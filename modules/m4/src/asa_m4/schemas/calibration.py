"""Calibration artifact (versioned JSON) and the decision rule it encodes.

Score direction everywhere: higher score = more support for the target phone.
A model maps a score to a verdict ``correct`` / ``error`` / ``uncertain``.

* ``threshold``: error if ``score <  threshold - band``; correct if ``score >= threshold + band``.
* ``platt`` / ``isotonic``: ``p_error`` from the fitted map; error if ``p >= t + band``,
  correct if ``p < t - band``.  Only these produce a calibrated probability.

Loading refuses a malformed artifact instead of repairing it: a default is used only for an
*absent* informational field, never for a wrong value (rules: ``docs/data_contract.md`` section 5).
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from reprlib import repr as short_repr
from typing import Any, NoReturn

import numpy as np

from ..config import CALIBRATION_FEATURES, CALIBRATION_METHODS
from ..exceptions import CalibrationError
from ..hashing import normalise_sha256
from ..inventory import split_stress

ARTIFACT_KIND = "asa_m4_calibration"
ARTIFACT_VERSION = "1.0"

# The model type each resolved method fits, for the global and the phone models.
_MODEL_TYPE = {
    "global_threshold": "threshold",
    "phone_specific_threshold": "threshold",
    "platt": "platt",
    "isotonic": "isotonic",
}
# The fitter places a threshold just below the lowest risk when it flags every dev phone.
_LOWEST_P_THRESHOLD = math.nextafter(0.0, -1.0)


@dataclass(frozen=True)
class Verdict:
    verdict: str  # "correct" | "error" | "uncertain"
    p_error: float | None
    threshold_used: float
    scope: str  # "global" | "phone:<ARPABET>"


def p_error_of(model: dict[str, Any], score: float) -> float | None:
    kind = model["type"]
    if kind == "platt":
        z = model["a"] * score + model["b"]
        return float(1.0 / (1.0 + np.exp(-z))) if z > -700 else 0.0
    if kind == "isotonic":
        return float(np.interp(score, model["x"], model["y"]))
    return None


def apply_model(model: dict[str, Any], score: float, band: float, scope: str = "global") -> Verdict:
    kind = model["type"]
    if kind == "threshold":
        t = float(model["threshold"])
        if score < t - band:
            v = "error"
        elif score >= t + band:
            v = "correct"
        else:
            v = "uncertain"
        return Verdict(v, None, t, scope)
    p = p_error_of(model, score)
    assert p is not None
    t = float(model["threshold_p_error"])
    if p >= t + band:
        v = "error"
    elif p < t - band:
        v = "correct"
    else:
        v = "uncertain"
    return Verdict(v, p, t, scope)


def _is_finite_number(value: object) -> bool:
    """A JSON number that fits a float; bool, NaN, infinity and oversized integers do not count."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and -sys.float_info.max <= value <= sys.float_info.max
    )


def is_valid_temperature(value: object) -> bool:
    """A posterior temperature is a finite number > 0 (bool is not a number here)."""
    return _is_finite_number(value) and value > 0  # type: ignore[operator]


def _refuse(field: str, expected: str, value: object) -> NoReturn:
    raise CalibrationError(
        f"Calibration artifact {field} must be {expected}; got {short_repr(value)}."
    )


def _object(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _refuse(field, "an object", value)
    return value


def _string_list(value: object, field: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        _refuse(field, "a list of strings", value)
    return value


def _number(obj: dict[str, Any], key: str, where: str) -> float:
    value = obj.get(key)
    if not _is_finite_number(value):
        _refuse(f"{where}{key}", "a finite number", value)
    return value  # type: ignore[return-value]


def _check_sha256(value: object, field: str) -> None:
    try:
        normalise_sha256(value)
    except ValueError:
        _refuse(field, "a SHA-256", value)


def _check_isotonic_points(model: dict[str, Any], where: str) -> None:
    for axis in ("x", "y"):
        points = model.get(axis)
        if not isinstance(points, list) or len(points) < 2:
            _refuse(f"{where}.{axis}", "a list of at least 2 numbers", points)
        if not all(_is_finite_number(v) for v in points):
            _refuse(f"{where}.{axis}", "a list of finite numbers", points)
    x, y = model["x"], model["y"]
    if len(x) != len(y):
        raise CalibrationError(
            f"Calibration artifact {where}.x and {where}.y must have equal length; "
            f"got {len(x)} and {len(y)}."
        )
    if any(a >= b for a, b in zip(x, x[1:], strict=False)):
        _refuse(f"{where}.x", "strictly increasing", x)
    if any(not 0 <= v <= 1 for v in y):
        _refuse(f"{where}.y", "probabilities in [0, 1]", y)
    # y is p_error and a higher score supports the target more, so p_error never rises with x.
    if any(a < b for a, b in zip(y, y[1:], strict=False)):
        _refuse(f"{where}.y", "non-increasing (p_error against ascending score)", y)


def _check_model(value: object, where: str, expected_type: str, method: str) -> None:
    model = _object(value, where)
    if model.get("type") != expected_type:
        _refuse(f"{where}.type", f"{expected_type!r} for method {method!r}", model.get("type"))
    if expected_type == "threshold":
        _number(model, "threshold", f"{where}.")
        return
    if expected_type == "platt":
        if _number(model, "a", f"{where}.") >= 0:
            _refuse(f"{where}.a", "negative (a higher score means fewer errors)", model["a"])
        _number(model, "b", f"{where}.")
    else:
        _check_isotonic_points(model, where)
    threshold = _number(model, "threshold_p_error", f"{where}.")
    if not _LOWEST_P_THRESHOLD <= threshold <= 1:
        _refuse(f"{where}.threshold_p_error", "a probability in [0, 1]", threshold)


def _check_models(d: dict[str, Any]) -> None:
    method = d["method"]
    expected_type = _MODEL_TYPE[method]
    _check_model(d["global_model"], "global_model", expected_type, method)
    phone_models = _object(d["phone_models"], "phone_models")
    if bool(phone_models) != (method == "phone_specific_threshold"):
        _refuse(
            "phone_models",
            "non-empty for method 'phone_specific_threshold' and empty for every other method",
            phone_models,
        )
    for phone, model in phone_models.items():
        if not _is_base_phone(phone):
            _refuse("phone_models key", "an upper-case ARPABET phone without stress", phone)
        _check_model(model, f"phone_models.{phone}", expected_type, method)


def _is_base_phone(label: str) -> bool:
    try:
        return split_stress(label) == (label, None)
    except ValueError:
        return False


def _recorded_temperature(dev: dict[str, Any]) -> float | None:
    value = dev.get("m3_temperature")
    if value is None:
        return None
    if not is_valid_temperature(value):
        _refuse("development_data.m3_temperature", "a finite number > 0", value)
    return float(value)


def _recorded_text(dev: dict[str, Any], key: str) -> str | None:
    value = dev.get(key)
    if value is not None and (not isinstance(value, str) or not value):
        _refuse(f"development_data.{key}", "a non-empty string or null", value)
    return value


def _recorded_int(dev: dict[str, Any], key: str) -> int | None:
    value = dev.get(key)
    if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
        _refuse(f"development_data.{key}", "an integer or null", value)
    return value


def _recorded_checkpoint(dev: dict[str, Any]) -> str | None:
    value = dev.get("m3_checkpoint_sha256")
    if value is not None:
        _check_sha256(value, "development_data.m3_checkpoint_sha256")
        return value
    # Otherwise a lost checkpoint would turn a scoped artifact into one applied to any model.
    m3_fields = ("m3_hidden_state_layer", "m3_encoder_revision", "m3_temperature")
    recorded = [key for key in m3_fields if dev.get(key) is not None]
    if recorded:
        _refuse("development_data.m3_checkpoint_sha256", f"recorded with {recorded}", value)
    return None


@dataclass(frozen=True)
class CalibrationScope:
    """The M3 model whose scores a calibration artifact was fitted on.

    LOSO-fitted artifacts record these in ``development_data``. Hand-fitted artifacts
    (``asa-m4 calibrate``) may record none, in which case the scope is unknown and
    ``is_scoped`` is False. ``m3_temperature`` is None for artifacts that do not record it;
    those apply only to scores at temperature 1.
    """

    m3_checkpoint_sha256: str | None
    outer_fold_speaker: str | None
    outer_seed: int | None
    m3_hidden_state_layer: int | None
    m3_encoder_revision: str | None
    m3_temperature: float | None
    development_speakers: tuple[str, ...]

    @property
    def is_scoped(self) -> bool:
        return self.m3_checkpoint_sha256 is not None

    @classmethod
    def from_development_data(cls, dev: dict[str, Any]) -> CalibrationScope:
        return cls(
            outer_fold_speaker=_recorded_text(dev, "outer_fold_speaker"),
            outer_seed=_recorded_int(dev, "outer_seed"),
            m3_hidden_state_layer=_recorded_int(dev, "m3_hidden_state_layer"),
            m3_encoder_revision=_recorded_text(dev, "m3_encoder_revision"),
            m3_temperature=_recorded_temperature(dev),
            m3_checkpoint_sha256=_recorded_checkpoint(dev),  # last: it reads the fields above
            development_speakers=tuple(
                _string_list(dev.get("speaker_ids", []), "development_data.speaker_ids")
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "m3_checkpoint_sha256": self.m3_checkpoint_sha256,
            "outer_fold_speaker": self.outer_fold_speaker,
            "outer_seed": self.outer_seed,
            "m3_hidden_state_layer": self.m3_hidden_state_layer,
            "m3_encoder_revision": self.m3_encoder_revision,
            "m3_temperature": self.m3_temperature,
            "development_speakers": list(self.development_speakers),
        }


@dataclass
class CalibrationArtifact:
    calibration_version: str
    created_at: str
    method: str
    feature: str
    objective: str
    uncertain_band_width: float
    inventory: dict[str, Any]
    development_data: dict[str, Any]
    global_model: dict[str, Any]
    phone_models: dict[str, dict[str, Any]]
    metrics: dict[str, Any]
    settings: dict[str, Any]
    notes: list[str]
    schema_version: str = ARTIFACT_VERSION
    kind: str = ARTIFACT_KIND

    @property
    def scope(self) -> CalibrationScope:
        return CalibrationScope.from_development_data(self.development_data)

    def model_for(self, phone: str) -> tuple[dict[str, Any], str]:
        if phone in self.phone_models:
            return self.phone_models[phone], f"phone:{phone}"
        return self.global_model, "global"

    def verdict(self, phone: str, score: float) -> Verdict:
        model, scope = self.model_for(phone)
        return apply_model(model, score, self.uncertain_band_width, scope)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "calibration_version": self.calibration_version,
            "created_at": self.created_at,
            "method": self.method,
            "feature": self.feature,
            "objective": self.objective,
            "uncertain_band_width": self.uncertain_band_width,
            "inventory": self.inventory,
            "development_data": self.development_data,
            "global_model": self.global_model,
            "phone_models": self.phone_models,
            "metrics": self.metrics,
            "settings": self.settings,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: Any) -> CalibrationArtifact:
        """Validate parsed JSON; a malformed value raises CalibrationError naming its field."""
        d = _object(d, "root")
        if d.get("kind") != ARTIFACT_KIND:
            raise CalibrationError(
                f"Not an M4 calibration artifact (kind={short_repr(d.get('kind'))})."
            )
        if d.get("schema_version") != ARTIFACT_VERSION:
            raise CalibrationError(
                f"Unsupported calibration schema_version {short_repr(d.get('schema_version'))}."
            )
        for key in (
            "method",
            "feature",
            "global_model",
            "phone_models",
            "uncertain_band_width",
            "development_data",
            "inventory",
        ):
            if key not in d:
                raise CalibrationError(f"Calibration artifact missing {key!r}.")
        if d["feature"] not in CALIBRATION_FEATURES:
            _refuse("feature", f"one of {CALIBRATION_FEATURES}", d["feature"])
        if d["method"] not in CALIBRATION_METHODS or d["method"] == "auto":
            _refuse("method", f"a resolved method, one of {tuple(_MODEL_TYPE)}", d["method"])
        _check_models(d)
        # In score units for a threshold model, in p_error units for platt and isotonic.
        band = _number(d, "uncertain_band_width", "")
        if band < 0:
            _refuse("uncertain_band_width", ">= 0", band)
        development_data = _object(d["development_data"], "development_data")
        if "speaker_ids" not in development_data:  # the speaker-leakage checks read it
            raise CalibrationError("Calibration artifact missing 'development_data.speaker_ids'.")
        speakers = CalibrationScope.from_development_data(development_data).development_speakers
        if not speakers or "" in speakers:
            _refuse("development_data.speaker_ids", "a non-empty list of ids", list(speakers))
        inventory = _object(d["inventory"], "inventory")
        if "fingerprint_sha256" in inventory:
            _check_sha256(inventory["fingerprint_sha256"], "inventory.fingerprint_sha256")
        for key in ("calibration_version", "created_at", "objective"):
            if not isinstance(d.get(key, ""), str):
                _refuse(key, "a string", d[key])
        return cls(
            calibration_version=d.get("calibration_version", ""),
            created_at=d.get("created_at", ""),
            method=d["method"],
            feature=d["feature"],
            objective=d.get("objective", ""),
            uncertain_band_width=float(band),
            inventory=inventory,
            development_data=development_data,
            global_model=d["global_model"],
            phone_models=d["phone_models"],
            metrics=_object(d.get("metrics", {}), "metrics"),
            settings=_object(d.get("settings", {}), "settings"),
            notes=list(_string_list(d.get("notes", []), "notes")),
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> CalibrationArtifact:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError) as exc:  # ValueError: bad UTF-8 or JSON
            raise CalibrationError(f"Cannot read calibration artifact {path}: {exc}") from exc
        return cls.from_dict(data)

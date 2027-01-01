"""Calibration artifact (versioned JSON) and the decision rule it encodes.

Score direction everywhere: higher score = more support for the target phone.
A model maps a score to a verdict ``correct`` / ``error`` / ``uncertain``.

* ``threshold``: error if ``score <  threshold - band``; correct if ``score >= threshold + band``.
* ``platt`` / ``isotonic``: ``p_error`` from the fitted map; error if ``p >= t + band``,
  correct if ``p < t - band``.  Only these produce a calibrated probability.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import CALIBRATION_FEATURES, CALIBRATION_METHODS
from ..exceptions import CalibrationError

ARTIFACT_KIND = "asa_m4_calibration"
ARTIFACT_VERSION = "1.0"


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


def is_valid_temperature(value: object) -> bool:
    """A posterior temperature is a finite number > 0 (bool is not a number here)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 < value <= sys.float_info.max  # False for NaN, infinity and oversized integers
    )


def _recorded_temperature(dev: dict[str, Any]) -> float | None:
    value = dev.get("m3_temperature")
    if value is None:
        return None
    if not is_valid_temperature(value):
        raise CalibrationError(
            f"Calibration development_data.m3_temperature must be a finite number > 0; "
            f"got {value!r}."
        )
    return float(value)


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
        seed = dev.get("outer_seed")
        layer = dev.get("m3_hidden_state_layer")
        return cls(
            m3_checkpoint_sha256=dev.get("m3_checkpoint_sha256") or None,
            outer_fold_speaker=dev.get("outer_fold_speaker") or None,
            outer_seed=None if seed is None else int(seed),
            m3_hidden_state_layer=None if layer is None else int(layer),
            m3_encoder_revision=dev.get("m3_encoder_revision") or None,
            m3_temperature=_recorded_temperature(dev),
            development_speakers=tuple(str(s) for s in dev.get("speaker_ids", [])),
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
    def from_dict(cls, d: dict[str, Any]) -> CalibrationArtifact:
        if d.get("kind") != ARTIFACT_KIND:
            raise CalibrationError(f"Not an M4 calibration artifact (kind={d.get('kind')!r}).")
        if d.get("schema_version") != ARTIFACT_VERSION:
            raise CalibrationError(
                f"Unsupported calibration schema_version {d.get('schema_version')!r}."
            )
        for key in ("method", "feature", "global_model", "development_data", "inventory"):
            if key not in d:
                raise CalibrationError(f"Calibration artifact missing {key!r}.")
        if not isinstance(d["development_data"], dict):
            raise CalibrationError("Calibration development_data must be an object.")
        _recorded_temperature(d["development_data"])
        if d["feature"] not in CALIBRATION_FEATURES:
            raise CalibrationError(f"Unknown calibration feature {d['feature']!r}.")
        if d["method"] not in CALIBRATION_METHODS or d["method"] == "auto":
            raise CalibrationError(f"Invalid resolved calibration method {d['method']!r}.")
        for model in [d["global_model"], *d.get("phone_models", {}).values()]:
            if model.get("type") not in ("threshold", "platt", "isotonic"):
                raise CalibrationError(f"Unknown model type {model.get('type')!r}.")
        return cls(
            calibration_version=str(d.get("calibration_version", "")),
            created_at=str(d.get("created_at", "")),
            method=d["method"],
            feature=d["feature"],
            objective=str(d.get("objective", "")),
            uncertain_band_width=float(d.get("uncertain_band_width", 0.0)),
            inventory=d["inventory"],
            development_data=d["development_data"],
            global_model=d["global_model"],
            phone_models=d.get("phone_models", {}),
            metrics=d.get("metrics", {}),
            settings=d.get("settings", {}),
            notes=list(d.get("notes", [])),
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
            return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            raise CalibrationError(f"Cannot read calibration artifact {path}: {exc}") from exc

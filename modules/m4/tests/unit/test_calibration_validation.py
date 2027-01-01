"""Loading a calibration artifact: valid formats load unchanged, malformed ones are refused.

Every case goes through the production loader. All artifacts are SYNTHETIC.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from asa_m4.calibration.calibrator import CalibrationExamples, fit_calibration
from asa_m4.config import CalibrationSettings
from asa_m4.exceptions import CalibrationError, InventoryMismatchError
from asa_m4.pipeline import load_calibration
from asa_m4.schemas.calibration import CalibrationArtifact
from conftest import make_artifact

pytestmark = pytest.mark.synthetic

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "synthetic_calibration_artifact.json"
THRESHOLD = {"type": "threshold", "threshold": -1.5}
PLATT = {"type": "platt", "a": -1.25, "b": 0.5, "threshold_p_error": 0.4}
# p_error against ascending score, so a fitted map never increases.
ISOTONIC = {
    "type": "isotonic",
    "x": [-2.0, 0.0, 3.0],
    "y": [1.0, 0.5, 0.0],
    "threshold_p_error": 0.5,
}
GLOBAL_MODELS = {"global_threshold": THRESHOLD, "platt": PLATT, "isotonic": ISOTONIC}
MISSING = object()


def _raw(method: str = "global_threshold", **changes: Any) -> dict[str, Any]:
    """A valid artifact as parsed JSON, with top-level fields replaced or removed."""
    d = make_artifact().to_dict()
    d.update(method=method, global_model=GLOBAL_MODELS.get(method, THRESHOLD))
    if method == "phone_specific_threshold":
        d["phone_models"] = {"AA": {**THRESHOLD, "n_dev": 40}, "ZH": {**THRESHOLD, "threshold": 2}}
    for key, value in changes.items():
        if value is MISSING:
            del d[key]
        else:
            d[key] = value
    return copy.deepcopy(d)


def _load(tmp_path: Path, data: Any) -> CalibrationArtifact:
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(data), encoding="utf-8")  # writes NaN/Infinity literals as such
    return CalibrationArtifact.load(path)


# ------------------------------------------------------------------------------ accepted
@pytest.mark.parametrize("method", [*GLOBAL_MODELS, "phone_specific_threshold"])
def test_every_fitted_format_loads_unchanged(tmp_path, method):
    data = _raw(method, uncertain_band_width=0.1)
    assert _load(tmp_path, data).to_dict() == data


def test_bundled_example_loads(inv):
    assert load_calibration(EXAMPLE, inv) is not None


def test_integer_numbers_and_unknown_informational_keys_are_accepted(tmp_path):
    data = _raw(
        uncertain_band_width=0, global_model={"type": "threshold", "threshold": 1, "x_note": "?"}
    )
    art = _load(tmp_path, {**data, "added_by_a_later_writer": {"a": 1}})
    assert art.verdict("AA", 1.0).verdict == "correct"


@pytest.mark.parametrize(
    ("key", "default"),
    [("calibration_version", ""), ("created_at", ""), ("objective", ""), ("metrics", {}),
     ("settings", {}), ("notes", [])],
)  # fmt: skip
def test_absent_informational_field_has_a_documented_default(tmp_path, key, default):
    assert getattr(_load(tmp_path, _raw(**{key: MISSING})), key) == default


def test_legacy_artifact_without_recorded_temperature_or_scope_loads(tmp_path):
    art = _load(tmp_path, _raw(development_data={"speaker_ids": ["A"]}))
    assert art.scope.m3_temperature is None and not art.scope.is_scoped


@pytest.mark.parametrize("method", [*GLOBAL_MODELS, "phone_specific_threshold"])
@pytest.mark.parametrize("separable", [False, True])
def test_artifacts_from_the_fitter_load(tmp_path, method, separable):
    rng = np.random.default_rng(3)
    error = np.tile([0, 1, 0, 1], 100)
    scores = np.where(error == 1, -2.0, 2.0) + (0 if separable else rng.normal(0, 2.5, 400))
    examples = CalibrationExamples(
        [f"S{i % 4 // 2}{i % 3}" for i in range(400)], ["AA", "AA", "S", "S"] * 100, scores, error
    )
    settings = CalibrationSettings(method=method, tune_uncertain_band=True)
    fitted = fit_calibration(examples, settings, inventory_info={}, dev_info={})
    fitted.save(tmp_path / "fitted.json")
    assert CalibrationArtifact.load(tmp_path / "fitted.json").to_dict() == fitted.to_dict()


def test_fitted_threshold_just_below_zero_probability_loads(tmp_path):
    # best_risk_threshold returns nextafter(0, -inf) when every dev phone is flagged.
    model = {**ISOTONIC, "threshold_p_error": math.nextafter(0.0, -1.0)}
    assert _load(tmp_path, _raw("isotonic", global_model=model)).global_model == model


# ------------------------------------------------------------------------------ refused
@pytest.mark.parametrize("root", [[], "x", 1, None, True, [{"kind": "asa_m4_calibration"}]])
def test_non_object_artifact_is_refused(tmp_path, root):
    with pytest.raises(CalibrationError, match="object"):
        _load(tmp_path, root)


@pytest.mark.parametrize("raw", [b"", b"{", b"\xff\xfe{}", b"[" * 200_000, b"1" * 5000])
def test_unparseable_file_is_refused(tmp_path, raw):
    path = tmp_path / "cal.json"
    path.write_bytes(raw)
    with pytest.raises(CalibrationError, match="Cannot read"):
        CalibrationArtifact.load(path)


@pytest.mark.parametrize(
    "key",
    ["kind", "schema_version", "method", "feature", "global_model", "phone_models",
     "uncertain_band_width", "development_data", "inventory"],
)  # fmt: skip
def test_missing_required_field_is_refused_by_name(tmp_path, key):
    with pytest.raises(CalibrationError, match=key):
        _load(tmp_path, {k: v for k, v in _raw().items() if k != key})


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        *[
            ("uncertain_band_width", v)
            for v in (None, "0.1", True, -0.1, math.nan, math.inf, [], 10**400)
        ],
        *[("phone_models", v) for v in (None, [], "x", 0)],
        *[("global_model", v) for v in (None, [], "threshold")],
        *[("inventory", v) for v in (None, [], "asa-arpabet-cmu39")],
        *[(k, v) for k in ("metrics", "settings") for v in (None, [], "x")],
        *[("notes", v) for v in (None, "note", {}, [1])],
        *[
            (k, v)
            for k in ("calibration_version", "created_at", "objective")
            for v in (None, 1, [])
        ],
        *[("method", v) for v in ("auto", "x", None, [])],
        *[("feature", v) for v in ("x", None, {})],
        *[("schema_version", v) for v in ("2.0", 1.0, None)],
    ],
)
def test_wrong_top_level_value_is_refused_by_name(tmp_path, key, bad):
    with pytest.raises(CalibrationError, match=key):
        _load(tmp_path, {**_raw(), key: bad})


NOT_FINITE_NUMBERS = (None, "1", True, math.nan, math.inf, -math.inf, [], 10**400, MISSING)


@pytest.mark.parametrize(
    ("method", "field", "bad"),
    [
        ("global_threshold", "type", "platt"),
        ("global_threshold", "type", "other"),
        ("global_threshold", "type", MISSING),
        *[("global_threshold", "threshold", v) for v in NOT_FINITE_NUMBERS],
        *[("platt", f, v) for f in ("a", "b") for v in NOT_FINITE_NUMBERS],
        # A slope that is not negative would call well-supported phones errors.
        *[("platt", "a", v) for v in (0, 1.5)],
        *[
            (m, "threshold_p_error", v)
            for m in ("platt", "isotonic")
            for v in (*NOT_FINITE_NUMBERS, -0.01, 1.01)
        ],
        *[
            ("isotonic", f, v)
            for f in ("x", "y")
            for v in (MISSING, None, "abc", {}, [], [0.5], [1.0, 0.5])
        ],
        *[
            ("isotonic", "x", v)
            for v in ([0.0, 0.0, 1.0], [1.0, 0.0, 2.0], [0.0, math.nan, 2.0], [0, True, 2])
        ],
        *[
            ("isotonic", "y", v)
            for v in ([0.0, 0.5, 1.0], [1.1, 0.5, 0.0], [1.0, 0.5, -0.1], [1.0, "0.5", 0.0])
        ],
    ],
)
def test_malformed_model_is_refused_with_its_path(tmp_path, method, field, bad):
    model = {k: v for k, v in {**GLOBAL_MODELS[method], field: bad}.items() if v is not MISSING}
    with pytest.raises(CalibrationError, match=rf"global_model\.{field}"):
        _load(tmp_path, _raw(method, global_model=model))


@pytest.mark.parametrize(
    "bad",
    [None, [], {}, {"type": "threshold"}, {"type": "threshold", "threshold": math.nan},
     {"type": "threshold", "treshold": 1.0}, PLATT],
)  # fmt: skip
def test_malformed_phone_model_names_the_phone(tmp_path, bad):
    with pytest.raises(CalibrationError, match=r"phone_models\.AA"):
        _load(tmp_path, _raw("phone_specific_threshold", phone_models={"S": THRESHOLD, "AA": bad}))


@pytest.mark.parametrize("phone", ["", "aa", "AA1", " AA", "AA\n", "A-A", "1"])
def test_phone_key_that_could_never_match_is_refused(tmp_path, phone):
    with pytest.raises(CalibrationError, match="phone_models"):
        _load(tmp_path, _raw("phone_specific_threshold", phone_models={phone: THRESHOLD}))


def test_phone_outside_the_inventory_is_refused(tmp_path, inv):
    path = tmp_path / "cal.json"
    data = _raw("phone_specific_threshold", phone_models={"AA": THRESHOLD, "QQ": THRESHOLD})
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(InventoryMismatchError, match="QQ"):
        load_calibration(path, inv)


@pytest.mark.parametrize(
    ("method", "phone_models"),
    [
        ("phone_specific_threshold", {}),
        ("global_threshold", {"AA": THRESHOLD}),
        ("platt", {"AA": PLATT}),
    ],
)
def test_phone_models_that_contradict_the_method_are_refused(tmp_path, method, phone_models):
    with pytest.raises(CalibrationError, match="phone_models"):
        _load(tmp_path, _raw(method, phone_models=phone_models))


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        *[("m3_checkpoint_sha256", v) for v in ("", "abc", 1, [], "g" * 64)],
        *[(f, v) for f in ("outer_fold_speaker", "m3_encoder_revision") for v in ("", 1, [])],
        *[(f, v) for f in ("outer_seed", "m3_hidden_state_layer") for v in ("42", 1.5, True, [])],
        *[("speaker_ids", v) for v in (None, "ABC", {}, [1], [None], [], [""])],
        *[("m3_temperature", v) for v in (0, -1, "1", True, math.nan)],
    ],
)
def test_malformed_scope_field_is_refused_by_name(tmp_path, field, bad):
    with pytest.raises(CalibrationError, match=rf"development_data\.{field}"):
        _load(tmp_path, _raw(development_data={"speaker_ids": ["A"], field: bad}))


def test_missing_speaker_ids_is_refused_because_leakage_checks_need_it(tmp_path):
    with pytest.raises(CalibrationError, match="speaker_ids"):
        _load(tmp_path, _raw(development_data={"speakers_ids": ["A"]}))


@pytest.mark.parametrize(
    "recorded",
    [{"m3_temperature": 1.5}, {"m3_hidden_state_layer": 18}, {"m3_encoder_revision": "rev"}],
)
def test_m3_scope_without_its_checkpoint_is_refused_not_unscoped(tmp_path, recorded):
    data = {"speaker_ids": ["A"], "m3_checkpont_sha256": "a" * 64, **recorded}
    with pytest.raises(CalibrationError, match="m3_checkpoint_sha256"):
        _load(tmp_path, _raw(development_data=data))


def test_legacy_fold_and_seed_without_checkpoint_stay_unscoped(tmp_path):
    data = {"speaker_ids": ["A"], "outer_fold_speaker": "B", "outer_seed": 42}
    assert not _load(tmp_path, _raw(development_data=data)).scope.is_scoped


@pytest.mark.parametrize("bad", [None, "", "abc", 1])
def test_malformed_inventory_fingerprint_is_refused_not_skipped(tmp_path, bad):
    inventory = {"id": "asa-arpabet-cmu39", "version": "1.0.0", "fingerprint_sha256": bad}
    with pytest.raises(CalibrationError, match=r"inventory\.fingerprint_sha256"):
        _load(tmp_path, _raw(inventory=inventory))

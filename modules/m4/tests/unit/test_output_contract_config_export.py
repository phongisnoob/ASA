"""Output-schema guard, configuration strictness and deterministic JSON export (synthetic)."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from asa_m4.config import (
    CalibrationSettings,
    EvaluationSettings,
    config_hash,
    load_calibration_settings,
    load_config,
    load_evaluation_settings,
)
from asa_m4.exceptions import ConfigError
from asa_m4.reporting.json_exporter import dumps, to_jsonable
from asa_m4.schemas.m4_output import validate_output
from conftest import make_artifact, run
from fixtures.synthetic import build_sample

pytestmark = pytest.mark.synthetic


@pytest.fixture
def good(tmp_path, cfg):
    return run(build_sample(substitutions={0: "S"}), tmp_path, cfg)


@pytest.fixture
def good_cal(tmp_path, cfg):
    return run(build_sample(substitutions={0: "S"}), tmp_path, cfg, make_artifact(0.0))


def test_valid_results_pass(good, good_cal):
    assert validate_output(good) == [] and validate_output(good_cal) == []


def test_validator_rejects_definitive_decisions_without_calibration(good):
    bad = copy.deepcopy(good)
    bad["phone_results"][0]["decision"] = "correct"
    assert any("without calibration" in p for p in validate_output(bad))
    bad = copy.deepcopy(good)
    bad["phone_results"][0]["calibrated_confidence"] = 0.9
    assert any("calibrated_confidence set without calibration" in p for p in validate_output(bad))


def test_validator_structural_errors(good_cal):
    for mutate, needle in [
        (lambda r: r.pop("summary"), "missing top-level"),
        (lambda r: r.update(kind="x"), "kind mismatch"),
        (lambda r: r.update(schema_version="2"), "schema_version"),
        (lambda r: r.update(analysis_status="done"), "analysis_status"),
        (lambda r: r["phone_results"][0].pop("log_margin"), "missing field"),
        (lambda r: r["phone_results"][0].update(decision="maybe"), "bad decision"),
        (
            lambda r: r["phone_results"][0].update(error_type="insertion", decision="substitution"),
            "error_type must equal",
        ),
        (lambda r: r["phone_results"][1].update(error_type="deletion"), "must be null"),
        (lambda r: r["phone_results"][0].update(error_type="weird"), "bad error_type"),
        (lambda r: r["phone_results"][0].update(log_margin=float("nan")), "non-finite"),
        (lambda r: r["phone_results"][0].update(reason_codes="x"), "reason_codes"),
    ]:
        bad = copy.deepcopy(good_cal)
        mutate(bad)
        assert any(needle in p for p in validate_output(bad)), needle


def test_validator_enforces_insertion_count_invariants(good):
    bad = copy.deepcopy(good)
    bad["summary"]["n_insertion_candidates"] = len(bad["insertion_candidates"]) + 1
    assert any("must equal len(insertion_candidates)" in p for p in validate_output(bad))
    bad = copy.deepcopy(good)
    bad["summary"]["n_insertion_candidates_detected"] += 1
    assert any("must equal detected" in p for p in validate_output(bad))


CONTRACT = Path(__file__).resolve().parents[4] / "contracts" / "m4" / "m4-output.schema.json"


@pytest.mark.skipif(not CONTRACT.is_file(), reason="monorepo contracts/ not present")
def test_published_contract_matches_validator(good, good_cal):
    """Regression: the contract listed 'calibrated', which M4 never emits."""
    from asa_m4.schemas.m4_output import ANALYSIS_STATUSES, KIND, SCHEMA_VERSION

    schema = json.loads(CONTRACT.read_text(encoding="utf-8"))
    props = schema["properties"]
    assert set(props["analysis_status"]["enum"]) == set(ANALYSIS_STATUSES)
    assert props["kind"]["const"] == KIND and props["schema_version"]["const"] == SCHEMA_VERSION
    for result in (good, good_cal):
        assert set(schema["required"]) <= set(result)
        assert result["analysis_status"] in props["analysis_status"]["enum"]
        assert set(props["summary"]["properties"]) <= set(result["summary"])
    scope_status = props["calibration"]["properties"]["scope"]["properties"]["status"]["enum"]
    assert good_cal["calibration"]["scope"]["status"] in scope_status
    assert good["calibration"]["scope"] is None


def test_json_export_is_stable_and_strict():
    d = {"b": np.float32(1.5), "a": np.arange(3), "n": float("nan"), "t": (1, 2), "i": np.int64(4)}
    out = json.loads(dumps(d))
    assert out == {"b": 1.5, "a": [0, 1, 2], "n": None, "t": [1, 2], "i": 4}
    assert dumps({"x": 1}) == dumps({"x": 1}) and dumps({"x": 1}).endswith("\n")
    assert to_jsonable({"k": [np.float64(2.0)]}) == {"k": [2.0]}
    with pytest.raises(ValueError):
        json.dumps({"x": float("inf")}, allow_nan=False)  # what M4 relies on: inf is never written


def test_default_config_file_equals_builtin_defaults():
    assert config_hash(load_config("configs/default.yaml")) == config_hash(load_config(None))


@pytest.mark.parametrize(
    "snippet,msg",
    [
        ("scoring: {epsilonn: 1}", "unknown key"),
        ("bogus: 1", "unknown key"),
        ("scoring: {epsilon: -1}", "epsilon"),
        ("scoring: {primary_score: magic}", "primary_score"),
        ("frame_mapping: {min_usable_frames: 0}", "min_usable_frames"),
        ("alignment_qc: {on_unusable: ignore}", "on_unusable"),
        ("sequence: {substitution_cost: 0}", "substitution_cost"),
        ("sensitivity: {shift_seconds: [0]}", "shift_seconds"),
        ("scoring: 5", "mapping"),
        ("inventory: {ctc_blank_id: abc}", "expected int"),
        ("alignment_qc: {accepted_statuses: success}", "list"),
        ("logging: {level: LOUD}", "logging.level"),
    ],
)
def test_config_rejects_bad_values(tmp_path, snippet, msg):
    p = tmp_path / "c.yaml"
    p.write_text(snippet)
    with pytest.raises(ConfigError, match=msg):
        load_config(p)


def test_config_file_errors_and_overrides(tmp_path):
    with pytest.raises(ConfigError, match="Cannot read"):
        load_config(tmp_path / "missing.yaml")
    p = tmp_path / "c.yaml"
    p.write_text(
        "scoring: {epsilon: 1}\n"
        "frame_mapping: {boundary_margin_seconds: 0.01}\n"
        "alignment_qc: {accepted_statuses: [success, partial]}"
    )
    c = load_config(p)
    assert c.scoring.epsilon == 1.0 and isinstance(c.scoring.epsilon, float)
    assert (
        c.alignment_qc.accepted_statuses == ("success", "partial")
        and c.frame_mapping.boundary_margin_seconds == 0.01
    )
    assert config_hash(c) != config_hash(load_config(None))


def test_calibration_and_evaluation_settings(tmp_path):
    assert load_calibration_settings("configs/calibration.yaml") == CalibrationSettings()
    assert load_evaluation_settings("configs/evaluation.yaml") == EvaluationSettings()
    for text in (
        "method: magic",
        "feature: nope",
        "objective: acc",
        "cv_folds: 1",
        "uncertain_band_width: -1",
    ):
        p = tmp_path / "c.yaml"
        p.write_text(text)
        with pytest.raises(ConfigError):
            load_calibration_settings(p)
    p.write_text("ece_bins: 0")
    with pytest.raises(ConfigError):
        load_evaluation_settings(p)


def test_no_hardcoded_decision_thresholds_in_source():
    """The prompt forbids universal thresholds such as 0.7 / 0.5 / 0.8 baked into the code."""
    import re
    from pathlib import Path

    banned = re.compile(r"(?<![\w.])0\.(7|8|9|5)\b(?!\d)")
    allowed_files = {"posterior_processor.py"}  # none expected; kept explicit
    offenders = []
    for path in Path("src/asa_m4").rglob("*.py"):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#")[0]
            if banned.search(code) and path.name not in allowed_files and "docstring" not in code:
                offenders.append(f"{path}:{n}: {line.strip()}")
    assert offenders == [], "\n".join(offenders)

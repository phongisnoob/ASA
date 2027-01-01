"""A calibration artifact must only be applied to scores from the M3 model it was fitted on.

All artifacts and samples here are SYNTHETIC; the checkpoint hashes are placeholders.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from asa_m4.calibration.scope import check_calibration_scope
from asa_m4.exceptions import CalibrationError, CalibrationScopeError
from asa_m4.schemas.calibration import CalibrationArtifact
from asa_m4.schemas.m4_output import Reason, validate_output
from conftest import make_artifact, run
from fixtures.synthetic import build_sample

pytestmark = pytest.mark.synthetic

SHA_A = "a" * 64
SHA_B = "b" * 64
REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"


def _provenance(**changes: object) -> dict[str, object]:
    return {
        "checkpoint_sha256": SHA_A,
        "checkpoint_fold": 1,
        "checkpoint_seed": 42,
        "held_out_speaker": "HQTV",
        "hidden_state_layer": 18,
        "resolved_model_revision": REVISION,
        **changes,
    }


def _scoped_artifact(speakers: list[str] | None = None) -> CalibrationArtifact:
    art = make_artifact(0.0, speakers=speakers or ["PNV", "THV", "TLV"])
    art.development_data.update(
        {
            "m3_checkpoint_sha256": SHA_A,
            "outer_fold_speaker": "HQTV",
            "outer_seed": 42,
            "m3_hidden_state_layer": 18,
            "m3_encoder_revision": REVISION,
        }
    )
    return art


def _sample_with_provenance(provenance: dict[str, object] | None, speaker: str = "LEARNER"):
    smp = build_sample(substitutions={0: "S"}, speaker_id=speaker)
    meta = dict(smp.meta)
    if provenance is not None:
        meta["model_provenance"] = provenance
    return dataclasses.replace(smp, meta=meta)


def test_unscoped_artifact_is_applied_but_reported_unverified(tmp_path, cfg):
    res = run(build_sample(substitutions={0: "S"}), tmp_path, cfg, make_artifact(0.0))
    scope = res["calibration"]["scope"]
    assert res["calibration"]["applied"] is True
    assert scope["verified"] is False and scope["status"] == "unscoped"
    assert validate_output(res) == []


def test_matching_scope_is_verified(tmp_path, cfg):
    res = run(_sample_with_provenance(_provenance()), tmp_path, cfg, _scoped_artifact())
    scope = res["calibration"]["scope"]
    assert res["analysis_status"] == "scored_calibrated"
    assert scope["verified"] is True and scope["status"] == "verified"
    assert scope["m3_checkpoint_sha256"] == SHA_A
    assert validate_output(res) == []


@pytest.mark.parametrize(
    "change",
    [
        {"checkpoint_sha256": SHA_B},
        {"held_out_speaker": "PNV"},
        {"checkpoint_seed": 52},
        {"hidden_state_layer": 17},
        {"resolved_model_revision": "0" * 40},
    ],
)
def test_mismatched_scope_is_refused(tmp_path, cfg, change):
    with pytest.raises(CalibrationScopeError, match="does not apply"):
        run(_sample_with_provenance(_provenance(**change)), tmp_path, cfg, _scoped_artifact())


def test_scoped_artifact_refuses_m3_output_without_provenance(tmp_path, cfg):
    with pytest.raises(CalibrationScopeError, match="no model_provenance"):
        run(_sample_with_provenance(None), tmp_path, cfg, _scoped_artifact())


def test_scope_error_is_a_calibration_error():
    assert issubclass(CalibrationScopeError, CalibrationError)


def test_development_speaker_is_flagged_as_in_sample(tmp_path, cfg):
    res = run(
        _sample_with_provenance(_provenance(), speaker="PNV"), tmp_path, cfg, _scoped_artifact()
    )
    assert res["calibration"]["scope"]["status"] == "verified_in_sample_speaker"
    codes = {flag["code"] for flag in res["quality_flags"]}
    assert Reason.CALIBRATION_SPEAKER_IN_DEVELOPMENT in codes


def test_scope_survives_artifact_roundtrip(tmp_path):
    art = _scoped_artifact()
    art.save(tmp_path / "cal.json")
    loaded = CalibrationArtifact.load(tmp_path / "cal.json")
    assert loaded.scope == art.scope and loaded.scope.is_scoped


def test_check_scope_ignores_fields_the_artifact_does_not_record():
    art = make_artifact(0.0)
    art.development_data["m3_checkpoint_sha256"] = SHA_A
    block = check_calibration_scope(art, {"checkpoint_sha256": SHA_A}, speaker_id=None)
    assert block["verified"] is True


# ------------------------------------------------------------------ posterior temperature
# M3 exports softmax(logits / T) and records model_provenance.temperature only when T != 1.
def _artifact_at(temperature: object) -> CalibrationArtifact:
    art = _scoped_artifact()
    art.development_data["m3_temperature"] = temperature
    return art


def test_matching_temperature_is_verified_and_reported(tmp_path, cfg):
    sample = _sample_with_provenance(_provenance(temperature=1.5))
    res = run(sample, tmp_path, cfg, _artifact_at(1.5))
    scope = res["calibration"]["scope"]
    assert scope["verified"] is True and scope["m3_temperature"] == 1.5
    assert validate_output(res) == []


def test_recorded_temperature_one_matches_m3_output_that_omits_it():
    block = check_calibration_scope(_artifact_at(1.0), _provenance())
    assert block["verified"] is True and block["m3_temperature"] == 1.0


@pytest.mark.parametrize(
    ("fitted", "served"),
    [(1.5, {}), (1.0, {"temperature": 2.0}), (1.5, {"temperature": 2.0})],
)
def test_temperature_mismatch_is_refused(tmp_path, cfg, fitted, served):
    with pytest.raises(CalibrationScopeError, match="temperature"):
        run(_sample_with_provenance(_provenance(**served)), tmp_path, cfg, _artifact_at(fitted))


def test_artifact_without_recorded_temperature_still_applies_to_unscaled_scores():
    block = check_calibration_scope(_scoped_artifact(), _provenance())
    assert block["verified"] is True and block["m3_temperature"] is None


def test_artifact_without_recorded_temperature_is_refused_for_scaled_scores():
    with pytest.raises(CalibrationScopeError, match="records no m3_temperature"):
        check_calibration_scope(_scoped_artifact(), _provenance(temperature=1.5))


@pytest.mark.parametrize("bad", ["1.5", True, None, 0, -1.0, float("nan"), float("inf"), 10**400])
def test_invalid_m3_temperature_is_refused(bad):
    with pytest.raises(CalibrationScopeError, match="temperature"):
        check_calibration_scope(_artifact_at(1.0), _provenance(temperature=bad))


@pytest.mark.parametrize("bad", ["1.5", True, 0, -1.0, float("nan"), float("inf"), 10**400])
def test_invalid_artifact_temperature_is_rejected_on_load(bad):
    with pytest.raises(CalibrationError, match="m3_temperature"):
        CalibrationArtifact.from_dict(_artifact_at(bad).to_dict())


@pytest.mark.parametrize("bad", [None, [], "x"])
def test_artifact_with_non_object_development_data_is_rejected_on_load(bad):
    with pytest.raises(CalibrationError, match="development_data"):
        CalibrationArtifact.from_dict({**_scoped_artifact().to_dict(), "development_data": bad})


@pytest.mark.parametrize("temperature", [1.5, True])
def test_loso_protocol_refuses_temperature_scaled_m3_output(tmp_path, temperature):
    from asa_m4.evaluation.loso_runner import XLSR_REVISION, _validate_m3_provenance
    from asa_m4.exceptions import M4Error

    path = tmp_path / "s.m3.json"
    good = _provenance(resolved_model_revision=XLSR_REVISION)
    path.write_text(json.dumps({"model_provenance": good}), encoding="utf-8")
    _validate_m3_provenance(path, "HQTV", 42, SHA_A)
    path.write_text(json.dumps({"model_provenance": {**good, "temperature": temperature}}), "utf-8")
    with pytest.raises(M4Error, match="temperature"):
        _validate_m3_provenance(path, "HQTV", 42, SHA_A)


# ----------------------------------------------------------------------------- public CLI
def test_cli_inspect_calibration_prints_scope(tmp_path, capsys):
    from asa_m4.cli import main

    _scoped_artifact().save(tmp_path / "cal.json")
    assert main(["inspect-calibration", "--calibration", str(tmp_path / "cal.json")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["scoped"] is True
    assert report["scope"]["outer_fold_speaker"] == "HQTV"


def test_cli_inspect_calibration_rejects_non_artifact(tmp_path, capsys):
    from asa_m4.cli import main

    (tmp_path / "cal.json").write_text("{}", encoding="utf-8")
    assert main(["inspect-calibration", "--calibration", str(tmp_path / "cal.json")]) == 2
    assert "CalibrationError" in capsys.readouterr().err


def test_cli_analyze_refuses_mismatched_calibration(tmp_path, capsys):
    from asa_m4.cli import main

    _scoped_artifact().save(tmp_path / "cal.json")
    m2p, m3j, m3z = _sample_with_provenance(_provenance(checkpoint_seed=62)).write(tmp_path)
    rc = main([
        "analyze", "--m2-json", str(m2p), "--m3-json", str(m3j), "--m3-scores", str(m3z),
        "--calibration", str(tmp_path / "cal.json"), "--output", str(tmp_path / "out.json"),
    ])
    assert rc == 2
    assert "CalibrationScopeError" in capsys.readouterr().err
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize("field", ["checkpoint_sha256", "held_out_speaker"])
def test_calibrate_refuses_a_scope_the_loader_would_refuse(field):
    from asa_m4.cli import _calibration_scope_from_predictions

    provenance = {"m3_model_provenance": _provenance(**{field: ""})}
    with pytest.raises(CalibrationError, match="development_data"):
        _calibration_scope_from_predictions({"S1": {"provenance": provenance}})

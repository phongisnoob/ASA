from __future__ import annotations

import numpy as np
import pytest

from asa_m4.evaluation.disjoint_calibration import fit_disjoint_calibration
from asa_m4.evaluation.gold import GoldRow
from asa_m4.exceptions import SpeakerLeakageError

PHONES = ("AA", "IY", "S", "T")


def _dev_set(n_speakers: int = 6, phones_per_utt: int = 60):
    rng = np.random.default_rng(0)
    rows, predictions = [], {}
    for s in range(n_speakers):
        speaker = f"epadb:spkr{s}" if s % 2 else f"speechocean762:{s:04d}"
        sid = f"utt{s}"
        results = []
        for i in range(phones_per_utt):
            error = rng.random() < 0.3
            phone = PHONES[i % len(PHONES)]
            margin = float(rng.normal(-2.0 if error else 2.0, 1.0))
            label = "substitution" if error else "correct"
            rows.append(GoldRow(sid, speaker, label, i, phone, None, None, None, None))
            results.append(
                {"phone_index": i, "target_phone": phone, "log_margin": margin, "reason_codes": []}
            )
        predictions[sid] = {"analysis_status": "ok", "phone_results": results}
    return rows, predictions


def test_disjoint_calibration_fits_both_operating_points_on_unseen_speakers(tmp_path):
    rows, predictions = _dev_set()
    artifacts = fit_disjoint_calibration(
        rows,
        predictions,
        m3_training_speakers={"l2arctic:ABA"},
        test_speakers={"l2arctic:HQTV"},
        inventory_info={"inventory_id": "test"},
        dev_info={"m3_checkpoint_sha256": "x"},
        seed=42,
        artifact_dir=tmp_path,
    )
    assert set(artifacts) == {"OP1", "OP2"}
    assert (tmp_path / "OP1_auto.json").is_file() and (tmp_path / "OP2_auto.json").is_file()
    dev = artifacts["OP1"].development_data
    assert dev["calibration_scope"] == "m3_unseen_speakers" and len(dev["speaker_ids"]) == 6


@pytest.mark.parametrize("field", ["m3_training_speakers", "test_speakers"])
def test_disjoint_calibration_refuses_overlapping_speakers(field):
    rows, predictions = _dev_set()
    speakers = {"m3_training_speakers": set(), "test_speakers": set()}
    speakers[field] = {rows[0].speaker_id}
    with pytest.raises(SpeakerLeakageError):
        fit_disjoint_calibration(
            rows, predictions, inventory_info={}, dev_info={}, seed=42, **speakers
        )


def test_disjoint_calibration_records_an_operating_point_that_cannot_be_fitted(monkeypatch):
    import asa_m4.evaluation.disjoint_calibration as module
    from asa_m4.exceptions import CalibrationError

    real_fit = module.fit_calibration

    def fit_or_fail(examples, settings, **kwargs):
        if settings.objective == "recall_at_frr":
            raise CalibrationError("No calibration method met the development FRR constraint.")
        return real_fit(examples, settings, **kwargs)

    monkeypatch.setattr(module, "fit_calibration", fit_or_fail)
    rows, predictions = _dev_set()
    common = dict(
        m3_training_speakers=set(), test_speakers=set(), inventory_info={}, dev_info={}, seed=42
    )
    failures: dict[str, str] = {}
    artifacts = fit_disjoint_calibration(rows, predictions, failures=failures, **common)
    assert set(artifacts) == {"OP1"} and "FRR" in failures["OP2"]
    with pytest.raises(CalibrationError):
        fit_disjoint_calibration(rows, predictions, **common)

"""Detection / diagnosis behaviour with and without calibration (synthetic inputs).

The calibration artifacts here are hand-made (SYNTHETIC) so that each decision rule can be
exercised in isolation; they are not fitted results and carry no scientific meaning.
"""

import dataclasses

import pytest

from asa_m4.config import load_config
from asa_m4.schemas.m4_output import Reason, validate_output
from conftest import by_index, make_artifact, run
from fixtures.synthetic import build_sample

pytestmark = pytest.mark.synthetic


# ---------------------------------------------------------------------------- uncalibrated default
def test_uncalibrated_never_makes_definitive_decisions(tmp_path, cfg):
    res = run(build_sample(substitutions={0: "S"}), tmp_path, cfg)
    assert (
        res["analysis_status"] == "scored_uncalibrated" and res["calibration"]["applied"] is False
    )
    assert (
        res["calibration"]["method"] is None and res["calibration"]["calibration_version"] is None
    )
    for pr in res["phone_results"]:
        assert pr["decision"] == "uncertain" and pr["error_type"] is None
        assert pr["calibrated_confidence"] is None and pr["calibrated_error_probability"] is None
        assert Reason.NOT_CALIBRATED in pr["reason_codes"]
    assert validate_output(res) == []


def test_uncalibrated_still_reports_error_candidates(tmp_path, cfg):
    res = run(build_sample(substitutions={0: "S"}), tmp_path, cfg)
    pr = by_index(res)
    cand = pr[0]["error_candidate"]
    assert cand["candidate_type"] == "substitution" and cand["hypothesis_phone"] == "S"
    assert cand["basis"] == "sequence_alignment"
    assert pr[1]["error_candidate"] is None
    assert res["summary"]["n_phones_with_error_candidate"] == 1
    assert res["summary"]["decision_counts"]["uncertain"] == 4
    assert {w["status"] for w in res["word_results"]} == {"scored_uncalibrated"}


def test_think_example_th_to_s(tmp_path):
    """The worked example of the task prompt: expected TH IH NG K, acoustic evidence S IH NG K."""
    res = run(build_sample(substitutions={0: "S"}), tmp_path, load_config(None), make_artifact(0.0))
    first = by_index(res)[0]
    assert (first["target_phone"], first["predicted_phone_hypothesis"]) == ("TH", "S")
    assert (first["decision"], first["error_type"]) == ("substitution", "substitution")
    assert [by_index(res)[i]["decision"] for i in (1, 2, 3)] == ["correct"] * 3


# ---------------------------------------------------------------------------- calibrated decisions
def test_calibrated_correct_and_substitution_decisions(tmp_path, cfg):
    res = run(build_sample(substitutions={0: "S"}), tmp_path, cfg, make_artifact(0.0))
    assert res["analysis_status"] == "scored_calibrated" and res["calibration"]["applied"]
    pr = by_index(res)
    assert (
        pr[0]["decision"] == "substitution"
        and pr[0]["evidence"]["diagnosis_basis"] == "sequence_alignment"
    )
    assert (
        Reason.SCORE_BELOW_THRESHOLD in pr[0]["reason_codes"]
        and Reason.SEQ_SUBSTITUTION in pr[0]["reason_codes"]
    )
    assert pr[1]["decision"] == "correct" and Reason.SCORE_ABOVE_THRESHOLD in pr[1]["reason_codes"]
    assert pr[0]["calibrated_confidence"] is None  # threshold method => no probability is claimed
    assert {w["word_index"]: w["status"] for w in res["word_results"]} == {0: "contains_error"}
    assert validate_output(res) == []


def test_platt_model_yields_calibrated_probability_fields(tmp_path, cfg):
    art = make_artifact(model={"type": "platt", "a": -1.0, "b": 0.0, "threshold_p_error": 0.5})
    pr = by_index(run(build_sample(substitutions={0: "S"}), tmp_path, cfg, art))
    assert pr[0]["decision"] == "substitution" and pr[0]["calibrated_error_probability"] > 0.99
    assert pr[0]["calibrated_confidence"] == pytest.approx(pr[0]["calibrated_error_probability"])
    assert pr[1]["decision"] == "correct" and pr[1]["calibrated_error_probability"] < 0.01
    assert pr[1]["calibrated_confidence"] == pytest.approx(
        1 - pr[1]["calibrated_error_probability"]
    )


def test_deletion_detected_from_decoded_sequence_not_from_low_posterior(tmp_path, cfg):
    smp = build_sample(deletions={2})  # NG absent from the audio-derived evidence
    art = make_artifact(threshold=1.0)  # error iff margin < 1  (margin of an absent phone is ~0)
    pr = by_index(run(smp, tmp_path, cfg, art))
    assert pr[2]["decision"] == "deletion" and pr[2]["error_type"] == "deletion"
    assert (
        pr[2]["predicted_phone_hypothesis"] is None and Reason.SEQ_DELETION in pr[2]["reason_codes"]
    )
    assert [pr[i]["decision"] for i in (0, 1, 3)] == ["correct"] * 3


def test_low_target_posterior_alone_is_not_a_deletion(tmp_path):
    """Calibrated 'error' + sequence MATCH => conflict => uncertain (never an invented deletion)."""
    smp = build_sample()  # all phones produced
    res = run(
        smp, tmp_path, load_config(None), make_artifact(threshold=50.0)
    )  # absurdly strict threshold
    for pr in res["phone_results"]:
        assert pr["decision"] == "uncertain" and Reason.CONFLICT in pr["reason_codes"]
        assert pr["error_type"] is None


def test_calibrated_correct_but_sequence_substitution_is_conflict(tmp_path, cfg):
    res = run(build_sample(substitutions={0: "S"}), tmp_path, cfg, make_artifact(threshold=-20.0))
    p0 = by_index(res)[0]
    assert p0["decision"] == "uncertain" and Reason.CONFLICT in p0["reason_codes"]
    assert p0["error_candidate"] is not None  # the candidate is still reported


def test_uncertain_band(tmp_path, cfg):
    res = run(build_sample(substitutions={0: "S"}), tmp_path, cfg, make_artifact(0.0, band=20.0))
    assert all(
        p["decision"] == "uncertain" and Reason.IN_UNCERTAIN_BAND in p["reason_codes"]
        for p in res["phone_results"]
    )
    assert {w["status"] for w in res["word_results"]} == {"uncertain"}


def test_phone_specific_threshold_is_used_for_that_phone_only(tmp_path, cfg):
    art = make_artifact(
        0.0, phone_models={"IH": {"type": "threshold", "threshold": 50.0, "n_dev": 99}}
    )
    pr = by_index(run(build_sample(), tmp_path, cfg, art))
    assert (
        pr[1]["evidence"]["threshold_scope"] == "phone:IH"
        and pr[0]["evidence"]["threshold_scope"] == "global"
    )
    assert (
        pr[1]["decision"] == "uncertain"
    )  # IH margin ~9 < 50 => 'error' verdict vs sequence match => conflict
    assert pr[0]["decision"] == "correct"


def test_acoustic_only_diagnosis_without_decoded_sequence(tmp_path):
    cfg = load_config(None)
    cfg = dataclasses.replace(
        cfg, sequence=dataclasses.replace(cfg.sequence, allow_m4_greedy_decode=False)
    )
    res = run(build_sample(substitutions={0: "S"}), tmp_path, cfg, make_artifact(0.0))
    p0 = by_index(res)[0]
    assert res["summary"]["sequence_evidence_available"] is False
    assert p0["decision"] == "substitution" and p0["predicted_phone_hypothesis"] == "S"
    assert (
        Reason.ACOUSTIC_ONLY_DIAGNOSIS in p0["reason_codes"]
        and Reason.SEQ_UNAVAILABLE in p0["reason_codes"]
    )
    assert p0["evidence"]["diagnosis_basis"] == "acoustic_only"
    assert by_index(res)[1]["decision"] == "correct"


def test_error_verdict_without_competitor_or_sequence_is_type_undetermined(tmp_path):
    cfg = load_config(None)
    cfg = dataclasses.replace(
        cfg, sequence=dataclasses.replace(cfg.sequence, allow_m4_greedy_decode=False)
    )
    res = run(build_sample(), tmp_path, cfg, make_artifact(threshold=50.0))
    p = by_index(res)[1]
    assert p["decision"] == "uncertain" and Reason.TYPE_UNDETERMINED in p["reason_codes"]


def test_not_evaluated_phones_stay_not_evaluated_when_calibrated(tmp_path, cfg):
    smp = build_sample(extra_phone_fields={1: {"start_time": 0.2, "end_time": 0.2}})
    res = run(smp, tmp_path, cfg, make_artifact(0.0))
    p = by_index(res)[1]
    assert (
        p["decision"] == "not_evaluated"
        and p["error_candidate"] is None
        and p["calibrated_confidence"] is None
    )


def test_calibration_with_other_feature(tmp_path, cfg):
    art = make_artifact(threshold=-1.0, feature="target_mean_log_posterior")
    pr = by_index(run(build_sample(substitutions={0: "S"}), tmp_path, cfg, art))
    assert (
        pr[0]["decision"] == "substitution"
        and pr[0]["evidence"]["score_feature"] == "target_mean_log_posterior"
    )


# ---------------------------------------------------------------------------- insertion
def test_insertion_candidate_has_timing_word_and_neighbour(tmp_path, cfg):
    res = run(build_sample(insertions={0: "S"}), tmp_path, cfg)
    ins = res["insertion_candidates"]
    assert len(ins) == 1
    c = ins[0]
    assert (
        c["decoded_phone"] == "S" and c["after_phone_index"] == 0 and c["before_phone_index"] == 1
    )
    assert (
        c["word"] == "think"
        and c["start_time"] == pytest.approx(0.20)
        and c["end_time"] == pytest.approx(0.26)
    )
    assert c["decision"] == "uncertain" and Reason.INSERTION_NOT_CALIBRATED in c["reason_codes"]
    assert res["summary"]["n_insertion_candidates"] == 1
    assert res["summary"]["n_insertion_candidates_detected"] == 1
    assert res["summary"]["n_insertion_candidates_with_timestamp"] == 1
    assert res["summary"]["n_insertion_candidates_without_timestamp"] == 0
    assert res["word_results"][0]["n_insertion_candidates"] == 1
    assert [p["decision"] for p in res["phone_results"]] == [
        "uncertain"
    ] * 4  # target phones are unaffected
    assert validate_output(res) == []


def test_no_insertion_claimed_when_nothing_extra_is_decoded(tmp_path, cfg):
    assert run(build_sample(), tmp_path, cfg)["insertion_candidates"] == []


def test_insertion_unavailable_without_decoded_timing(tmp_path, cfg):
    smp = build_sample(insertions={0: "S"}, decoded_in_npz=True)
    smp.extra_npz.pop("decoded_start_seconds")
    smp.extra_npz.pop("decoded_end_seconds")
    res = run(smp, tmp_path, cfg)
    assert res["insertion_candidates"] == []
    assert any(f["code"] == Reason.INSERTION_NO_TIMING for f in res["quality_flags"])
    # Regression: the located count stays equal to the emitted records; the untimed
    # candidate is reported separately instead of silently inflating it.
    summary = res["summary"]
    assert summary["n_insertion_candidates"] == len(res["insertion_candidates"]) == 0
    assert summary["n_insertion_candidates_detected"] == 1
    assert summary["n_insertion_candidates_with_timestamp"] == 0
    assert summary["n_insertion_candidates_without_timestamp"] == 1
    assert validate_output(res) == []


def test_m3_supplied_decoded_sequence_takes_precedence(tmp_path, cfg):
    res = run(build_sample(substitutions={0: "S"}, decoded_in_npz=True), tmp_path, cfg)
    assert res["provenance"]["decoded_sequence"]["source"] == "m3"
    assert not any(
        f["code"] == "decoded_sequence_from_m4_greedy_decode" for f in res["quality_flags"]
    )
    assert by_index(res)[0]["error_candidate"]["hypothesis_phone"] == "S"


def test_empty_decoded_sequence_is_treated_as_unavailable_not_as_all_deletions(tmp_path):
    smp = build_sample(decoded_in_npz=True)
    import numpy as np

    smp.extra_npz.update(
        decoded_phone_ids=np.array([], dtype=np.int64),
        decoded_start_seconds=np.array([]),
        decoded_end_seconds=np.array([]),
    )
    res = run(smp, tmp_path, load_config(None), make_artifact(0.0))
    assert any(f["code"] == "decoded_sequence_empty" for f in res["quality_flags"])
    assert all(p["decision"] != "deletion" for p in res["phone_results"])


# ---------------------------------------------------------------------------- word level
def test_word_aggregation_counts(tmp_path, cfg):
    words = [("think", ["TH", "IH1", "NG", "K"]), ("sing", ["S", "IH1", "NG"])]
    res = run(
        build_sample(words=words, substitutions={0: "S", 5: "Z"}), tmp_path, cfg, make_artifact(0.0)
    )
    w = {x["word"]: x for x in res["word_results"]}
    assert (
        w["think"]["n_expected_phones"] == 4
        and w["think"]["n_error_decisions"] == 1
        and w["think"]["n_correct"] == 3
    )
    assert w["think"]["status"] == "contains_error"
    assert w["sing"]["n_expected_phones"] == 3 and w["sing"]["n_error_decisions"] == 1
    assert all(
        "score" not in k for x in res["word_results"] for k in x
    )  # no invented pronunciation score

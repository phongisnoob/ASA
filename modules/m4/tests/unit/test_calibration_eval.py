"""Calibration, speaker-leakage protection and evaluation metrics.

All data is SYNTHETIC.  Expected metric values are computed by hand in the comments; none of
this says anything about real M4 performance.
"""

import csv

import numpy as np
import pytest

from asa_m4.calibration.calibrator import CalibrationExamples, fit_calibration
from asa_m4.calibration.threshold_optimizer import best_risk_threshold
from asa_m4.config import CalibrationSettings, EvaluationSettings
from asa_m4.evaluation import metrics as M
from asa_m4.evaluation.evaluator import _risk_coverage, evaluate, load_predictions
from asa_m4.evaluation.gold import GoldRow, GoldTable, load_gold
from asa_m4.evaluation.splits import assert_speaker_disjoint, speaker_independent_split
from asa_m4.exceptions import (
    CalibrationError,
    EvaluationError,
    InventoryMismatchError,
    SpeakerLeakageError,
)
from asa_m4.pipeline import load_calibration
from asa_m4.schemas.calibration import CalibrationArtifact, apply_model
from conftest import make_artifact

pytestmark = pytest.mark.synthetic

RELAXED = CalibrationSettings(
    min_total_instances=40,
    min_class_instances=8,
    min_phone_instances=10,
    min_phone_class_instances=3,
    min_isotonic_instances=60,
    cv_folds=3,
)


def _examples(n=240, n_spk=8, seed=0, sep=3.0, p_err=0.3, flip=False):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < p_err).astype(int)
    sc = np.where(y == 1, rng.normal(-sep / 2, 1.0, n), rng.normal(sep / 2, 1.0, n))
    if flip:
        sc = -sc
    return CalibrationExamples(
        [f"D{i % n_spk}" for i in range(n)], list(rng.choice(["S", "TH", "IH", "K"], n)), sc, y
    )


# ------------------------------------------------------------------------------ metrics
def test_prf_far_frr_by_hand():
    # tp=3 fp=1 fn=1 tn=5 -> P=.75 R=.75 F1=.75 ; FAR=fn/(tp+fn)=.25 ; FRR=fp/(fp+tn)=1/6
    yt = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    yp = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
    c = M.confusion_counts(yt, yp)
    assert c == {"tp": 3, "fp": 1, "fn": 1, "tn": 5}
    m = M.prf_from_counts(c)
    assert (
        m["precision"] == pytest.approx(0.75)
        and m["recall"] == pytest.approx(0.75)
        and m["f1"] == pytest.approx(0.75)
    )
    assert m["far"] == pytest.approx(0.25) and m["frr"] == pytest.approx(1 / 6)
    f1_neg = 2 * (5 / 6) * (5 / 6) / (5 / 6 + 5 / 6)
    assert m["macro_f1"] == pytest.approx((0.75 + f1_neg) / 2)


def test_metrics_return_none_instead_of_inventing_values():
    m = M.prf_from_counts({"tp": 0, "fp": 0, "fn": 0, "tn": 4})
    assert m["precision"] is None and m["recall"] is None and m["f1"] is None and m["far"] is None
    assert M.roc_auc([1, 1], [0.1, 0.2]) is None and M.average_precision([0, 0], [0.1, 0.2]) is None
    assert M.diagnosis_error_rate(0, 0) is None


def test_roc_auc_and_average_precision_by_hand():
    y, s = [1, 1, 0, 0], [0.9, 0.4, 0.5, 0.1]
    assert M.roc_auc(y, s) == pytest.approx(0.75)  # 3 of 4 pos/neg pairs ordered correctly
    assert M.average_precision(y, s) == pytest.approx(1.0 * 0.5 + (2 / 3) * 0.5)
    assert M.roc_auc([1, 0], [0.5, 0.5]) == pytest.approx(0.5)  # ties count half
    assert M.roc_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0


def test_brier_and_ece_by_hand():
    y, p = [1, 0, 1, 0], [0.9, 0.2, 0.6, 0.4]
    assert M.brier_score(y, p) == pytest.approx((0.01 + 0.04 + 0.16 + 0.16) / 4)
    ece = M.expected_calibration_error([1, 1, 0, 0], [0.9, 0.9, 0.1, 0.1], 10)
    assert ece["ece"] == pytest.approx(0.1) and sum(b["count"] for b in ece["bins"]) == 4
    assert M.expected_calibration_error([], [], 5) is None
    assert M.negative_log_likelihood([1, 0], [0.8, 0.2]) == pytest.approx(-np.log(0.8))
    assert np.isfinite(M.negative_log_likelihood([1, 0], [1.0, 0.0]))


# ------------------------------------------------------------------------------ thresholds
def test_threshold_optimizer_separable_midpoint_and_errors():
    r = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    y = np.array([0, 0, 0, 1, 1])
    assert best_risk_threshold(r, y) == pytest.approx(0.55)
    assert best_risk_threshold(r, y, "youden") == pytest.approx(0.55)
    with pytest.raises(CalibrationError):
        best_risk_threshold(r, np.zeros(5, dtype=int))  # one class only
    with pytest.raises(CalibrationError):
        best_risk_threshold(np.ones(5), np.array([0, 1, 0, 1, 0]))  # constant score
    with pytest.raises(CalibrationError):
        best_risk_threshold(r, y, "nope")
    low_false_report = best_risk_threshold(
        np.array([0.1, 0.2, 0.3, 0.8, 0.9]),
        np.array([0, 0, 1, 1, 1]),
        "recall_at_frr",
        max_frr=0.0,
    )
    forced = np.array([0.1, 0.2, 0.3, 0.8, 0.9]) >= low_false_report
    assert forced[:2].sum() == 0  # FRR is zero: no correct phone is falsely flagged
    assert forced[2:].sum() == 3  # all errors flagged with no correct-phone false reports


def test_recall_at_frr_refuses_flag_nothing_when_cap_is_unreachable():
    """Regression: an unmet FRR cap used to return a threshold above every score."""
    # The highest-risk phone is correct, so flagging any error costs FRR >= 1/3 > 0.
    risk = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    labels = np.array([0, 1, 1, 0, 0])
    with pytest.raises(CalibrationError, match="flags nothing") as error:
        best_risk_threshold(risk, labels, "recall_at_frr", max_frr=0.0)
    assert "FRR 0.3333" in str(error.value)


def test_recall_at_frr_returns_a_threshold_that_flags_errors_when_feasible():
    risk = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    labels = np.array([0, 1, 1, 0, 0])
    threshold = best_risk_threshold(risk, labels, "recall_at_frr", max_frr=0.34)
    flagged = risk >= threshold
    assert flagged[labels == 1].all()
    assert flagged[labels == 0].sum() == 1


def test_phone_specific_threshold_falls_back_to_global_when_phone_cap_is_unreachable():
    from asa_m4.calibration.calibrator import _fit_method

    rng = np.random.default_rng(0)
    phones = ["AA"] * 40 + ["TH"] * 40
    scores = np.r_[rng.normal(0, 1, 40), rng.normal(0, 1, 40)]
    is_error = np.r_[(scores[:40] < -0.5).astype(int), np.zeros(40, dtype=int)]
    is_error[40] = 1  # TH: one error, at a score some correct TH phones are below
    scores[40] = 5.0
    ex = CalibrationExamples(["S1"] * 40 + ["S2"] * 40, phones, scores, is_error)
    settings = CalibrationSettings(
        **{**RELAXED.__dict__, "method": "phone_specific_threshold", "objective": "recall_at_frr",
           "max_frr": 0.0, "min_phone_class_instances": 1}
    )
    fitted = _fit_method("phone_specific_threshold", ex, settings)
    assert "AA" in fitted.phone_models and "TH" not in fitted.phone_models


# ------------------------------------------------------------------------------ calibrator
@pytest.mark.parametrize(
    "method", ["global_threshold", "phone_specific_threshold", "platt", "isotonic"]
)
def test_each_method_fits_and_roundtrips(tmp_path, method):
    ex = _examples()
    s = CalibrationSettings(**{**RELAXED.__dict__, "method": method})
    art = fit_calibration(
        ex,
        s,
        inventory_info={"id": "i", "version": "1"},
        dev_info={"annotation_sha256": "x"},
        created_at="2000-01-01T00:00:00+00:00",
    )
    assert art.method == method and art.development_data["n_speakers"] == 8
    assert art.development_data["speaker_ids"] == sorted(set(ex.speaker_ids))
    assert art.metrics["in_sample"]["f1"] > 0.8 and "optimistic" in art.metrics["in_sample"]["note"]
    p = tmp_path / "cal.json"
    art.save(p)
    again = CalibrationArtifact.load(p)
    assert again.to_dict() == art.to_dict()
    assert (
        again.verdict("S", 5.0).verdict == "correct" and again.verdict("S", -5.0).verdict == "error"
    )


def test_probabilistic_methods_give_monotone_probabilities():
    ex = _examples()
    for method in ("platt", "isotonic"):
        art = fit_calibration(
            ex,
            CalibrationSettings(**{**RELAXED.__dict__, "method": method}),
            inventory_info={},
            dev_info={},
            created_at="x",
        )
        ps = [apply_model(art.global_model, s, 0.0).p_error for s in (-6, -3, 0, 3, 6)]
        assert all(0.0 <= p <= 1.0 for p in ps) and ps == sorted(ps, reverse=True)


def test_auto_selects_by_speaker_grouped_cv_and_is_deterministic():
    ex = _examples()
    kw = dict(inventory_info={}, dev_info={}, created_at="x")
    a1 = fit_calibration(ex, RELAXED, **kw)
    a2 = fit_calibration(ex, RELAXED, **kw)
    assert a1.to_dict() == a2.to_dict() and a1.calibration_version.startswith("cal-")
    cv = a1.metrics["cross_validation"]
    assert {"global_threshold", "platt"} <= set(cv) and cv["global_threshold"]["n_folds"] == 3
    assert "auto chose" in " ".join(a1.notes)
    assert a1.method in ("global_threshold", "platt", "isotonic", "phone_specific_threshold")


def test_phone_specific_falls_back_to_global_for_rare_phones():
    ex = _examples(n=300)
    ph = list(ex.phones)
    for i in range(3):  # make "R" very rare
        ph[i] = "R"
    ex.phones = ph
    art = fit_calibration(
        ex,
        CalibrationSettings(**{**RELAXED.__dict__, "method": "phone_specific_threshold"}),
        inventory_info={},
        dev_info={},
        created_at="x",
    )
    assert "R" not in art.phone_models and art.model_for("R")[1] == "global"
    assert art.model_for("S")[1] == "phone:S"


def test_refuses_to_calibrate_with_too_little_or_imbalanced_data():
    with pytest.raises(CalibrationError, match="annotated dev phones"):
        fit_calibration(_examples(n=30), RELAXED, inventory_info={}, dev_info={})
    ex = _examples(n=200, p_err=0.02)  # ~4 errors
    with pytest.raises(CalibrationError, match="Class counts"):
        fit_calibration(ex, RELAXED, inventory_info={}, dev_info={})


def test_uninformative_or_inverted_score_is_rejected_for_platt():
    s = CalibrationSettings(**{**RELAXED.__dict__, "method": "platt"})
    with pytest.raises(CalibrationError, match="slope"):
        fit_calibration(_examples(flip=True), s, inventory_info={}, dev_info={})


def test_cv_needs_two_dev_speakers():
    with pytest.raises(CalibrationError, match="at least 2 dev speakers"):
        fit_calibration(_examples(n_spk=1), RELAXED, inventory_info={}, dev_info={})


def test_non_finite_scores_rejected():
    ex = _examples()
    ex.scores[3] = np.nan
    with pytest.raises(CalibrationError, match="Non-finite"):
        fit_calibration(ex, RELAXED, inventory_info={}, dev_info={})


def test_artifact_validation_and_inventory_compatibility(tmp_path, inv):
    d = make_artifact().to_dict()
    for bad in (
        {"kind": "other"},
        {"schema_version": "9"},
        {"feature": "nonsense"},
        {"method": "auto"},
    ):
        with pytest.raises(CalibrationError):
            CalibrationArtifact.from_dict({**d, **bad})
    ok = tmp_path / "ok.json"
    make_artifact().save(ok)
    assert load_calibration(ok, inv) is not None and load_calibration(None, inv) is None
    other = make_artifact()
    other.inventory = {"id": "other", "version": "1"}
    p = tmp_path / "other.json"
    other.save(p)
    with pytest.raises(InventoryMismatchError):
        load_calibration(p, inv)
    swapped = make_artifact()
    swapped.inventory = {**inv.describe(), "fingerprint_sha256": "0" * 64}
    p2 = tmp_path / "fp.json"
    swapped.save(p2)
    with pytest.raises(InventoryMismatchError, match="fingerprint"):
        load_calibration(p2, inv)


# ------------------------------------------------------------------------------ gold / splits
def _write_gold(
    path,
    rows,
    header=(
        "sample_id",
        "speaker_id",
        "phone_index",
        "label",
        "target_phone",
        "realized_phone",
        "insertion_after_phone_index",
        "l1",
        "split",
    ),
):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def test_gold_loader_filters_split_so_calibration_never_sees_test(tmp_path):
    p = tmp_path / "g.csv"
    _write_gold(
        p,
        [
            ["a", "S1", 0, "correct", "TH", "", "", "ARA", "dev"],
            ["b", "S2", 0, "substitution", "TH", "S", "", "ARA", "test"],
            ["c", "S3", 0, "deletion", "TH", "", "", "MAN", "train"],
        ],
    )
    dev = load_gold(p, use_split="dev")
    assert (
        [r.sample_id for r in dev.rows] == ["a"]
        and dev.speakers == {"S1"}
        and dev.split_filter == "dev"
    )
    assert {r.speaker_id for r in load_gold(p, use_split="test").rows} == {"S2"}
    assert len(dev.sha256) == 64


def test_gold_loader_errors(tmp_path):
    with pytest.raises(EvaluationError, match="not found"):
        load_gold(tmp_path / "missing.csv", use_split=None)
    p = tmp_path / "g.csv"
    _write_gold(p, [["a", "S1", 0, "correct", "", "", "", "", "test"]])
    with pytest.raises(EvaluationError, match="No gold rows"):
        load_gold(p, use_split="dev")
    for rows, msg in (
        [[["a", "S1", 0, "weird", "", "", "", "", ""]], "unknown label"],
        [[["a", "S1", 0, "substitution", "TH", "", "", "", ""]], "realized_phone required"],
        [[["a", "S1", "", "correct", "TH", "", "", "", ""]], "phone_index required"],
        [
            [
                ["a", "S1", 0, "correct", "", "", "", "", ""],
                ["a", "S1", 0, "correct", "", "", "", "", ""],
            ],
            "duplicate",
        ],
    ):
        _write_gold(p, rows)
        with pytest.raises(EvaluationError, match=msg):
            load_gold(p, use_split=None)
    _write_gold(p, [], header=("sample_id", "label"))
    with pytest.raises(EvaluationError, match="missing required column"):
        load_gold(p, use_split=None)


def test_speaker_leakage_detection():
    assert_speaker_disjoint(["a", "b"], ["c"], ("dev", "test"))
    with pytest.raises(SpeakerLeakageError, match="b"):
        assert_speaker_disjoint(["a", "b"], ["b", "c"], ("dev", "test"))


def test_speaker_independent_split_disjoint_stratified_and_reproducible():
    speakers = {f"S{i:02d}": ["ARA", "MAN", "KOR", "SPA"][i % 4] for i in range(40)}
    sp = speaker_independent_split(speakers, (0.5, 0.25, 0.25), seed=3)
    assert set(sp) == set(speakers) and sp == speaker_independent_split(
        speakers, (0.5, 0.25, 0.25), seed=3
    )
    parts = {s: {k for k, v in sp.items() if v == s} for s in ("train", "dev", "test")}
    assert sum(len(v) for v in parts.values()) == 40
    assert not (
        parts["train"] & parts["dev"]
        or parts["train"] & parts["test"]
        or parts["dev"] & parts["test"]
    )
    for l1 in ("ARA", "MAN", "KOR", "SPA"):
        for s in ("dev", "test"):
            assert any(speakers[k] == l1 for k in parts[s])  # every L1 present in dev and test
    with pytest.raises(ValueError):
        speaker_independent_split(speakers, (0.5, 0.5, 0.5))


# ------------------------------------------------------------------------------ evaluator
def _pred(idx, target, decision, hyp=None, margin=0.0, p_err=None, etype=None):
    return {
        "phone_index": idx,
        "target_phone": target,
        "decision": decision,
        "error_type": etype,
        "predicted_phone_hypothesis": hyp,
        "log_margin": margin,
        "target_mean_log_posterior": margin,
        "calibrated_error_probability": p_err,
        "evidence": {"peak_log_margin": margin, "score_value": margin, "threshold_used": 0.0},
        "reason_codes": [],
    }


def _g(sample, spk, idx, label, target="", realized=None, l1="ARA"):
    return GoldRow(sample, spk, label, idx, target or None, realized, None, l1, "test")


def _hand_case():
    preds = {
        "A": {
            "kind": "asa_m4_mdd_result",
            "sample_id": "A",
            "analysis_status": "scored_calibrated",
            "insertion_candidates": [],
            "phone_results": [
                _pred(0, "TH", "substitution", "S", -5, 0.95, "substitution"),
                _pred(1, "IH", "correct", "IH", 5, 0.05),
                _pred(2, "NG", "deletion", None, 0, 0.60, "deletion"),
                _pred(3, "K", "substitution", "G", 4, 0.40, "substitution"),  # false alarm
                _pred(
                    4, "S", "substitution", "F", -3, 0.80, "substitution"
                ),  # detected, WRONG diagnosis
                _pred(5, "Z", "uncertain", None, 6, None),
            ],
        }
    }
    gold = GoldTable(
        [
            _g("A", "T1", 0, "substitution", "TH", "S"),
            _g("A", "T1", 1, "correct", "IH"),
            _g("A", "T1", 2, "deletion", "NG"),
            _g("A", "T1", 3, "correct", "K"),
            _g("A", "T1", 4, "substitution", "S", "Z"),
            _g("A", "T1", 5, "correct", "Z"),
        ],
        "sha",
        "gold.csv",
    )
    return preds, gold


def test_evaluator_matches_hand_computed_values():
    preds, gold = _hand_case()
    rep = evaluate(preds, gold, EvaluationSettings(min_group_size=1))
    det = rep["detection_overall"]
    assert det["counts"] == {"tp": 3, "fp": 1, "fn": 0, "tn": 1}
    assert (
        det["n_gold"] == 6
        and det["n_decided"] == 5
        and det["n_uncertain"] == 1
        and det["coverage"] == pytest.approx(5 / 6)
    )
    assert det["selective_f1"] == det["metrics"]["f1"]
    assert det["abstention_rate"] == pytest.approx(1 / 6)
    assert det["conflict_rate"] == 0.0
    forced = rep["forced_decision"]
    assert forced["counts"] == {"tp": 3, "fp": 1, "fn": 0, "tn": 2}
    assert forced["f1"] == pytest.approx(0.8571428571428571)
    assert forced["far"] == 0.0 and forced["frr"] == pytest.approx(1 / 3)
    assert det["metrics"]["precision"] == pytest.approx(0.75) and det["metrics"]["recall"] == 1.0
    assert det["metrics"]["far"] == 0.0 and det["metrics"]["frr"] == pytest.approx(0.5)
    d = rep["diagnosis"]
    assert (d["correctly_diagnosed"], d["diagnosis_errors"], d["diagnosis_error_rate"]) == (
        1,
        1,
        0.5,
    )
    assert d["substitution_diagnosis_accuracy_over_all_gold_substitutions"] == pytest.approx(0.5)
    assert rep["error_type_metrics"]["substitution"]["precision"] == pytest.approx(2 / 3)
    assert rep["error_type_metrics"]["deletion"]["recall"] == 1.0
    cm = rep["confusion_matrix"]
    assert cm["gold_labels"] == ["correct", "substitution", "deletion"]
    assert cm["matrix"][1][cm["predicted_labels"].index("substitution")] == 2
    assert cm["matrix"][0][cm["predicted_labels"].index("uncertain")] == 1
    assert rep["threshold_free"]["log_margin"]["roc_auc"] == 1.0
    assert rep["gold_label_distribution"] == {"substitution": 2, "correct": 3, "deletion": 1}
    assert (
        rep["detection_all_gold_undecided_as_not_flagged"]["counts"]["tn"] == 2
    )  # uncertain counted as not flagged
    q = rep["calibration_quality"]
    assert q["n"] == 5 and q["brier"] is not None and q["nll"] is not None and q["ece"]["ece"] >= 0
    assert rep["detection_overall"]["risk_coverage"]["n_ranked"] == 6


def test_all_correct_selective_metrics_keep_undefined_values_null():
    rows = [_pred(i, "TH", "correct", margin=2, p_err=0.1) for i in range(2)]
    preds = {"A": {"analysis_status": "scored_calibrated", "insertion_candidates": [],
                   "phone_results": rows}}
    gold = GoldTable([_g("A", "T1", i, "correct", "TH") for i in range(2)], "sha", "gold.csv")
    report = evaluate(preds, gold, EvaluationSettings(min_group_size=1))
    assert report["detection_overall"]["coverage"] == 1.0
    assert report["detection_overall"]["selective_f1"] is None
    assert report["forced_decision"]["f1"] is None
    assert report["forced_decision"]["roc_auc"] is None


def test_conflict_is_counted_as_abstention_and_forced_not_flagged():
    from asa_m4.schemas.m4_output import Reason

    preds, gold = _hand_case()
    conflict_row = preds["A"]["phone_results"][5]
    conflict_row["reason_codes"] = [Reason.CONFLICT]
    artifact = make_artifact(speakers=["DEV_A", "DEV_B"])
    report = evaluate(preds, gold, EvaluationSettings(min_group_size=1), calibration=artifact)
    assert report["detection_overall"]["n_conflict"] == 1
    assert report["detection_overall"]["conflict_rate"] == pytest.approx(1 / 6)
    assert report["detection_overall"]["coverage"] == pytest.approx(5 / 6)
    assert report["forced_decision"]["counts"]["tn"] == 2


def test_small_groups_report_counts_not_metrics():
    preds, gold = _hand_case()
    rep = evaluate(preds, gold, EvaluationSettings(min_group_size=30))
    assert rep["detection_per_phone"]["TH"]["metrics"] is None
    assert rep["detection_per_phone"]["TH"]["reason"] == "insufficient_samples"
    assert rep["detection_per_phone"]["TH"]["n_gold"] == 1
    assert rep["detection_per_l1"]["ARA"]["metrics"] is None


def test_missing_predictions_are_counted_not_dropped():
    preds, gold = _hand_case()
    gold.rows.append(_g("MISSING", "T9", 0, "substitution", "TH", "S"))
    rep = evaluate(preds, gold, EvaluationSettings(min_group_size=1))
    assert (
        rep["detection_overall"]["n_not_evaluated_or_missing"] == 1
        and rep["n_gold_phone_rows"] == 7
    )
    assert rep["detection_all_gold_undecided_as_not_flagged"]["counts"]["fn"] == 1
    assert (
        rep["confusion_matrix"]["matrix"][1][
            rep["confusion_matrix"]["predicted_labels"].index("missing_prediction")
        ]
        == 1
    )


def test_insertion_candidates_count_events_and_leave_unlabeled_quality_undefined():
    preds = {
        "A": {
            "analysis_status": "scored_calibrated",
            "phone_results": [_pred(0, "TH", "correct", margin=2, p_err=0.1)],
            "summary": {
                "n_insertion_candidates": 2,
                "n_insertion_candidates_with_timestamp": 1,
                "n_insertion_candidates_without_timestamp": 1,
            },
            # The decoded sequence has two identical candidate identities. The summary
            # keeps event counts; the list contains only candidates that can be located.
            "insertion_candidates": [
                {"after_phone_index": 0, "decoded_phone": "S", "has_timestamp": True,
                 "start_time": 0.1, "end_time": 0.2}
            ],
        }
    }
    gold = GoldTable([_g("A", "T1", 0, "correct", "TH")], "sha", "gold.csv")
    report = evaluate(preds, gold, EvaluationSettings(min_group_size=1))
    insertion = report["insertion_candidates"]
    assert insertion["n_candidates"] == 2
    assert insertion["n_candidates_with_timestamp"] == 1
    assert insertion["n_candidates_without_timestamp"] == 1
    assert insertion["n_gold"] == 0
    assert insertion["precision"] is None and insertion["recall"] is None


def test_evaluation_refuses_speakers_used_for_calibration():
    preds, gold = _hand_case()
    leaky = make_artifact(speakers=["DEV1", "T1"])  # T1 is also an evaluation speaker
    with pytest.raises(SpeakerLeakageError):
        evaluate(preds, gold, EvaluationSettings(), calibration=leaky)
    clean = make_artifact(speakers=["DEV1", "DEV2"])
    assert (
        evaluate(preds, gold, EvaluationSettings(min_group_size=1), calibration=clean)[
            "calibration_version"
        ]
        == "cal-synthetic-test"
    )


def test_uncalibrated_predictions_warn_and_still_report_threshold_free():
    preds, gold = _hand_case()
    preds["A"]["analysis_status"] = "scored_uncalibrated"
    for p in preds["A"]["phone_results"]:
        p["decision"], p["error_type"] = "uncertain", None
    rep = evaluate(preds, gold, EvaluationSettings(min_group_size=1))
    assert (
        rep["detection_overall"]["n_decided"] == 0 and rep["detection_overall"]["metrics"] is None
    )
    assert rep["threshold_free"]["log_margin"]["roc_auc"] == 1.0
    assert any("scored_uncalibrated" in w for w in rep["warnings"]) and any(
        "No gold phone" in w for w in rep["warnings"]
    )


def test_evaluator_without_phone_gold_is_an_error():
    preds, _ = _hand_case()
    only_ins = GoldTable(
        [GoldRow("A", "T1", "insertion", None, None, "S", 0, None, None)], "s", "g.csv"
    )
    with pytest.raises(EvaluationError, match="no phone-level"):
        evaluate(preds, only_ins, EvaluationSettings())


def test_insertion_event_counts_use_detected_total_not_located_count():
    """Current outputs: n_insertion_candidates counts located records only."""
    preds = {
        "A": {
            "analysis_status": "scored_calibrated",
            "phone_results": [_pred(0, "TH", "correct", margin=2, p_err=0.1)],
            "summary": {
                "n_insertion_candidates": 1,
                "n_insertion_candidates_detected": 3,
                "n_insertion_candidates_with_timestamp": 1,
                "n_insertion_candidates_without_timestamp": 2,
            },
            "insertion_candidates": [
                {"after_phone_index": 0, "decoded_phone": "S", "has_timestamp": True,
                 "start_time": 0.1, "end_time": 0.2}
            ],
        }
    }
    gold = GoldTable([_g("A", "T1", 0, "correct", "TH")], "sha", "gold.csv")
    insertion = evaluate(preds, gold, EvaluationSettings(min_group_size=1))["insertion_candidates"]
    assert insertion["n_candidates"] == 3
    timed = insertion["n_candidates_with_timestamp"]
    assert timed + insertion["n_candidates_without_timestamp"] == 3


def test_insertion_precision_counts_only_emitted_candidates():
    preds = {
        "A": {
            "analysis_status": "scored_calibrated",
            "phone_results": [_pred(0, "TH", "correct", margin=2, p_err=0.1)],
            # five detected, but only two carry timing and are emitted for matching
            "summary": {"n_insertion_candidates_detected": 5},
            "insertion_candidates": [
                {"after_phone_index": 0, "decoded_phone": "S", "has_timestamp": True},
                {"after_phone_index": 1, "decoded_phone": "T", "has_timestamp": True},
            ],
        }
    }
    gold = GoldTable(
        [
            _g("A", "T1", 0, "correct", "TH"),
            GoldRow("A", "T1", "insertion", None, None, "S", 0, "ARA", "test"),
        ],
        "sha",
        "gold.csv",
    )
    insertion = evaluate(preds, gold, EvaluationSettings(min_group_size=1))["insertion_candidates"]
    assert insertion["n_candidates"] == 5
    assert insertion["precision"] == pytest.approx(0.5) and insertion["recall"] == 1.0


def test_aurc_is_the_mean_selective_risk():
    def pred(score):
        return {"evidence": {"threshold_used": 0.0, "score_value": score}, "reason_codes": []}

    joined = [
        (_g("A", "T1", 0, "correct", "TH"), "x", pred(-5.0)),  # most confident, and wrong
        (_g("A", "T1", 1, "correct", "S"), "x", pred(1.0)),  # less confident, right
    ]
    rc = _risk_coverage(joined, "global_threshold")
    assert rc["aurc"] == pytest.approx((1.0 + 0.5) / 2)
    assert rc["curve"][0] == {"coverage": 0.5, "risk": 1.0}


def test_unreadable_prediction_file_is_an_error(tmp_path):
    (tmp_path / "ok.json").write_text(
        '{"kind": "asa_m4_mdd_result", "sample_id": "A"}', encoding="utf-8"
    )
    (tmp_path / "broken.json").write_text('{"kind": "asa_m4_mdd', encoding="utf-8")
    with pytest.raises(EvaluationError, match="broken.json"):
        load_predictions(tmp_path)

"""Evaluate M4 predictions against gold annotations (never fits anything).

Only metrics that can be computed reliably are reported; each metric block carries its
sample counts.  Groups smaller than ``min_group_size`` report counts only.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ..config import EvaluationSettings
from ..exceptions import EvaluationError
from ..schemas.calibration import CalibrationArtifact
from ..schemas.m4_output import KIND, Reason
from .confusion_matrix import build_confusion
from .gold import PHONE_LABELS, GoldRow, GoldTable
from .metrics import (
    average_precision,
    brier_score,
    confusion_counts,
    diagnosis_error_rate,
    expected_calibration_error,
    negative_log_likelihood,
    prf_from_counts,
    roc_auc,
)
from .splits import assert_speaker_disjoint

ERROR_DECISIONS = ("substitution", "deletion")
PRED_COLUMNS = (
    "correct",
    "substitution",
    "deletion",
    "uncertain",
    "not_evaluated",
    "missing_prediction",
)


def load_predictions(path: str | Path) -> tuple[dict[str, dict[str, Any]], str]:
    """Load M4 result JSON file(s); returns ({sample_id: result}, sha256 of all file hashes)."""
    p = Path(path)
    files = [p] if p.is_file() else sorted(p.glob("*.json"))
    out: dict[str, dict[str, Any]] = {}
    h = hashlib.sha256()
    for f in files:
        raw = f.read_bytes()
        try:
            d = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EvaluationError(
                f"Prediction file {f.name} is not valid UTF-8 JSON ({exc}); fix or remove it "
                "rather than letting its samples count as missing."
            ) from exc
        if not isinstance(d, dict) or d.get("kind") != KIND:
            continue
        sid = d["sample_id"]
        if sid in out:
            raise EvaluationError(f"Duplicate predictions for sample {sid!r} ({f.name}).")
        out[sid] = d
        h.update(hashlib.sha256(raw).digest())
    if not out:
        raise EvaluationError(f"No M4 result files (kind={KIND}) found in {p}.")
    return out, h.hexdigest()


def feature_from_result(pr: dict[str, Any], feature: str) -> float | None:
    if feature in ("log_margin", "mean_log_margin"):
        return pr.get("log_margin")
    if feature == "target_mean_log_posterior":
        return pr.get("target_mean_log_posterior")
    return (pr.get("evidence") or {}).get(feature)


def _index(predictions: dict[str, dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    return {
        (sid, pr["phone_index"]): pr
        for sid, res in predictions.items()
        for pr in res["phone_results"]
        if pr["phone_index"] is not None
    }


def _detection_block(rows: list[tuple[GoldRow, str]], min_n: int) -> dict[str, Any]:
    """rows: (gold row, predicted decision).  Metrics on *decided* phones only."""
    decided = [(g, d) for g, d in rows if d in ("correct", *ERROR_DECISIONS)]
    n_err = sum(1 for g, _ in decided if g.label != "correct")
    block: dict[str, Any] = {
        "n_gold": len(rows),
        "n_decided": len(decided),
        "n_decided_gold_error": n_err,
        "n_decided_gold_correct": len(decided) - n_err,
        "n_uncertain": sum(1 for _, d in rows if d == "uncertain"),
        "n_not_evaluated_or_missing": sum(
            1 for _, d in rows if d in ("not_evaluated", "missing_prediction")
        ),
        "coverage": (len(decided) / len(rows)) if rows else None,
    }
    if len(decided) < min_n:
        block.update(metrics=None, reason="insufficient_samples")
        return block
    yt = [0 if g.label == "correct" else 1 for g, _ in decided]
    yp = [1 if d in ERROR_DECISIONS else 0 for _, d in decided]
    block["counts"] = confusion_counts(yt, yp)
    block["metrics"] = prf_from_counts(block["counts"])
    return block


def _risk_coverage(
    joined: list[tuple[GoldRow, str, dict[str, Any] | None]], method: str
) -> dict[str, Any]:
    ranked: list[tuple[float, int]] = []
    probabilistic = method in ("platt", "isotonic")
    for gold, _, prediction in joined:
        if prediction is None or Reason.CONFLICT in prediction.get("reason_codes", []):
            continue
        evidence = prediction.get("evidence") or {}
        threshold = evidence.get("threshold_used")
        if threshold is None:
            continue
        if probabilistic:
            value = prediction.get("calibrated_error_probability")
            is_error_prediction = None if value is None else float(value) >= float(threshold)
        else:
            value = evidence.get("score_value")
            is_error_prediction = None if value is None else float(value) < float(threshold)
        if value is None:
            continue
        margin = abs(float(value) - float(threshold))
        ranked.append((margin, int(bool(is_error_prediction) != (gold.label != "correct"))))
    if not ranked:
        return {"n_ranked": 0, "max_coverage_of_gold": 0.0, "aurc": None, "curve": []}
    ranked.sort(key=lambda item: item[0], reverse=True)
    n = len(ranked)
    curve: list[dict[str, float]] = []
    errors = 0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ranked[j + 1][0] == ranked[i][0]:
            j += 1
        errors += sum(item[1] for item in ranked[i : j + 1])
        curve.append({"coverage": (j + 1) / n, "risk": errors / (j + 1)})
        i = j + 1
    # Mean selective risk over the n coverage levels (Geifman et al.): each tie group adds
    # its size times the risk at the group's end.
    aurc = sum(
        (point["coverage"] - previous) * point["risk"]
        for point, previous in zip(curve, [0.0] + [p["coverage"] for p in curve], strict=False)
    )
    return {
        "n_ranked": n,
        "max_coverage_of_gold": n / len(joined),
        "aurc": aurc,
        "curve": curve,
    }


def evaluate(
    predictions: dict[str, dict[str, Any]],
    gold: GoldTable,
    settings: EvaluationSettings,
    *,
    calibration: CalibrationArtifact | None = None,
    predictions_sha256: str | None = None,
) -> dict[str, Any]:
    settings.validate()
    if calibration is not None:  # test speakers must never have been used for calibration
        assert_speaker_disjoint(
            calibration.development_data.get("speaker_ids", []),
            gold.speakers,
            ("calibration development speakers", "evaluation speakers"),
        )
    idx = _index(predictions)
    phone_rows = gold.phone_rows
    if not phone_rows:
        raise EvaluationError("Gold table has no phone-level (correct/substitution/deletion) rows.")

    joined: list[tuple[GoldRow, str, dict[str, Any] | None]] = []
    mismatches = 0
    for g in phone_rows:
        pr = idx.get((g.sample_id, g.phone_index)) if g.phone_index is not None else None
        if pr is None:
            joined.append((g, "missing_prediction", None))
            continue
        if g.target_phone and pr["target_phone"] and g.target_phone != pr["target_phone"]:
            mismatches += 1
        joined.append((g, pr["decision"], pr))

    label_counts = Counter(g.label for g, _, _ in joined)
    report: dict[str, Any] = {
        "kind": "asa_m4_evaluation",
        "schema_version": "1.0",
        "gold": {
            "file": gold.source,
            "sha256": gold.sha256,
            "split_filter": gold.split_filter,
            "n_speakers": len(gold.speakers),
            "notes": gold.notes,
        },
        "predictions_sha256": predictions_sha256,
        "n_gold_phone_rows": len(joined),
        "gold_label_distribution": dict(label_counts),
        "n_target_phone_label_mismatches": mismatches,
        "calibration_version": calibration.calibration_version if calibration else None,
        "warnings": [],
    }
    if mismatches:
        report["warnings"].append(
            f"{mismatches} gold row(s) have a target_phone different from the M4 prediction "
            "(phone_index mismatch?) - check that gold and M2 use the same indexing."
        )
    status_counts = Counter(p["analysis_status"] for p in predictions.values())
    report["analysis_status_counts"] = dict(status_counts)
    if "scored_uncalibrated" in status_counts:
        report["warnings"].append(
            "Some predictions are scored_uncalibrated: their phones are 'uncertain', so threshold "
            "metrics only cover calibrated predictions; use the threshold-free AUCs."
        )

    # ---- detection (overall + groups) ----------------------------------------------------
    pairs = [(g, d) for g, d, _ in joined]
    report["detection_overall"] = _detection_block(pairs, 1)
    detection = report["detection_overall"]
    conflict_count = sum(
        1
        for _, _, prediction in joined
        if prediction is not None and Reason.CONFLICT in prediction.get("reason_codes", [])
    )
    detection["n_conflict"] = conflict_count
    detection["conflict_rate"] = conflict_count / len(joined) if joined else None
    detection["abstention_rate"] = (
        1.0 - detection["coverage"] if detection["coverage"] is not None else None
    )
    detection["selective_f1"] = (detection.get("metrics") or {}).get("f1")
    detection["risk_coverage"] = _risk_coverage(
        joined, calibration.method if calibration is not None else ""
    )
    strict_pred = [1 if d in ERROR_DECISIONS else 0 for _, d in pairs]
    strict_true = [0 if g.label == "correct" else 1 for g, _ in pairs]
    report["detection_all_gold_undecided_as_not_flagged"] = {
        "note": "uncertain / not_evaluated / missing predictions count as 'not flagged'",
        "counts": confusion_counts(strict_true, strict_pred),
        **prf_from_counts(confusion_counts(strict_true, strict_pred)),
    }
    report["forced_decision"] = {
        "note": (
            "uncertain, not_evaluated and missing_prediction are mapped to correct (not flagged)"
        ),
        "counts": confusion_counts(strict_true, strict_pred),
        **prf_from_counts(confusion_counts(strict_true, strict_pred)),
    }
    by_phone: dict[str, list[tuple[GoldRow, str]]] = {}
    by_type: dict[str, list[tuple[GoldRow, str]]] = {}
    by_l1: dict[str, list[tuple[GoldRow, str]]] = {}
    for g, d, pr in joined:
        ph = (pr["target_phone"] if pr else None) or g.target_phone or "unknown"
        by_phone.setdefault(ph, []).append((g, d))
        by_type.setdefault(g.label, []).append((g, d))
        by_l1.setdefault(g.l1 or "unknown_l1", []).append((g, d))
    m = settings.min_group_size
    report["detection_per_phone"] = {k: _detection_block(v, m) for k, v in sorted(by_phone.items())}
    report["detection_per_gold_label"] = {
        k: _detection_block(v, 1) for k, v in sorted(by_type.items())
    }
    report["detection_per_l1"] = {k: _detection_block(v, m) for k, v in sorted(by_l1.items())}

    # ---- threshold-free ranking quality ----------------------------------------------------
    auc: dict[str, Any] = {}
    for feat in ("log_margin", "peak_log_margin", "target_mean_log_posterior"):
        ys, ss = [], []
        for g, _, pr in joined:
            v = feature_from_result(pr, feat) if pr else None
            if v is not None:
                ys.append(0 if g.label == "correct" else 1)
                ss.append(-float(v))  # higher risk = lower score
        auc[feat] = {
            "n": len(ys),
            "n_gold_error": int(sum(ys)),
            "roc_auc": roc_auc(ys, ss) if ys else None,
            "pr_auc": average_precision(ys, ss) if ys else None,
        }
    report["threshold_free"] = auc
    report["forced_decision"]["pr_auc"] = auc["log_margin"]["pr_auc"]
    report["forced_decision"]["roc_auc"] = auc["log_margin"]["roc_auc"]
    report["forced_decision"]["auc_n_scorable"] = auc["log_margin"]["n"]
    report["forced_decision"]["auc_note"] = (
        "Ranking AUC uses rows with a usable log_margin; "
        "forced threshold metrics include all gold rows."
    )

    # ---- diagnosis ------------------------------------------------------------------------
    cd = de = 0
    for g, d, pr in joined:
        if g.label == "substitution" and d == "substitution" and pr is not None:
            if pr["predicted_phone_hypothesis"] == g.realized_phone:
                cd += 1
            else:
                de += 1
    n_gold_sub = label_counts.get("substitution", 0)
    report["diagnosis"] = {
        "n_gold_substitutions": n_gold_sub,
        "correctly_diagnosed": cd,
        "diagnosis_errors": de,
        "diagnosis_error_rate": diagnosis_error_rate(cd, de),
        "substitution_diagnosis_accuracy_over_all_gold_substitutions": (cd / n_gold_sub)
        if n_gold_sub
        else None,
        "definition": "DER = DE / (CD + DE) over gold substitutions predicted as substitution",
    }
    reason_counts = Counter(
        reason
        for _, _, prediction in joined
        if prediction is not None
        for reason in prediction.get("reason_codes", [])
    )
    report["diagnosis_evidence"] = {
        "n_conflict": reason_counts.get(Reason.CONFLICT, 0),
        "conflict_rate": reason_counts.get(Reason.CONFLICT, 0) / len(joined) if joined else None,
        "n_acoustic_only_diagnosis": reason_counts.get(Reason.ACOUSTIC_ONLY_DIAGNOSIS, 0),
        "acoustic_only_diagnosis_rate": (
            reason_counts.get(Reason.ACOUSTIC_ONLY_DIAGNOSIS, 0) / len(joined)
            if joined
            else None
        ),
    }
    types: dict[str, Any] = {}
    for t in ERROR_DECISIONS:
        tp = sum(1 for g, d, _ in joined if g.label == t and d == t)
        fp = sum(1 for g, d, _ in joined if g.label != t and d == t)
        fn = sum(1 for g, d, _ in joined if g.label == t and d != t)
        counts = {"tp": tp, "fp": fp, "fn": fn, "tn": 0}
        full = prf_from_counts(counts)
        types[t] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            **{k: full[k] for k in ("precision", "recall", "f1")},
        }
    report["error_type_metrics"] = types
    report["confusion_matrix"] = build_confusion(
        [(g.label, d) for g, d, _ in joined], PHONE_LABELS, PRED_COLUMNS
    )

    # ---- calibration quality (only for probabilistic calibrators) -----------------------
    ys, ps = [], []
    for g, _, pr in joined:
        if pr and pr.get("calibrated_error_probability") is not None:
            ys.append(0 if g.label == "correct" else 1)
            ps.append(float(pr["calibrated_error_probability"]))
    report["calibration_quality"] = (
        {
            "n": len(ys),
            "brier": brier_score(ys, ps),
            "nll": negative_log_likelihood(ys, ps),
            "ece": expected_calibration_error(ys, ps, settings.ece_bins),
        }
        if ys
        else {
            "n": 0,
            "note": "no calibrated probabilities available (threshold-only or uncalibrated)",
        }
    )

    # ---- insertions (candidate level) ---------------------------------------------------
    ins_gold = {
        (g.sample_id, g.insertion_after_phone_index, g.realized_phone)
        for g in gold.insertion_rows
        if g.sample_id in predictions
    }
    gold_sample_ids = {g.sample_id for g in gold.rows}
    scoped_predictions = {
        sid: res for sid, res in predictions.items() if sid in gold_sample_ids
    }

    def _insertion_counts(result: dict[str, Any]) -> tuple[int, int, int]:
        summary = result.get("summary") or {}
        candidates = result.get("insertion_candidates") or []
        # ``_detected`` includes candidates without timing; outputs written before it existed
        # only carry ``n_insertion_candidates``.
        total = int(
            summary.get(
                "n_insertion_candidates_detected",
                summary.get("n_insertion_candidates", len(candidates)),
            )
        )
        with_timestamp = summary.get("n_insertion_candidates_with_timestamp")
        if with_timestamp is None:
            with_timestamp = sum(
                1
                for candidate in candidates
                if candidate.get(
                    "has_timestamp",
                    candidate.get("start_time") is not None
                    and candidate.get("end_time") is not None,
                )
            )
        with_timestamp = int(with_timestamp)
        without_timestamp = summary.get("n_insertion_candidates_without_timestamp")
        if without_timestamp is None:
            without_timestamp = max(0, total - with_timestamp)
        return total, with_timestamp, int(without_timestamp)

    ins_pred = {
        (sid, c["after_phone_index"], c["decoded_phone"])
        for sid, res in scoped_predictions.items()
        for c in res.get("insertion_candidates", [])
    }
    insertion_counts = [_insertion_counts(res) for res in scoped_predictions.values()]
    n_candidates = sum(item[0] for item in insertion_counts)
    n_candidates_with_timestamp = sum(item[1] for item in insertion_counts)
    n_candidates_without_timestamp = sum(item[2] for item in insertion_counts)
    tp_i = len(ins_gold & ins_pred)
    report["insertion_candidates"] = {
        "note": (
            "candidate-level counts; insertion decisions are never calibrated in v1; "
            "precision/recall require insertion gold labels"
        ),
        "n_gold": len(ins_gold),
        "n_candidates": n_candidates,
        "n_candidates_with_timestamp": n_candidates_with_timestamp,
        "n_candidates_without_timestamp": n_candidates_without_timestamp,
        "matched": tp_i,
        # only emitted (timed) candidates can match gold, so they are the denominator
        "precision": (tp_i / len(ins_pred)) if ins_gold and ins_pred else None,
        "recall": (tp_i / len(ins_gold)) if ins_gold else None,
    }
    n_ins_total = len(gold.insertion_rows)
    if n_ins_total != len(ins_gold):
        report["warnings"].append("Some gold insertions belong to samples without predictions.")
    gold_ids = {g.sample_id for g in gold.rows}
    report["samples"] = {
        "n_gold_samples": len(gold_ids),
        "n_with_predictions": len(gold_ids & set(predictions)),
        "n_predictions_without_gold": len(set(predictions) - gold_ids),
    }
    if np.isclose(report["detection_overall"]["coverage"] or 0.0, 0.0):
        report["warnings"].append(
            "No gold phone received a definitive decision; threshold metrics are empty."
        )
    return report

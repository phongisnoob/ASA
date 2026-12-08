"""Pure metric functions (NumPy only).  Conventions are documented in docs/evaluation.md.

Positive class = *mispronounced / error*.

* FAR (false acceptance rate) = FN / (TP + FN): mispronounced phones accepted as correct.
* FRR (false rejection rate)  = FP / (FP + TN): correct phones flagged as errors.
* DER (diagnosis error rate)  = DE / (CD + DE), computed over correctly *detected* errors:
  CD = diagnosis matches the annotated realised phone, DE = it does not.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

IntArr = Sequence[int] | np.ndarray
FloatArr = Sequence[float] | np.ndarray


def _safe_div(num: float, den: float) -> float | None:
    return None if den == 0 else float(num / den)


def confusion_counts(y_true: IntArr, y_pred: IntArr) -> dict[str, int]:
    t = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    return {
        "tp": int(((t == 1) & (p == 1)).sum()),
        "fp": int(((t == 0) & (p == 1)).sum()),
        "fn": int(((t == 1) & (p == 0)).sum()),
        "tn": int(((t == 0) & (p == 0)).sum()),
    }


def prf_from_counts(c: dict[str, int]) -> dict[str, float | None]:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = None if prec is None or rec is None or (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
    if f1 is None and tp + fp + fn > 0:
        f1 = 0.0 if (prec is not None or rec is not None) else None
    # F1 of the negative (correct) class for macro-F1
    nprec = _safe_div(tn, tn + fn)
    nrec = _safe_div(tn, tn + fp)
    nf1 = (
        None
        if nprec is None or nrec is None or (nprec + nrec) == 0
        else 2 * nprec * nrec / (nprec + nrec)
    )
    macro = None if f1 is None or nf1 is None else (f1 + nf1) / 2
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "macro_f1": macro,
        "far": _safe_div(fn, tp + fn),
        "frr": _safe_div(fp, fp + tn),
    }


def roc_auc(y_true: IntArr, score: FloatArr) -> float | None:
    """Mann-Whitney AUC; ``score`` higher = more likely positive.  None if one class is absent."""
    t = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    n_pos, n_neg = int((t == 1).sum()), int((t == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[t == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y_true: IntArr, score: FloatArr) -> float | None:
    """Average precision (step-wise PR-AUC); None when there are no positives."""
    t = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    n_pos = int((t == 1).sum())
    if n_pos == 0 or n_pos == len(t):
        return None
    order = np.argsort(-s, kind="mergesort")
    ts, ss = t[order], s[order]
    tp = np.cumsum(ts)
    fp = np.cumsum(1 - ts)
    ends = np.r_[ss[1:] != ss[:-1], True]
    prec = tp[ends] / (tp[ends] + fp[ends])
    rec = tp[ends] / n_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(((rec - rec_prev) * prec).sum())


def brier_score(y_true: IntArr, p: FloatArr) -> float | None:
    t = np.asarray(y_true, dtype=float)
    q = np.asarray(p, dtype=float)
    return None if len(t) == 0 else float(((q - t) ** 2).mean())


def negative_log_likelihood(y_true: IntArr, p: FloatArr) -> float | None:
    """Binary log loss for calibrated error probabilities."""
    t = np.asarray(y_true, dtype=float)
    q = np.asarray(p, dtype=float)
    if len(t) == 0:
        return None
    q = np.clip(q, np.finfo(float).tiny, 1.0 - np.finfo(float).eps)
    return float(-np.mean(t * np.log(q) + (1 - t) * np.log1p(-q)))


def expected_calibration_error(
    y_true: IntArr, p: FloatArr, n_bins: int = 10
) -> dict[str, Any] | None:
    """Equal-width ECE of P(positive).  Returns the per-bin table too."""
    t = np.asarray(y_true, dtype=float)
    q = np.asarray(p, dtype=float)
    if len(t) == 0:
        return None
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(q, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        m = idx == b
        cnt = int(m.sum())
        if cnt:
            conf, acc = float(q[m].mean()), float(t[m].mean())
            ece += cnt / len(t) * abs(acc - conf)
            bins.append({"bin": b, "count": cnt, "mean_predicted": conf, "observed_rate": acc})
        else:
            bins.append({"bin": b, "count": 0, "mean_predicted": None, "observed_rate": None})
    return {"ece": float(ece), "n_bins": n_bins, "bins": bins}


def diagnosis_error_rate(n_correct_diagnosis: int, n_diagnosis_error: int) -> float | None:
    return _safe_div(n_diagnosis_error, n_correct_diagnosis + n_diagnosis_error)


def finite_or_none(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)

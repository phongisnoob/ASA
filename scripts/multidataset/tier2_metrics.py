"""Shared metrics of the Paper 1 tier-2 scripts (numpy only, no model or data imports).

Rows follow the rescore format of score_eval600.py (phones.csv / per_counts.csv), with an optional
`p_error` column (M4 calibrated error probability) for ECE. Gap rows follow
confirm_insertions_v3.py (sample_id, speaker, gap, y, realized, predicted, score, flag, decided).

Definitions
  Canonical-only MDD (Leung et al., 2019): over canonical phones only (insertions excluded),
      TA = correct & accepted, FR = correct & flagged, FA = mispronounced & accepted,
      TR = mispronounced & flagged. Precision = TR/(TR+FR), recall = TR/(TR+FA),
      FRR = FR/(TA+FR), FAR = FA/(FA+TR).
  Forced: `uncertain`, `not_evaluated` and `missing_prediction` count as accepted (M4 evaluator's
      `forced_decision`). Selective: only decided phones (`correct`, `substitution`, `deletion`).
  PER: Levenshtein (S + D + I) / N of the greedy CTC output against the annotated phones, after
      removing artificial silence tokens from both sides (as Yang et al., 2022 do before scoring).
  Bootstrap: weights over units (utterances); `cluster` draws whole speakers with replacement,
      `stratified` draws utterances with replacement inside each speaker. Row 0 is the point
      estimate (all weights 1); one draw is shared by every configuration (paired).
"""

from __future__ import annotations

import math
import statistics as st
from collections import defaultdict
from collections.abc import Iterable, Sequence

import numpy as np

SIL_TOKENS = frozenset({"sil", "sp", "spn", "<sil>", "<sp>", "pau", ""})
ERROR_DECISIONS = ("substitution", "deletion")
DECIDED = ("correct", *ERROR_DECISIONS)


def strip_sil(seq: Iterable[str]) -> list[str]:
    """Drop artificial silence / pause tokens (case-insensitive) before PER scoring."""
    return [p for p in seq if p.strip().lower() not in SIL_TOKENS]


def edit_counts(ref: Sequence, hyp: Sequence) -> tuple[int, int, int]:
    """(substitutions, deletions, insertions) of a minimum-edit alignment of hyp to ref."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int64)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(
                d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1
            )
    s = de = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            de, i = de + 1, i - 1
        else:
            ins, j = ins + 1, j - 1
    return int(s), de, ins


def per_counts(ref: Sequence[str], hyp: Sequence[str], strip: bool = True) -> tuple[int, ...]:
    """(S, D, I, N) with silences removed from both sides when `strip`."""
    r, h = (strip_sil(ref), strip_sil(hyp)) if strip else (list(ref), list(hyp))
    return (*edit_counts(r, h), len(r))


def leung_counts(labels: Sequence[str], decisions: Sequence[str], forced: bool = True) -> dict:
    """TA/FR/FA/TR over canonical phones; `forced` keeps undecided phones as accepted."""
    k = {"TA": 0, "FR": 0, "FA": 0, "TR": 0}
    for lab, dec in zip(labels, decisions, strict=True):
        if lab == "insertion" or (not forced and dec not in DECIDED):
            continue
        flagged, wrong = dec in ERROR_DECISIONS, lab != "correct"
        k[("T" if wrong == flagged else "F") + ("R" if flagged else "A")] += 1
    return k


def leung_metrics(k: dict) -> dict:
    def div(a: float, b: float) -> float:
        return a / b if b else float("nan")

    p, r = div(k["TR"], k["TR"] + k["FR"]), div(k["TR"], k["TR"] + k["FA"])
    return {
        "precision": p,
        "recall": r,
        "f1": div(2 * k["TR"], 2 * k["TR"] + k["FR"] + k["FA"]),
        "frr": div(k["FR"], k["TA"] + k["FR"]),
        "far": div(k["FA"], k["FA"] + k["TR"]),
    }


def weighted_auc(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float]:
    """ROC-AUC and average precision of risk score `s` for labels `y` (1 = error), with weights."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    _, inv = np.unique(-s, return_inverse=True)
    pos = np.bincount(inv, weights=w * y)
    neg = np.bincount(inv, weights=w * (1 - y))
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    if tp[-1] <= 0 or fp[-1] <= 0:
        return float("nan"), float("nan")
    auc = float((pos * (fp[-1] - fp + 0.5 * neg)).sum() / (tp[-1] * fp[-1]))
    seen = tp + fp
    ap = float((pos * np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)).sum() / tp[-1])
    return auc, ap


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10, w: np.ndarray | None = None) -> float:
    """Expected calibration error with equal-width bins (weights allowed)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    if w.sum() <= 0:
        return float("nan")
    idx = np.minimum((p * bins).astype(int), bins - 1)
    conf = np.bincount(idx, weights=w * p, minlength=bins)
    acc = np.bincount(idx, weights=w * y, minlength=bins)
    return float(np.abs(conf - acc).sum() / w.sum())


def cohen_kappa(a: Sequence, b: Sequence, labels: Sequence | None = None) -> float:
    """Cohen's kappa of two label sequences (nan when chance agreement is 1)."""
    labels = list(labels) if labels is not None else sorted(set(a) | set(b))
    cm = confusion(a, b, labels).astype(float)
    n = cm.sum()
    if n == 0:
        return float("nan")
    po = np.trace(cm) / n
    pe = float((cm.sum(1) * cm.sum(0)).sum() / n**2)
    return float("nan") if math.isclose(pe, 1.0) else float((po - pe) / (1 - pe))


def confusion(a: Sequence, b: Sequence, labels: Sequence) -> np.ndarray:
    """Counts with rows = labels of `a`, columns = labels of `b`."""
    pos = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for x, y in zip(a, b, strict=True):
        cm[pos[x], pos[y]] += 1
    return cm


def bootstrap_weights(
    clusters: Sequence[str], n_boot: int = 1000, seed: int = 20261215, mode: str = "cluster"
) -> np.ndarray:
    """[n_boot + 1, n_units] resampling weights; row 0 = ones. See module docstring for modes."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        groups[c].append(i)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    w = np.zeros((n_boot + 1, len(clusters)))
    w[0] = 1.0
    for b in range(1, n_boot + 1):
        if mode == "cluster":
            for k in rng.choice(len(keys), size=len(keys), replace=True):
                w[b, groups[keys[k]]] += 1
        elif mode == "stratified":
            for idx in groups.values():
                np.add.at(w[b], rng.choice(idx, size=len(idx), replace=True), 1)
        else:
            raise ValueError(mode)
    return w


def summarise_draws(values: np.ndarray) -> dict:
    """Point (row 0) and percentile 95% CI of the bootstrap rows."""
    v = np.asarray(values, float)
    rest = v[1:][np.isfinite(v[1:])]
    lo, hi = (float(np.percentile(rest, q)) for q in (2.5, 97.5)) if len(rest) else (math.nan,) * 2
    return {"point": float(v[0]), "ci95": [lo, hi]}


def mean_std(values: Iterable[float]) -> dict:
    v = [x for x in values if x is not None and not math.isnan(x)]
    return {
        "mean": st.mean(v) if v else math.nan,
        "std": st.stdev(v) if len(v) > 1 else 0.0 if v else math.nan,
        "n": len(v),
    }


def _f(x: str | float | None) -> float:
    return float(x) if x not in (None, "", "None") else math.nan


def phone_metrics(rows: list[dict], weights: np.ndarray, unit_of: dict[str, int]) -> dict:
    """Detection metrics of one seed/OP (phones.csv rows) for every bootstrap weight row."""
    u = np.array([unit_of[r["sample_id"]] for r in rows])
    err = np.array([r["label"] != "correct" for r in rows], float)
    dec = [r["decision"] for r in rows]
    flag = np.array([d in ERROR_DECISIONS for d in dec], float)
    decided = np.array([d in DECIDED for d in dec], float)
    cols = np.column_stack(
        [
            (1 - err) * (1 - flag),  # TA (forced)
            (1 - err) * flag,  # FR
            err * (1 - flag),  # FA
            err * flag,  # TR
            decided * (1 - err) * (1 - flag),
            decided * (1 - err) * flag,
            decided * err * (1 - flag),
            decided * err * flag,
            decided,
            np.ones(len(rows)),
        ]
    )
    k = np.zeros((weights.shape[1], cols.shape[1]))
    np.add.at(k, u, cols)
    t = weights @ k
    out: dict[str, np.ndarray] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for pre, o in (("forced", 0), ("selective", 4)):
            ta, fr, fa, tr = (t[:, o + i] for i in range(4))
            out[f"{pre}_precision"] = tr / (tr + fr)
            out[f"{pre}_recall"] = tr / (tr + fa)
            out[f"{pre}_f1"] = 2 * tr / (2 * tr + fr + fa)
            out[f"{pre}_frr"] = fr / (ta + fr)
            out[f"{pre}_far"] = fa / (fa + tr)
        out["coverage"] = t[:, 8] / t[:, 9]
    m = np.array([_f(r.get("log_margin")) for r in rows])
    ok = np.isfinite(m)
    if ok.any():
        aucs = np.array([weighted_auc(err[ok], -m[ok], w[u[ok]]) for w in weights])
        out["roc_auc"], out["pr_auc"] = aucs[:, 0], aucs[:, 1]
    p = np.array([_f(r.get("p_error")) for r in rows])
    okp = np.isfinite(p)
    if okp.any():
        out["ece"] = np.array([ece(p[okp], err[okp], 10, w[u[okp]]) for w in weights])
    return out


def per_metric(rows: list[dict], weights: np.ndarray, unit_of: dict[str, int]) -> np.ndarray:
    """PER (%) of per_counts.csv rows (S, D, I, N) for every weight row."""
    k = np.zeros((weights.shape[1], 2))
    for r in rows:
        k[unit_of[r["sample_id"]]] += (int(r["S"]) + int(r["D"]) + int(r["I"]), int(r["N"]))
    t = weights @ k
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 * t[:, 0] / t[:, 1]


def gap_metrics(rows: list[dict], weights: np.ndarray, unit_of: dict[str, int]) -> dict:
    """Gap-level insertion metrics of one seed (gap rows) for every weight row."""
    u = np.array([unit_of[r["sample_id"]] for r in rows])
    y = np.array([int(r["y"]) for r in rows], float)
    s = np.array([float(r["score"]) for r in rows])
    f = np.array([int(r["flag"]) for r in rows], float)
    d = np.array([int(r.get("decided", 1)) for r in rows], float)
    real = [str(r.get("realized") or "").split("|") for r in rows]
    ex = np.array([bool(fl) and (r.get("predicted") or "") in rz for r, fl, rz in zip(
        rows, f, real, strict=True)], float)  # fmt: skip
    n_real = np.array([len([x for x in rz if x]) for rz in real], float)
    cols = np.column_stack([y * f, (1 - y) * f, y * (1 - f), d * y * f, d * (1 - y) * f,
                            d * y * (1 - f), d, np.ones(len(rows)), ex, n_real])  # fmt: skip
    k = np.zeros((weights.shape[1], cols.shape[1]))
    np.add.at(k, u, cols)
    t = weights @ k
    out: dict[str, np.ndarray] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["forced_precision"] = t[:, 0] / (t[:, 0] + t[:, 1])
        out["forced_recall"] = t[:, 0] / (t[:, 0] + t[:, 2])
        out["forced_f1"] = 2 * t[:, 0] / (2 * t[:, 0] + t[:, 1] + t[:, 2])
        out["selective_f1"] = 2 * t[:, 3] / (2 * t[:, 3] + t[:, 4] + t[:, 5])
        out["coverage"] = t[:, 6] / t[:, 7]
        out["exact_f1"] = 2 * t[:, 8] / (t[:, 0] + t[:, 1] + t[:, 9])
    aucs = np.array([weighted_auc(y, s, w[u]) for w in weights])
    out["roc_auc"], out["pr_auc"] = aucs[:, 0], aucs[:, 1]
    return out


def seed_pooled(per_seed: list[dict]) -> dict:
    """Mean over seeds of each metric's draws -> point, 95% CI, and seed mean ± std."""
    out = {}
    for key in sorted({k for d in per_seed for k in d}):
        vals = [d[key] for d in per_seed if key in d]
        draws = np.nanmean(np.vstack(vals), 0)
        out[key] = {**summarise_draws(draws), "seeds": mean_std(float(v[0]) for v in vals)}
    return out

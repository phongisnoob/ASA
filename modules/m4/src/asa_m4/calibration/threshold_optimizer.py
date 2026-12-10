"""Threshold search on *development* data only."""

from __future__ import annotations

import numpy as np

from ..exceptions import CalibrationError


def best_risk_threshold(
    risk: np.ndarray,
    is_error: np.ndarray,
    objective: str = "f1",
    *,
    max_frr: float = 5 / 100,
) -> float:
    """Return ``thr`` such that ``risk >= thr`` predicts *error*, optimising ``objective``.

    ``risk``: higher = more error-like.  The threshold is placed midway between two
    distinct observed risk values so dev samples never sit exactly on the boundary.
    Ties between equally good cut-points choose the highest threshold (fewest flagged).

    ``recall_at_frr`` raises :class:`CalibrationError` when no cut-point flags any error
    within the FRR cap, instead of returning a threshold that flags nothing.
    """
    r = np.asarray(risk, dtype=float)
    y = np.asarray(is_error, dtype=int)
    if r.shape != y.shape or r.ndim != 1 or r.size == 0:
        raise CalibrationError("risk and labels must be non-empty 1-D arrays of equal length")
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise CalibrationError(
            "Both correct and error examples are required to choose a threshold."
        )
    if np.unique(r).size < 2:
        raise CalibrationError(
            "Score has a single distinct value on dev data; no threshold exists."
        )

    order = np.argsort(-r, kind="stable")
    rs, ys = r[order], y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    group_end = np.r_[rs[1:] != rs[:-1], True]
    fn = n_pos - tp
    if objective == "f1":
        denom = 2 * tp + fp + fn
        value = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    elif objective == "youden":
        value = tp / n_pos - fp / n_neg
    elif objective == "recall_at_frr":
        return _recall_at_frr_threshold(rs, ys, tp, fp, group_end, n_pos, n_neg, max_frr)
    else:
        raise CalibrationError(f"Unknown objective {objective!r}")
    value = np.where(group_end, value, -np.inf)
    k = int(np.argmax(value))  # first maximum = highest threshold
    if k + 1 < rs.size:
        return float((rs[k] + rs[k + 1]) / 2.0)
    return float(np.nextafter(rs[k], -np.inf))


def _recall_at_frr_threshold(
    rs: np.ndarray,
    ys: np.ndarray,
    tp: np.ndarray,
    fp: np.ndarray,
    group_end: np.ndarray,
    n_pos: int,
    n_neg: int,
    max_frr: float,
) -> float:
    """Highest-recall cut-point whose development FRR is within ``max_frr``.

    Raises instead of falling back to "flag nothing": a zero-recall threshold meets any FRR
    cap trivially, so returning it would look like a fitted operating point that detects no
    errors. Callers decide what an infeasible cap means (``phone_specific_threshold`` falls
    back to the global model for that phone; a method whose global fit fails is unusable).
    """
    _validate_frr(max_frr)
    best: tuple[float, float] | None = None
    for i in np.flatnonzero(group_end):
        if fp[i] / n_neg > max_frr or tp[i] == 0:
            continue
        if i + 1 < rs.size:
            threshold = float((rs[i] + rs[i + 1]) / 2.0)
        else:
            threshold = float(np.nextafter(rs[i], -np.inf))
        candidate = (float(tp[i] / n_pos), threshold)
        # Maximise recall; ties prefer the highest threshold (fewest false reports).
        if best is None or candidate > best:
            best = candidate
    if best is None:
        first_error = int(np.flatnonzero(ys)[0])
        first_cut = int(np.flatnonzero(group_end[first_error:])[0]) + first_error
        lowest_frr = float(fp[first_cut] / n_neg)
        raise CalibrationError(
            f"No threshold flags any error with development FRR <= {max_frr:.4g}; the best "
            f"cut-point that flags an error has FRR {lowest_frr:.4g}. Refusing to fit a "
            "threshold that flags nothing."
        )
    return best[1]


def _validate_frr(max_frr: float) -> None:
    if not np.isfinite(max_frr) or not 0 <= max_frr <= 1:
        raise CalibrationError("max_frr must be finite and within [0, 1]")

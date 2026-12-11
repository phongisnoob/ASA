"""Convert declared M3 scores into validated probabilities / log-probabilities.

Rules (never relaxed silently):

* ``logits``            -> a single, numerically stable softmax.
* ``probabilities``     -> validated (finite, in [0,1], rows sum to 1 within a
                           documented tolerance); never softmaxed.
* ``log_probabilities`` -> validated via log-sum-exp; never softmaxed again.

Invalid data raises :class:`ScoreValidationError`.  The only permitted repair is
the opt-in ``renormalize_invalid_probabilities`` which always adds a warning.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import ScoreConfig
from ..exceptions import ScoreValidationError
from ..schemas.m3_input import M3_SCORE_TYPES


@dataclass
class ProcessedPosteriors:
    probs: np.ndarray
    log_probs: np.ndarray
    scores_type: str
    softmax_applied: bool
    warnings: list[str] = field(default_factory=list)


def log_softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def logsumexp_rows(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True))).ravel()


def process_scores(
    scores: np.ndarray,
    scores_type: str,
    cfg: ScoreConfig,
    *,
    expected_classes: int | None = None,
) -> ProcessedPosteriors:
    if scores_type not in M3_SCORE_TYPES:
        raise ScoreValidationError(
            f"Unknown scores_type {scores_type!r}; must be one of {M3_SCORE_TYPES}."
        )
    arr = np.asarray(scores)
    if arr.ndim != 2:
        raise ScoreValidationError(f"Scores must be 2-D [T, C]; got shape {arr.shape}.")
    if arr.dtype.kind not in "fiu":
        raise ScoreValidationError(f"Scores must be numeric; got dtype {arr.dtype}.")
    if arr.shape[0] < 1:
        raise ScoreValidationError("Scores contain zero frames.")
    if expected_classes is not None and arr.shape[1] != expected_classes:
        raise ScoreValidationError(
            f"Scores have {arr.shape[1]} classes but the inventory defines {expected_classes}."
        )
    x = arr.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        bad = int((~np.isfinite(x)).sum())
        raise ScoreValidationError(f"Scores contain {bad} NaN/Inf value(s).")

    warnings: list[str] = []
    if scores_type == "logits":
        lp = log_softmax(x)
        return ProcessedPosteriors(np.exp(lp), lp, scores_type, True, warnings)

    if scores_type == "probabilities":
        tol = cfg.probability_range_tolerance
        if x.min() < -tol or x.max() > 1.0 + tol:
            raise ScoreValidationError(
                f"Probabilities outside [0, 1]: min={x.min():.6g}, max={x.max():.6g}."
            )
        p = np.clip(x, 0.0, 1.0)
        sums = p.sum(axis=1)
        worst = float(np.abs(sums - 1.0).max())
        if worst > cfg.prob_row_sum_tolerance:
            if not cfg.renormalize_invalid_probabilities:
                raise ScoreValidationError(
                    f"Probability rows do not sum to 1 (max deviation {worst:.3g} > tolerance "
                    f"{cfg.prob_row_sum_tolerance}). If these are logits, declare scores_type="
                    "'logits'; M4 will not guess."
                )
            p = p / sums[:, None]
            warnings.append(f"probabilities_renormalized_max_row_sum_deviation={worst:.3g}")
        lp = np.log(np.clip(p, cfg.log_floor, 1.0))
        return ProcessedPosteriors(p, lp, scores_type, False, warnings)

    # log_probabilities
    if x.max() > cfg.log_prob_upper_tolerance:
        raise ScoreValidationError(
            f"Log-probabilities must be <= 0; max value is {x.max():.6g}. "
            "If these are logits, declare scores_type='logits'."
        )
    lse = logsumexp_rows(x)
    worst = float(np.abs(lse).max())
    if worst > cfg.log_prob_lse_tolerance:
        raise ScoreValidationError(
            f"Log-probability rows do not normalise (max |logsumexp| = {worst:.3g} > "
            f"{cfg.log_prob_lse_tolerance})."
        )
    return ProcessedPosteriors(np.exp(x), x.copy(), scores_type, False, warnings)


def apply_temperature(log_probs: np.ndarray, temperature: float) -> np.ndarray:
    """Post-hoc temperature scaling of [T, C] log-posteriors: ``log_softmax(log_probs / T)``.

    This equals ``log_softmax(logits / T)``: the row normaliser of the log-posteriors cancels.
    ``T > 1`` softens, ``T < 1`` sharpens; frame argmaxes (the CTC decode) never change.
    """
    if not (np.isfinite(temperature) and temperature > 0):
        raise ScoreValidationError(f"Temperature must be a finite value > 0; got {temperature!r}.")
    return log_softmax(np.asarray(log_probs, dtype=np.float64) / temperature)

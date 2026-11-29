"""Acoustic evidence for one target phone over its (weighted) frame selection.

GOP-LIKE (not a published GOP re-implementation).  With frame weights w_t
(normalised to sum to 1), posterior vector P_t over C classes (blank included):

    m              = sum_t w_t * P_t                         (mean posterior vector)
    target_mean    = m[target]
    competitor     = argmax_{c != target, c != blank} m[c]
    log_margin     = log(m[target] + eps) - log(m[competitor] + eps)      (higher = more
                     support for the target; < 0 means a competitor is better supported)
    peak_log_margin= log(max_t P_t[target] + eps) - log(max_c max_t P_t[c] + eps)  (c as above)

Because CTC models tend to emit short, "peaky" non-blank spikes and put most
frames on blank, the *mean* posterior over a phone interval can be low even for
a correct phone; the peak-based margin and frame-wise fractions are provided
next to it.  ``log_margin`` is invariant to dividing by the non-blank mass.
Nothing here is a calibrated probability of correct pronunciation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SegmentEvidence:
    frames_used: int
    effective_weight_seconds: float
    target_posterior_mean: float
    target_mean_log_posterior: float
    target_nonblank_normalized: float | None
    best_competitor_id: int | None
    best_competitor_posterior_mean: float | None
    best_competitor_nonblank_normalized: float | None
    log_margin: float | None
    blank_posterior_mean: float
    nonblank_mass: float
    posterior_entropy: float
    entropy_of_mean_posterior: float
    target_posterior_peak: float
    competitor_posterior_peak: float | None
    peak_competitor_id: int | None
    peak_log_margin: float | None
    target_frame_fraction: float
    competitor_frame_fraction: float | None
    top_class_id: int
    blank_is_top_class: bool
    # number of competitor classes tied (within 1e-12) for best mean posterior; >1 means the
    # identity of 'best competitor' is arbitrary (typical when all competitors sit at a noise floor)
    competitor_tie_count: int = 0


def score_segment(
    probs: np.ndarray,
    log_probs: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    target_id: int,
    blank_id: int,
    eps: float,
) -> SegmentEvidence:
    n_classes = probs.shape[1]
    w = weights / weights.sum()
    P = probs[indices]
    LP = log_probs[indices]

    mean_post = (w[:, None] * P).sum(axis=0)
    target_mean = float(mean_post[target_id])
    target_mean_log = float((w * LP[:, target_id]).sum())
    blank_mean = float(mean_post[blank_id])
    nonblank_mass = float(1.0 - blank_mean)

    nonblank = np.ones(n_classes, dtype=bool)
    nonblank[blank_id] = False
    comp_mask = nonblank.copy()
    comp_mask[target_id] = False
    comp_ids = np.flatnonzero(comp_mask)

    best_comp: int | None = None
    tie_count = 0
    best_comp_mean: float | None = None
    log_margin: float | None = None
    best_peak_comp: int | None = None
    comp_peak: float | None = None
    peak_margin: float | None = None
    target_peak = float(P[:, target_id].max())
    comp_frac: float | None = None
    if comp_ids.size:
        j = int(comp_ids[np.argmax(mean_post[comp_ids])])
        best_comp, best_comp_mean = j, float(mean_post[j])
        tie_count = int((mean_post[comp_ids] >= best_comp_mean - 1e-12).sum())
        log_margin = float(np.log(target_mean + eps) - np.log(best_comp_mean + eps))
        peaks = P[:, comp_ids].max(axis=0)
        k = int(np.argmax(peaks))
        best_peak_comp, comp_peak = int(comp_ids[k]), float(peaks[k])
        peak_margin = float(np.log(target_peak + eps) - np.log(comp_peak + eps))

    nb_ids = np.flatnonzero(nonblank)
    frame_arg = nb_ids[np.argmax(P[:, nb_ids], axis=1)]
    target_frac = float(w[frame_arg == target_id].sum())
    if best_comp is not None:
        comp_frac = float(w[frame_arg == best_comp].sum())

    denom = nonblank_mass if nonblank_mass > 0 else None
    frame_entropy = -(P * LP).sum(axis=1)
    mean_entropy = float((w * frame_entropy).sum())
    ent_of_mean = float(-(mean_post[mean_post > 0] * np.log(mean_post[mean_post > 0])).sum())
    top = int(np.argmax(mean_post))
    return SegmentEvidence(
        frames_used=int(indices.shape[0]),
        effective_weight_seconds=float(weights.sum()),
        target_posterior_mean=target_mean,
        target_mean_log_posterior=target_mean_log,
        target_nonblank_normalized=None if denom is None else target_mean / denom,
        best_competitor_id=best_comp,
        best_competitor_posterior_mean=best_comp_mean,
        best_competitor_nonblank_normalized=(
            None if denom is None or best_comp_mean is None else best_comp_mean / denom
        ),
        log_margin=log_margin,
        blank_posterior_mean=blank_mean,
        nonblank_mass=nonblank_mass,
        posterior_entropy=mean_entropy,
        entropy_of_mean_posterior=ent_of_mean,
        target_posterior_peak=target_peak,
        competitor_posterior_peak=comp_peak,
        peak_competitor_id=best_peak_comp,
        peak_log_margin=peak_margin,
        target_frame_fraction=target_frac,
        competitor_frame_fraction=comp_frac,
        top_class_id=top,
        blank_is_top_class=top == blank_id,
        competitor_tie_count=tie_count,
    )

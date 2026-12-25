"""Faithfulness, localisation and background-shortcut metrics for the XAI audit.

Conventions: `a` is one attribution value per 20 ms encoder frame ([T], sign ignored, |a| is used);
`S` and `B_sil` are integer frame indices of the target phone and of sil/sp. All masking is done on
the RAW waveform, so every global path of the encoder (utterance normalisation, positional
convolution, self-attention) is open. Phone segments are never changed.

Direction of every metric (up = larger is better / more faithful, unless stated):
  in_span_mass              up    attribution share inside the phone; compare with chance_share
  pointing_game_hit         up    1 if the largest |a| lies inside the phone
  silence_leakage_ratio     down  attribution share on sil/sp; compare with |B_sil| / T
  comprehensiveness, aopc   up    removing the top frames lowers the score
  deletion_auc              down  score left while the top frames are removed
  sufficiency               down  score lost when only the top frames are kept (0 = sufficient;
                                  negative = the kept frames alone score higher than the full input)
  sufficiency_abs           down  same, absolute difference per k, so that signs do not cancel
  insertion_auc             up    score recovered while the top frames are put back
  background_flip_rate      down  share of decisions changed by a background-only edit
  mean_abs_delta_bg         down  |change of p_error| under a background-only edit
  target_to_context_ratio   up    effect of masking the phone / effect of masking everything else
The deletion/insertion numbers only mean something next to those of `random_ranking`.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SR = 16000
EPS = 1e-12
GRID = (0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
NEAR_ZERO = 1e-4  # target_to_context_ratio is undefined when both effects are below this


# --- localisation -------------------------------------------------------------------------------
def in_span_mass(a: np.ndarray, S: np.ndarray, eps: float = EPS) -> float:
    """sum_{t in S} |a_t| / (sum_t |a_t| + eps)."""
    m = np.abs(np.asarray(a, float))
    return float(m[np.unique(np.asarray(S, int))].sum() / (m.sum() + eps))


def pointing_game_hit(a: np.ndarray, S: np.ndarray) -> int:
    """1[argmax_t |a_t| in S]."""
    return int(np.argmax(np.abs(a)) in np.asarray(S, int))


def silence_leakage_ratio(a: np.ndarray, B_sil: np.ndarray, eps: float = EPS) -> float:
    """Attribution share that falls on sil/sp frames."""
    return in_span_mass(a, B_sil, eps)


def expand_frames(S: np.ndarray, T: int, ms: float = 40) -> np.ndarray:
    """S widened by `ms` on both sides (20 ms per frame), clipped to [0, T)."""
    S = np.asarray(S, int)
    if not S.size:
        return S
    n = round(ms / 20)
    return np.unique(np.clip((S[:, None] + np.arange(-n, n + 1)).ravel(), 0, T - 1))


def chance_share(S: np.ndarray, T: int) -> float:
    """|S| / T: the mass that a uniform attribution would get."""
    return len(np.unique(np.asarray(S, int))) / T


# --- deletion / insertion -----------------------------------------------------------------------
def random_ranking(T: int, seed: int = 42) -> np.ndarray:
    """Control attribution: a random permutation of 1..T."""
    return np.random.default_rng(seed).permutation(T) + 1.0


def _frames_to_intervals(frames: np.ndarray, T: int, n_samples: int) -> list[tuple[float, float]]:
    """Merged frame cells in seconds. The first and last cells are stretched to the file edges, so
    that masking all T frames masks every sample."""
    from scripts.xai.perturbations import merge_frames

    if not len(frames):
        return []
    out = [list(iv) for iv in merge_frames(np.sort(frames))]
    if np.min(frames) == 0:
        out[0][0] = 0.0
    if np.max(frames) == T - 1:
        out[-1][1] = n_samples / SR
    return [(float(s), float(e)) for s, e in out]


def _masked_curve(model, wav, a, segments, target_idx, baseline, grid, keep: bool) -> dict:
    """p_error of the original and of the masked inputs, all in one predict_batch call.

    keep=False removes the top ceil(k*T) frames (row 0 = nothing removed = the original);
    keep=True keeps only them (row 0 = k = 0, everything masked)."""
    from scripts.xai.perturbations import mask_intervals

    wav = np.asarray(wav, np.float32)
    a = np.abs(np.asarray(a, float))
    T = len(a)
    order = np.argsort(-a, kind="stable")
    waves = [wav]
    for k in ((0.0, *grid) if keep else grid):
        n = math.ceil(k * T - 1e-9)  # 0.1 * 30 is 3.0000000000000004 in floating point
        frames = order[n:] if keep else order[:n]
        waves.append(mask_intervals(wav, _frames_to_intervals(frames, T, len(wav)), baseline))
    p = np.asarray(model.predict_batch(np.stack(waves), segments, target_idx)["p_error"], float)
    return {"p_x": float(p[0]), "p_curve": p[1:] if keep else p, "k": np.array([0.0, *grid])}


def _pred_view(p_x: float, p: np.ndarray) -> tuple[float, np.ndarray]:
    """Probability of the class predicted on the original input."""
    return (p_x, p) if p_x >= 0.5 else (1.0 - p_x, 1.0 - p)


def _norm_auc(k: np.ndarray, p: np.ndarray) -> float:
    """Trapezoid area divided by the k range."""
    return float(np.trapezoid(p, k) / (k[-1] - k[0]))


def comprehensiveness_and_deletion_auc(
    model, wav, a, segments, target_idx, baseline="pink_noise", grid=GRID
) -> dict:
    """Remove the top ceil(k*T) frames for each k in `grid`.

    comprehensiveness = mean_k [p(x) - p(x_k)]                    (ERASER; up)
    aopc              = 1/(K+1) sum_{k=0..K} [p(x) - p(x_k)]      (Samek et al.; k=0 gives 0; up)
    deletion_auc      = normalised trapezoid of p(x_k), from k=0  (down)
    `*_pred`: the same with the probability of the class predicted on x."""
    c = _masked_curve(model, wav, a, segments, target_idx, baseline, grid, keep=False)
    out = {"p_x": c["p_x"], "k": c["k"].tolist(), "curve": c["p_curve"].tolist()}
    for suffix, (p_x, p) in (
        ("", (c["p_x"], c["p_curve"])),
        ("_pred", _pred_view(c["p_x"], c["p_curve"])),
    ):
        drop = p_x - p  # drop[0] = 0
        out[f"comprehensiveness{suffix}"] = float(drop[1:].mean())
        out[f"aopc{suffix}"] = float(drop.sum() / len(drop))
        out[f"deletion_auc{suffix}"] = _norm_auc(c["k"], p)
    return out


def sufficiency_and_insertion_auc(
    model, wav, a, segments, target_idx, baseline="pink_noise", grid=GRID
) -> dict:
    """Keep only the top ceil(k*T) frames for each k in `grid`, mask the rest.

    sufficiency     = mean_k [p(x) - p(kept_k)]     (ERASER, signed; down)
    sufficiency_abs = mean_k |p(x) - p(kept_k)|     (down)
    insertion_auc   = normalised trapezoid of p(kept_k), from k=0 = everything masked (up)
    `*_pred`: the same with the probability of the class predicted on x."""
    c = _masked_curve(model, wav, a, segments, target_idx, baseline, grid, keep=True)
    out = {"p_x": c["p_x"], "k": c["k"].tolist(), "curve": c["p_curve"].tolist()}
    for suffix, (p_x, p) in (
        ("", (c["p_x"], c["p_curve"])),
        ("_pred", _pred_view(c["p_x"], c["p_curve"])),
    ):
        gap = p_x - p[1:]
        out[f"sufficiency{suffix}"] = float(gap.mean())
        out[f"sufficiency_abs{suffix}"] = float(np.abs(gap).mean())
        out[f"insertion_auc{suffix}"] = _norm_auc(c["k"], p)
    return out


# --- background shortcut ------------------------------------------------------------------------
def background_flip_rate(orig, swapped) -> float:
    """Share of decisions that changed. Call once per operating point (decision_op1 / _op2)."""
    orig, swapped = np.atleast_1d(orig), np.atleast_1d(swapped)
    return float((orig != swapped).mean()) if orig.size else math.nan


def mean_abs_delta_bg(orig_p, swapped_p) -> dict:
    """Mean and 95th percentile of |p_error(x) - p_error(x with another background)|."""
    d = np.abs(np.atleast_1d(orig_p).astype(float) - np.atleast_1d(swapped_p).astype(float))
    if not d.size:
        return {"mean": math.nan, "p95": math.nan}
    return {"mean": float(d.mean()), "p95": float(np.percentile(d, 95))}


def target_to_context_ratio(d_target, d_outside, eps: float = 1e-8):
    """R_TC = |d_target| / (|d_outside| + eps); > 1 means that the phone matters more.

    NaN when BOTH effects are below NEAR_ZERO: nothing moved the score (typically a saturated
    p_error), so the ratio would be noise. Report how many are NaN. The ratio has a heavy right
    tail: report the median or the share > 1, not only the mean. Scalars in, float out."""
    t, o = np.abs(np.asarray(d_target, float)), np.abs(np.asarray(d_outside, float))
    r = np.where((t < NEAR_ZERO) & (o < NEAR_ZERO), np.nan, t / (o + eps))
    return float(r) if r.ndim == 0 else r


# --- bootstrap ----------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _tier2_metrics():
    """tier2_metrics as loaded by stats_ci.py, which reads sys.argv and ASA_DIR on import."""
    path = REPO / "scripts/multidataset/paper1_step1/stats_ci.py"
    argv, asa, sys_path = sys.argv, os.environ.get("ASA_DIR"), list(sys.path)
    try:
        sys.argv = [str(path), "02", str(REPO)]
        os.environ["ASA_DIR"] = str(REPO)
        spec = importlib.util.spec_from_file_location("paper1_stats_ci", path)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
        sys.path[:] = sys_path
        if asa is None:
            os.environ.pop("ASA_DIR", None)
        else:
            os.environ["ASA_DIR"] = asa
    return module.tm


def bootstrap_summary(values, speaker_ids, unit_ids, B: int = 1000, seed: int = 42) -> dict:
    """Mean over phones with a 95% percentile CI -> {"point", "ci95", "n"}.

    The resampling unit is the utterance (`unit_ids`), drawn within each speaker; an utterance's
    weight applies to all of its phones. NaN values are left out (n = number of finite values) but
    their utterances are still drawn, so systems scored on the same phones share the same draws."""
    v = np.asarray(values, float)
    keys = [(str(s), str(u)) for s, u in zip(speaker_ids, unit_ids, strict=True)]
    if len(keys) != len(v):
        raise ValueError("values, speaker_ids and unit_ids must have the same length")
    ok = np.isfinite(v)
    if not ok.any():
        return {"point": math.nan, "ci95": [math.nan, math.nan], "n": 0}
    units = sorted(set(keys))
    index = {k: i for i, k in enumerate(units)}
    u = np.array([index[k] for k in keys])
    tm = _tier2_metrics()
    w = tm.bootstrap_weights([s for s, _ in units], B, seed, "stratified")
    total = np.bincount(u[ok], v[ok], len(units))
    count = np.bincount(u[ok], minlength=len(units))
    with np.errstate(divide="ignore", invalid="ignore"):
        draws = (w @ total) / (w @ count)
    return {**tm.summarise_draws(draws), "n": int(ok.sum())}


def paired_bootstrap_diff(
    values_a, values_b, speaker_ids, unit_ids, B: int = 1000, seed: int = 42
) -> dict:
    """bootstrap_summary of a - b on the same phones; a phone counts only if both are finite."""
    d = np.asarray(values_a, float) - np.asarray(values_b, float)
    return bootstrap_summary(d, speaker_ids, unit_ids, B, seed)

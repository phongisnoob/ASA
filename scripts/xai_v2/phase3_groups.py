"""Phase 3: four groups of audio around a phone, their removal, and the arithmetic on the scores.
Definitions: phase_3_group_definition.md; formulas: phase_3_formula_audit.md. Runs no model.

A coalition is a bit mask of the groups that are KEPT (bit k = GROUPS[k]); 15 keeps everything.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import factorial

import numpy as np

from scripts.xai import perturbations as pt
from scripts.xai.adapters import SR

GROUPS = ("target", "near", "far", "silence")
N = len(GROUPS)
FULL = 2**N - 1
NEAR = 0.1  # s
DISTANCES = (0.0, 0.04, 0.1, 0.2, 0.4, np.inf)  # s from the edge of the target
Intervals = list[tuple[float, float]]


def groups_of(segments, idx: int, silences, seconds: float) -> dict[str, Intervals]:
    """Disjoint and covering. The target wins over a silence label; what no phone covers is
    silence; near speech lies within NEAR of the target."""
    s = segments[idx]
    whole, target = [(0.0, seconds)], [(s.t_start, s.t_end)]
    phones = [(x.t_start, x.t_end) for x in segments]
    speech = pt.subtract_intervals(pt.subtract_intervals(phones, silences), target)
    window = [(max(0.0, s.t_start - NEAR), min(seconds, s.t_end + NEAR))]
    far = pt.subtract_intervals(speech, window)
    return {"target": target, "near": pt.subtract_intervals(speech, far), "far": far,
            "silence": pt.subtract_intervals(whole, target + speech)}  # fmt: skip


def rings(segments, idx: int, silences, seconds: float) -> list[Intervals]:
    """The speech context cut by its distance to the target."""
    s, g = segments[idx], groups_of(segments, idx, silences, seconds)
    speech, out = pt.merge_intervals(g["near"] + g["far"]), []
    for a, b in zip(DISTANCES[:-1], DISTANCES[1:], strict=True):
        ring = [(s.t_start - b, s.t_start - a), (s.t_end + a, s.t_end + b)]
        ring = [(max(0.0, x), min(seconds, y)) for x, y in ring]
        out.append(pt.subtract_intervals(speech, pt.subtract_intervals([(0.0, seconds)], ring)))
    return out


def neighbours(segments, idx: int) -> Intervals:
    """The phones right before and after the target, whatever their length."""
    s = segments[idx]
    some = [segments[i] for i in (idx - 1, idx + 1) if 0 <= i < len(segments)]
    return pt.subtract_intervals([(x.t_start, x.t_end) for x in some], [(s.t_start, s.t_end)])


def stretch_of(where: Intervals, seconds: float, at: float) -> Intervals:
    """`seconds` of audio out of `where`, starting at the fraction `at` of what is possible."""
    skip = at * max(0.0, sum(b - a for a, b in where) - seconds)
    out, left = [], seconds
    for a, b in where:
        start = a + min(skip, b - a)
        skip -= start - a
        end = min(b, start + left)
        if end > start:
            out.append((start, end))
            left -= end - start
    return out


def background(donor: np.ndarray, wav: np.ndarray, silences) -> np.ndarray:
    """Donor background noise at the level of this recording's own silence (sil >= 0.1 s, 20 ms cut
    at both ends); at the donor's level if there is none."""
    noise = pt._loop_noise(donor, len(wav), 5)
    own = [wav[round((a + 0.02) * SR) : round((b - 0.02) * SR)]
           for a, b in silences if b - a >= 0.1]  # fmt: skip
    if not sum(map(len, own)):
        return noise
    level = np.sqrt(np.mean(np.concatenate(own).astype(np.float64) ** 2))
    return noise * np.float32(level / max(np.sqrt(np.mean(noise.astype(np.float64) ** 2)), 1e-12))


def remove(wav: np.ndarray, where: Intervals, noise: np.ndarray) -> np.ndarray:
    """Crossfade to `noise` inside `where`; every other sample is unchanged."""
    return pt._blend(wav, noise, pt._mask_weight(len(wav), where, 5))


def keep(wav: np.ndarray, groups: dict[str, Intervals], kept: int, noise: np.ndarray) -> np.ndarray:
    gone = [iv for k, g in enumerate(GROUPS) if not kept >> k & 1 for iv in groups[g]]
    return remove(wav, gone, noise)


# ---- arithmetic: v[S] for every coalition S, in the last axis ------------------------------------


def bits(*names: str) -> int:
    return sum(1 << GROUPS.index(n) for n in names)


CONTEXT = bits("near", "far")


def loss(v: np.ndarray, gone: int, start: int = FULL) -> np.ndarray:
    """What is lost when the groups `gone` are removed from the coalition `start`."""
    return v[..., start] - v[..., start & ~gone]


def interaction(v: np.ndarray, a: int, b: int) -> np.ndarray:
    """Difference in differences: loss of a with b present minus loss of a with b removed."""
    return loss(v, a) - loss(v, a, FULL & ~b)


def shapley(v: Sequence[float] | np.ndarray) -> np.ndarray:
    """Exact Shapley value of every player, in the last axis."""
    v = np.asarray(v, float)
    n = int(np.log2(v.shape[-1]))
    out = np.zeros((*v.shape[:-1], n))
    for i in range(n):
        for s in (s for s in range(2**n) if not s >> i & 1):
            k = s.bit_count()
            weight = factorial(k) * factorial(n - k - 1) / factorial(n)
            out[..., i] += weight * (v[..., s | 1 << i] - v[..., s])
    return out


def pair_index(v: Sequence[float] | np.ndarray) -> np.ndarray:
    """Exact pairwise Shapley interaction index (Grabisch & Roubens), [.., n, n], 0 diagonal."""
    v = np.asarray(v, float)
    n = int(np.log2(v.shape[-1]))
    out = np.zeros((*v.shape[:-1], n, n))
    for i in range(n):
        for j in range(i):
            both = 1 << i | 1 << j
            for s in (s for s in range(2**n) if not s & both):
                k = s.bit_count()
                weight = factorial(k) * factorial(n - k - 2) / factorial(n - 1)
                d = v[..., s | both] - v[..., s | 1 << i] - v[..., s | 1 << j] + v[..., s]
                out[..., i, j] += weight * d
            out[..., j, i] = out[..., i, j]
    return out


def debiased_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA with the unbiased HSIC estimator; rows are phones."""

    def centred(a: np.ndarray) -> np.ndarray:
        k = (a - a.mean(0)) @ (a - a.mean(0)).T
        n = len(k)
        np.fill_diagonal(k, 0)
        row = k.sum(1) / (n - 2)
        k = k - row[:, None] - row[None] + k.sum() / ((n - 1) * (n - 2))
        np.fill_diagonal(k, 0)
        return k

    a, b = centred(np.asarray(x, float)), centred(np.asarray(y, float))
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))

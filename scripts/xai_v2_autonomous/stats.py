"""Statistics of the protocol. The unit is the speaker. Runs no model."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata
from scipy.stats import t as student

from scripts.xai_v2.phase1_stats import holm

__all__ = ["auc", "crossed_bootstrap", "flip_p", "holm", "phone_auc", "same_place_auc", "summary",
           "within_phone"]  # fmt: skip
EXACT, FLIPS, SEED = 16, 200_000, 20270102
MIN_PAIRS, MIN_UTTERANCES = 100, 10  # of a speaker, for the confirmatory tests


def auc(score: np.ndarray, wrong: np.ndarray) -> float:
    n1, n0 = int(wrong.sum()), int((~wrong).sum())
    if not n1 or not n0:
        return math.nan
    return float((rankdata(score)[wrong].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def within_phone(score: np.ndarray, wrong: np.ndarray, phone: np.ndarray) -> tuple[float, int]:
    """AUC over the pairs (error, correct) of the same phone, and the number of pairs. A score that
    knows only the phone gets 0.5."""
    wins, pairs = 0.0, 0
    for p in np.unique(phone):
        k = phone == p
        n = int(wrong[k].sum()) * int((~wrong[k]).sum())
        if n:
            wins, pairs = wins + n * auc(score[k], wrong[k]), pairs + n
    return (wins / pairs if pairs else math.nan), pairs


def phone_auc(score, wrong, phone, speaker, least: int) -> dict[str, dict]:
    """AUC of every phone from pairs inside a speaker, pooled over speakers. `stable` = at least
    `least` errors and as many correct cases; the other phones are listed, not dropped."""
    out = {}
    for p in np.unique(phone):
        k = phone == p
        value, pairs = within_phone(score[k], wrong[k], speaker[k])  # speakers as the cells
        n1, n0 = int(wrong[k].sum()), int((~wrong[k]).sum())
        out[str(p)] = {"auc": None if math.isnan(value) else value, "pairs": pairs, "errors": n1,
                       "correct": n0, "stable": min(n1, n0) >= least and pairs > 0}  # fmt: skip
    return out


def same_place_auc(score, wrong, place, speaker) -> tuple[float, int]:
    """AUC over pairs at the same place of the same sentence, read by two different speakers. The
    text cannot help here; the level of a speaker can (standardise the score to remove it)."""
    wins, pairs = 0.0, 0
    for p in np.unique(place):
        k = np.flatnonzero(place == p)
        bad, good = k[wrong[k]], k[~wrong[k]]
        other = speaker[bad][:, None] != speaker[good][None]
        d = score[bad][:, None] - score[good][None]
        wins += float(((d > 0) + 0.5 * (d == 0))[other].sum())
        pairs += int(other.sum())
    return (wins / pairs if pairs else math.nan), pairs


def flip_p(values: Sequence[float] | np.ndarray) -> float:
    """Two-sided sign-flip test of mean 0: exact up to 16 speakers, else 200,000 random flips
    (then the smallest p is 1 / 200,001)."""
    v = np.asarray(values, float)
    seen = abs(v.mean()) - 1e-12
    if len(v) <= EXACT:
        signs = np.array(list(itertools.product((1, -1), repeat=len(v))))
        return float(np.mean(np.abs(signs @ v) / len(v) >= seen))
    rng, hits = np.random.default_rng(SEED), 0
    for _ in range(FLIPS // 20_000):
        signs = rng.integers(0, 2, (20_000, len(v))) * 2 - 1
        hits += int((np.abs(signs @ v) / len(v) >= seen).sum())
    return (hits + 1) / (FLIPS + 1)


def summary(by_speaker: Mapping[str, float], test: bool = False) -> dict:
    """Mean over speakers, t interval, standardised effect; speakers without a value are named."""
    ok = {k: float(v) for k, v in sorted(by_speaker.items()) if math.isfinite(v)}
    v = np.array(list(ok.values()))
    out: dict = {"n_speakers": len(v), "without_value": sorted(set(by_speaker) - set(ok))}
    if not len(v):
        return out | {"mean": None} | ({"p": None} if test else {})
    out |= {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
            "above_0": int((v > 0).sum())}  # fmt: skip
    if len(v) > 1:
        sd = float(v.std(ddof=1))
        half = float(student.ppf(0.975, len(v) - 1)) * sd / math.sqrt(len(v))
        out |= {"sd": sd, "ci95": [out["mean"] - half, out["mean"] + half],
                "effect_in_sd": out["mean"] / sd if sd else None}  # fmt: skip
    if test:
        out["p"] = flip_p(v)
    return out


def at_equal_text(rows: Sequence[tuple[str, float, float]], least: int = 1,
                  draws: int = 5000, seed: int = SEED) -> dict:  # fmt: skip
    """rows: (speaker, effect, gap of the text score between the two readings). The mean over
    speakers of effect - slope * gap, one slope inside speakers for all; the interval draws
    speakers again and fits the slope again each time."""
    by: dict[str, list[tuple[float, float]]] = {}
    for s, e, g in rows:
        if math.isfinite(e) and math.isfinite(g):
            by.setdefault(s, []).append((e, g))
    x = {s: np.array(v) for s, v in sorted(by.items()) if len(v) >= least}
    if len(x) < 2:
        return {"n_speakers": len(x), "mean": None}
    mean = np.array([v.mean(0) for v in x.values()])  # effect, gap
    cross = np.array([((v[:, 0] - v[:, 0].mean()) * (v[:, 1] - v[:, 1].mean())).sum()
                      for v in x.values()])  # fmt: skip
    square = np.array([((v[:, 1] - v[:, 1].mean()) ** 2).sum() for v in x.values()])

    def fit(k: np.ndarray) -> tuple[float, float]:
        slope = cross[k].sum() / square[k].sum() if square[k].sum() > 0 else 0.0
        return float((mean[k, 0] - slope * mean[k, 1]).mean()), float(slope)

    rng, every = np.random.default_rng(seed), np.arange(len(x))
    drawn = [fit(rng.integers(0, len(x), len(x)))[0] for _ in range(draws)]
    value, slope = fit(every)
    return {"n_speakers": len(x), "mean": value, "slope": slope,
            "mean_gap": float(mean[:, 1].mean()),
            "ci95": [float(q) for q in np.quantile(drawn, (0.025, 0.975))]}  # fmt: skip


def crossed_bootstrap(value: Callable[[np.ndarray], float], speaker: np.ndarray, text: np.ndarray,
                      draws: int = 300, seed: int = SEED) -> list[float]:  # fmt: skip
    """95% interval of the mean over speakers of value(rows of a speaker) when speakers AND
    sentences are drawn again. A sentence drawn k times gives its rows k times."""
    rng = np.random.default_rng(seed)
    names, texts, out = np.unique(speaker), np.unique(text), []
    rows = {s: np.flatnonzero(speaker == s) for s in names}
    which = np.searchsorted(texts, text)
    for _ in range(draws):
        times = np.bincount(rng.integers(0, len(texts), len(texts)), minlength=len(texts))
        got = []
        for s, k in zip(*np.unique(rng.choice(names, len(names)), return_counts=True), strict=True):
            pick = np.repeat(rows[s], times[which[rows[s]]])
            got += [value(pick) if len(pick) else math.nan] * int(k)
        out.append(np.nanmean(got) if np.isfinite(got).any() else math.nan)
    return [float(q) for q in np.nanquantile(out, (0.025, 0.975))]

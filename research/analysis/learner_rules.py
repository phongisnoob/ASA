"""Speaker-level false-alarm rules and the exact numbers behind them. Standard statistics.

Convention: score s, larger = more likely wrong. A phone raises an alarm when s > t.
FPR (false alarms) of a speaker = alarms on phones labelled correct / phones labelled correct.
Recall = alarms on phones labelled wrong / phones labelled wrong. FNR (misses) = 1 - recall.
An abstained phone raises no alarm and stays in both denominators.
"""

from __future__ import annotations

from math import ceil

import numpy as np
from scipy import stats


def rank_for(n: int, protection: float) -> int | None:
    """Which of the n sorted speaker cuts to use; None when n speakers cannot support the target."""
    k = ceil((n + 1) * protection - 1e-9)
    return k if k <= n else None


def own_cuts(score: np.ndarray, wrong: np.ndarray, budget: float) -> np.ndarray:
    """Per row (speaker): the smallest cut with at most `budget` of the correct phones above it."""
    if np.isnan(score).any():
        raise ValueError("drop phones without a score first: NaN would stay in the denominators")
    ranked = -np.sort(-np.where(wrong, -np.inf, score), axis=1)
    allowed = np.floor(budget * (~wrong).sum(1) + 1e-9).astype(int)
    return ranked[np.arange(len(score)), allowed]


def speaker_cut(own: np.ndarray, protection: float) -> float:
    k = rank_for(len(own), protection)
    return float(np.sort(own)[k - 1]) if k else float("inf")


def pooled_cut(score: np.ndarray, wrong: np.ndarray, budget: float) -> float:
    return float(own_cuts(score[~wrong][None], np.zeros((1, (~wrong).sum()), bool), budget)[0])


def rates(score: np.ndarray, wrong: np.ndarray, cut: float) -> tuple[np.ndarray, np.ndarray]:
    """Per row: FPR and recall."""
    if np.isnan(score).any():
        raise ValueError("drop phones without a score first: NaN would stay in the denominators")
    alarm = score > cut
    good = ~wrong
    errors = np.where(wrong.any(1), wrong.sum(1), np.nan)  # no labelled error: recall undefined
    return (alarm & good).sum(1) / good.sum(1), (alarm & wrong).sum(1) / errors


def speakers_needed(protection: float, confidence: float | None) -> int:
    """Smallest n for `protection` on average (None) or, with `confidence`, for one calibration set.

    With k = n (the largest cut) the protected share follows Beta(n, 1), so P(share >= p) = 1 - p^n.
    """
    if confidence is None:
        return next(n for n in range(1, 10_000) if rank_for(n, protection))
    return next(n for n in range(1, 10_000) if 1 - protection**n >= confidence)


def protected_share_interval(n: int, protection: float, level: float = 0.9) -> tuple[float, float]:
    """Range of the true protected share over calibration sets of n speakers (Beta law)."""
    k = rank_for(n, protection)
    assert k
    low, high = stats.beta.interval(level, k, n + 1 - k)
    return float(low), float(high)


def violations_pvalue(n_cal: int, k: int, n_test: int, over: int) -> float:
    """P(at least `over` of n_test new speakers break the budget) if all are exchangeable.

    Beta-binomial: the test speakers share one calibration set, so a plain binomial is wrong.
    """
    return float(stats.betabinom(n_test, n_cal + 1 - k, k).sf(over - 1))


class Speakers:
    """One score on n speakers, reduced to what the speaker rule needs.

    Every threshold the rule can pick is one of the speakers' own cuts, so `recall[i, j]` (speaker i
    at the cut of speaker j) is enough to recalibrate for any resample without the phone scores.
    Speakers with fewer than `min_errors` wrong phones set thresholds but do not count in recall.
    """

    def __init__(
        self, score: list[np.ndarray], wrong: list[np.ndarray], budget: float, min_errors: int = 1
    ):
        self.own = np.array([own_cuts(s[None], w[None], budget)[0] for s, w in zip(score, wrong,
                             strict=True)])  # fmt: skip
        self.recall = np.array(
            [
                (s[w][:, None] > self.own).mean(0)
                if w.sum() >= min_errors
                else np.full(len(self.own), np.nan)
                for s, w in zip(score, wrong, strict=True)
            ]
        )

    def leave_one_out(self, protection: float, copies: np.ndarray) -> np.ndarray:
        """Mean recall per row of `copies` (how often each speaker is drawn).

        Speaker i is judged at the cut set by the drawn speakers other than i (all copies left out).
        """
        n = len(self.own)
        order = np.argsort(self.own)
        w = copies[:, order]
        total = np.cumsum(w, axis=1)
        k = np.ceil((total[:, [-1]] - w + 1) * protection - 1e-9).astype(int)
        assert (k <= total[:, [-1]] - w).all(), "too few speakers for this protection"
        step = 2 * int(total.max()) + 2  # one flat sorted array for all rows
        flat = (total + step * np.arange(len(w))[:, None]).ravel()
        base = step * np.arange(len(w))[:, None]
        start = n * np.arange(len(w))[:, None]
        pick = np.searchsorted(flat, base + k) - start
        # At or beyond speaker i the running total still counts i, who must be left out.
        pick = np.where(pick < np.arange(n), pick, np.searchsorted(flat, base + k + w) - start)
        recall = self.recall[order][:, order][np.arange(n), pick]
        return np.nansum(recall * w, axis=1) / (w * ~np.isnan(recall)).sum(1)


def split_cost(
    score: np.ndarray,
    wrong: np.ndarray,
    phones: int,
    budget: float,
    protection: float,
    shuffles: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Split the recall cost of the speaker rule into recording noise and learner differences.

    Noise part: the same rule on pseudo-learners made of utterances (blocks of `phones` columns)
    drawn from everybody, so that learners no longer differ. All cuts are judged on the real
    learners. Calibrated and judged on the same speakers: for large n, a point estimate only.
    """

    def recall(cut: float) -> float:
        return float(np.nanmean(rates(score, wrong, cut)[1]))

    n, m = score.shape
    blocks = score.reshape(-1, phones), wrong.reshape(-1, phones)
    noise = []
    for _ in range(shuffles):
        order = rng.permutation(len(blocks[0]))
        s, w = (b[order].reshape(n, m) for b in blocks)
        noise.append(recall(speaker_cut(own_cuts(s, w, budget), protection)))
    pooled = recall(pooled_cut(score, wrong, budget))
    real = recall(speaker_cut(own_cuts(score, wrong, budget), protection))
    middle = float(np.mean(noise))
    return {"total": real - pooled, "noise": middle - pooled, "learners": real - middle}


def recalibrated_bootstrap(
    terms: list[tuple[float, Speakers]], protection: float, draws: int, rng: np.random.Generator
) -> dict[str, float]:
    """Weighted sum of mean recalls, speakers resampled AND the thresholds set again every time.

    All terms share the resampled speakers. Two scores over three seeds: weights +1/3 and -1/3.
    A difference between detectors: the four-way contrast, same weights with opposite signs.
    """
    n = len(terms[0][1].own)
    copies = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    copies = copies[(copies > 0).sum(1) > 5]
    one = np.ones((1, n), int)

    def total(c: np.ndarray) -> np.ndarray:
        return np.sum([w * s.leave_one_out(protection, c) for w, s in terms], axis=0)

    seen, se = float(total(one)[0]), float(total(copies).std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1)) * se
    return {
        "difference": seen,
        "se": se,
        "low": seen - half,
        "high": seen + half,
        "p": float(2 * stats.t.sf(abs(seen) / se, n - 1)) if se else 1.0,
    }


def transfer_power(
    n_cal: int, protection: float, n_test: int, true_share: float, alpha: float = 0.05
) -> float:
    """Power to show, at one-sided `alpha`, that fewer than `protection` of speakers are safe."""
    k = rank_for(n_cal, protection)
    assert k
    reject = next(v for v in range(n_test + 2) if violations_pvalue(n_cal, k, n_test, v) <= alpha)
    return float(stats.binom(n_test, 1 - true_share).sf(reject - 1))


def kappa_phones(kappa: float, prevalence: float, half_width: float, design: float) -> int:
    """Doubly labelled phones for a 95% interval of Cohen's kappa of +- half_width.

    Two raters with the same error prevalence; large-sample variance, times a design effect for
    phones clustered in speakers and utterances.
    """
    chance = prevalence**2 + (1 - prevalence) ** 2
    agree = chance + kappa * (1 - chance)
    variance = agree * (1 - agree) / (1 - chance) ** 2
    return ceil(design * variance * (1.96 / half_width) ** 2)


def sign_flip(difference: np.ndarray, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Two-sided sign-flip p-value for each row of paired speaker differences.

    Kept to show that it fails here: thresholds shared between speakers make it reject too often.
    """
    signs = rng.choice((-1.0, 1.0), size=(draws, difference.shape[1]))
    null = np.abs(difference @ signs.T) / difference.shape[1]
    seen = np.abs(difference.mean(1))[:, None]
    return (1 + (null >= seen - 1e-12).sum(1)) / (draws + 1)

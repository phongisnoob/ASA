"""H6: with the alarms fixed, how much does each learner's FPR move when only the reference changes?

1. Labels only: a score column plays the detector, each other column plays the reference.
2. Real labels, SYNTHETIC detector scores: alarms at 5% pooled FPR. Not evidence about a real one.
Yardstick: how much the same learner's FPR would move between two recordings of this length.

    python research/analysis/reference_effect.py SPEECHOCEAN762_DIR OUT_JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import label_reference_audit as labels
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

BUDGET, SEED, REPEATS = 0.05, 20270101, 20


def per_learner_fpr(alarm: np.ndarray, correct: np.ndarray, who: np.ndarray) -> np.ndarray:
    return np.bincount(who, alarm & correct) / np.bincount(who, correct)


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def over(fpr: np.ndarray) -> np.ndarray:
    return fpr > BUDGET + 1e-12


def compare(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Two sets of per-learner FPR for the same learners."""
    return {
        "rank_corr": rank_corr(a, b),
        "mean_shift_points": 100 * float((b - a).mean()),
        "sd_of_shift_points": 100 * float((b - a).std(ddof=1)),
        "learners_changing_side": float((over(a) != over(b)).mean()),
    }


def recording_noise(alarm: np.ndarray, correct: np.ndarray, who: np.ndarray, block: np.ndarray,
                    rng: np.random.Generator) -> dict[str, float]:  # fmt: skip
    """Same detector and reference, two bootstrap recordings: words drawn anew within a learner."""
    size = int(block.max()) + 1
    owner = np.zeros(size, int)
    owner[block] = who
    hit, all_ = (np.bincount(block, x, size) for x in (alarm & correct, correct))
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    count = np.diff(np.r_[starts, size])

    def again() -> np.ndarray:
        pick = np.repeat(starts, count) + (rng.random(size) * np.repeat(count, count)).astype(int)
        return np.bincount(owner, hit[pick]) / np.bincount(owner, all_[pick])

    return compare(again(), again())


def mean_of(rows: list[dict[str, float]]) -> dict[str, float]:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def columns_as_detectors(score: np.ndarray, who: np.ndarray, block: np.ndarray) -> dict:
    rng = np.random.default_rng(SEED)
    n = score.shape[1]
    share = np.full((n, n), np.nan)
    pairs, noise = [], []
    for a in range(n):
        alarm = score[:, a] < 2
        fpr = {r: per_learner_fpr(alarm, score[:, r] == 2, who) for r in range(n) if r != a}
        for r, f in fpr.items():
            share[a, r] = over(f).mean()
            pairs += [compare(f, g) for q, g in fpr.items() if q > r]
            noise += [
                recording_noise(alarm, score[:, r] == 2, who, block, rng) for _ in range(REPEATS)
            ]
    return {
        "share_over_budget_alarm_by_reference": [
            [None if np.isnan(x) else float(x) for x in row] for row in share
        ],
        "range_when_only_reference_changes": [
            float(np.nanmax(r) - np.nanmin(r)) for r in share
        ],
        "range_when_only_alarms_change": [
            float(np.nanmax(c) - np.nanmin(c)) for c in share.T
        ],
        "two_references": mean_of(pairs),
        "lowest_rank_corr_between_references": min(p["rank_corr"] for p in pairs),
        "two_recordings": mean_of(noise),
    }  # fmt: skip


def synthetic(score: np.ndarray, who: np.ndarray, block: np.ndarray, auc: float, spread: float,
              seed: int) -> dict:  # fmt: skip
    """Score = shift x (share of columns below 2) + learner offset + noise; so disputed phones
    sit between clear ones. One threshold, 5% pooled FPR against the majority."""
    rng = np.random.default_rng(seed)
    low = score < 2
    s = np.sqrt(2) * ndtri(auc) * low.mean(1) / low.mean(1)[low.sum(1) >= 3].mean()
    s = s + rng.normal(size=len(s)) + rng.normal(0, spread, who.max() + 1)[who]
    refs = [low.sum(1) <= 2, *(~low).T]
    cut = np.quantile(s[refs[0]], 1 - BUDGET)
    fixed = [per_learner_fpr(s > cut, r, who) for r in refs]
    reset = [per_learner_fpr(s > np.quantile(s[r], 1 - BUDGET), r, who) for r in refs]
    shares = [float(over(f).mean()) for f in fixed]
    return {
        "range_of_share_over_budget": max(shares) - min(shares),
        **{f"two_references_{k}": v
           for k, v in mean_of([compare(fixed[0], f) for f in fixed[1:]]).items()},
        "threshold_reset_learners_changing_side":
            float(np.mean([(over(reset[0]) != over(f)).mean() for f in reset[1:]])),
        **{f"two_recordings_{k}": v
           for k, v in recording_noise(s > cut, refs[0], who, block, rng).items()},
    }  # fmt: skip


def main(root: Path, out: Path) -> None:
    score, who, block = labels.load(root, words=True)
    order = np.argsort(who, kind="stable")
    score, who = score[order], who[order]
    block = np.unique(who * (int(block.max()) + 1) + block[order], return_inverse=True)[1]
    result = {
        "status": "labels already inspected; the detector scores in part 2 are synthetic",
        "seed": SEED,
        "labels_only": columns_as_detectors(score, who, block),
        "synthetic_detector": {
            f"AUC {auc}, learner spread {sd}": mean_of(
                [synthetic(score, who, block, auc, sd, SEED + i) for i in range(REPEATS)]
            )
            for auc in (0.74, 0.83, 0.9)
            for sd in (0.1, 0.3)
        },
    }
    rounded = json.loads(json.dumps(result), parse_float=lambda x: round(float(x), 4))
    out.write_text(json.dumps(rounded, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

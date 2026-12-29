"""Simulated design numbers for the HANU C - L comparison and the precision of FRR (assumptions).

Speaker effects and seed effects are Gaussian; the sampling error of one speaker's AUC difference
is 0.075 / sqrt(phones), a value fitted to the exploratory scores.

    python research/analysis/design_simulation.py OUT_JSON
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RNG = np.random.default_rng(20261229)
PHONES, SEED_SD = 680, 0.002  # two recordings per speaker; SD of the difference between seeds


def bootstrap_coverage(speakers: int, trials: int = 4000, draws: int = 1000) -> float:
    """How often a nominal 95% percentile bootstrap over speakers contains the true mean."""
    hit = 0
    for _ in range(trials):
        x = RNG.normal(size=speakers)
        means = x[RNG.integers(0, speakers, (draws, speakers))].mean(1)
        low, high = np.percentile(means, (2.5, 97.5))
        hit += low <= 0 <= high
    return hit / trials


def power(effect: float, tau: float, speakers: int, seeds: int, trials: int = 20000) -> float:
    """Two-sided 5% test with speaker and seed variance (Satterthwaite degrees of freedom)."""
    a = RNG.normal(0, np.sqrt(tau**2 + 0.075**2 / PHONES), (trials, speakers))
    b = RNG.normal(0, SEED_SD, (trials, seeds))
    va, vb = a.var(1, ddof=1) / speakers, b.var(1, ddof=1) / seeds
    df = (va + vb) ** 2 / (va**2 / (speakers - 1) + vb**2 / (seeds - 1))
    t = np.abs(effect + a.mean(1) + b.mean(1)) / np.sqrt(va + vb)
    return float((t > stats.t.ppf(0.975, df)).mean())


def main(out: Path) -> None:
    result = {
        "status": "simulation under assumed Gaussian effects",
        "speaker_bootstrap_coverage": {n: round(bootstrap_coverage(n), 3) for n in (4, 6, 11, 20)},
        "power_auc_difference_20_speakers": {
            f"effect {e}, speaker SD {tau}, {k} seeds": round(power(e, tau, 20, k), 2)
            for e in (0.003, 0.005, 0.01) for tau in (0.0035, 0.006) for k in (3, 5, 10)
        },
        "frr_t95_half_width_20_speakers": {  # 510 correct phones per speaker, FRR 5%
            f"speaker SD {sd}": round(float(stats.t.ppf(0.975, 19) * np.sqrt(
                (sd**2 + 0.05 * 0.95 / 510) / 20)), 4) for sd in (0.013, 0.02, 0.05)
        },
    }  # fmt: skip
    text = json.dumps(result, indent=1)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

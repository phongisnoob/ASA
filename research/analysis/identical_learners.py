"""How much recall does the per-learner rule cost when all learners are IDENTICAL? Exact, no data.

Every learner has the same score distribution, so any "cost of protecting learners" is only the
sampling noise of the empirical false-alarm rate. Scores are normal: correct N(0, 1), wrong N(d, 1).
Many calibration speakers: the pooled cut has a false-alarm rate of 5%; the speaker rule has the
rate p at which a learner with m correct phones stays within the budget with probability 0.8.

    python research/analysis/identical_learners.py OUT_JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy import optimize, stats

BUDGET, PROTECTION = 0.05, 0.8


def rate_kept_by(m: int, budget: float = BUDGET, protection: float = PROTECTION) -> float:
    """Largest latent false-alarm rate with P(alarms <= budget * m) >= protection."""
    allowed = int(budget * m + 1e-9)
    return float(
        optimize.brentq(lambda p: stats.binom.cdf(allowed, m, p) - protection, 1e-9, 0.999)
    )


def recall_at(rate: float, d: float) -> float:
    return float(stats.norm.sf(stats.norm.isf(rate) - d))


def separation(auc: float) -> float:
    return float(2**0.5 * stats.norm.ppf(auc))


def main(out: Path) -> None:
    result: dict = {
        "status": "exact calculation under identical learners, not evidence about real learners",
        "budget": BUDGET,
        "protection": PROTECTION,
        "rows": [],
    }
    for auc in (0.74, 0.79, 0.83):
        for m in (100, 160, 344, 1000, 3440):
            p, d = rate_kept_by(m), separation(auc)
            result["rows"].append(
                {
                    "auc": auc,
                    "correct_phones": m,
                    "latent_rate_allowed": round(p, 4),
                    "share_over_budget_at_pooled_cut": round(
                        float(stats.binom.sf(int(BUDGET * m + 1e-9), m, BUDGET)), 3
                    ),
                    "recall_pooled": round(recall_at(BUDGET, d), 4),
                    "recall_speaker_rule": round(recall_at(p, d), 4),
                    "cost_points": round(100 * (recall_at(p, d) - recall_at(BUDGET, d)), 2),
                }
            )
    out.write_text(json.dumps(result, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

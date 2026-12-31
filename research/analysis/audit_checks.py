"""Exact checks for the phase 2.5 audit. No data, no simulation.

python research/analysis/audit_checks.py OUT_JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import learner_rules as rules
from scipy import stats


def rank_for_confidence(n: int, protection: float, confidence: float) -> int | None:
    """Smallest rank whose cut protects >= `protection` of the population with that confidence.

    The share protected by the k-th smallest of n own cuts is Beta(k, n + 1 - k) (continuous cuts).
    """
    ranks = (k for k in range(1, n + 1) if stats.beta.sf(protection, k, n + 1 - k) >= confidence)
    return next(ranks, None)


def lower_bound(within: int, n: int, level: float = 0.95) -> float:
    """One-sided exact (Clopper-Pearson) lower bound for the share a FIXED threshold protects."""
    return float(stats.beta.ppf(1 - level, within, n - within + 1)) if within else 0.0


def power_to_show(n: int, true_share: float, claim: float) -> float:
    """P(the lower bound reaches `claim`) with n target speakers."""
    need = next((x for x in range(n + 1) if lower_bound(x, n) >= claim), n + 1)
    return float(stats.binom.sf(need - 1, n, true_share))


def targets_needed(true_share: float, claim: float, power: float = 0.8) -> int | None:
    """Smallest n from which the power stays at or above `power` for the next 20 sizes."""
    if true_share <= claim:
        return None
    good = 0
    for n in range(5, 2000):
        good = good + 1 if power_to_show(n, true_share, claim) >= power else 0
        if good == 20:
            return n - 19
    return None


def decision(effect: float, se: float, margin: float = 3.0) -> dict[str, float]:
    """One detector, normal estimate, 95% interval, first Holm step (two detectors)."""
    z, holm, d = 1.97, 2.255, stats.norm(effect, se)
    inside = margin - z * se
    return {
        "detected_at_first_holm_step": float(d.sf(holm * se) + d.cdf(-holm * se)),
        "interval_beyond_margin": float(d.sf(margin + z * se) + d.cdf(-margin - z * se)),
        "equivalent": float(d.cdf(inside) - d.cdf(-inside)) if inside > 0 else 0.0,
    }


def main(out: Path) -> None:
    result = {
        "status": "exact calculations, not evidence about real learners",
        "share_really_protected_at_least_80pct": {
            n: float(stats.beta.sf(0.8, k, n + 1 - k))
            for n in (20, 125, 250)
            if (k := rules.rank_for(n, 0.8))
        },
        "rank_for_95pct_confidence": {n: rank_for_confidence(n, 0.8, 0.95) for n in (125, 250)},
        "transfer_not_rejected": {
            f"{n} targets, true share {q}": {
                a: 1 - rules.transfer_power(125, 0.8, n, q, a) for a in (0.05, 0.0125)
            }
            for n in (10, 20, 43)
            for q in (0.6, 0.7)
        },
        "targets_to_show_share": {
            f"at least {c}, true {q}": targets_needed(q, c)
            for c in (0.7, 0.8)
            for q in (0.8, 0.85, 0.9)
        },
        "decision_probabilities": {
            f"effect {e}, SE {s}": decision(e, s)
            for s in (0.5, 1.0, 1.3, 1.6)
            for e in (0.0, 1.0, 3.0)
        },
    }
    rounded = json.loads(json.dumps(result), parse_float=lambda x: round(float(x), 4))
    out.write_text(json.dumps(rounded, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

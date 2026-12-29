"""Planning numbers from the exploratory scores (sets already inspected). Not a confirmatory test.

1. centred   recall of centred minus raw scores under the speaker rule, with the standard error that
             recalibrates in every resample. Gives the number of speakers the study would need.
2. length    does GMU break the budget more often only because its speakers have 4 utterances?
             The calibration speakers are cut down to 4 random utterances before setting the rule.

    python research/analysis/pilot_variance.py RAW_DIR OUT_JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import learner_rules as rules
import numpy as np
import per_learner_feasibility as pilot
import speaker_level_and_text_baseline as base

PROTECTION, SEED = 0.8, 20261229
WITHIN = {"l2arctic": pilot.GROUPS["l2arctic_all"], "epadb": pilot.GROUPS["epadb_all"]}


def reduced(people: dict) -> rules.Speakers:
    z = [p[0] for p in people.values()]
    return rules.Speakers(z, [p[1] for p in people.values()], pilot.BUDGET)


def four_utterances(person: tuple, rng: np.random.Generator) -> tuple:
    z, w, utt = person
    names = np.unique(utt.astype(str))
    keep = np.isin(utt.astype(str), rng.choice(names, min(4, len(names)), replace=False))
    return z[keep], w[keep], utt[keep]


def main(raw: Path, out: Path) -> None:
    base.SETS = (*pilot.CAL, *pilot.TARGETS)  # type: ignore[assignment]
    data, rng = base.load(raw), np.random.default_rng(SEED)
    result: dict = {
        "status": "exploratory, inspected sets",
        "seed": SEED,
        "centred": {},
        "length": {},
    }
    for c in base.CONFIGS:
        for name, sets in WITHIN.items():
            got = []
            for seed in base.SEEDS:
                two = [reduced(pilot.merged(data, sets, c, seed, x)) for x in (True, False)]
                got.append(rules.recalibrated_bootstrap(two[0], two[1], PROTECTION, 1000, rng))
            n = len(two[0].own)
            se = float(np.mean([g["se"] for g in got]))
            result["centred"][f"{c} {name}"] = {
                "speakers": n,
                "recall_difference_by_seed": [g["difference"] for g in got],
                "mean_se": se,
                # (1.96 + 0.84)^2 * SE^2 * n / 0.03^2: 80% power for 3 points, two-sided 5%
                "speakers_for_3_points": int(np.ceil(7.85 * se**2 * n / 0.03**2)),
            }
        table: dict = {"full": [], "four": []}
        for seed in base.SEEDS:
            cal = [p for n in pilot.CAL for p in pilot.speakers(data, n, c, seed, False).values()]
            gmu = list(pilot.speakers(data, "gmu", c, seed, False).values())

            def over(people: list, gmu: list = gmu) -> int:
                cut = pilot.threshold(people, PROTECTION)
                return sum(pilot.rates(p, cut)[0] > pilot.BUDGET for p in gmu)

            table["full"].append(over(cal))
            table["four"].append(
                float(np.mean([over([four_utterances(p, rng) for p in cal]) for _ in range(100)]))
            )
        result["length"][c] = {"gmu_speakers_over_budget_by_seed": table, "gmu_speakers": 11}
    text = json.dumps(result, default=float)
    rounded = json.loads(text, parse_float=lambda x: round(float(x), 4))
    out.write_text(json.dumps(rounded, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

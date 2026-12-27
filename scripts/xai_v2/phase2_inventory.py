"""Count labels and donor phones for the Phase 2 plan. Counts only: no audio and no model score.

python -m scripts.xai_v2.phase2_inventory --data-root D:/Project/ASA-platform
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from scripts.xai_v2 import phase1_run as run
from scripts.xai_v2 import phase1_sample as ps
from scripts.xai_v2.phase0_baseline import OUT, write_json

DONORS, STRETCH, MIN_SECONDS = 3, 1.5, 0.04
FRICATIVES, STOPS = set("S Z SH ZH F V TH DH".split()), set("P B T D K G".split())


def inventory(tokens: list[tuple], seen: set, vowels: set) -> dict:
    """tokens: (speaker, utterance, canonical phone, label, realised phone, seconds)."""

    def group(p: str) -> str:
        names = ((vowels, "vowel"), (FRICATIVES, "fricative"), (STOPS, "stop"))
        return next((n for s, n in names if p in s), "other")

    correct: dict[tuple, list] = defaultdict(list)
    confusions: dict[str, Counter] = defaultdict(Counter)
    for t in tokens:
        if t[3] == "correct":
            correct[t[0], t[2]].append(t)
        elif t[3] == "substitution":
            confusions[t[2]][t[4]] += 1
    known = {t[2] for t in tokens}

    def enough(t: tuple, phone: str) -> bool:
        """Correct tokens of `phone`, same speaker, other utterance, similar duration."""
        near = [d for d in correct[t[0], phone]
                if d[1] != t[1] and 1 / STRETCH <= d[5] / t[5] <= STRETCH]  # fmt: skip
        return len(near) >= DONORS

    usable: dict[str, list] = {"a_correct_to_error": [], "b_error_to_correct": []}
    for t in tokens:
        if t[1] in seen or t[5] < MIN_SECONDS:
            continue
        if t[3] == "correct":
            other = [q for q, _ in confusions[t[2]].most_common() if q in known and q != t[2]]
            if other and enough(t, t[2]) and enough(t, other[0]):
                usable["a_correct_to_error"].append(t)
        elif t[3] == "substitution" and t[4] in known and t[4] != t[2]:
            if enough(t, t[2]) and enough(t, t[4]):
                usable["b_error_to_correct"].append(t)
    wrong = [t for t in tokens if t[3] == "substitution"]
    canonical = [t for t in wrong if enough(t, t[2])]
    arms = {}
    for arm, ts in usable.items():
        per = Counter(speaker for speaker, _ in {t[:2] for t in ts})
        n = per.values()
        arms[arm] = {"tokens_by_group": dict(Counter(group(t[2]) for t in ts)),
                     "utterances_per_speaker_min_max": [min(n, default=0), max(n, default=0)],
                     "speakers": len(per)}  # fmt: skip
    return {
        "speakers": len({t[0] for t in tokens}), "labels": dict(Counter(t[3] for t in tokens)),
        "substitutions_by_group": dict(Counter(group(t[2]) for t in wrong)),
        "with_canonical_donors": len(canonical),
        "with_canonical_donors_by_group": dict(Counter(group(t[2]) for t in canonical)),
        "with_realised_donors": sum(enough(t, t[4].split("_")[0].rstrip("012*")) for t in wrong),
        "utterances_not_seen_before": len({t[1] for t in tokens} - seen),
        "arms": arms,
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    s = run.Session(ap.parse_args().data_root, "cpu")
    reference, corpora = ps.reference_rows(), {}
    for c in s.rd.CORPORA:
        with s.rd.PUBLISHED[c, "linear_l18"].open(encoding="utf-8") as f:
            real = {(r["sample_id"], int(r["phone_index"])): r["realized_phone"]
                    for r in csv.DictReader(f)}  # fmt: skip
        tokens = []
        for u in s.ctx["utts"][c]:
            for i, ph in u.phones.items():
                g = u.segments[i]
                tokens.append((u.speaker, u.sid, g.phone, ph["label"], real[u.sid, g.phone_index],
                               g.t_end - g.t_start))  # fmt: skip
        seen = set(ps.seen_utterances(s.ctx, c, reference))
        corpora[c] = inventory(tokens, seen, set(s.rd.VOWELS))
        phase1 = {row[1] for row in s.sample[c]}
        corpora[c]["of_those_in_the_phase_1_sample"] = len(phase1 - seen)
    rules = {"donors": DONORS, "max_stretch": STRETCH, "min_seconds": MIN_SECONDS}
    write_json(OUT / "phase_2/inventory.json", {"rules": rules, "corpora": corpora})


if __name__ == "__main__":
    main()

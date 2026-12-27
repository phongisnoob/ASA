"""Phase 3, looked at AFTER the results, prompted by the independent review. Not confirmatory.

python -m scripts.xai_v2.phase3_exploratory
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from scripts.xai_v2 import phase1_stats as st
from scripts.xai_v2 import phase3_groups as gr
from scripts.xai_v2 import phase3_run as p3
from scripts.xai_v2.phase0_baseline import write_json


def phone_part(rows: list[dict], kind: str) -> list[float]:
    """For every phone with ALL audio removed: the mean score of the same phone in the other
    speakers (of all their phones, if they lack it)."""
    empty = [float(p3.donor_mean(r, kind)[0]) for r in rows]
    out = []
    for r in rows:
        others = [(q["phone"], v) for q, v in zip(rows, empty, strict=True)
                  if q["speaker"] != r["speaker"]]  # fmt: skip
        same = [v for phone, v in others if phone == r["phone"]]
        out.append(float(np.mean(same or [v for _, v in others])))
    return out


def main() -> None:
    path = p3.WORK / "scores.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    out: dict = defaultdict(dict)
    for c in p3.CORPORA:
        mine = [r for r in rows if r["corpus"] == c]
        pairs = p3.pairs_of(mine)
        who = [a["speaker"] for a, _ in pairs]
        first = {}
        for kind in p3.KINDS:
            r: dict = {}
            for at, name in enumerate(("mispronounced", "correct")):
                w = np.stack([p3.donor_mean(p[at], kind) for p in pairs])
                r[f"interaction_{name}"] = st.summary(
                    zip(who, gr.interaction(w, p3.T, p3.C), strict=True))  # fmt: skip
            guess = phone_part(mine, kind)
            left = [p3.separation(p, kind)[0] for p in pairs]
            r["separation_without_audio"] = st.summary(zip(who, left, strict=True))
            r["of_it_predicted_by_the_phone"] = st.summary(
                (s, guess[2 * i] - guess[2 * i + 1]) for i, s in enumerate(who))  # fmt: skip
            for g in ("near", "far"):
                size = [np.mean([abs(gr.loss(p3.donor_mean(x, kind), gr.bits(g))) for x in p])
                        for p in pairs]  # fmt: skip
                r[f"abs_change_without_{g}"] = st.summary(zip(who, map(float, size), strict=True))
            out[c][kind] = r
            first[kind] = [p3.h1(p3.separation(p, kind)) for p in pairs]
        a, b = (np.array(first[k]) for k in p3.KINDS)
        out[c]["H1_directmd_minus_linear_l18"] = st.summary(zip(who, a - b, strict=True), True)
    write_json(p3.RESULTS / "exploratory.json", dict(out))
    for c, d in out.items():
        for k, r in d.items():
            for n, v in (r if "mean" not in r else {"": r}).items():
                print(c, k, n, round(v["mean"], 2), np.round(v["t_ci95"], 2), v.get("p", ""))


if __name__ == "__main__":
    main()

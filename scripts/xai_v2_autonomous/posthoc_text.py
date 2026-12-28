"""Post hoc, after the reserved speakers were opened (asked by Agent H): does the audio still add
to the text when the text table is learned from all other speakers and not from the 10 of dev?

python -m scripts.xai_v2_autonomous.posthoc_text --runs DEV TEST FRESH --data-root ...

For every eligible fresh speaker the table is counted on the 49 others. The weights of text and
detector are fitted on the test speakers, each with a table without them and without the speaker
that is scored.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.xai_v2_autonomous import data as dt
from scripts.xai_v2_autonomous import evidence as ev
from scripts.xai_v2_autonomous import provenance as pv
from scripts.xai_v2_autonomous import stats as st
from scripts.xai_v2_autonomous.results_population import eligible

PARTS = ("dev", "test", "fresh")


def speaker_values(every: ev.Table, s: str, test: list[str]) -> dict[str, float]:
    """Within-phone AUC of the text and of text + detector for the speaker s."""
    rest, mine = ev.take(every, every["speaker"] != s), ev.take(every, every["speaker"] == s)
    fit = ev.take(rest, np.isin(rest["speaker"], test))
    seen = np.empty((len(fit["wrong"]), 2))
    for r in test:
        k = fit["speaker"] == r
        seen[k] = ev.text_scores(ev.take(rest, rest["speaker"] != r), ev.take(fit, k))
    text = ev.text_scores(rest, mine)
    out: dict = {}
    for kind in dt.KINDS:
        alone, both = ev.added(fit, seen, fit[f"{kind}/clean"], text, mine[f"{kind}/clean"])
        ok = np.isfinite(both)
        a, b = (st.within_phone(v[ok], mine["wrong"][ok], mine["phone"][ok])[0]
                for v in (alone, both))  # fmt: skip
        out |= {f"text/{kind}": a, f"gain/{kind}": b - a}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs=3, metavar=("DEV", "TEST", "FRESH"), required=True)
    p.add_argument("--data-root", type=Path, required=True)
    o = p.parse_args()
    code = pv.analysis_code(Path(__file__), "fresh")
    d = dt.Data(o.data_root, PARTS)
    parts = [ev.table(d, pv.open_run(r), n)[0] for r, n in zip(o.runs, PARTS, strict=True)]
    every, test = ev.join(*parts), [str(s) for s in np.unique(parts[1]["speaker"])]
    got = {s: speaker_values(every, s, test) for s in eligible(parts[2])}
    names = next(iter(got.values()))
    pv.write_once(pv.RESULTS / "fresh/posthoc_text.json", {
        "status": "post hoc", "runs": o.runs, "analysis_code": code,
        "speakers_behind_the_table": len(np.unique(every["speaker"])) - 1,
        "values": {n: st.summary({s: v[n] for s, v in got.items()}) for n in names}})  # fmt: skip


if __name__ == "__main__":
    main()

"""Why did the judges fail on spliced audio? Descriptive, after the second gate failed.

1. Where does the judge's evidence for a phone lie, relative to the M2 interval of that phone?
2. How much around the phone must be replaced by noise before the judge stops hearing it?

python -m scripts.xai_v2.phase2_context --data-root D:/Project/ASA-platform
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.xai_v2 import phase2_audio as au
from scripts.xai_v2 import phase2_splice as sp
from scripts.xai_v2.phase0_baseline import REPO, write_json
from scripts.xai_v2.phase2_judges import NAMES, SAYS, Wav2Vec2Judge, sequence_scores
from scripts.xai_v2.phase2_tokens import GROUPS, group, read

MARGINS = (0.0, 0.03, 0.06, 0.1)  # s on either side of the M2 interval
FRAME, FIRST = 0.02, 0.0125  # s: hop of the judge and centre of its first frame


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--data-root", type=Path, required=True)
    natural = sp.Natural(read(a.parse_args().data_root))
    judge = Wav2Vec2Judge(REPO / ".tmp/xai_v2/judges", "cuda")
    offsets: dict = defaultdict(list)
    kept: dict = defaultdict(lambda: defaultdict(list))
    chosen: dict[str, set] = {}
    specs = sp.read_plan("controls")
    for s in specs:
        chosen.setdefault(s["token"].corpus, set()).add((s["p"], s["q"]))
    rules = {c: natural.rule("wav2vec2", c, sorted(v)) for c, v in chosen.items()}
    for n, s in enumerate(specs):
        t, g = s["token"], group(s["p"])
        wav = sp.wave(t.wav)
        emission = judge(wav).exp().numpy()
        time = FIRST + FRAME * np.arange(len(emission))
        symbols = [1 + NAMES.index(x) for says in SAYS[s["p"]] for x in says.split()]
        near = (time > t.start - 0.15) & (time < t.end + 0.15)
        strongest = time[near][emission[near][:, symbols].sum(1).argmax()]
        offsets[g].append((strongest - (t.start + t.end) / 2, t.start <= strongest <= t.end))
        for m in MARGINS:
            span = (max(0.0, t.start - m), min(len(wav) / au.SR, t.end + m))
            size = np.subtract(*au.samples(*span, len(wav))[::-1])
            noise = np.random.default_rng([sp.SEED, 15, n]).normal(0, 1, size)
            x = sequence_scores(judge(au.replace_phone(wav, span, noise)), list(t.said_all), t.at)
            rule = rules[t.corpus]
            kept[g][str(m)].append(rule.hears(x, s["p"], s["q"]) == s["p"])
            kept[g][f"{m}_accepted"].append(rule.accepts(x, s["p"], s["p"], s["q"]))
    out: dict = {}
    for g in GROUPS:
        d, inside = map(np.array, zip(*offsets[g], strict=True))
        out[g] = {"n": len(d), "offset_s_quartiles": np.quantile(d, (0.25, 0.5, 0.75)).tolist(),
                  "peak_inside_m2_interval": float(inside.mean()),
                  "still_hears_p_after_noise": {k: float(np.mean(v)) for k, v in kept[g].items()},
                  }  # fmt: skip
        print(g, out[g])
    write_json(sp.RESULTS / "splice_context.json", out)


if __name__ == "__main__":
    main()

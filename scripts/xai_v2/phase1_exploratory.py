"""Follow-up of the two independent audits. Exploratory: chosen AFTER the Phase 1 results were seen,
no p-values, and it changes none of the seven tests.

python -m scripts.xai_v2.phase1_exploratory --data-root D:/Project/ASA-platform
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.xai import metrics as mt
from scripts.xai.adapters import frames_of_interval
from scripts.xai_v2 import phase1_run as run
from scripts.xai_v2 import phase1_stats as st

PADS = (0, 40, 100, 200)


def top_kept(m: st.Maps, target: str, kind: str, edit: str) -> float:
    """Share of the 10% strongest frames that are still among the 10% strongest after the edit."""
    a, b = (m.attr(target, kind, "trained", n) for n in ("zero", edit))
    if a is None or b is None:
        return st.NAN
    top = st.top_frames(np.abs(a))
    return len(top & st.top_frames(np.abs(b))) / len(top)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    s = run.Session(ap.parse_args().data_root, "cuda")  # reads the cache only, no GPU work
    m = st.Maps(s.open_cache("maps").data)
    targets: dict = {t.key: t for t in s.targets}

    def mass(pad: int):
        def f(attr: np.ndarray, key: str) -> float:
            t = targets[key]
            g = t.utt.segments[t.idx]
            frames = frames_of_interval(len(attr), g.t_start, g.t_end)
            share = mt.in_span_mass(attr, mt.expand_frames(frames, len(attr), pad))
            return share if share > 0 else st.NAN

        return f

    out: dict = {"note": "exploratory, chosen after the results were seen", "corpora": {}}
    for corpus, sample in s.sample.items():
        us = [(p, f"{corpus}/{sid}/{e}", f"{corpus}/{sid}/{c}") for p, sid, e, c in sample]
        out["corpora"][corpus] = {}
        for k in run.KINDS:

            def other(e: str, c: str, k: str = k) -> float:
                """Two phones AND two baselines, both ways round."""
                names = (("zero", "pink"), ("pink", "zero"))
                return st.mean(m.rho((e, k, "trained", a), (c, k, "trained", b)) for a, b in names)

            def own(e: str, c: str, name: str, k: str = k) -> float:
                return st.mean(m.rho((t, k, "trained", "zero"), (t, k, "trained", name))
                               for t in (e, c))  # fmt: skip

            out["corpora"][corpus][k] = {
                "h3_by_padding_ms": {pad: st.summary(
                    [(p, st.h3(m, e, c, k, mass(pad))) for p, e, c in us]) for pad in PADS},
                "reference_other_phone_and_other_baseline": st.summary(
                    [(p, other(e, c)) for p, e, c in us]),
                "h1_against_that_reference": st.summary(
                    [(p, own(e, c, "pink") - other(e, c)) for p, e, c in us]),
                "h2_by_edit": {x: st.summary(
                    [(p, own(e, c, x) - st.reference(m, e, c, k)) for p, e, c in us])
                    for x in st.EDITS},
                "top10_frames_kept": {x: st.summary(
                    [(p, st.mean(top_kept(m, t, k, x) for t in (e, c))) for p, e, c in us])
                    for x in st.EDITS},
            }  # fmt: skip
    st.write_json(run.RESULTS / "exploratory.json", out)
    for corpus, kinds in out["corpora"].items():
        for k, r in kinds.items():
            for name, v in r.items():
                flat = {"": v} if "n_speakers" in v else v
                print(corpus, k, name, {a: [round(x, 3) for x in (b["mean"], *b["t_ci95"])]
                                        for a, b in flat.items()})  # fmt: skip


if __name__ == "__main__":
    main()

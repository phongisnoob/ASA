"""All labelled phones of a part of EpaDB: clean, four mild noises, and regions removed.

python -m scripts.xai_v2_autonomous.population --part test --data-root D:/Project/ASA-platform \
    --v2-work D:/Project/ASA-xai-faithfulness-v2/.tmp/xai_v2 --new-run

Removal: the region is replaced by background noise of other speakers at the level of this
recording's own silence, with the normalisation of the original wave (Phase 3 of V2).
  no_target   the target phone is gone      no_context  all other speech is gone
  silence     all speech is gone            nothing     the whole recording is gone
The pooled layer-18 features of the target phone are stored next to the records.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from scripts.xai.adapters import SR
from scripts.xai_v2 import phase3_groups as gr
from scripts.xai_v2 import phase4_conditions as pc
from scripts.xai_v2.additive_noise import add_noise, seed_of
from scripts.xai_v2_autonomous import data as dt
from scripts.xai_v2_autonomous import provenance as pv

SEED = 20270101
BENIGN = ("pink/full/20", "babble/full/20", "room/full/20", "room/silence_only/20")
REMOVED = ("no_target", "no_context", "silence", "nothing")
CONDITIONS = ("clean", *BENIGN, *REMOVED)
SPEECH = gr.bits("target", "near", "far")
RECHECK = 40  # every so many utterances are scored a second time


def edits(wav: np.ndarray, u, only: list[int], fill: np.ndarray) -> np.ndarray:
    """[2 n + 2, samples]: no_target and no_context of every phone, then silence and nothing."""
    out = []
    for i in only:
        g = gr.groups_of(u.segments, i, u.silences, len(wav) / SR)
        out += [gr.keep(wav, g, gr.FULL & ~gone, fill) for gone in (gr.bits("target"), gr.CONTEXT)]
    g = gr.groups_of(u.segments, only[0], u.silences, len(wav) / SR)
    out += [gr.keep(wav, g, gr.FULL & ~SPEECH, fill), np.asarray(fill, np.float32)]
    return np.stack(out)


def utterance(e, d: dt.Data, u, pool: np.ndarray) -> tuple[dict, np.ndarray]:
    """(record, pooled features [condition, phone, 2H])."""
    wav, only = u.wave(), sorted(u.phones)
    scored = [u.segments[i] for i in only]
    text = d.about[u.sid].text
    noise = {k: pc.noise_of(k, u, text, len(wav), d.talk, pool, SEED) for k in pc.NOISES}
    mild = []
    for name in BENIGN:
        k, scope, snr = name.split("/")
        mild.append(add_noise(wav, noise[k], u.segments, float(snr), scope))
    free = np.stack([wav, *mild])
    h = e.hidden(free)
    logit = e.logits(h, scored)
    op = e.decisions(h, logit, u.segments, only)
    features = [e.pooled(h, scored).cpu().numpy()]
    stats = (float(wav.mean()), float(wav.std()))
    fill = gr.background(np.roll(pool, -(seed_of(SEED, u.sid, "fill") % len(pool))), wav,
                         u.silences)  # fmt: skip
    gone = e.hidden(edits(wav, u, only, fill), stats)
    n = len(only)
    all_logit, all_pooled = e.logits(gone, scored), e.pooled(gone, scored).cpu().numpy()
    at = [(2 * np.arange(n), np.arange(n)), (2 * np.arange(n) + 1, np.arange(n)),
          (np.full(n, 2 * n), np.arange(n)), (np.full(n, 2 * n + 1), np.arange(n))]  # fmt: skip
    features += [all_pooled[a, b][None] for a, b in at]
    from scripts.xai_v2_autonomous.engine import rounded

    row: dict = {"speaker": u.speaker, "only": only, "logit": {}, "OP1": {}, "OP2": {}}
    for kind in dt.KINDS:
        values = [*logit[kind], *(all_logit[kind][a, b] for a, b in at)]
        row["logit"][kind] = {c: rounded(v) for c, v in zip(CONDITIONS, values, strict=True)}
        for o in ("OP1", "OP2"):
            row[o][kind] = {c: v.astype(int).tolist()
                            for c, v in zip(CONDITIONS, op[kind][o], strict=False)}  # fmt: skip
    return row, np.concatenate(features).astype(np.float16)


def difference(a: dict, b: dict) -> float:
    """Largest difference between the logits of two records of the same utterance."""
    x, y = ([v for k in dt.KINDS for c in CONDITIONS for v in r["logit"][k][c]] for r in (a, b))
    if [v is None for v in x] != [v is None for v in y]:
        return float("inf")
    return max(abs(v - w) for v, w in zip(x, y, strict=True) if v is not None)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--part", choices=tuple(dt.ROLES), required=True)
    a.add_argument("--data-root", type=Path, required=True)
    a.add_argument("--v2-work", type=Path, required=True)
    a.add_argument("--device", default="cuda")
    pv.add_arguments(a)
    o = a.parse_args()
    d = dt.Data(o.data_root, (o.part,))
    utts, donors = d.utts[o.part], d.donors(o.part)
    keys = [u.sid for u in utts]
    content = dt.manifest(
        d, entry=[Path(__file__)], config={"conditions": list(CONDITIONS), "part": o.part},
        seeds=[SEED], device=o.device, donors={k: v["wav"] for k, v in donors.items()},
        samples=keys, v2_work=o.v2_work)  # fmt: skip
    run = pv.start(pv.Run(f"population-{o.part}", content), o, len(keys))
    if run is None:
        return
    from scripts.xai_v2_autonomous.engine import Engine

    e, start, worst = Engine(d, o.device), time.time(), 0.0
    (run.folder / "features").mkdir(exist_ok=True)
    for n, u in enumerate(utts, start=1):
        if u.sid in run.data:
            continue
        row, features = utterance(e, d, u, donors[u.speaker]["wav"])
        if n % RECHECK == 0:
            worst = max(worst, difference(row, utterance(e, d, u, donors[u.speaker]["wav"])[0]))
        np.save(run.folder / f"features/{u.sid}.npy", features)
        run.add(u.sid, row)
        if n % 25 == 0:
            print(o.part, n, "of", len(utts), f"{time.time() - start:.0f} s", flush=True)
    run.seal(keys, {}, e.close() | {"seconds": round(time.time() - start),
                                    "largest_difference_when_scored_twice": worst})  # fmt: skip
    print("finished", run.id)


if __name__ == "__main__":
    main()

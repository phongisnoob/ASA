"""Phase 3: what each region of the recording adds to telling an error from a correct phone.

python -m scripts.xai_v2_autonomous.coalitions --part test --data-root ... --v2-work ... --new-run

Pairs of the same phone and speaker (pairs.py). Per phone: all 16 coalitions of target, near speech
(100 ms), far speech and silence, removed with four fills; the context removed inside or outside of
40/100/200/400 ms; and 10 or 0 dB pink noise in one region only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.xai.adapters import SR
from scripts.xai_v2 import phase3_groups as gr
from scripts.xai_v2.additive_noise import seed_of
from scripts.xai_v2_autonomous import audio as au
from scripts.xai_v2_autonomous import data as dt
from scripts.xai_v2_autonomous import pairs as pr
from scripts.xai_v2_autonomous import runner

SEED = 20270103
PER_SPEAKER = 10
FILLS = {"room_a": "room", "room_b": "room", "pink": "pink", "zero": "zero"}
EDGES = (0.04, 0.1, 0.2, 0.4)  # s from the target
LOCAL = (10, 0)  # dB
CONFIG = {"per_speaker": PER_SPEAKER, "fills": list(FILLS), "edges": list(EDGES),
          "local_snr": list(LOCAL), "near": gr.NEAR}  # fmt: skip


def plan(d: dt.Data, utts: list) -> dict:
    out: dict = {}
    for n, (w, r) in enumerate(pr.matched_pairs(utts, PER_SPEAKER, SEED)):
        out |= {f"{n:04d}/{'wrong' if t.wrong else 'right'}": (n, t) for t in (w, r)}
    return out


def split_at(edge: float, segments, idx: int, silences, seconds: float) -> tuple[list, list]:
    """The speech context closer to the target than `edge`, and the rest of it."""
    rings = gr.rings(segments, idx, silences, seconds)
    k = gr.DISTANCES.index(edge)
    return sum(rings[:k], []), sum(rings[k:], [])


def work(e, d: dt.Data, task, pools: dict, extra) -> dict:
    from scripts.xai_v2_autonomous.engine import rounded

    n, t = task
    u = next(x for v in d.utts.values() for x in v if x.sid == t.sid)
    wav, seconds, scored = u.wave(), 0.0, [u.segments[t.at]]
    seconds = len(wav) / SR
    g = gr.groups_of(u.segments, t.at, u.silences, seconds)
    fills = {k: au.fill(kind, wav, u.silences, pools[u.speaker], seed_of(SEED, u.sid, k))
             for k, kind in FILLS.items()}  # fmt: skip
    names, waves = ["full"], [wav]
    for k, f in fills.items():
        names += [f"{k}/{s}" for s in range(gr.FULL)]
        waves += [gr.keep(wav, g, s, f) for s in range(gr.FULL)]
    for edge in EDGES:
        inner, outer = split_at(edge, u.segments, t.at, u.silences, seconds)
        names += [f"inside/{edge}", f"outside/{edge}"]
        waves += [gr.remove(wav, x, fills["room_a"]) for x in (inner, outer)]
    stats = (float(wav.mean()), float(wav.std()))
    v = e.logits(e.hidden(np.stack(waves), stats), scored)
    local, noisy = {}, []
    noise = au.noise_of("pink", u, "", len(wav), [], pools[u.speaker], SEED)
    for snr in LOCAL:
        for name in gr.GROUPS:
            new = au.add_noise(wav, noise, u.segments, snr, g[name])
            noisy.append(new)
            local[f"{name}/{snr}"] = min(99.0, round(au.measured_snr(wav, new, g["target"]), 2))
    w = e.logits(e.hidden(np.stack(noisy)), scored)
    return {
        "pair": n, "speaker": t.speaker, "sid": t.sid, "at": t.at, "phone": t.phone,
        "wrong": t.wrong, "seconds": {k: round(sum(b - a for a, b in x), 3) for k, x in g.items()},
        "logit": {k: dict(zip(names, rounded(v[k][:, 0]), strict=True)) for k in dt.KINDS},
        "noise": {k: dict(zip(local, rounded(w[k][:, 0]), strict=True)) for k in dt.KINDS},
        "snr_in_target": local,
    }  # fmt: skip


if __name__ == "__main__":
    runner.experiment("coalitions", Path(__file__), plan, work, CONFIG, SEED)

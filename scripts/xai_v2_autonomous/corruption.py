"""Phase 4: 16 noises on the whole recording, 8 in one part of it, 13 channels, on all phones.

python -m scripts.xai_v2_autonomous.corruption --part test --data-root ... --v2-work ... --new-run
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.xai_v2_autonomous import audio as au
from scripts.xai_v2_autonomous import data as dt
from scripts.xai_v2_autonomous import runner

SEED = 20270104
PARTIAL_SNR = 10
NOISY = [f"{k}/full/{s}" for k in au.NOISES for s in au.SNRS]
NOISY += [f"{k}/{w}/{PARTIAL_SNR}" for k in au.NOISES for w in ("speech_only", "silence_only")]
CONDITIONS = ["clean", *NOISY, *au.CHANNEL]


def plan(d: dt.Data, utts: list) -> dict:
    return {u.sid: u for u in utts}


def work(e, d: dt.Data, u, pools: dict, extra) -> dict:
    from scripts.xai_v2_autonomous.engine import rounded

    wav, only = u.wave(), sorted(u.phones)
    noise = {k: au.noise_of(k, u, d.about[u.sid].text, len(wav), d.talk, pools[u.speaker], SEED)
             for k in au.NOISES}  # fmt: skip
    waves = {"clean": wav}
    for name in NOISY:
        k, where, level = name.split("/")
        waves[name] = au.add_noise(wav, noise[k], u.segments, float(level), where)
    waves |= {name: change(wav, u) for name, change in au.CHANNEL.items()}
    phones = [(s.t_start, s.t_end) for s in u.segments]
    snr = {k: min(99.0, round(au.measured_snr(wav, waves[k], phones), 2)) for k in NOISY}
    h = e.hidden(np.stack([waves[k] for k in CONDITIONS]))
    logit = e.logits(h, [u.segments[i] for i in only])
    op = e.decisions(h, logit, u.segments, only)
    return {"speaker": u.speaker, "only": only, "snr_in_speech": snr,
            "phone": [u.segments[i].phone for i in only],
            "wrong": [u.phones[i]["label"] != "correct" for i in only],
            "logit": {k: {c: rounded(x) for c, x in zip(CONDITIONS, logit[k], strict=True)}
                      for k in dt.KINDS},
            **{o: {k: {c: x.astype(int).tolist() for c, x in zip(CONDITIONS, op[k][o], strict=True)}
                   for k in dt.KINDS} for o in ("OP1", "OP2")}}  # fmt: skip


if __name__ == "__main__":
    runner.experiment("corruption", Path(__file__), plan, work,
                      {"conditions": CONDITIONS}, SEED)  # fmt: skip

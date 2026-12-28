"""Phase 1: can the explanations find a cause that we put there ourselves?

python -m scripts.xai_v2_autonomous.planted --part test --data-root ... --v2-work ... --new-run

A 60 ms tone is added in one region (target, near, far, silence) of real recordings. One DirectMD
head per region is trained on the frozen encoder, on dev, to report the tone of its region only, so
the right answer is known: the explanation must point to that region. Heads that do not learn the
tone are reported and leave the comparison. A method that fails here is not to be trusted; one that
passes has only passed on a loud, simple cause.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.xai.adapters import SR
from scripts.xai_v2 import phase3_groups as gr
from scripts.xai_v2.additive_noise import seed_of
from scripts.xai_v2_autonomous import attribution as ab
from scripts.xai_v2_autonomous import audio as au
from scripts.xai_v2_autonomous import data as dt
from scripts.xai_v2_autonomous import pairs as pr
from scripts.xai_v2_autonomous import runner

SEED, HEAD_SEED = 20270107, 42
SECONDS, HZ = 0.06, 2500.0
PER_SPEAKER, TRAIN_PHONES = 4, 2
CONFIG = {"tone_seconds": SECONDS, "tone_hz": HZ, "per_speaker": PER_SPEAKER,
          "train_phones_per_utterance": TRAIN_PHONES, "head_seed": HEAD_SEED}  # fmt: skip


def places(u, i: int, seconds: float) -> dict[str, float] | None:
    """Centre of the longest stretch of every region; None unless all of them can hold the tone."""
    out = {}
    for name, spans in gr.groups_of(u.segments, i, u.silences, seconds).items():
        a, b = max(spans, key=lambda s: s[1] - s[0], default=(0.0, 0.0))
        if b - a < SECONDS + 0.01:
            return None
        out[name] = (a + b) / 2
    return out


def add_tone(wav: np.ndarray, centre: float, level: float) -> np.ndarray:
    n = round(SECONDS * SR)
    a = round(centre * SR) - n // 2
    out = wav.copy()
    tone = np.sqrt(2) * level * np.sin(2 * np.pi * HZ * np.arange(n) / SR) * np.hanning(n)
    out[a : a + n] += tone.astype(np.float32)
    return out


def usable(utts: list, most: int) -> list[tuple]:
    """(utterance, phone, places): correct phones with room for the tone in every region."""
    out = []
    for u in utts:
        seconds, n = len(u.wave()) / SR, 0
        good = [i for i, p in sorted(u.phones.items()) if p["label"] == "correct"]
        for i in pr.shuffled(good, SEED, u.sid):
            if n < most and (where := places(u, i, seconds)):
                out.append((u, i, where))
                n += 1
    return out


def plan(d: dt.Data, utts: list) -> dict:
    out: dict = {}
    for s in sorted({u.speaker for u in utts}):
        mine = pr.shuffled([u for u in utts if u.speaker == s], SEED, s)
        for u, i, where in usable(mine, 1)[:PER_SPEAKER]:
            out[f"{u.sid}/{i}"] = (u, i, where)
    return out


def versions(u, i: int, where: dict[str, float]) -> np.ndarray:
    """Clean, then the tone in every region."""
    wav = u.wave()
    level = au.rms(au.high_pass(wav)[au.an.speech_samples(len(wav), u.segments)])
    return np.stack([wav, *(add_tone(wav, where[g], level) for g in gr.GROUPS)])


def prepare(e, d: dt.Data) -> dict:
    """{region: DirectMD-shaped detector that reports the tone of this region}."""
    import torch

    from scripts.xai_v2.phase1_heads import train_pooled
    from scripts.xai_v2.phase1_maps import with_parts

    seen = []
    for u, i, where in usable(d.utts["dev"], TRAIN_PHONES):
        z = e.pooled(e.hidden(versions(u, i, where)), [u.segments[i]])[:, 0].float().cpu()
        seen.append((z, torch.full((len(z),), u.segments[i].phone_id)))
    out, base = {}, e.models["directmd"]
    for k, region in enumerate(gr.GROUPS, start=1):
        y = torch.zeros(len(gr.GROUPS) + 1)
        y[k] = 1
        head = train_pooled([(z, p, y) for z, p in seen], HEAD_SEED)
        out[region] = with_parts(base, e.trunk, head)
    return out


def work(e, d: dt.Data, task, pools: dict, heads: dict) -> dict:
    from scripts.xai_v2_autonomous.engine import rounded

    u, i, where = task
    waves, scored = versions(u, i, where), [u.segments[i]]
    h = e.hidden(waves)
    g = gr.groups_of(u.segments, i, u.silences, waves.shape[1] / SR)
    out: dict = {"speaker": u.speaker, "phone": u.segments[i].phone, "regions": {}}
    for k, (region, m) in enumerate(heads.items(), start=1):
        wav = waves[k]
        fill = au.fill("room", waves[0], u.silences, pools[u.speaker], seed_of(SEED, u.sid, "fill"))
        every = np.stack([gr.keep(wav, g, s, fill) for s in range(gr.FULL + 1)])
        v = m._md_logits(e.hidden(every, (float(wav.mean()), float(wav.std()))), scored)
        out["regions"][region] = {
            "logit": dict(zip(("clean", *gr.GROUPS),
                              rounded(m._md_logits(h, scored)[:, 0].cpu()), strict=True)),
            "coalitions": rounded(v[:, 0].cpu()),
            "ig_room": ab.explain(m, u, wav, i, g, fill),
            "ig_zero": ab.explain(m, u, wav, i, g, np.zeros_like(wav)),
        }  # fmt: skip
    return out


if __name__ == "__main__":
    runner.experiment("planted", Path(__file__), plan, work, CONFIG, SEED, prepare, ("dev",))

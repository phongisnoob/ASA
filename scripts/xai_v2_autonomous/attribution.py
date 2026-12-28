"""Phase 1: do IG and the removal of regions agree when both explain the same difference?

python -m scripts.xai_v2_autonomous.attribution --part test --data-root ... --v2-work ... --new-run

The first PER_SPEAKER pairs of every speaker in coalitions.py. IG runs from the full recording to
the same background noise that replaces every region there, with the same normalisation. So the
region sums of IG and the exact Shapley values of the regions add up to the same number.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from scripts.xai.adapters import SR, frame_centers
from scripts.xai_v2 import phase3_groups as gr
from scripts.xai_v2.additive_noise import seed_of
from scripts.xai_v2_autonomous import audio as au
from scripts.xai_v2_autonomous import coalitions as co
from scripts.xai_v2_autonomous import data as dt
from scripts.xai_v2_autonomous import runner

PER_SPEAKER = 3
CONFIG = {"per_speaker": PER_SPEAKER, "baselines": ["room_a", "zero"]}


def by_region(attr, groups: dict) -> dict[str, list[float]]:
    """{region: [signed sum, sum of absolute values]}; a frame belongs to its centre."""
    a, centre = np.asarray(attr, float), frame_centers(len(attr))
    out, left = {}, np.ones(len(a), bool)
    for name in gr.GROUPS:
        k = np.zeros(len(a), bool)
        for x, y in groups[name]:
            k |= (centre >= x) & (centre < y)
        k &= left
        left &= ~k
        out[name] = [float(a[k].sum()), float(np.abs(a[k]).sum())]
    out["silence"][0] += float(a[left].sum())  # after the last sample
    out["silence"][1] += float(np.abs(a[left]).sum())
    return {k: [round(x, 5) for x in v] for k, v in out.items()}


def plan(d: dt.Data, utts: list) -> dict:
    out: dict = {}
    seen: Counter = Counter()
    for key, (n, t) in co.plan(d, utts).items():
        if seen[t.speaker] < 2 * PER_SPEAKER:
            seen[t.speaker] += 1
            out[key] = (n, t)
    return out


def explain(model, u, wav: np.ndarray, at: int, groups: dict, baseline: np.ndarray) -> dict:
    from scripts.xai_v2.phase1_maps import Signal, ig_record

    r = ig_record(model, Signal(wav, u.segments, u.silences), at, baseline)
    return {"regions": by_region(r["attr"], groups), "f_x": round(r["f_x"], 5),
            "f_baseline": round(r["f_baseline"], 5), "residual": round(r["residual"], 5),
            "converged": not r["not_converged"], "steps": r["steps"],
            "status": r["status"]}  # fmt: skip


def work(e, d: dt.Data, task, pools: dict, extra) -> dict:
    n, t = task
    u = next(x for v in d.utts.values() for x in v if x.sid == t.sid)
    wav = u.wave()
    g = gr.groups_of(u.segments, t.at, u.silences, len(wav) / SR)
    room = au.fill("room", wav, u.silences, pools[u.speaker], seed_of(co.SEED, u.sid, "room_a"))
    return {"pair": n, "speaker": t.speaker, "phone": t.phone, "wrong": t.wrong,
            "ig": {k: {"room_a": explain(m, u, wav, t.at, g, room),
                       "zero": explain(m, u, wav, t.at, g, np.zeros_like(wav))}
                   for k, m in e.models.items()}}  # fmt: skip


if __name__ == "__main__":
    runner.experiment("attribution", Path(__file__), plan, work, CONFIG, co.SEED)

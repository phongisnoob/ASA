"""Phase 2: audio of the same phone and speaker swapped between errors and correct readings.

python -m scripts.xai_v2_autonomous.crossover --part test --data-root ... --v2-work ... --new-run

A cell is a phone of a speaker with two correct and two substituted tokens, by the human labels,
from different sentences or recordings. Every token (recipient) gets the audio of each other one
(donor) at the recipient's length and level. So the donor's label varies with the recipient, the
canonical phone, the speaker and the editing held fixed, and the other way round.
Controls: the recipient's own audio stretched and back; another phone of the speaker; the same kind
of swap at another place of the utterance; and hard cuts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.xai_v2 import phase2_audio as pa
from scripts.xai_v2.phase2_tokens import group
from scripts.xai_v2_autonomous import data as dt
from scripts.xai_v2_autonomous import pairs as pr
from scripts.xai_v2_autonomous import runner, validity

SEED = 20270106
AWAY = 0.2  # s between the target and the swap of the displaced control
CONFIG = {"tokens_per_label": 2, "max_stretch": pa.MAX_STRETCH, "fade_ms": pa.FADE_MS,
          "away": AWAY}  # fmt: skip


def plan(d: dt.Data, utts: list) -> dict:
    return pr.crossed_cells(utts, SEED)


def span(u, i: int) -> tuple[float, float]:
    return u.segments[i].t_start, u.segments[i].t_end


def fits(n: int, m: int) -> bool:
    return 1 / pa.MAX_STRETCH <= n / max(m, 1) <= pa.MAX_STRETCH


def cut(u, i: int) -> np.ndarray:
    wav = u.wave()
    a, b = pa.samples(*span(u, i), len(wav))
    return wav[a:b]


def frame(u, i: int) -> tuple[str, str]:
    """Kind of the neighbours; # at the edge."""
    s = u.segments
    return (group(s[i - 1].phone) if i else "#", group(s[i + 1].phone) if i + 1 < len(s) else "#")


def own_twice(piece: np.ndarray) -> np.ndarray:
    """The same audio after the stretching that a donor goes through."""
    return pa.stretch(pa.stretch(piece, round(1.2 * len(piece))), len(piece))


def sources(d: dt.Data, speaker: str) -> list[tuple]:
    """(utterance, index, phone) of the correct phones of a speaker."""
    return [(u, i, u.segments[i].phone) for v in d.utts.values() for u in v
            if u.speaker == speaker for i, p in sorted(u.phones.items())
            if p["label"] == "correct"]  # fmt: skip


def other_phone(d: dt.Data, u, i: int, length: int):
    """A correct phone of the same broad kind but another name, closest in length."""
    me = u.segments[i].phone
    found = [(abs(np.log((v.segments[j].t_end - v.segments[j].t_start) * 16000 / length)), v.sid, j,
              v) for v, j, p in sources(d, u.speaker)
             if p != me and group(p) == group(me) and v.sid != u.sid]  # fmt: skip
    return min(found, key=lambda x: x[:3])[2:] if found else None


def displaced(d: dt.Data, u, i: int):
    """(index of another correct phone of the utterance, utterance and index of its double)."""
    a, b = span(u, i)
    for k in pr.shuffled([k for k, p in sorted(u.phones.items()) if p["label"] == "correct"],
                         SEED, u.sid, i):  # fmt: skip
        s, e = span(u, k)
        if e > a - AWAY and s < b + AWAY:
            continue
        for v, j, p in sources(d, u.speaker):
            if p == u.segments[k].phone and v.sid != u.sid and fits(
                    round((e - s) * 16000), round((span(v, j)[1] - span(v, j)[0]) * 16000)):
                return k, v, j
    return None


def work(e, d: dt.Data, task, pools: dict, extra) -> dict:
    from scripts.xai_v2_autonomous.engine import rounded

    tokens = [*task[True], *task[False]]
    utts = {u.sid: u for v in d.utts.values() for u in v}
    rows = []
    for t in tokens:
        u = utts[t.sid]
        wav, target = u.wave(), span(u, t.at)
        a, b = pa.samples(*target, len(wav))
        waves, about = [wav], [{"what": "intact"}]
        waves.append(pa.replace_phone(wav, target, own_twice(wav[a:b])))
        about.append({"what": "own audio"})
        for o in tokens:
            v = utts[o.sid]
            piece = cut(v, o.at)
            if o.sid == t.sid or not fits(b - a, len(piece)):
                continue
            info = {"donor": f"{o.sid}/{o.at}", "donor_wrong": o.wrong,
                    "stretch": round((b - a) / len(piece), 3),
                    "same_neighbours": frame(u, t.at) == frame(v, o.at),
                    "donor_said": d.about[o.sid].said.get(o.at)}  # fmt: skip
            waves.append(pa.replace_phone(wav, target, piece))
            about.append({"what": "donor"} | info)
            waves.append(pa.replace_phone(wav, target, piece, fade_ms=0))
            about.append({"what": "donor, hard cut"} | info)
        if found := other_phone(d, u, t.at, b - a):
            j, v = found
            if fits(b - a, len(piece := cut(v, j))):
                waves.append(pa.replace_phone(wav, target, piece))
                about.append({"what": "other phone", "phone": v.segments[j].phone})
        if away := displaced(d, u, t.at):
            k, v, j = away
            waves.append(pa.replace_phone(wav, span(u, k), cut(v, j)))
            about.append({"what": "elsewhere", "phone": u.segments[k].phone})
        logit = e.logits(e.hidden(np.stack(waves)), [u.segments[t.at]])
        for n, (w, x) in enumerate(zip(waves, about, strict=True)):
            x["logit"] = {k: rounded(logit[k][n])[0] for k in dt.KINDS}
            if x["what"] != "elsewhere":
                x["joints"] = [{m: None if y is None else round(y, 4) for m, y in q.items()}
                               for q in validity.joints(w, target)]  # fmt: skip
        rows.append({"recipient": f"{t.sid}/{t.at}", "wrong": t.wrong,
                     "said": d.about[t.sid].said.get(t.at), "waves": about})  # fmt: skip
    return {"speaker": tokens[0].speaker, "phone": tokens[0].phone, "recipients": rows}


if __name__ == "__main__":
    runner.experiment("crossover", Path(__file__), plan, work, CONFIG, SEED)

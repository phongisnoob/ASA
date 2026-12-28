"""Which phones are compared: always the same canonical phone of the same speaker, once read right
and once replaced by another phone. V2 drew the two at random (1 of its 150 EpaDB pairs had the same
phone), so its difference between errors and correct phones was partly one between phones."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

MIN_SECONDS = 0.04


@dataclass(frozen=True)
class Token:
    speaker: str
    sid: str
    at: int  # index of the segment
    phone: str
    wrong: bool


def cells(utts: list) -> dict[tuple[str, str], dict[bool, list[Token]]]:
    """{(speaker, phone): {wrong: tokens}} of correct and substituted phones of 40 ms or more."""
    out: dict = defaultdict(lambda: {True: [], False: []})
    for u in utts:
        for i, p in sorted(u.phones.items()):
            s = u.segments[i]
            if p["label"] in ("correct", "substitution") and s.t_end - s.t_start >= MIN_SECONDS:
                wrong = p["label"] == "substitution"
                out[u.speaker, s.phone][wrong].append(Token(u.speaker, u.sid, i, s.phone, wrong))
    return dict(out)


def shuffled(items: list, seed: int, *key) -> list:
    from scripts.xai_v2.additive_noise import seed_of

    rng = np.random.default_rng(seed_of(seed, *key))
    return [items[i] for i in rng.permutation(len(items))]


def apart(tokens: list[Token], n: int) -> list[Token]:
    """The first n tokens that come from different utterances."""
    out: dict[str, Token] = {}
    for t in tokens:
        out.setdefault(t.sid, t)
    return list(out.values())[:n]


def matched_pairs(utts: list, per_speaker: int, seed: int) -> list[tuple[Token, Token]]:
    """(wrong, correct), from two utterances. Phones take turns, so a common one cannot fill the
    sample; no token is used twice."""
    by_speaker: dict = defaultdict(dict)
    for (s, p), c in cells(utts).items():
        found, right = [], shuffled(c[False], seed, s, p, "right")
        for w in shuffled(c[True], seed, s, p, "wrong"):
            other = next((r for r in right if r.sid != w.sid), None)
            if other:
                right.remove(other)
                found.append((w, other))
        if found:
            by_speaker[s][p] = found
    out = []
    for s in sorted(by_speaker):
        order, mine = shuffled(sorted(by_speaker[s]), seed, s), []
        for turn in range(per_speaker):
            mine += [by_speaker[s][p][turn] for p in order if turn < len(by_speaker[s][p])]
        out += mine[:per_speaker]
    return out


def crossed_cells(utts: list, seed: int, most: int = 2) -> dict[str, dict[bool, list[Token]]]:
    """{speaker/phone: {wrong: 2 or more tokens}}: every token can then receive another token of
    its own label and one of the other label."""
    out = {}
    for (s, p), c in sorted(cells(utts).items()):
        got = {w: apart(shuffled(c[w], seed, s, p, w), most) for w in (True, False)}
        used = {t.sid for t in got[True]}
        got[False] = apart([t for t in shuffled(c[False], seed, s, p, False)
                            if t.sid not in used], most)  # fmt: skip
        if min(map(len, got.values())) >= 2:
            out[f"{s}/{p}"] = got
    return out

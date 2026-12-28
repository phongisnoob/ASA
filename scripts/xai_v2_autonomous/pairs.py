"""Which phones are compared: always the same canonical phone of the same speaker, once read right
and once replaced by another phone. V2 drew the two at random (1 of its 150 EpaDB pairs had the same
phone), so its difference between errors and correct phones was partly one between phones."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from scripts.xai_v2.phase2_tokens import group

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


def crossed_cells(utts: list, seed: int, stretch: float = 1.5) -> dict[str, dict]:
    """{speaker/phone: {wrong: 2 tokens}} from four utterances: every token can then receive another
    one of its own label and those of the other label. Among the first 8 tokens of each label the
    four with most possible swaps are taken (length ratio up to `stretch`), then those with most
    swaps between equal kinds of neighbours. The detectors play no part."""
    about = {(u.sid, i): (s.t_end - s.t_start, neighbours(u, i)) for u in utts
             for i, s in enumerate(u.segments)}  # fmt: skip

    def worth(four: tuple[Token, ...]) -> tuple[int, int]:
        fit = same = 0
        for a, b in combinations([about[t.sid, t.at] for t in four], 2):
            ok = max(a[0], b[0]) <= stretch * min(a[0], b[0])
            fit, same = fit + ok, same + (ok and a[1] == b[1])
        return fit, same

    out = {}
    for (s, p), c in sorted(cells(utts).items()):
        wrong, right = (apart(shuffled(c[w], seed, s, p, w), 8) for w in (True, False))
        four = [(*w, *r) for w in combinations(wrong, 2) for r in combinations(right, 2)
                if len({t.sid for t in (*w, *r)}) == 4]  # fmt: skip
        if four:
            best = max(four, key=worth)  # the first of equals, in the drawn order
            out[f"{s}/{p}"] = {True: list(best[:2]), False: list(best[2:])}
    return out


def neighbours(u, i: int) -> tuple[str, str]:
    """Kind of the phones before and after; # at the edge."""
    s = u.segments
    return (group(s[i - 1].phone) if i else "#", group(s[i + 1].phone) if i + 1 < len(s) else "#")

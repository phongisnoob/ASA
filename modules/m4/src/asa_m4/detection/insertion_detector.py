"""Insertion *candidates*: decoded phones not matched to any expected target.

Requires decoded timing.  Without timestamps the extra token cannot be located in
the audio, so insertion detection is declared unavailable instead of guessed.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..diagnosis.sequence_aligner import AlignOp, DecodedToken, TargetToken


@dataclass(frozen=True)
class InsertionCandidate:
    decoded: DecodedToken
    after_target: TargetToken | None  # nearest preceding target token in the sequence
    before_target: TargetToken | None
    word_index: int | None


def find_insertion_candidates(ops: list[AlignOp]) -> list[InsertionCandidate]:
    out: list[InsertionCandidate] = []
    last_target: TargetToken | None = None
    for k, op in enumerate(ops):
        if op.target is not None:
            last_target = op.target
        if op.op != "insertion" or op.decoded is None:
            continue
        nxt = next((o.target for o in ops[k + 1 :] if o.target is not None), None)
        word_index: int | None = None
        for cand in (last_target, nxt):  # word of the neighbouring target (preceding first)
            if cand is not None and cand.word_index is not None:
                word_index = cand.word_index
                break
        out.append(InsertionCandidate(op.decoded, last_target, nxt, word_index))
    return out

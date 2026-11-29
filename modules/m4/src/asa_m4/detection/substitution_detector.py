"""Substitution *candidates*: aligned target/decoded pairs with different phones."""

from __future__ import annotations

from dataclasses import dataclass

from ..diagnosis.sequence_aligner import AlignOp, DecodedToken, TargetToken


@dataclass(frozen=True)
class SubstitutionCandidate:
    target: TargetToken
    decoded: DecodedToken


def find_substitution_candidates(ops: list[AlignOp]) -> dict[int, SubstitutionCandidate]:
    """Map target ``seq_index`` -> candidate."""
    return {
        op.target.seq_index: SubstitutionCandidate(op.target, op.decoded)
        for op in ops
        if op.op == "substitution" and op.target is not None and op.decoded is not None
    }

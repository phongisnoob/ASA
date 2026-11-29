"""Deletion *candidates*: target phones with no counterpart in the decoded sequence.

A low target posterior alone never proves a deletion; this detector only reads the
sequence-level alignment against the independently decoded M3 sequence.
"""

from __future__ import annotations

from ..diagnosis.sequence_aligner import AlignOp, TargetToken


def find_deletion_candidates(ops: list[AlignOp]) -> dict[int, TargetToken]:
    """Map target ``seq_index`` -> deleted target token."""
    return {
        op.target.seq_index: op.target
        for op in ops
        if op.op == "deletion" and op.target is not None
    }

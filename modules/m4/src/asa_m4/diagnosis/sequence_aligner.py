"""Edit-distance alignment between the M2 target sequence and the decoded M3 sequence.

Operations: match, substitution, deletion (target without decoded counterpart),
insertion (decoded token without target).  Costs come from the configuration.

Among alignments with equal edit cost, the one with the larger summed temporal
overlap between aligned target and decoded tokens wins (optional, deterministic);
remaining ties prefer diagonal > deletion > insertion.

A mismatch here is an *error candidate*, not a confirmed learner error and not a
statement about acoustic certainty.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import SequenceConfig


@dataclass(frozen=True)
class TargetToken:
    seq_index: int
    phone_id: int
    phone: str
    phone_index: int | None
    canonical_phone_index: int | None
    word_index: int | None
    start: float | None
    end: float | None


@dataclass(frozen=True)
class DecodedToken:
    seq_index: int
    phone_id: int
    phone: str
    start: float | None
    end: float | None
    confidence: float | None


@dataclass(frozen=True)
class AlignOp:
    op: str  # "match" | "substitution" | "deletion" | "insertion"
    target: TargetToken | None
    decoded: DecodedToken | None
    overlap_seconds: float = 0.0


def _overlap(a0: float | None, a1: float | None, b0: float | None, b1: float | None) -> float:
    if None in (a0, a1, b0, b1):
        return 0.0
    assert a0 is not None and a1 is not None and b0 is not None and b1 is not None
    return max(0.0, min(a1, b1) - max(a0, b0))


def align_sequences(
    targets: list[TargetToken], decoded: list[DecodedToken], cfg: SequenceConfig
) -> list[AlignOp]:
    n, m = len(targets), len(decoded)
    D: list[list[tuple[float, float]]] = [[(0.0, 0.0)] * (m + 1) for _ in range(n + 1)]
    B: list[list[str]] = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0] = (D[i - 1][0][0] + cfg.deletion_cost, 0.0)
        B[i][0] = "D"
    for j in range(1, m + 1):
        D[0][j] = (D[0][j - 1][0] + cfg.insertion_cost, 0.0)
        B[0][j] = "I"

    for i in range(1, n + 1):
        t = targets[i - 1]
        for j in range(1, m + 1):
            d = decoded[j - 1]
            same = t.phone_id == d.phone_id
            ov = _overlap(t.start, t.end, d.start, d.end) if cfg.time_tiebreak else 0.0
            diag = (
                D[i - 1][j - 1][0] + (cfg.match_cost if same else cfg.substitution_cost),
                D[i - 1][j - 1][1] - ov,
                0,
                "M",
            )
            dele = (D[i - 1][j][0] + cfg.deletion_cost, D[i - 1][j][1], 1, "D")
            ins = (D[i][j - 1][0] + cfg.insertion_cost, D[i][j - 1][1], 2, "I")
            best = min((diag, dele, ins), key=lambda c: (round(c[0], 9), round(c[1], 9), c[2]))
            D[i][j] = (best[0], best[1])
            B[i][j] = best[3]

    ops: list[AlignOp] = []
    i, j = n, m
    while i > 0 or j > 0:
        step = B[i][j]
        if step == "M":
            t, d = targets[i - 1], decoded[j - 1]
            ov = _overlap(t.start, t.end, d.start, d.end)
            ops.append(AlignOp("match" if t.phone_id == d.phone_id else "substitution", t, d, ov))
            i, j = i - 1, j - 1
        elif step == "D":
            ops.append(AlignOp("deletion", targets[i - 1], None))
            i -= 1
        else:
            ops.append(AlignOp("insertion", None, decoded[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def edit_cost(ops: list[AlignOp], cfg: SequenceConfig) -> float:
    cost = 0.0
    for op in ops:
        cost += {
            "match": cfg.match_cost,
            "substitution": cfg.substitution_cost,
            "deletion": cfg.deletion_cost,
            "insertion": cfg.insertion_cost,
        }[op.op]
    return cost

"""CTC collapse and greedy decoding with timestamps.

Standard CTC rule: merge *consecutive* identical ids, then drop blanks.  A blank
between two identical ids keeps them as two separate tokens:

    S S _ S IH IH _ NG K K   ->   S S IH NG K
"""

from __future__ import annotations

import numpy as np

from ..schemas.m3_input import DecodedSequence, FrameTiming


def ctc_collapse(frame_ids: list[int] | np.ndarray, blank_id: int) -> list[int]:
    out: list[int] = []
    prev: int | None = None
    for cur in (int(v) for v in frame_ids):
        if cur != prev and cur != blank_id:
            out.append(cur)
        prev = cur
    return out


def ctc_collapse_with_spans(
    frame_ids: list[int] | np.ndarray, blank_id: int
) -> list[tuple[int, int, int]]:
    """Return ``(phone_id, first_frame, last_frame)`` per collapsed token."""
    spans: list[tuple[int, int, int]] = []
    prev: int | None = None
    for i, cur in enumerate(int(v) for v in frame_ids):
        if cur != blank_id:
            if cur == prev and spans:
                spans[-1] = (spans[-1][0], spans[-1][1], i)
            else:
                spans.append((cur, i, i))
        prev = cur
    return spans


def greedy_decode(
    probs: np.ndarray,
    timing: FrameTiming,
    blank_id: int,
    *,
    decoding_mode: str = "ctc_greedy",
) -> DecodedSequence:
    """Greedy CTC decoding of *M3 posteriors* (never of M2 information).

    Token time span = [start of first frame, end of last frame] of its run
    (frame centres are used when the timing is centre-only).  Token confidence is
    the mean per-frame argmax probability over the run.
    """
    frame_ids = probs.argmax(axis=1)
    spans = ctc_collapse_with_spans(frame_ids, blank_id)
    ids = np.array([s[0] for s in spans], dtype=np.int64)
    if timing.starts is not None and timing.ends is not None:
        starts = np.array([timing.starts[s[1]] for s in spans], dtype=np.float64)
        ends = np.array([timing.ends[s[2]] for s in spans], dtype=np.float64)
    else:
        starts = np.array([timing.centers[s[1]] for s in spans], dtype=np.float64)
        ends = np.array([timing.centers[s[2]] for s in spans], dtype=np.float64)
    conf = np.array([float(probs[s[1] : s[2] + 1, s[0]].mean()) for s in spans], dtype=np.float64)
    return DecodedSequence(
        phone_ids=ids,
        starts=starts,
        ends=ends,
        confidences=conf,
        source="m4_greedy_from_m3_posteriors",
        decoding_mode=decoding_mode,
    )

"""Map an M2 phone interval onto M3 frames, using the declared M3 frame timing.

* ``intervals`` timing: every frame with strictly positive overlap contributes,
  weighted by its overlap in seconds (duration-weighted).
* ``centers`` timing: a frame contributes with weight 1 iff
  ``start <= centre < end`` (half-open interval, documented rule).

Nothing here guesses a stride or offset.  The optional boundary margin / offsets
are explicit configuration used for sensitivity analysis and are recorded in the
output (``evidence.interval_used``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import FrameMappingConfig
from ..schemas.m3_input import FrameTiming
from ..schemas.m4_output import Reason


@dataclass
class FrameSelection:
    indices: np.ndarray
    weights: np.ndarray
    interval_used: tuple[float, float]
    reasons: list[str] = field(default_factory=list)
    margin_applied_seconds: float = 0.0

    @property
    def n_frames(self) -> int:
        return int(self.indices.shape[0])

    @property
    def total_weight(self) -> float:
        return float(self.weights.sum())


def _empty(interval: tuple[float, float], reasons: list[str]) -> FrameSelection:
    return FrameSelection(np.empty(0, dtype=np.int64), np.empty(0), interval, reasons)


def adjust_interval(
    start: float, end: float, fm: FrameMappingConfig
) -> tuple[float, float, list[str], float]:
    """Apply explicit offsets then the symmetric margin; never silently."""
    reasons: list[str] = []
    s = start + fm.boundary_start_offset_seconds
    e = end + fm.boundary_end_offset_seconds
    applied = 0.0
    m = fm.boundary_margin_seconds
    if m > 0:
        if e - s - 2 * m > 0:
            s, e, applied = s + m, e - m, m
        else:
            reasons.append(Reason.MARGIN_NOT_APPLIED)
    return s, e, reasons, applied


def select_frames(
    timing: FrameTiming, start: float, end: float, fm: FrameMappingConfig
) -> FrameSelection:
    s, e, reasons, applied = adjust_interval(start, end, fm)
    if not e > s:
        return _empty((s, e), reasons + [Reason.INVALID_TIMESTAMPS])

    if timing.kind == "intervals":
        assert timing.starts is not None and timing.ends is not None
        lo = int(np.searchsorted(timing.ends, s, side="right"))  # first frame with end > s
        hi = int(np.searchsorted(timing.starts, e, side="left"))  # frames with start < e
        if hi <= lo:
            return FrameSelection(
                np.empty(0, dtype=np.int64), np.empty(0), (s, e), reasons, applied
            )
        idx = np.arange(lo, hi)
        overlap = np.minimum(timing.ends[idx], e) - np.maximum(timing.starts[idx], s)
        keep = overlap > max(fm.min_overlap_seconds, fm.numeric_epsilon_seconds)
        idx, overlap = idx[keep], overlap[keep]
        if timing.n_frames > 1:
            median_frame = float(np.median(timing.ends - timing.starts))
            if (e - s) < median_frame:
                reasons.append(Reason.SHORT_INTERVAL)
        return FrameSelection(idx, overlap.astype(np.float64), (s, e), reasons, applied)

    lo = int(np.searchsorted(timing.centers, s, side="left"))
    hi = int(np.searchsorted(timing.centers, e, side="left"))
    idx = np.arange(lo, max(lo, hi))
    if timing.n_frames > 1 and (e - s) < float(np.median(np.diff(timing.centers))):
        reasons.append(Reason.SHORT_INTERVAL)
    return FrameSelection(idx, np.ones(idx.shape[0]), (s, e), reasons, applied)

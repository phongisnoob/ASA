"""CTC loss validation and greedy decoding helpers."""

from __future__ import annotations

import numpy as np


def minimum_ctc_frames(target: list[int] | tuple[int, ...]) -> int:
    return len(target) + sum(a == b for a, b in zip(target, target[1:], strict=False))


def validate_target(target: list[int] | tuple[int, ...], *, blank_id: int, num_classes: int, input_frames: int) -> None:
    bad = [int(x) for x in target if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 0 or x >= num_classes or x == blank_id]
    if bad:
        raise ValueError(f"CTC target has invalid IDs (blank/out of range): {bad}")
    needed = minimum_ctc_frames(target)
    if input_frames < needed:
        raise ValueError(f"CTC sequence needs at least {needed} frames, got {input_frames}")


def greedy_decode(scores: np.ndarray, blank_id: int = 0) -> tuple[list[int], list[int]]:
    matrix = np.asarray(scores)
    if matrix.ndim != 2 or matrix.shape[1] < 2 or not np.isfinite(matrix).all():
        raise ValueError("scores must be a finite [T,C] matrix")
    path = matrix.argmax(axis=1).tolist()
    ids, frames, previous = [], [], None
    for i, value in enumerate(path):
        if value != previous and value != blank_id:
            ids.append(int(value))
            frames.append(i)
        previous = value
    return ids, frames

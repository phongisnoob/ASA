"""Speaker-independent splitting and leakage checks."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..exceptions import SpeakerLeakageError


def assert_speaker_disjoint(a: Iterable[str], b: Iterable[str], names: tuple[str, str]) -> None:
    overlap = sorted(set(a) & set(b))
    if overlap:
        raise SpeakerLeakageError(
            f"Speaker leakage between {names[0]} and {names[1]}: {overlap[:10]}"
            + (" ..." if len(overlap) > 10 else "")
        )


def speaker_independent_split(
    speakers: dict[str, str | None],
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 0,
) -> dict[str, str]:
    """Assign each *speaker* to train/dev/test, stratified by L1 where known.

    All utterances of a speaker inherit the speaker's split, so no random utterance-level
    splitting (and therefore no speaker leakage) can occur.
    """
    if abs(sum(fractions) - 1.0) > 1e-9 or min(fractions) < 0:
        raise ValueError("fractions must be non-negative and sum to 1")
    rng = np.random.default_rng(seed)
    by_l1: dict[str, list[str]] = {}
    for spk in sorted(speakers):
        by_l1.setdefault(speakers[spk] or "unknown_l1", []).append(spk)
    out: dict[str, str] = {}
    for l1 in sorted(by_l1):
        group = by_l1[l1]
        rng.shuffle(group)
        n = len(group)
        n_test = int(round(fractions[2] * n))
        n_dev = int(round(fractions[1] * n))
        if n >= 3:  # keep at least one speaker per set when the L1 group is large enough
            n_test, n_dev = max(n_test, 1), max(n_dev, 1)
        n_test = min(n_test, n)
        n_dev = min(n_dev, n - n_test)
        for i, spk in enumerate(group):
            out[spk] = "test" if i < n_test else ("dev" if i < n_test + n_dev else "train")
    return out

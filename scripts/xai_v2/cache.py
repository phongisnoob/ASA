"""Cache keys that change with everything a stored score depends on (risks R01 and R02).

The v1 code stays frozen, so the fixes are here: `Trunk` replaces v1's XLSRTrunk, whose in-memory
cache ignores the weights, and `run_inputs` + `fingerprint` replace v1's on-disk key, which leaves
out the encoder, the 7c19bf8 checkpoint, the alignments and more.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.xai.adapters import XLSRTrunk
from scripts.xai_v2.phase0_baseline import REPO, sha256

INT_OF_SIZE = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
CHUNK = 1 << 22
FROZEN_CODE = ("scripts/xai", "modules/m3/src", "modules/m4/src")
PACKAGES = ("torch", "transformers", "numpy", "scipy")


def _checksum(t: torch.Tensor) -> torch.Tensor:
    """Position-dependent 64-bit sum of the exact bits (integer arithmetic, wraps around). Plain
    sums or norms would miss a permutation of the weights, which is what v1's sanity check does."""
    bits = t.detach().reshape(-1).view(INT_OF_SIZE[t.element_size()])
    total = torch.zeros((), dtype=torch.int64, device=t.device)
    for a in range(0, len(bits), CHUNK):
        v = bits[a : a + CHUNK].to(torch.int64) * 0x1E3779B97F4A7C15
        v ^= v >> 32
        odd = 2 * torch.arange(a, a + len(v), device=t.device) + 1
        total += (v * odd).sum()
    return total


@torch.no_grad()
def weights_digest(module: nn.Module, known: str | None = None) -> str:
    """Digest of the names, shapes and exact values of all parameters and buffers. Computed on the
    module's device, because it runs before every cached forward pass.

    The RTX 3050 of this project gets about 1 of 800 checksums wrong under load while the weights
    are intact. So a digest other than `known` counts only after two passes that agree on every
    tensor; a tensor on which they differ is computed again until two in a row are equal."""
    state = module.state_dict()

    def digest(sums: list[int]) -> str:
        rows = [(k, str(t.dtype), list(t.shape), s)
                for (k, t), s in zip(state.items(), sums, strict=True)]  # fmt: skip
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()

    def one_pass() -> list[int]:
        return torch.stack([_checksum(t) for t in state.values()]).tolist()

    sums = one_pass()
    if known is not None and digest(sums) == known:
        return known
    for i, (t, second) in enumerate(zip(state.values(), one_pass(), strict=True)):
        while second != sums[i]:
            sums[i], second = second, int(_checksum(t))
    return digest(sums)


class Trunk(XLSRTrunk):
    """XLSRTrunk whose cached features are dropped as soon as any weight differs, however it was
    changed: in place, through `.data`, or by swapping a layer. The GPU has returned NaN for single
    rows: such features are computed once more and are never kept."""

    _weights: str | None = None

    def hidden(self, raw_wavs, norm_stats=None) -> torch.Tensor:
        now = weights_digest(self, self._weights)
        if now != self._weights:
            self._forget()
            self._weights = now
        out = super().hidden(raw_wavs, norm_stats)
        if not torch.isfinite(out).all():
            self._forget()
            out = super().hidden(raw_wavs, norm_stats)
            if not torch.isfinite(out).all():
                self._forget()
        return out

    def _forget(self) -> None:
        self._cache.clear()
        self._cache_bytes = 0


def _text_hash(path: Path) -> str:
    """Of source code, with normalised line ends: a checkout must not change it."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _files(paths: Iterable[Path], what: str) -> dict[str, str]:
    out = {}
    for p in paths:
        if p.name in out:
            raise ValueError(f"{what}: two files are called {p.name}; pass a mapping instead")
        out[p.name] = sha256(p)
    if not out:
        raise ValueError(f"{what}: no files")
    return out


def run_inputs(*, encoder: Path, detectors: Mapping[str, Path],
               operating_points: Mapping[str, Path], alignments: Iterable[Path],
               audio: Iterable[Path], donors: Mapping[str, np.ndarray], code: Iterable[Path],
               device: str, settings: Mapping) -> dict:  # fmt: skip
    """Everything a stored score depends on, as hashes. All arguments are required, so that no
    input can be left out silently. `code`: the v2 files that compute the scores (v1, M3 and M4
    are always included). `settings`: seeds, steps, baselines; must be JSON data."""
    weights = [
        p for p in sorted(encoder.iterdir()) if p.suffix in (".bin", ".safetensors", ".json")
    ]
    frozen = [p for d in FROZEN_CODE for p in sorted((REPO / d).rglob("*.py"))]
    return {
        "encoder": _files(weights, "encoder"),
        "detectors": {k: sha256(p) for k, p in detectors.items()},
        "operating_points": {k: sha256(p) for k, p in operating_points.items()},
        "alignments": _files(alignments, "alignments"),
        "audio": _files(audio, "audio"),
        "donors": {k: hashlib.sha256(str(w.dtype).encode() + w.tobytes()).hexdigest()
                   for k, w in donors.items()},
        "code": {p.resolve().relative_to(REPO).as_posix(): _text_hash(p) for p in [*frozen, *code]},
        "packages": {p: metadata.version(p) for p in PACKAGES},
        "device": device,
        "settings": dict(settings),
    }  # fmt: skip


def fingerprint(inputs: dict) -> str:
    text = json.dumps(inputs, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()

"""Restricted checkpoint loading shared by inference, evaluation and resume."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.torch_version import TorchVersion


def load_checkpoint_safely(checkpoint: Path, map_location: str | torch.device = "cpu") -> dict:
    """Read known tensor/config/RNG value types without enabling arbitrary pickle globals."""
    reconstruct = getattr(getattr(np, "_core", None), "multiarray", None)
    if reconstruct is None:
        reconstruct = np.core.multiarray
    reconstruct = reconstruct._reconstruct
    allowed = [TorchVersion, reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
    try:
        with torch.serialization.safe_globals(allowed):
            state = torch.load(checkpoint, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            "Checkpoint could not be loaded by PyTorch's restricted weights-only loader; "
            "refusing unsafe pickle loading"
        ) from exc
    if not isinstance(state, dict):
        raise ValueError("Checkpoint root must be a state dictionary")
    return state

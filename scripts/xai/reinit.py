"""Cascading parameter re-initialisation (Adebayo et al., 2018), protocol section 8.6.

Layers get fresh default initial weights (`reset_parameters`), from the output downwards; a layer
stays re-initialised in all later stages. Only copies are changed: the originals come back when the
context manager ends.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator

import torch
from torch import nn


def fresh_copy(module: nn.Module, seed: int) -> nn.Module:
    """A copy with every sub-module's default initialisation, drawn on the CPU from `seed`."""
    device = next(module.parameters()).device
    out = copy.deepcopy(module).cpu()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for m in out.modules():
            if callable(getattr(m, "reset_parameters", None)):
                m.reset_parameters()  # type: ignore[operator]
    return out.to(device).requires_grad_(False).eval()


def head_stages(model) -> list[tuple[str, list[str]]]:
    """(stage, attribute paths inside model.head), from the classification layer downwards."""
    if model.kind == "directmd":
        return [("final_linear", ["mlp.3"]), ("whole_head", ["mlp.0", "phone"])]
    return [("ctc_head", ["head"])]


def _swap(root: nn.Module, path: str, seed: int) -> None:
    parent_path, _, name = path.rpartition(".")
    parent = root.get_submodule(parent_path)
    setattr(parent, name, fresh_copy(getattr(parent, name), seed))


def cascade(model, seed: int = 42, encoder_groups=((1,), (2, 3, 4))) -> Iterator[str]:
    """Yields the stage name while `model` is randomised down to that stage. encoder_groups counts
    trunk layers from the top: ((1,), (2, 3, 4)) = the last layer, then the three below it."""
    layers, head = model.trunk.layers, model.head
    originals = list(layers)

    def forget():
        model.trunk._cache.clear()  # keyed by the waveform only, blind to a changed layer
        model.trunk._cache_bytes = 0

    try:
        model.head = copy.deepcopy(head)
        for k, (stage, paths) in enumerate(head_stages(model)):
            for j, path in enumerate(paths):
                _swap(model.head, path, seed + 100 * k + j)
            yield stage
        for group in encoder_groups:
            for g in group:
                i = len(originals) - g
                layers[i] = fresh_copy(originals[i], seed + 1000 + g)
            forget()
            first, last = len(originals) - group[0] + 1, len(originals) - group[-1] + 1
            yield f"encoder_{first}" if first == last else f"encoder_{first}_{last}"
    finally:
        model.head = head
        for i, layer in enumerate(originals):
            layers[i] = layer
        forget()

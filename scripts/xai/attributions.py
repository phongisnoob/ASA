"""Gradient attributions on the 20 ms CNN frame sequence, i.e. before transformer layers 1-18.

At this level evidence that reaches the target frames through the positional convolution or
self-attention is still credited to the frame it came from. The CNN features already contain the
utterance normalisation, so that path is only visible to the waveform perturbations.
All functions explain f = the target's logit (higher = more likely mispronounced) and raise
ValueError for a linear_l18 phone that contains no frame centre.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from scipy.stats import spearmanr

from scripts.xai.adapters import normalise
from scripts.xai.perturbations import baseline_wave

MAX_STEPS = 320
PANEL_NODES = 8
TOLERANCE = 0.05
FRAMES_PER_BATCH = 1200  # T * batch size of one backward pass; fits next to a desktop in 4 GB


def _input_and_baseline(model, wav, baseline_mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """CNN features of the wave and of the baseline wave, both on the wave's own mean/std (so
    the pink noise keeps its -40 dBFS level instead of being scaled up to unit variance)."""
    wav = np.asarray(wav, np.float32)
    stats = (float(wav.mean()), float(wav.std()))
    pair = np.stack([wav, baseline_wave(len(wav), baseline_mode)])
    with torch.no_grad():
        feats = model.trunk.cnn(torch.from_numpy(normalise(pair, stats)).to(model.trunk.device))
    return feats[:1], feats[1:]


def _gradients(model, points: torch.Tensor, segments, target_idx: int) -> torch.Tensor:
    x = points.detach().requires_grad_(True)
    f = model.forward_from_cnn_features(x, segments, target_idx)
    return torch.autograd.grad(f.sum(), x)[0]


def _path_values(model, x, x0, alphas, segments, target_idx) -> list[float]:
    with torch.no_grad():
        return [
            model.forward_from_cnn_features(x0 + a * (x - x0), segments, target_idx).item()
            for a in alphas
        ]


def _panel(model, x, x0, lo: float, hi: float, segments, target_idx,
           n: int = PANEL_NODES) -> np.ndarray:  # fmt: skip
    """Per-frame IG contribution of the path section [lo, hi] with n Gauss-Legendre nodes."""
    nodes, weights = np.polynomial.legendre.leggauss(n)
    alphas = torch.tensor(lo + (hi - lo) * (nodes + 1) / 2, dtype=x.dtype, device=x.device)
    w = torch.tensor(weights * (hi - lo) / 2, device=x.device)[:, None, None]
    size = max(1, min(8, FRAMES_PER_BATCH // x.shape[1]))
    total = torch.zeros_like(x[0], dtype=torch.float64)
    for a in range(0, n, size):
        points = x0 + alphas[a : a + size, None, None] * (x - x0)
        grad = _gradients(model, points, segments, target_idx)
        total += (grad.double() * w[a : a + size]).sum(0)
    return (total * (x - x0)[0].double()).sum(-1).cpu().numpy()


def _ig(model, x, x0, segments, target_idx, steps: int, max_steps: int,
        tolerance: float) -> dict:  # fmt: skip
    """One global Gauss-Legendre rule with `steps` nodes. If its completeness error is
    >= tolerance, the path is cut into steps / PANEL_NODES equal panels, and then the panel whose
    own residual |f(hi) - f(lo) - sum| is largest is split in two until the error passes. f can
    jump within a few percent of the path, where doubling a global rule converges erratically.
    `steps_used` counts every gradient evaluated, <= max_steps (or `steps` if that is larger)."""
    n = max(2, round(steps / PANEL_NODES))
    edges = [i / n for i in range(n + 1)]
    f = dict(zip(edges, _path_values(model, x, x0, edges, segments, target_idx), strict=True))
    panels = {(0.0, 1.0): _panel(model, x, x0, 0.0, 1.0, segments, target_idx, steps)}
    used, delta = steps, f[1.0] - f[0.0]
    if (abs(delta - panels[0.0, 1.0].sum()) / (abs(delta) + 1e-8) >= tolerance
            and used + n * PANEL_NODES <= max_steps):  # fmt: skip
        panels = {
            (lo, hi): _panel(model, x, x0, lo, hi, segments, target_idx)
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        }
        used += n * PANEL_NODES
    while True:
        attr = sum(panels.values())
        error = abs(delta - attr.sum()) / (abs(delta) + 1e-8)  # type: ignore[union-attr]
        if error < tolerance or len(panels) == 1 or used + 2 * PANEL_NODES > max_steps:
            break
        lo, hi = max(panels, key=lambda p: abs(f[p[1]] - f[p[0]] - panels[p].sum()))
        del panels[lo, hi]
        mid = (lo + hi) / 2
        f[mid] = _path_values(model, x, x0, [mid], segments, target_idx)[0]
        for part in ((lo, mid), (mid, hi)):
            panels[part] = _panel(model, x, x0, *part, segments, target_idx)
        used += 2 * PANEL_NODES
    if x.is_cuda:
        torch.cuda.empty_cache()
    return {"attr": attr, "completeness_error": float(error), "steps_used": used,
            "f_x": f[1.0], "f_baseline": f[0.0]}  # fmt: skip


def integrated_gradients_frames(model, wav, segments, target_idx, steps=40,
                                baseline_mode="zero") -> dict:  # fmt: skip
    """Signed IG per frame (summed over the 512 features). Nodes are added, up to 320, while the
    completeness error |f(x) - f(x') - sum(IG)| / |f(x) - f(x')| is at least 5%."""
    x, x0 = _input_and_baseline(model, wav, baseline_mode)
    return _ig(model, x, x0, segments, target_idx, steps, MAX_STEPS, TOLERANCE)


def input_x_gradient_frames(model, wav, segments, target_idx, baseline_mode="zero") -> dict:
    """(x - x') * gradient at x: the one-step version of IG with the same baseline."""
    x, x0 = _input_and_baseline(model, wav, baseline_mode)
    grad = _gradients(model, x, segments, target_idx)
    return {"attr": (grad * (x - x0)).sum(-1)[0].double().cpu().numpy()}


def _shuffled_copy(module: torch.nn.Module, generator: torch.Generator) -> torch.nn.Module:
    out = copy.deepcopy(module)
    with torch.no_grad():
        for p in out.parameters():
            order = torch.randperm(p.numel(), generator=generator).to(p.device)
            p.copy_(p.flatten()[order].view_as(p))
    return out


def adebayo_sanity_check(model, wav, segments, target_idx, layers_to_randomize=(17, 16, 15, 14),
                         steps=40, baseline_mode="zero") -> dict:  # fmt: skip
    """Cascading weight randomisation (Adebayo et al., 2018), from the output downwards.

    Stage `head` shuffles the head's weights, stage `layer_k` additionally those of
    trunk.layers[k] (0-based). The reference IG adds nodes until it passes the completeness
    tolerance; every stage then spends exactly as many gradients. The shuffled modules are copies
    that stand in for the originals during the call; the originals are never written to."""
    x, x0 = _input_and_baseline(model, wav, baseline_mode)
    ref = _ig(model, x, x0, segments, target_idx, steps, MAX_STEPS, TOLERANCE)
    reference = ref["attr"]
    generator = torch.Generator().manual_seed(42)
    layers = model.trunk.layers
    head, originals = model.head, {k: layers[k] for k in layers_to_randomize}
    stages = []
    try:
        for name in ("head", *layers_to_randomize):
            if name == "head":
                model.head = _shuffled_copy(head, generator)
            else:
                layers[name] = _shuffled_copy(originals[name], generator)
            ig = _ig(model, x, x0, segments, target_idx, steps, ref["steps_used"], 0.0)
            attr = ig["attr"]
            norm = np.linalg.norm(attr) * np.linalg.norm(reference)
            stages.append({
                "stage": name if name == "head" else f"layer_{name}",
                "spearman_abs": float(spearmanr(np.abs(reference), np.abs(attr)).statistic),
                "cosine": float(reference @ attr / max(norm, 1e-30)),
                "spearman_signed": float(spearmanr(reference, attr).statistic),
                "completeness_error": ig["completeness_error"],
            })  # fmt: skip
    finally:
        model.head = head
        for k, layer in originals.items():
            layers[k] = layer
    return {"stages": stages, "steps": ref["steps_used"],
            "reference_completeness_error": ref["completeness_error"]}  # fmt: skip

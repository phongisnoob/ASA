"""Phase 1 building blocks: IG baselines, label-preserving edits, randomised models, detectors.

Definitions: docs/reports/xai_faithfulness_v2/phase_1_plan.md, sections 2, 4, 5 and 8. IG is taken
on the CNN frame sequence [T, 512], not on the waveform; every baseline is made as a waveform.
"""

from __future__ import annotations

import copy
import json
import math
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.utils.parametrize import is_parametrized

from scripts.xai import attributions as at
from scripts.xai import metrics as mt
from scripts.xai import perturbations as pt
from scripts.xai.adapters import (
    BLANK_ID,
    SR,
    FrameTiming,
    MDDExplainableModel,
    PhoneSegment,
    frame_centers,
    normalise,
)
from scripts.xai_v2.additive_noise import add_noise, pink_noise, seed_of
from scripts.xai_v2.cache import Trunk
from scripts.xai_v2.phase0_baseline import sha256

LOW_DELTA = 0.1  # logits
STEPS = 40  # first rule of v1's quadrature
SHIFT_FRAMES = 5  # 100 ms
SNR_DB = 30.0
FADE_MS = 5
BASELINES = ("zero", "pink", "matched", "context")
EDITS = ("noise_30db", "silence_swap", "shift_100ms")
PARTS = ("head", "top_layers", "low_layers", "position", "cnn")
N_TOP = 4


@dataclass(frozen=True)
class Signal:
    """An utterance with its own time line."""

    wav: np.ndarray
    segments: list[PhoneSegment]
    silences: list[tuple[float, float]]


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2))) if len(x) else 0.0


def dbfs(x: np.ndarray) -> float | None:
    return 20 * math.log10(r) if (r := _rms(x)) > 0 else None


# ---- baselines -----------------------------------------------------------------------------------


def matched_noise(sig: Signal, donor: np.ndarray) -> tuple[np.ndarray, str]:
    """B3: the recording's own silence (sil/sp >= 0.1 s, 50 ms cut at both ends), looped to full
    length. With less than 0.2 s of it: the donor, scaled to the RMS of the utterance's silence."""
    n, fade = len(sig.wav), round(FADE_MS * SR / 1000)
    cut = [sig.wav[round((a + 0.05) * SR) : round((b - 0.05) * SR)]
           for a, b in sig.silences if b - a >= 0.1]  # fmt: skip
    noise = np.zeros(0, np.float32)
    up = np.sin(np.pi / 2 * (np.arange(fade) + 0.5) / fade).astype(np.float32)
    for piece in (p for p in cut if len(p) > 2 * fade):
        if len(noise):  # equal-power join, no click
            joint = noise[-fade:] * up[::-1] + piece[:fade] * up
            noise, piece = np.concatenate([noise[:-fade], joint]), piece[fade:]
        noise = np.concatenate([noise, piece])
    if len(noise) >= 0.2 * SR:
        return pt._loop_noise(noise, n, FADE_MS), "own_silence"
    level = _rms(sig.wav[pt._mask_weight(n, sig.silences, 0) > 0])
    out = pt._loop_noise(donor, n, FADE_MS)
    return out * np.float32(level / max(_rms(out), 1e-12)), "donor"


def baseline_waves(sig: Signal, idx: int, donor: np.ndarray) -> tuple[dict[str, np.ndarray], str]:
    """The four baselines as waveforms, and where the noise of B3 and B4 came from."""
    n, s = len(sig.wav), sig.segments[idx]
    noise, source = matched_noise(sig, donor)
    inside = pt._mask_weight(n, [(s.t_start, s.t_end)], FADE_MS)
    return {"zero": pt.baseline_wave(n, "zero"), "pink": pt.baseline_wave(n, "pink_noise"),
            "matched": noise, "context": pt._blend(sig.wav, noise, inside)}, source  # fmt: skip


# ---- edits that keep the phonetic content --------------------------------------------------------


def edit(sig: Signal, name: str, sid: str, donor: np.ndarray) -> Signal:
    if name == "noise_30db":
        noise = pink_noise(len(sig.wav), sid)
        return replace(sig, wav=add_noise(sig.wav, noise, sig.segments, SNR_DB))
    if name == "silence_swap":
        wav = pt.silence_swap_waves(sig.wav, sig.segments, sig.silences, donor)
        if np.array_equal(wav, sig.wav):
            raise ValueError(f"{sid}: silence_swap changed nothing")
        return replace(sig, wav=wav)
    if name != "shift_100ms":
        raise ValueError(name)
    lead = pt._loop_noise(donor, SHIFT_FRAMES * 320, FADE_MS)
    d = len(lead) / SR
    return Signal(
        np.concatenate([lead, sig.wav]),
        [replace(s, t_start=s.t_start + d, t_end=s.t_end + d) for s in sig.segments],
        [(0.0, d), *((a + d, b + d) for a, b in sig.silences)],
    )


def original_frames(attr: np.ndarray, name: str) -> np.ndarray:
    """The map of an edited signal on the frames of the original one."""
    return attr[SHIFT_FRAMES:] if name == "shift_100ms" else attr


# ---- integrated gradients ------------------------------------------------------------------------


def _pair(model, wav, baseline, free: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """CNN features of the signal and the baseline. Frozen normalisation puts both on the signal's
    mean/std; `free` gives the baseline its own."""
    wav = np.asarray(wav, np.float32)
    stats = (float(wav.mean()), float(wav.std()))
    waves = np.concatenate([normalise(wav, stats), normalise(baseline, None if free else stats)])
    with torch.no_grad():
        feats = model.trunk.cnn(torch.from_numpy(waves).to(model.trunk.device))
    return feats[:1], feats[1:]


def status_of(attr: np.ndarray) -> str:
    """Only `ok` maps enter an analysis; the others are counted by reason."""
    if not np.isfinite(attr).all():
        return "non_finite"
    return "ok" if np.abs(attr).max(initial=0) > 0 else "all_zero"


def ig_record(model, sig: Signal, idx: int, baseline: np.ndarray, free: bool = False) -> dict:
    """v1's quadrature (40 to 320 gradients, 5% tolerance). A relative completeness error is not
    defined when f hardly differs between the ends: then only the absolute residual is given, and
    it is judged against the tolerance at a difference of LOW_DELTA."""
    x, x0 = _pair(model, sig.wav, baseline, free)
    r = at._ig(model, x, x0, sig.segments, idx, STEPS, at.MAX_STEPS, at.TOLERANCE)
    delta = r["f_x"] - r["f_baseline"]
    low = abs(delta) < LOW_DELTA
    residual = float(abs(delta - r["attr"].sum()))
    return {
        "attr": r["attr"].tolist(), "f_x": r["f_x"], "f_baseline": r["f_baseline"],
        "status": status_of(r["attr"]) if math.isfinite(delta) else "non_finite",
        "residual": residual,
        "completeness_error": None if low else r["completeness_error"], "low_delta": low,
        "not_converged": not residual < at.TOLERANCE * max(abs(delta), LOW_DELTA),
        "steps": r["steps_used"], "baseline_dbfs": dbfs(baseline),
    }  # fmt: skip


def input_x_gradient(model, sig: Signal, idx: int, baseline: np.ndarray) -> dict:
    x, x0 = _pair(model, sig.wav, baseline, False)
    grad = at._gradients(model, x, sig.segments, idx)
    attr = (grad * (x - x0)).sum(-1)[0].double().cpu().numpy()
    return {"attr": attr.tolist(), "status": status_of(attr)}


# ---- detectors -----------------------------------------------------------------------------------


class Detector(MDDExplainableModel):
    """v1's detector with M4's own timing in the greedy-decode veto: decoded tokens carry the full
    receptive field of their frames, not only the centres (risk R06)."""

    @staticmethod
    def _matched(probs: np.ndarray, segments, only=None) -> np.ndarray:
        from scripts.xai import adapters as ad

        centers = frame_centers(len(probs))
        timing = FrameTiming("intervals", centers - 0.0125, centers + 0.0125, centers)
        dec = ad.greedy_decode(probs, timing, BLANK_ID)
        ops = ad.align_sequences(
            [ad.TargetToken(i, s.phone_id, s.phone, s.phone_index, None, None, s.t_start, s.t_end)
             for i, s in enumerate(segments)],
            [ad.DecodedToken(i, int(k), "", float(dec.starts[i]), float(dec.ends[i]), None)
             for i, k in enumerate(dec.phone_ids)],
            ad.SequenceConfig(),
        )  # fmt: skip
        out = np.zeros(len(segments), bool)
        out[[op.target.seq_index for op in ops if op.op == "match"]] = True
        return out if only is None else out[only]


def with_parts(model: Detector, trunk: Trunk, head: nn.Module) -> Detector:
    return Detector(trunk, model.kind, copy.deepcopy(head), thresholds=model.thresholds,
                    artifacts=model.artifacts, platt=model.platt, name=model.name)  # fmt: skip


def load_detector(rd, fold: str, kind: str, trunk: Trunk) -> Detector:
    from asa_m3.single_encoder import DirectMDHead
    from asa_m4.schemas.calibration import CalibrationArtifact
    from scripts.xai.adapters import load_linear_head

    if kind == "directmd":
        saved = torch.load(rd.HEADS / f"{fold}.pt", weights_only=True, map_location="cpu")
        head = DirectMDHead()
        head.load_state_dict(saved["state_dict"])
        return Detector(trunk, kind, head, thresholds=saved["thresholds"])
    ckpt = rd.linear_checkpoint(fold)
    arts = {}
    for op in ("OP1", "OP2"):
        text = rd.op_artifact(fold, op).read_text(encoding="utf-8")
        arts[op] = CalibrationArtifact.from_dict(json.loads(text))
    for op, art in arts.items():  # risk R11: the thresholds must belong to this checkpoint
        if art.scope.m3_checkpoint_sha256 != sha256(ckpt):
            raise SystemExit(f"{fold} {op}: calibrated on another checkpoint than {ckpt}")
        if fold in art.scope.development_speakers:
            raise SystemExit(f"{fold} {op}: calibrated on the scored speaker")
    platt = json.loads((rd.HEADS / "platt.json").read_text(encoding="utf-8"))[fold]
    return Detector(trunk, kind, load_linear_head(ckpt), artifacts=arts,
                    platt=(platt["a"], platt["b"]))  # fmt: skip


# ---- randomised copies ---------------------------------------------------------------------------


def clone_trunk(trunk: Trunk, device: str = "cpu") -> Trunk:
    """An independent copy with an empty cache; the original is never moved or written to."""
    held, trunk._cache = trunk._cache, OrderedDict()
    try:
        out = copy.deepcopy(trunk)
    finally:
        trunk._cache = held
    out._cache_bytes, out._weights, out.device = 0, None, torch.device(device)
    return out.to(out.device)


def fresh(module: nn.Module, seed: int, init: str = "torch") -> nn.Module:
    """A CPU copy with PyTorch's default initialisation of every sub-module. `reset_parameters` has
    no effect on a weight-normalised convolution, so that one is assigned a new weight.
    init="transformers": the rules of Wav2Vec2's _init_weights for linear layers and the positional
    convolution (the two that differ from PyTorch's in the transformer)."""
    hf = init == "transformers"
    out = copy.deepcopy(module).cpu()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        for m in out.modules():
            if is_parametrized(m, "weight"):
                assert isinstance(m, nn.Conv1d)
                new = nn.Conv1d(m.in_channels, m.out_channels, m.kernel_size, groups=m.groups)
                if hf:
                    new.weight.normal_(0, 2 * math.sqrt(1 / (m.kernel_size[0] * m.in_channels)))
                    new.bias.zero_()
                m.weight = new.weight.detach().clone()
                if m.bias is not None and new.bias is not None:
                    m.bias.copy_(new.bias)
            elif callable(reset := getattr(m, "reset_parameters", None)):
                reset()
                if hf and isinstance(m, nn.Linear):
                    m.weight.normal_(0, 0.02)  # initializer_range of XLS-R's config
                    if m.bias is not None:
                        m.bias.zero_()
    return out.requires_grad_(False).eval()


def randomised_head(model: Detector, seed: int) -> nn.Module:
    return fresh(model.head, 1000 * seed)


def randomised(model: Detector, parts: Iterable[str], seed: int, init: str = "torch") -> Detector:
    """A copy on the CPU in which `parts` are re-initialised. One seed gives a part the same new
    weights in every combination, so a cascade adds parts to the previous stage. `init` is for the
    layers and the positional convolution; the head and the projection always get PyTorch's."""
    parts = set(parts)
    if unknown := parts - set(PARTS):
        raise ValueError(f"Unknown parts {unknown}")
    trunk = clone_trunk(model.trunk)
    head = randomised_head(model, seed) if "head" in parts else model.head
    part_seed = {p: 1000 * seed + 10 * k for k, p in enumerate(PARTS)}
    n = len(trunk.layers)
    for part, indices in (("top_layers", range(n - N_TOP, n)), ("low_layers", range(n - N_TOP))):
        if part in parts:
            for i, layer in zip(
                indices,
                fresh(nn.ModuleList([trunk.layers[i] for i in indices]), part_seed[part], init),
                strict=True,
            ):
                trunk.layers[i] = layer
    if "position" in parts:
        trunk.feature_projection = fresh(trunk.feature_projection, part_seed["position"])
        trunk.pos_conv_embed = fresh(trunk.pos_conv_embed, part_seed["position"] + 1, init)
    if "cnn" in parts:
        trunk.feature_extractor = fresh(trunk.feature_extractor, part_seed["cnn"])
    out = with_parts(model, trunk, head)
    if (seen := changed_parts(model, out)) != parts:
        raise RuntimeError(f"Asked to randomise {sorted(parts)}, outputs changed in {sorted(seen)}")
    return out


@torch.no_grad()
def changed_parts(a: Detector, b: Detector) -> set[str]:
    """The parts whose OUTPUT differs, each module fed with a's own input to it. Every module of a
    part must differ: a part of which only some modules changed is an error."""
    probe = np.random.default_rng(0).standard_normal(SR).astype(np.float32) * 0.1
    n = len(a.trunk.layers) - N_TOP

    def head(m: Detector, x: torch.Tensor) -> torch.Tensor:
        if m.kind == "linear_l18":
            return m.head.classify_hidden_states(x)
        spans = torch.tensor([[0, x.shape[1]]], device=x.device)
        return m.head(x[0], spans, torch.tensor([1], device=x.device))

    def differ(y: torch.Tensor, z: torch.Tensor) -> bool:
        return bool((y - z).norm() / y.norm() > 1e-3)

    seen: dict[str, list[bool]] = {p: [] for p in PARTS}
    s, t = a.trunk, b.trunk
    x = torch.from_numpy(normalise(probe)).to(s.device)
    c = x[:, None]
    for f, g in zip(s.feature_extractor.conv_layers, t.feature_extractor.conv_layers, strict=True):
        y = f(c)
        seen["cnn"].append(differ(y, g(c)))
        c = y
    x = s.cnn(x)
    h = s.feature_projection(x)[0]
    p = s.pos_conv_embed(h)
    seen["position"] += [differ(h, t.feature_projection(x)[0]), differ(p, t.pos_conv_embed(h))]
    x = h + p
    with sdpa_kernel(SDPBackend.MATH):
        for i, (f, g) in enumerate(zip(s.layers, t.layers, strict=True)):
            y = f(x)[0]
            seen["low_layers" if i < n else "top_layers"].append(differ(y, g(x)[0]))
            x = y
    seen["head"].append(differ(head(a, x), head(b, x)))
    if partly := [p for p, v in seen.items() if any(v) and not all(v)]:
        raise RuntimeError(f"Only some modules changed in {partly}: {seen}")
    return {p for p, v in seen.items() if v and all(v)}


# ---- comprehensiveness and sufficiency -----------------------------------------------------------


def faithfulness(model, sig: Signal, idx: int, attr: np.ndarray, sign: int) -> dict:
    """Remove (comprehensiveness, higher is better) or keep (sufficiency, lower is better) the top
    k of the frames by |attr|, average over v1's grid of k. Both are drops of the score of the
    class decided at OP2 (risk R09): sign = +1 if the phone was flagged, else -1."""
    T, order = len(attr), np.argsort(-np.abs(attr), kind="stable")
    tops = [math.ceil(k * T - 1e-9) for k in mt.GRID]
    sets = [order[:n] for n in tops] + [order[n:] for n in tops]
    waves = [sig.wav, *(pt.mask_intervals(sig.wav, mt._frames_to_intervals(f, T, len(sig.wav)))
                        for f in sets)]  # fmt: skip
    out = model.predict_batch(np.stack(waves), sig.segments, idx)
    res: dict = {"comprehensiveness": {}, "sufficiency": {}}
    for scale, key in (("logit", "logit"), ("p", "p_error")):
        drop = sign * (out[key][0] - out[key][1:])
        res["comprehensiveness"][scale] = float(drop[: len(tops)].mean())
        res["sufficiency"][scale] = float(drop[len(tops) :].mean())
    return res


def shifted(attr: np.ndarray, key: str, n: int = 20) -> list[np.ndarray]:
    """Control: the same map rolled by random offsets. It keeps the runs of frames, which a random
    ranking breaks up (risk R10)."""
    rng = np.random.default_rng(seed_of("phase1", key, "shift"))
    return [np.roll(attr, int(k)) for k in rng.integers(1, max(2, len(attr)), n)]

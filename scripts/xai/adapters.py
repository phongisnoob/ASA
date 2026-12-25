"""One interface over the two audited detectors, starting from the RAW 16 kHz waveform.

Both read layer 18 of the same frozen XLS-R 300M, so they share one `XLSRTrunk`:
  directmd    DirectMDHead (asa_m3.single_encoder): pooled segment + canonical phone -> logit
  linear_l18  7c19bf8: linear CTC head on layer 18, scored by M4's segment log margin

Three global paths can carry silence / noise into the frames of a phone: the per-utterance
mean/std normalisation, the positional convolution and self-attention. The perturbations edit the
raw waveform and `XLSRTrunk.hidden` normalises afterwards, so all three stay inside the model.

Convention: higher logit = more likely mispronounced; log_margin = -logit for both models.
"""

from __future__ import annotations

import hashlib
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    p for p in (str(REPO / "modules/m3/src"), str(REPO / "modules/m4/src")) if p not in sys.path
]

from asa_m3.audio import preprocess_waveform  # noqa: E402
from asa_m3.checkpoint_io import load_checkpoint_safely  # noqa: E402
from asa_m3.model import FrozenXLSRCTC, model_options  # noqa: E402
from asa_m4.acoustic.ctc_decoder import greedy_decode  # noqa: E402
from asa_m4.acoustic.frame_mapper import select_frames  # noqa: E402
from asa_m4.config import FrameMappingConfig, SequenceConfig  # noqa: E402
from asa_m4.diagnosis.sequence_aligner import (  # noqa: E402
    DecodedToken,
    TargetToken,
    align_sequences,
)
from asa_m4.inventory import CMU39_PHONES, split_stress  # noqa: E402
from asa_m4.schemas.m3_input import FrameTiming  # noqa: E402

SR = 16000
STRIDE, RECEPTIVE = 320, 400  # samples; XLS-R convolutional front end
EPS = 1e-8  # M4 ScoringConfig.epsilon
BLANK_ID = 0
PHONE_TO_ID = {p: i for i, p in enumerate(CMU39_PHONES, start=1)}
CACHE_BYTES = 1_000_000_000  # CPU RAM for cached layer-18 rows


@dataclass(frozen=True)
class PhoneSegment:
    phone_index: int
    phone: str
    phone_id: int
    t_start: float
    t_end: float


def segments_from_m2(m2) -> list[PhoneSegment]:
    """Phones with a usable interval and a target inside the inventory, in M2 order."""
    out = []
    for iv in m2.phone_intervals:
        if None in (iv.phone_index, iv.start_time, iv.end_time, iv.canonical_target_phone):
            continue
        phone = split_stress(iv.canonical_target_phone)[0]
        if phone in PHONE_TO_ID and iv.end_time > iv.start_time:
            out.append(PhoneSegment(iv.phone_index, phone, PHONE_TO_ID[phone],
                                    iv.start_time, iv.end_time))  # fmt: skip
    return out


def silence_intervals_from_m2(m2) -> list[tuple[float, float]]:
    return [
        (iv.start_time, iv.end_time)
        for iv in m2.intervals
        if iv.label_role == "silence" and None not in (iv.start_time, iv.end_time)
        and iv.end_time > iv.start_time
    ]  # fmt: skip


def load_raw_wave(path) -> np.ndarray:
    """float32 mono 16 kHz, decoded as in training but NOT mean/std normalised."""
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return preprocess_waveform(audio, sr, SR, normalize=False)


def frame_centers(T: int) -> np.ndarray:
    start = np.arange(T, dtype=np.float64) * STRIDE
    return (start / SR + (start + RECEPTIVE) / SR) / 2


def frames_of_interval(T: int, t0: float, t1: float) -> np.ndarray:
    """Frames whose centre lies in [t0, t1): the rule M4 applies to `centers` timing."""
    timing = FrameTiming("centers", None, None, frame_centers(T))
    return select_frames(timing, t0, t1, FrameMappingConfig()).indices


def normalise(raw_wavs: np.ndarray, norm_stats: tuple[float, float] | None = None) -> np.ndarray:
    """preprocess_waveform's per-utterance mean/std, or a fixed (mean, std). [B, N] float32.

    Unlike preprocess_waveform it accepts constant input (a silent wave maps to zeros).
    """
    rows = []
    for row in np.atleast_2d(np.asarray(raw_wavs, np.float32)):
        mean, std = norm_stats or (float(row.mean()), float(row.std()))
        rows.append(((row - mean) / max(std, 1e-7)).astype(np.float32))
    return np.stack(rows)


class XLSRTrunk(nn.Module):
    """Frozen CNN front end + transformer layers 1..n_layers of a stable-layer-norm wav2vec2."""

    def __init__(self, encoder: nn.Module, n_layers: int = 18, device: str = "cuda"):
        super().__init__()
        if not encoder.config.do_stable_layer_norm:
            raise ValueError("XLSRTrunk expects a stable-layer-norm wav2vec2 (XLS-R)")
        self.feature_extractor = encoder.feature_extractor
        self.feature_projection = encoder.feature_projection
        self.pos_conv_embed = encoder.encoder.pos_conv_embed
        self.layers = nn.ModuleList(encoder.encoder.layers[:n_layers])
        self.device = torch.device(device)
        self._cache: OrderedDict[bytes, torch.Tensor] = OrderedDict()
        self._cache_bytes = 0
        self.requires_grad_(False).eval().to(self.device)

    @classmethod
    def load(cls, path, device: str = "cuda") -> XLSRTrunk:
        from transformers import AutoModel

        return cls(AutoModel.from_pretrained(str(path), local_files_only=True), device=device)

    def train(self, mode: bool = True):
        return super().train(False)  # frozen: dropout and layerdrop never switch on

    def cnn(self, wav_norm: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(wav_norm).transpose(1, 2)

    def transformer(self, cnn_feats: torch.Tensor) -> torch.Tensor:
        """Output of the last kept layer, before XLS-R's final layer norm (= hidden_states[n]).

        Plain (math) attention: with torch's default backend choice, long occlusion runs on the
        RTX 3050 died more often with "CUDA error: misaligned address". Same speed, same scores.
        """
        h = self.feature_projection(cnn_feats)[0]
        h = h + self.pos_conv_embed(h)
        with sdpa_kernel(SDPBackend.MATH):
            for layer in self.layers:
                h = layer(h)[0]
        return h

    @torch.no_grad()
    def hidden(self, raw_wavs, norm_stats: tuple[float, float] | None = None) -> torch.Tensor:
        """Layer-n features [B, T, H] of raw waveforms; rows are cached by normalised content."""
        wavs = normalise(raw_wavs, norm_stats)
        keys = [hashlib.blake2b(w.tobytes(), digest_size=16).digest() for w in wavs]
        rows = {k: self._cache[k] for k in keys if k in self._cache}
        for k in rows:
            self._cache.move_to_end(k)
        todo = list({k: i for i, k in enumerate(keys) if k not in rows}.items())
        size = max(1, min(8, 8 * 6 * SR // wavs.shape[1]))
        for a in range(0, len(todo), size):
            part = todo[a : a + size]
            x = torch.from_numpy(wavs[[i for _, i in part]]).to(self.device)
            out = self.transformer(self.cnn(x)).cpu()
            for (k, _), h in zip(part, out, strict=True):
                rows[k] = h.clone()  # own storage, so eviction really frees memory
                self._remember(k, rows[k])
        return torch.stack([rows[k] for k in keys]).to(self.device)

    def _remember(self, key: bytes, h: torch.Tensor) -> None:
        self._cache[key] = h
        self._cache_bytes += h.nbytes
        while self._cache_bytes > CACHE_BYTES:
            self._cache_bytes -= self._cache.popitem(last=False)[1].nbytes


class _ConfigOnly(nn.Module):
    """Stands in for the encoder: classify_hidden_states only needs config.hidden_size."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)


def load_linear_head(best_pt) -> FrozenXLSRCTC:
    """The trained 7c19bf8 head inside its original class, without a second encoder."""
    state = load_checkpoint_safely(Path(best_pt))
    weight = state["head"]["weight"]
    head = FrozenXLSRCTC(
        encoder=_ConfigOnly(weight.shape[1]), num_classes=weight.shape[0],
        **model_options(state["config"]["model"]),
    )  # fmt: skip
    head.head.load_state_dict(state["head"])
    if head.hidden_state_layer != 18 or not head.normalize_hidden_states:
        raise ValueError(f"{best_pt} is not a layer-18 + layer-norm (7c19bf8) checkpoint")
    return head


def torch_log_margin(logits: torch.Tensor, frame_idx, weights, target_id: int,
                     blank_id: int = BLANK_ID, eps: float = EPS) -> torch.Tensor:  # fmt: skip
    """Differentiable `score_segment(...).log_margin` for logits [B, T, C] -> [B] (float64)."""
    idx = torch.as_tensor(frame_idx, device=logits.device, dtype=torch.long)
    if idx.numel() == 0:
        raise ValueError("The segment contains no frame centre")
    w = torch.as_tensor(weights, device=logits.device, dtype=torch.float64)
    probs = torch.softmax(logits.float(), -1).double()[:, idx]
    mean = (probs * (w / w.sum())[None, :, None]).sum(1)
    competitors = [c for c in range(mean.shape[1]) if c not in (target_id, blank_id)]
    best = mean[:, competitors].amax(1)
    return torch.log(mean[:, target_id] + eps) - torch.log(best + eps)


class MDDExplainableModel:
    """A detector as a function of the raw waveform (and of the CNN frame sequence, for IG).

    thresholds {"OP1": t, "OP2": t}: directmd, flagged iff logit >= t.
    artifacts {"OP1": CalibrationArtifact, ...}: linear_l18, flagged as in full M4: the verdict is
    `error` and the greedy decode of the utterance does not contain the target at its place
    (`uncertain` counts as accepted). platt (a, b): linear_l18, p_error = sigmoid(a*margin + b).
    Without thresholds / artifacts every decision is False; without platt p_error is NaN.
    A phone that no frame centre falls into scores NaN for linear_l18 (M4 does not evaluate it).
    """

    def __init__(self, trunk: XLSRTrunk, kind: str, head: nn.Module, *, thresholds=None,
                 artifacts=None, platt=None, name: str = ""):  # fmt: skip
        if kind not in ("directmd", "linear_l18"):
            raise ValueError(f"Unknown model kind {kind!r}")
        self.trunk, self.kind = trunk, kind
        self.head = head.to(trunk.device).requires_grad_(False).eval()
        self.thresholds, self.artifacts, self.platt = thresholds, artifacts, platt
        self.name = name or kind

    # ------------------------------------------------------------------ heads
    def _md_spans(self, segments, T: int) -> torch.Tensor:
        """Frame [start, end) as in ablate_single_encoder.segments: at least one frame."""
        c = frame_centers(T)
        a = np.searchsorted(c, [s.t_start for s in segments])
        b = np.maximum(a + 1, np.searchsorted(c, [s.t_end for s in segments]))
        return torch.as_tensor(np.stack([a, np.minimum(b, T)], 1), device=self.trunk.device)

    def _md_logits(self, hidden: torch.Tensor, segments) -> torch.Tensor:
        """[B, T, H] -> [B, n_segments]"""
        spans = self._md_spans(segments, hidden.shape[1])
        phones = torch.tensor([s.phone_id for s in segments], device=hidden.device)
        return torch.stack([self.head(h, spans, phones) for h in hidden])

    def _probs(self, hidden: torch.Tensor) -> np.ndarray:
        logits = self.head.classify_hidden_states(hidden)
        return torch.softmax(logits, -1).cpu().numpy().astype(np.float64)

    @staticmethod
    def _margins(probs: np.ndarray, segments) -> np.ndarray:
        """score_segment's log_margin for every row and segment (vectorised over rows)."""
        out = np.full((len(probs), len(segments)), np.nan)
        for j, s in enumerate(segments):
            idx = frames_of_interval(probs.shape[1], s.t_start, s.t_end)
            if idx.size:
                mean = probs[:, idx].mean(1)
                target = mean[:, s.phone_id].copy()
                mean[:, [s.phone_id, BLANK_ID]] = -1.0
                out[:, j] = np.log(target + EPS) - np.log(mean.max(1) + EPS)
        return out

    # ------------------------------------------------------------------ prediction
    @torch.no_grad()
    def predict_all(self, raw_wavs, segments, norm_stats=None, only=None) -> dict[str, np.ndarray]:
        """[B, n_segments] arrays, or [B, len(only)] for the segment positions in `only`.
        `segments` must be the whole utterance: M4 aligns its decode with all of them."""
        raw_wavs = np.atleast_2d(raw_wavs)
        scored = segments if only is None else [segments[i] for i in only]
        logits: list = []
        vetoes: list = []
        for a in range(0, len(raw_wavs), 32):
            h = self.trunk.hidden(raw_wavs[a : a + 32], norm_stats)
            if self.kind == "directmd":
                logits.append(self._md_logits(h, scored).double().cpu().numpy())
            else:
                probs = self._probs(h)
                logits.append(-self._margins(probs, scored))
                vetoes += [self._matched(p, segments, only) if self.artifacts else None
                           for p in probs]  # fmt: skip
        logit = np.concatenate(logits)
        out = {"logit": logit, "p_error": self._p_error(logit), "log_margin": -logit}
        for op in ("OP1", "OP2"):
            flagged = self._decide(logit, scored, op)
            if self.kind == "linear_l18" and self.artifacts:
                flagged &= ~np.stack(vetoes)
            out[f"decision_{op.lower()}"] = flagged
        return out

    @staticmethod
    def _matched(probs: np.ndarray, segments, only=None) -> np.ndarray:
        """True where the utterance's greedy decode aligns with the target phone itself; M4 then
        answers `uncertain` instead of an error."""
        timing = FrameTiming("centers", None, None, frame_centers(len(probs)))
        dec = greedy_decode(probs, timing, BLANK_ID)
        ops = align_sequences(
            [TargetToken(i, s.phone_id, s.phone, s.phone_index, None, None, s.t_start, s.t_end)
             for i, s in enumerate(segments)],
            [DecodedToken(i, int(k), "", float(dec.starts[i]), float(dec.ends[i]), None)
             for i, k in enumerate(dec.phone_ids)],
            SequenceConfig(),
        )  # fmt: skip
        out = np.zeros(len(segments), bool)
        out[[op.target.seq_index for op in ops if op.op == "match"]] = True
        return out if only is None else out[only]

    def _p_error(self, logit: np.ndarray) -> np.ndarray:
        if self.kind == "directmd":
            z = logit
        elif self.platt is None:
            return np.full_like(logit, np.nan)
        else:
            z = self.platt[0] * -logit + self.platt[1]
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def _decide(self, logit: np.ndarray, segments, op: str) -> np.ndarray:
        if self.kind == "directmd":
            t = self.thresholds[op] if self.thresholds else np.inf
            return logit >= t
        flagged = np.zeros(logit.shape, bool)
        if self.artifacts:
            for (i, j), v in np.ndenumerate(logit):
                if np.isfinite(v):
                    verdict = self.artifacts[op].verdict(segments[j].phone, float(-v))
                    flagged[i, j] = verdict.verdict == "error"
        return flagged

    def predict_batch(self, raw_wavs, segments, target_idx: int,
                      norm_stats=None) -> dict[str, np.ndarray]:  # fmt: skip
        out = self.predict_all(raw_wavs, segments, norm_stats, only=[target_idx])
        return {k: v[:, 0] for k, v in out.items()}

    def predict_phoneme_score(self, waveform_16k, segments, target_idx: int) -> dict:
        out = self.predict_batch(waveform_16k, segments, target_idx)
        return {k: v[0].item() for k, v in out.items()}

    # ------------------------------------------------------------------ differentiable path
    @torch.no_grad()
    def extract_cnn_features(self, waveform_16k) -> torch.Tensor:
        return self.trunk.cnn(torch.from_numpy(normalise(waveform_16k)).to(self.trunk.device))

    def forward_from_cnn_features(self, cnn_feats: torch.Tensor, segments,
                                  target_idx: int) -> torch.Tensor:  # fmt: skip
        """Logit of the target phone per row [B], differentiable w.r.t. the CNN frames."""
        h = self.trunk.transformer(cnn_feats)
        s = segments[target_idx]
        if self.kind == "directmd":
            return self._md_logits(h, [s])[:, 0]
        idx = frames_of_interval(h.shape[1], s.t_start, s.t_end)
        logits = self.head.classify_hidden_states(h)
        return -torch_log_margin(logits, idx, np.ones(len(idx)), s.phone_id)

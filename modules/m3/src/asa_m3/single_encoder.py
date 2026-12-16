"""Single-backbone alternatives to the Dual-Path model (Paper 1 ablation, WS4).

Dual-Path runs two XLS-R 300M encoders: the frozen one under the 7c19bf8 detection head (layer
18) and the fine-tuned one under the diagnosis/PR/insertion head. Two cheaper variants:

SharedTrunkSplitTop  One wav2vec2 encoder. CNN + transformer layers 1..split (default 18) are
    frozen and run once; the detection head reads that hidden state (parameter-free LayerNorm +
    Linear, the 7c19bf8 head, loadable frozen); layers split+1..N (trainable) continue from the
    same hidden state and the encoder's final LayerNorm feeds the diagnosis head. Cost ~ one
    backbone plus a trainable copy-free top: ~1.2x of 7c19bf8 at inference, not 2x.
DirectMDHead (after Vidal et al., SLaTE 2023)  A binary correct/mispronounced classifier per
    canonical phone segment: mean- and max-pooled frozen features of the segment (one layer, or
    a softmax-weighted sum of layers) concatenated with an embedding of the canonical phone,
    then an MLP; trained with (weighted) BCE.

Hidden-state convention: `hidden_states[k]` of a HF stable-layer-norm wav2vec2 encoder is the
output of transformer layer k before the final LayerNorm; SharedTrunkSplitTop.trunk() returns
exactly that tensor for k = split (asserted against HF in the tests).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


class SharedTrunkSplitTop(nn.Module):
    def __init__(self, encoder: nn.Module, num_classes: int = 40, split_layer: int = 18):
        super().__init__()
        cfg = encoder.config
        if not getattr(cfg, "do_stable_layer_norm", False):
            raise ValueError("SharedTrunkSplitTop expects a stable-layer-norm wav2vec2 (XLS-R)")
        n = int(cfg.num_hidden_layers)
        if not 1 <= split_layer < n:
            raise ValueError(f"split_layer must be in 1..{n - 1}")
        self.encoder, self.split = encoder, split_layer
        hidden = int(cfg.hidden_size)
        self.detection_head = nn.Linear(hidden, num_classes)
        self.diagnosis_head = nn.Linear(hidden, num_classes)
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        for layer in self.encoder.encoder.layers[split_layer:]:
            for p in layer.parameters():
                p.requires_grad_(True)
        for p in self.encoder.encoder.layer_norm.parameters():
            p.requires_grad_(True)

    def trunk(self, input_values: torch.Tensor) -> torch.Tensor:
        """Frozen CNN + layers 1..split (no grad): [B, T, H]."""
        enc = self.encoder
        with torch.no_grad():
            feats = enc.feature_extractor(input_values).transpose(1, 2)
            hidden, _ = enc.feature_projection(feats)
            if self._frame_mask is not None:  # as HF: padded frames zeroed before pos_conv
                hidden = hidden * self._frame_mask[..., None].to(hidden.dtype)
            hidden = hidden + enc.encoder.pos_conv_embed(hidden)
            hidden = enc.encoder.dropout(hidden)
            for layer in enc.encoder.layers[: self.split]:
                hidden = layer(hidden, attention_mask=self._bias)[0]
        return hidden

    def top(self, hidden: torch.Tensor) -> torch.Tensor:
        for layer in self.encoder.encoder.layers[self.split :]:
            hidden = layer(hidden, attention_mask=self._bias)[0]
        return self.encoder.encoder.layer_norm(hidden)

    def _set_mask(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None) -> None:
        """Sample-level mask [B, S] -> frame mask and additive attention bias, as HF does."""
        self._frame_mask = self._bias = None
        if attention_mask is None:
            return
        n = int(self.encoder._get_feat_extract_output_lengths(input_values.shape[-1]))
        frames = self.encoder._get_feature_vector_attention_mask(n, attention_mask)
        bias = (1.0 - frames[:, None, None, :].float()) * torch.finfo(torch.float32).min
        self._frame_mask, self._bias = frames, bias.expand(-1, 1, n, n)

    _frame_mask: torch.Tensor | None = None
    _bias: torch.Tensor | None = None

    def forward(self, input_values: torch.Tensor,
                attention_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(detection logits from layer `split`, diagnosis logits from the top), each [B, T, C].
        `attention_mask` [B, samples] (1 = audio) masks padding exactly as Wav2Vec2Model does."""
        self._set_mask(input_values, attention_mask)
        h = self.trunk(input_values)
        det = self.detection_head(F.layer_norm(h, h.shape[-1:]))
        return det, self.diagnosis_head(self.top(h))

    def identity_top(self):
        """Zero each top layer's residual outputs (attention out_proj, FFN output_dense) and reset
        the final layer norm, so that at initialisation top(h) == layer_norm(h) without affine:
        the diagnosis branch starts on the 7c19bf8 features (layer `split`, parameter-free
        normalisation) instead of XLS-R's pretrained top, which a CTC head barely learns from."""
        with torch.no_grad():
            for layer in self.encoder.encoder.layers[self.split :]:
                for lin in (layer.attention.out_proj, layer.feed_forward.output_dense):
                    lin.weight.zero_()
                    lin.bias.zero_()
            self.encoder.encoder.layer_norm.weight.fill_(1.0)
            self.encoder.encoder.layer_norm.bias.zero_()
        return self

    def load_detection_head(self, weight: torch.Tensor, bias: torch.Tensor, freeze: bool = True):
        """Load a 7c19bf8-style head (normalize_hidden_states=True) into the detection branch."""
        self.detection_head.weight.data.copy_(weight)
        self.detection_head.bias.data.copy_(bias)
        self.detection_head.requires_grad_(not freeze)
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.feature_extractor.eval()
        for layer in self.encoder.encoder.layers[: self.split]:
            layer.eval()
        return self


class DirectMDHead(nn.Module):
    """Per-segment mispronunciation logit from pooled frozen features + canonical phone."""

    def __init__(self, hidden: int = 1024, num_phones: int = 40, n_layers: int = 1,
                 phone_dim: int = 64, mlp_dim: int = 256, dropout: float = 0.1):  # fmt: skip
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.phone = nn.Embedding(num_phones, phone_dim)
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden + phone_dim, mlp_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_dim, 1),
        )  # fmt: skip

    def pool(self, hidden: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
        """hidden [L, T, H] (or [T, H]); segments [N, 2] frame [start, end) -> [N, 2H]."""
        if hidden.ndim == 2:
            hidden = hidden.unsqueeze(0)
        w = torch.softmax(self.layer_logits, 0)
        x = F.layer_norm(hidden, hidden.shape[-1:])
        x = (w[:, None, None] * x).sum(0)
        t = torch.arange(x.shape[0], device=x.device)
        start, end = segments[:, 0:1], segments[:, 1:2].clamp(min=segments[:, 0:1] + 1)
        mask = ((t[None, :] >= start) & (t[None, :] < end)).float()  # [N, T]
        mean = mask @ x / mask.sum(1, keepdim=True).clamp(min=1)
        big = torch.finfo(x.dtype).min
        mx = torch.where(mask[..., None] > 0, x[None], torch.full_like(x[None], big)).amax(1)
        return torch.cat([mean, mx], -1)

    def forward(self, hidden: torch.Tensor, segments: torch.Tensor,
                phones: torch.Tensor) -> torch.Tensor:  # fmt: skip
        """Logit of `mispronounced` per segment, [N]."""
        z = torch.cat([self.pool(hidden, segments), self.phone(phones)], -1)
        return self.mlp(z).squeeze(-1)


def bce_loss(logits: torch.Tensor, y: torch.Tensor, pos_weight: float | None = None):
    """BCE with the positive class weighted (default: negatives / positives of the batch)."""
    y = y.float()
    if pos_weight is None:
        pos = y.sum().clamp(min=1)
        pos_weight = float((y.numel() - pos) / pos)
    return F.binary_cross_entropy_with_logits(
        logits, y, pos_weight=torch.tensor(pos_weight, device=logits.device)
    )

"""Frozen XLS-R encoder plus a trainable framewise CTC classifier."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class FrozenXLSRCTC(nn.Module):
    def __init__(self, checkpoint: str = "facebook/wav2vec2-xls-r-300m", revision: str | None = None, num_classes: int = 40, encoder: nn.Module | None = None):
        super().__init__()
        if encoder is None:
            try:
                from transformers import AutoModel
            except ImportError as exc:
                raise RuntimeError("Install asa-m3 dependencies including transformers to load XLS-R") from exc
            local_checkpoint = Path(checkpoint).expanduser()
            local_only = local_checkpoint.is_dir()
            encoder = AutoModel.from_pretrained(
                str(local_checkpoint) if local_only else checkpoint,
                revision=revision,
                local_files_only=local_only,
            )
        self.encoder = encoder
        hidden = int(self.encoder.config.hidden_size)
        self.head = nn.Linear(hidden, num_classes)
        for param in self.encoder.parameters():
            param.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        with torch.no_grad():
            encoded = self.encoder(input_values=input_values, attention_mask=attention_mask).last_hidden_state
        return self.classify_hidden_states(encoded)

    def classify_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the trainable CTC head without executing the frozen encoder."""
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != int(self.encoder.config.hidden_size):
            raise ValueError("Hidden states must have shape [batch, frames, encoder_hidden_size]")
        return self.head(hidden_states)

    def output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        fn = getattr(self.encoder, "_get_feat_extract_output_lengths", None)
        if fn is None:
            raise RuntimeError("XLS-R model does not expose its convolutional output-length function")
        return fn(input_lengths)

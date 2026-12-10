"""Frozen XLS-R encoder plus a trainable framewise CTC classifier."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def model_options(model_config: dict) -> dict[str, object]:
    """Constructor options a model config asks for; absent keys keep the historical model."""
    options: dict[str, object] = {}
    if model_config.get("hidden_state_layer") is not None:
        options["hidden_state_layer"] = model_config["hidden_state_layer"]
    if model_config.get("normalize_hidden_states"):
        options["normalize_hidden_states"] = True
    return options


def initialize_blank_bias(head: nn.Linear, blank_id: int, value: float) -> None:
    """Start a fresh CTC head with blank favoured.

    From the default zero bias the head can drift into a blank-free solution
    that emits a phone on every frame; its validation PER then stays near 80%
    for the whole run. A positive blank bias starts it on the blank-dominant
    side, where CTC training normally converges.
    """
    with torch.no_grad():
        head.bias[blank_id] = value


class FrozenXLSRCTC(nn.Module):
    def __init__(self, checkpoint: str = "facebook/wav2vec2-xls-r-300m", revision: str | None = None, num_classes: int = 40, encoder: nn.Module | None = None, hidden_state_layer: int | None = None, normalize_hidden_states: bool = False):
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
        if hidden_state_layer is not None:
            if isinstance(hidden_state_layer, bool) or not isinstance(hidden_state_layer, int) or hidden_state_layer < 1:
                raise ValueError("hidden_state_layer must be a 1-based transformer layer index")
            layer_count = getattr(self.encoder.config, "num_hidden_layers", None)
            if layer_count is not None and hidden_state_layer > int(layer_count):
                raise ValueError(f"hidden_state_layer must be between 1 and {int(layer_count)}")
        self.hidden_state_layer = hidden_state_layer
        # Parameter-free LayerNorm over each frame's features: XLS-R layer scales
        # vary widely, and an unnormalized input lets the linear head drift into
        # poor solutions on some data orders.
        self.normalize_hidden_states = bool(normalize_hidden_states)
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
            if self.hidden_state_layer is None:
                # Preserve the historical default path and its output exactly.
                encoded = self.encoder(input_values=input_values, attention_mask=attention_mask).last_hidden_state
            else:
                output = self.encoder(input_values=input_values, attention_mask=attention_mask, output_hidden_states=True)
                hidden_states = getattr(output, "hidden_states", None)
                if hidden_states is None or self.hidden_state_layer >= len(hidden_states):
                    raise ValueError("Encoder did not return the requested transformer hidden state")
                encoded = hidden_states[self.hidden_state_layer]
        return self.classify_hidden_states(encoded)

    def classify_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the trainable CTC head without executing the frozen encoder."""
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != int(self.encoder.config.hidden_size):
            raise ValueError("Hidden states must have shape [batch, frames, encoder_hidden_size]")
        if self.normalize_hidden_states:
            hidden_states = F.layer_norm(hidden_states, hidden_states.shape[-1:])
        return self.head(hidden_states)

    def output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        fn = getattr(self.encoder, "_get_feat_extract_output_lengths", None)
        if fn is None:
            raise RuntimeError("XLS-R model does not expose its convolutional output-length function")
        return fn(input_lengths)

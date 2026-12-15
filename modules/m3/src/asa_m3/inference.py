"""Audio-only XLS-R inference and M4 contract export."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from .artifacts import PINNED_ENCODERS, XLSR_REVISION, verify_checkpoint_metadata
from .audio import load_canonical_audio
from .checkpoint_io import load_checkpoint_safely
from .export import export_m4
from .m2_audio import verify_m2_audio
from .model import FrozenXLSRCTC, model_options
from .model_validation import verify_local_xlsr_snapshot
from .module_paths import configured_xlsr_dir, resolve_m3_local_path
from .timing import frame_intervals
from .training import validate_checkpoint_provenance

log = logging.getLogger("asa_m3.inference")


def is_finetuned_config(model: dict) -> bool:
    """A v3 checkpoint trains (part of) the encoder: ``encoder_frozen: false`` or top layers."""
    top_layers = model.get("trainable_top_layers")
    return model.get("encoder_frozen") is False or (
        isinstance(top_layers, int) and not isinstance(top_layers, bool) and top_layers > 0
    )


def _validate_inference_config(state: dict, inventory, config: dict, revision: str) -> None:
    model = config.get("model")
    audio = config.get("audio")
    if not isinstance(model, dict) or not isinstance(audio, dict):
        raise ValueError("Checkpoint training config is missing its model or audio settings")
    finetuned = is_finetuned_config(model)
    # The default (frozen) checkpoints use exactly the pinned XLS-R; a fine-tuned encoder must
    # start from one of the pinned snapshots and run on that same snapshot.
    allowed = set(PINNED_ENCODERS) if finetuned else {XLSR_REVISION}
    if revision not in allowed or model.get("revision") != revision:
        raise ValueError("Checkpoint runtime revision differs from the pinned XLS-R revision")
    if (not finetuned and model.get("encoder_frozen") is not True) or model.get("num_classes") != 40 or model.get("blank_id") != 0:
        raise ValueError("Checkpoint config must declare a frozen 40-class CTC head with blank ID 0")
    if audio.get("sample_rate") != 16000 or audio.get("mono") is not True or audio.get("max_duration_seconds") is not None:
        raise ValueError("Checkpoint audio preprocessing config does not match canonical 16 kHz mono audio")
    if inventory.num_classes != 40 or inventory.blank_id != 0 or state.get("class_order") != inventory.class_order:
        raise ValueError("Checkpoint class ordering differs from the active M2 phone inventory")
    if state.get("num_classes") != 40 or state.get("ctc_blank_id") != 0:
        raise ValueError("Checkpoint provenance does not declare 40 output classes and CTC blank ID 0")
    if state.get("hidden_size") != 1024:
        raise ValueError("Checkpoint provenance does not declare the XLS-R 300M hidden size of 1024")
    if state.get("requested_model_revision") != revision or state.get("resolved_model_revision") != revision:
        raise ValueError("Checkpoint provenance does not match the pinned XLS-R revision")
    if finetuned:
        if not isinstance(state.get("encoder"), dict):
            raise ValueError("Fine-tuned checkpoint is missing its encoder state dictionary")
        name = model.get("model_name_or_path")
        if name is not None and not PINNED_ENCODERS[revision][0].endswith(
            Path(str(name)).name
        ):
            raise ValueError(
                f"Checkpoint model_name_or_path {name!r} is not the pinned encoder "
                f"{PINNED_ENCODERS[revision][0]} of revision {revision}"
            )


def load_ctc_head(state: dict, model: FrozenXLSRCTC, inventory) -> None:
    """Load the stored head only after checking its M2 column ordering and dimensions."""
    if model.head.out_features != 40 or state.get("num_classes") != 40 or state.get("ctc_blank_id") != 0:
        raise ValueError("Checkpoint and runtime CTC head must use 40 classes with blank ID 0")
    if state.get("class_order") != inventory.class_order:
        raise ValueError("Checkpoint class order differs from the active M2 phone inventory")
    head = state.get("head")
    if not isinstance(head, dict):
        raise ValueError("Checkpoint is missing its CTC head state dictionary")
    model.head.load_state_dict(head, strict=True)
    if model.head.weight.shape != (40, 1024) or model.head.bias.shape != (40,):
        raise ValueError("Loaded CTC head must have weight [40,1024] and bias [40]")


def load_finetuned_encoder(state: dict, model: FrozenXLSRCTC) -> None:
    """Replace the pretrained encoder weights with a v3 checkpoint's fine-tuned ones (strict)."""
    encoder = state.get("encoder")
    if not isinstance(encoder, dict):
        raise ValueError("Fine-tuned checkpoint is missing its encoder state dictionary")
    # Checkpoints may store float16 weights; the runtime model starts in float32.
    model.encoder.load_state_dict(
        {k: v.float() if torch.is_floating_point(v) else v for k, v in encoder.items()}, strict=True
    )


def resolve_temperature(config: dict, explicit: float | None = None) -> float:
    """Posterior temperature T: argument, else ASA_M3_TEMPERATURE, else the checkpoint, else 1."""
    value: object = explicit
    if value is None:
        configured = os.environ.get("ASA_M3_TEMPERATURE", "").strip()
        value = float(configured) if configured else config.get("model", {}).get("temperature", 1.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Temperature must be a number; got {value!r}")
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"Temperature must be a finite value > 0; got {value!r}")
    return float(value)


def resolve_dtype(device: str, requested: str | None = None) -> torch.dtype:
    """float32 by default; ``fp16`` (argument or ASA_M3_DTYPE) only on CUDA."""
    name = (requested or os.environ.get("ASA_M3_DTYPE") or "fp32").strip().lower()
    if name not in {"fp32", "fp16"}:
        raise ValueError("M3 dtype must be 'fp32' or 'fp16'")
    if name == "fp16" and device != "cuda":
        log.warning("ASA_M3_DTYPE=fp16 needs CUDA; running %s inference in float32", device)
        return torch.float32
    return torch.float16 if name == "fp16" else torch.float32


class M3Predictor:
    """The selected checkpoint loaded once (encoder, head, inventory, provenance).

    ``predict_many`` reuses the loaded model for every call, so a service keeps it in memory
    instead of re-reading XLS-R per request. Calls are serialised by an internal lock: one
    forward pass at a time, so concurrent requests cannot race on the model or multiply its
    peak memory.
    """

    def __init__(
        self,
        checkpoint: Path,
        inventory,
        model_name: str,
        revision: str | None = None,
        xlsr_dir: Path | None = None,
        device: str | None = None,
        *,
        dtype: str | None = None,
        temperature: float | None = None,
    ) -> None:
        checkpoint = resolve_m3_local_path(checkpoint)
        self.inventory = inventory
        self.verified_checkpoint = verify_checkpoint_metadata(checkpoint, inventory)
        self.state = state = load_checkpoint_safely(checkpoint)
        config = state.get("config")
        if not isinstance(config, dict):
            raise ValueError("Checkpoint is missing its original full training config")
        self.config = config
        validate_checkpoint_provenance(state, inventory, config)
        model_config = config.get("model") if isinstance(config.get("model"), dict) else {}
        self.finetuned = is_finetuned_config(model_config)
        default_revision = model_config.get("revision") if self.finetuned else XLSR_REVISION
        runtime_revision = revision or os.environ.get("ASA_M3_MODEL_REVISION") or default_revision
        _validate_inference_config(state, inventory, config, runtime_revision)
        self.metadata = metadata = self.verified_checkpoint["metadata"]
        if metadata.get("fold_id") != self.verified_checkpoint["fold"] or metadata.get("seed") != self.verified_checkpoint["seed"]:
            raise ValueError("Checkpoint fold/seed identity differs from its metadata path")
        if self.finetuned and metadata.get("encoder_frozen") is not False:
            raise ValueError("Fine-tuned checkpoint config disagrees with its metadata (encoder_frozen)")
        self.model_name = (
            str(model_config.get("model_name_or_path") or PINNED_ENCODERS[runtime_revision][0])
            if self.finetuned
            else model_name
        )
        self.temperature = resolve_temperature(config, temperature)

        self.xlsr_dir = runtime_xlsr_dir = configured_xlsr_dir(xlsr_dir)
        verify_local_xlsr_snapshot(runtime_xlsr_dir, runtime_revision)
        model = FrozenXLSRCTC(
            str(runtime_xlsr_dir), runtime_revision, inventory.num_classes, **model_options(config["model"])
        )
        validate_checkpoint_provenance(state, inventory, config, model, encoder_path=runtime_xlsr_dir)
        if self.finetuned:
            load_finetuned_encoder(state, model)
        load_ctc_head(state, model, inventory)

        selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if selected_device not in {"cpu", "cuda"}:
            raise ValueError("Inference device must be 'cpu' or 'cuda'")
        if selected_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self.device = torch.device(selected_device)
        self.dtype = resolve_dtype(selected_device, dtype)
        model.to(self.device)
        if self.dtype != torch.float32:
            model.to(dtype=self.dtype)
        self.model = model.eval()
        self._lock = threading.Lock()

    def describe(self) -> dict[str, object]:
        """What is loaded, for service health reports."""
        return {
            "checkpoint_sha256": self.verified_checkpoint["sha256"],
            "checkpoint_fold": self.verified_checkpoint["fold"],
            "checkpoint_seed": self.verified_checkpoint["seed"],
            "model_name": self.model_name,
            "encoder_revision": self.state.get("resolved_model_revision"),
            "encoder_finetuned": self.finetuned,
            "device": str(self.device),
            "dtype": str(self.dtype).removeprefix("torch."),
            "temperature": self.temperature,
        }

    def warm_up(self, seconds: float = 0.5) -> None:
        """One forward pass on silence, so the first request does not pay one-time setup."""
        silence = torch.zeros(1, int(16000 * seconds), device=self.device, dtype=self.dtype)
        with self._lock, torch.inference_mode():
            self.model(silence)

    def predict_one(
        self,
        audio_path: Path,
        sample_id: str,
        speaker_id: str | None,
        output_dir: Path,
        m2_corpus_manifest: Path,
    ) -> tuple[Path, Path]:
        return self.predict_many([(audio_path, sample_id)], speaker_id, output_dir, m2_corpus_manifest)[0]

    def predict_many(
        self,
        samples: Sequence[tuple[Path, str]],
        speaker_id: str | None,
        output_dir: Path,
        m2_corpus_manifest: Path,
    ) -> list[tuple[Path, Path]]:
        if not samples:
            raise ValueError("predict_many needs at least one (audio, sample_id) pair")
        verified_audio = [
            (sample_id, *verify_m2_audio(m2_corpus_manifest, sample_id, audio_path, speaker_id))
            for audio_path, sample_id in samples
        ]
        with self._lock:
            return [
                _predict_one(
                    self.model, self.device, self.config, self.state, self.metadata,
                    self.verified_checkpoint, self.inventory, output_dir, self.model_name, sample_id,
                    canonical_audio, canonical_hash, manifest_hash, resolved_speaker_id,
                    temperature=self.temperature, finetuned=self.finetuned,
                )
                for sample_id, canonical_audio, canonical_hash, manifest_hash, resolved_speaker_id in verified_audio
            ]


def predict(
    audio_path: Path,
    sample_id: str,
    speaker_id: str | None,
    checkpoint: Path,
    inventory,
    output_dir: Path,
    model_name: str,
    m2_corpus_manifest: Path,
    revision: str | None = None,
    xlsr_dir: Path | None = None,
    device: str | None = None,
) -> tuple[Path, Path]:
    return predict_many(
        [(audio_path, sample_id)], speaker_id, checkpoint, inventory, output_dir, model_name,
        m2_corpus_manifest, revision=revision, xlsr_dir=xlsr_dir, device=device,
    )[0]


def predict_many(
    samples: Sequence[tuple[Path, str]],
    speaker_id: str | None,
    checkpoint: Path,
    inventory,
    output_dir: Path,
    model_name: str,
    m2_corpus_manifest: Path,
    revision: str | None = None,
    xlsr_dir: Path | None = None,
    device: str | None = None,
) -> list[tuple[Path, Path]]:
    """Run ``predict`` for several samples of one M2 corpus, loading XLS-R and the head once."""
    if not samples:
        raise ValueError("predict_many needs at least one (audio, sample_id) pair")
    predictor = M3Predictor(
        checkpoint, inventory, model_name, revision=revision, xlsr_dir=xlsr_dir, device=device
    )
    return predictor.predict_many(samples, speaker_id, output_dir, m2_corpus_manifest)


def _predict_one(
    model: FrozenXLSRCTC,
    target: torch.device,
    config: dict,
    state: dict,
    metadata: dict,
    verified_checkpoint: dict,
    inventory,
    output_dir: Path,
    model_name: str,
    sample_id: str,
    canonical_audio: Path,
    canonical_hash: str,
    manifest_hash: str,
    resolved_speaker_id: str,
    *,
    temperature: float = 1.0,
    finetuned: bool = False,
) -> tuple[Path, Path]:
    audio, sample_rate = load_canonical_audio(canonical_audio, config["audio"]["sample_rate"])
    input_values = torch.from_numpy(audio).unsqueeze(0).to(target)
    weight_dtype = next(model.parameters()).dtype
    if weight_dtype != input_values.dtype:  # float16 inference on CUDA
        input_values = input_values.to(dtype=weight_dtype)
    with torch.inference_mode():
        logits = model(input_values)[0]
    if logits.ndim != 2 or logits.shape[-1] != 40 or not torch.isfinite(logits).all():
        raise ValueError("Model output must be finite logits shaped [T,40]")
    expected_frames = int(model.output_lengths(torch.tensor([len(audio)], device=target))[0])
    if logits.shape[0] != expected_frames:
        raise ValueError(f"Encoder emitted {logits.shape[0]} frames; model config predicts {expected_frames}")
    logits = logits.float()
    if temperature != 1.0:  # post-hoc temperature scaling: softmax(logits / T)
        logits = logits / temperature
    probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Softmax output contains non-finite or non-normalized frame probabilities")
    starts, ends, centers = frame_intervals(len(probabilities), len(audio), sample_rate, model.encoder.config)
    if len(starts) != len(probabilities):
        raise ValueError("Frame timing dropped encoder frames")
    paths = export_m4(
        sample_id,
        resolved_speaker_id,
        canonical_audio,
        sample_rate,
        probabilities,
        starts,
        ends,
        inventory,
        output_dir,
        model_name,
        state["resolved_model_revision"],
        {
            "canonical_audio_sha256": canonical_hash,
            "m2_corpus_manifest_sha256": manifest_hash,
            "canonical_audio_path": str(canonical_audio),
            "m2_sample_id": sample_id,
            "frame_centers_seconds": centers.tolist(),
        },
        {
            "checkpoint_sha256": verified_checkpoint["sha256"],
            "checkpoint_fold": verified_checkpoint["fold"],
            "checkpoint_seed": verified_checkpoint["seed"],
            "held_out_speaker": metadata.get("held_out_speaker"),
            "hidden_state_layer": config["model"].get("hidden_state_layer"),
            "resolved_model_revision": state.get("resolved_model_revision"),
            # Recorded only when used, so default exports stay byte-identical.
            **({"encoder_finetuned": True} if finetuned else {}),
            **({"temperature": temperature} if temperature != 1.0 else {}),
        },
    )
    exported = json.loads(paths[0].read_text(encoding="utf-8"))
    if exported.get("audio_sha256") != canonical_hash:
        raise ValueError("Audio changed during inference/export; M3 evidence hash differs from the verified M2 WAV")
    return paths

"""Audio-only XLS-R inference and M4 contract export."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from .artifacts import XLSR_REVISION, verify_checkpoint_metadata
from .audio import load_canonical_audio
from .checkpoint_io import load_checkpoint_safely
from .export import export_m4
from .m2_audio import verify_m2_audio
from .model import FrozenXLSRCTC, model_options
from .model_validation import verify_local_xlsr_snapshot
from .module_paths import configured_xlsr_dir, resolve_m3_local_path
from .timing import frame_intervals
from .training import validate_checkpoint_provenance


def _validate_inference_config(state: dict, inventory, config: dict, revision: str) -> None:
    model = config.get("model")
    audio = config.get("audio")
    if not isinstance(model, dict) or not isinstance(audio, dict):
        raise ValueError("Checkpoint training config is missing its model or audio settings")
    if revision != XLSR_REVISION or model.get("revision") != XLSR_REVISION:
        raise ValueError("Checkpoint runtime revision differs from the pinned XLS-R revision")
    if model.get("encoder_frozen") is not True or model.get("num_classes") != 40 or model.get("blank_id") != 0:
        raise ValueError("Checkpoint config must declare a frozen 40-class CTC head with blank ID 0")
    if audio.get("sample_rate") != 16000 or audio.get("mono") is not True or audio.get("max_duration_seconds") is not None:
        raise ValueError("Checkpoint audio preprocessing config does not match canonical 16 kHz mono audio")
    if inventory.num_classes != 40 or inventory.blank_id != 0 or state.get("class_order") != inventory.class_order:
        raise ValueError("Checkpoint class ordering differs from the active M2 phone inventory")
    if state.get("num_classes") != 40 or state.get("ctc_blank_id") != 0:
        raise ValueError("Checkpoint provenance does not declare 40 output classes and CTC blank ID 0")
    if state.get("hidden_size") != 1024:
        raise ValueError("Checkpoint provenance does not declare the XLS-R 300M hidden size of 1024")
    if state.get("requested_model_revision") != XLSR_REVISION or state.get("resolved_model_revision") != XLSR_REVISION:
        raise ValueError("Checkpoint provenance does not match the pinned XLS-R revision")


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
    checkpoint = resolve_m3_local_path(checkpoint)
    verified_checkpoint = verify_checkpoint_metadata(checkpoint, inventory)
    state = load_checkpoint_safely(checkpoint)
    config = state.get("config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing its original full training config")
    validate_checkpoint_provenance(state, inventory, config)
    runtime_revision = revision or os.environ.get("ASA_M3_MODEL_REVISION") or XLSR_REVISION
    _validate_inference_config(state, inventory, config, runtime_revision)
    metadata = verified_checkpoint["metadata"]
    if metadata.get("fold_id") != verified_checkpoint["fold"] or metadata.get("seed") != verified_checkpoint["seed"]:
        raise ValueError("Checkpoint fold/seed identity differs from its metadata path")

    runtime_xlsr_dir = configured_xlsr_dir(xlsr_dir)
    verify_local_xlsr_snapshot(runtime_xlsr_dir, runtime_revision)
    verified_audio = [
        (sample_id, *verify_m2_audio(m2_corpus_manifest, sample_id, audio_path, speaker_id))
        for audio_path, sample_id in samples
    ]
    model = FrozenXLSRCTC(
        str(runtime_xlsr_dir), runtime_revision, inventory.num_classes, **model_options(config["model"])
    )
    validate_checkpoint_provenance(state, inventory, config, model, encoder_path=runtime_xlsr_dir)
    load_ctc_head(state, model, inventory)

    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if selected_device not in {"cpu", "cuda"}:
        raise ValueError("Inference device must be 'cpu' or 'cuda'")
    if selected_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    target = torch.device(selected_device)
    model.to(target).eval()
    return [
        _predict_one(
            model, target, config, state, metadata, verified_checkpoint, inventory, output_dir,
            model_name, sample_id, canonical_audio, canonical_hash, manifest_hash, resolved_speaker_id,
        )
        for sample_id, canonical_audio, canonical_hash, manifest_hash, resolved_speaker_id in verified_audio
    ]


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
) -> tuple[Path, Path]:
    audio, sample_rate = load_canonical_audio(canonical_audio, config["audio"]["sample_rate"])
    input_values = torch.from_numpy(audio).unsqueeze(0).to(target)
    with torch.inference_mode():
        logits = model(input_values)[0]
    if logits.ndim != 2 or logits.shape[-1] != 40 or not torch.isfinite(logits).all():
        raise ValueError("Model output must be finite logits shaped [T,40]")
    expected_frames = int(model.output_lengths(torch.tensor([len(audio)], device=target))[0])
    if logits.shape[0] != expected_frames:
        raise ValueError(f"Encoder emitted {logits.shape[0]} frames; model config predicts {expected_frames}")
    probabilities = torch.softmax(logits.float(), dim=-1).cpu().numpy()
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
        },
    )
    exported = json.loads(paths[0].read_text(encoding="utf-8"))
    if exported.get("audio_sha256") != canonical_hash:
        raise ValueError("Audio changed during inference/export; M3 evidence hash differs from the verified M2 WAV")
    return paths

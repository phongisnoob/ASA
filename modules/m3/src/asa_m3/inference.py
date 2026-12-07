"""Audio-only XLS-R inference and M4 contract export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .audio import load_canonical_audio
from .export import export_m4
from .model import FrozenXLSRCTC
from .m2_audio import verify_m2_audio
from .timing import frame_intervals
from .training import validate_checkpoint_provenance


def predict(audio_path: Path, sample_id: str, speaker_id: str | None, checkpoint: Path, inventory, output_dir: Path, model_name: str, m2_corpus_manifest: Path, revision: str | None = None) -> tuple[Path, Path]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config=state.get("config")
    if not isinstance(config,dict):raise ValueError("Checkpoint is missing its full training config")
    validate_checkpoint_provenance(state,inventory,config)
    canonical_audio,canonical_hash,manifest_hash=verify_m2_audio(m2_corpus_manifest,sample_id,audio_path)
    config = state["config"]; model_cfg = config["model"]
    resolved_revision=state.get("resolved_model_revision") or revision or model_cfg.get("revision")
    layer=model_cfg.get("hidden_state_layer")
    model=(FrozenXLSRCTC(model_cfg["checkpoint"],resolved_revision,inventory.num_classes,hidden_state_layer=layer) if layer is not None else FrozenXLSRCTC(model_cfg["checkpoint"],resolved_revision,inventory.num_classes))
    validate_checkpoint_provenance(state,inventory,config,model)
    if model.head.out_features!=40 or state.get("class_order")!=inventory.class_order:raise ValueError("Checkpoint class order/output dimension differs from active M2 inventory")
    model.head.load_state_dict(state["head"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device).eval()
    audio, sr = load_canonical_audio(canonical_audio, config["audio"]["sample_rate"])
    input_values=torch.from_numpy(audio).unsqueeze(0).to(device)
    with torch.no_grad(): logits = model(input_values)[0]
    if logits.ndim!=2 or logits.shape[-1]!=40:raise ValueError("Model output class order/dimension is not verified as [T,40]")
    expected_frames=int(model.output_lengths(torch.tensor([len(audio)],device=device))[0])
    if logits.shape[0]!=expected_frames:raise ValueError(f"Encoder emitted {logits.shape[0]} frames; model config predicts {expected_frames}")
    probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    starts,ends,centers=frame_intervals(len(probs),len(audio),sr,model.encoder.config)
    if len(starts)!=len(probs):raise ValueError("Frame timing dropped encoder frames")
    paths=export_m4(sample_id,speaker_id,canonical_audio,sr,probs,starts,ends,inventory,output_dir,state["model_id"],state.get("resolved_model_revision"),{"canonical_audio_sha256":canonical_hash,"m2_corpus_manifest_sha256":manifest_hash,"canonical_audio_path":str(canonical_audio),"m2_sample_id":sample_id,"frame_centers_seconds":centers.tolist()})
    exported=json.loads(paths[0].read_text(encoding="utf-8"))
    if exported.get("audio_sha256")!=canonical_hash:raise ValueError("Audio changed during inference/export; M3 evidence hash differs from the verified M2 WAV")
    return paths

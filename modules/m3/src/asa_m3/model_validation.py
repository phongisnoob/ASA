"""Local-only XLS-R checkpoint provenance and forward validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig

from .audio import load_canonical_audio
from .audio_dataset import sha256_file
from .feature_cache import encoder_checkpoint_fingerprint
from .model import FrozenXLSRCTC
from .timing import convolution_geometry


def validate_local_xlsr(checkpoint: Path, revision: str, inventory, *, audio_path: Path | None = None, report_path: Path | None = None) -> dict:
    checkpoint=checkpoint.resolve()
    manifest_path=checkpoint/"model_manifest.json"
    if not manifest_path.is_file():raise FileNotFoundError(f"Pinned model manifest is missing: {manifest_path}")
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("repo_id")!="facebook/wav2vec2-xls-r-300m" or manifest.get("resolved_revision")!=revision:
        raise ValueError("Local XLS-R repository/revision does not match the requested pinned model")
    weight_path=checkpoint/manifest["checkpoint_file"]
    actual_sha=sha256_file(weight_path)
    if actual_sha!=manifest.get("checkpoint_sha256") or actual_sha!=manifest.get("expected_lfs_sha256"):
        raise ValueError("Local XLS-R checkpoint SHA-256 differs from its pinned model manifest")
    config=AutoConfig.from_pretrained(checkpoint,local_files_only=True)
    if int(config.hidden_size)!=1024:
        raise ValueError(f"Pinned XLS-R hidden size should be 1024; found {config.hidden_size}")
    geometry=convolution_geometry(config)
    model=FrozenXLSRCTC(str(checkpoint),revision,inventory.num_classes)
    encoder_parameters=sum(parameter.numel() for parameter in model.encoder.parameters())
    if any(parameter.requires_grad for parameter in model.encoder.parameters()):raise ValueError("Loaded XLS-R encoder is not frozen")
    if any(not parameter.requires_grad for parameter in model.head.parameters()):raise ValueError("New CTC head contains frozen parameters")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
    if audio_path is None:
        audio=np.zeros(16000,dtype=np.float32);audio[::100]=0.5
        sample_rate=16000;sample_id=None;audio_sha256=None
    else:
        audio_path=audio_path.resolve();audio,sample_rate=load_canonical_audio(audio_path,16000);sample_id=audio_path.stem;audio_sha256=sha256_file(audio_path)
    with torch.inference_mode():
        logits=model(torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0).to(device))[0]
    expected=int(model.output_lengths(torch.tensor([len(audio)],device=device))[0])
    if logits.ndim!=2 or logits.shape[-1]!=inventory.num_classes or len(logits)!=expected or not torch.isfinite(logits).all():
        raise ValueError("XLS-R/CTC forward output failed shape, output-length, or finiteness checks")
    result={"status":"passed","model_id":"facebook/wav2vec2-xls-r-300m","resolved_revision":revision,"checkpoint_path":str(checkpoint),"checkpoint_sha256":actual_sha,"encoder_weight_fingerprint":encoder_checkpoint_fingerprint(checkpoint),"hidden_size":int(model.encoder.config.hidden_size),"encoder_parameter_count":encoder_parameters,"encoder_trainable_parameter_count":sum(p.numel() for p in model.encoder.parameters() if p.requires_grad),"ctc_head_parameter_count":sum(p.numel() for p in model.head.parameters()),"ctc_output_classes":model.head.out_features,"inventory_fingerprint":inventory.fingerprint(),"sample_rate":sample_rate,"sample_id":sample_id,"audio_sha256":audio_sha256,"input_samples":len(audio),"output_frames":len(logits),"expected_output_frames":expected,"conv_stride_samples":geometry.stride_samples,"receptive_field_samples":geometry.receptive_field_samples,"device":str(device),"cuda_peak_memory_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,"finite_logits":True}
    if report_path is not None:
        report_path.parent.mkdir(parents=True,exist_ok=True)
        report_path.write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

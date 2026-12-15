"""Local-only XLS-R checkpoint provenance and forward validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig

from .artifacts import PINNED_ENCODERS, XLSR_MODEL_ID, XLSR_REVISION, XLSR_WEIGHT_SHA256
from .audio import load_canonical_audio
from .audio_dataset import sha256_file
from .feature_cache import encoder_checkpoint_fingerprint
from .model import FrozenXLSRCTC
from .timing import convolution_geometry


def verify_local_xlsr_snapshot(checkpoint: Path, revision: str = XLSR_REVISION) -> dict:
    """Verify a local XLS-R snapshot and every file recorded in its manifest."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    if revision == XLSR_REVISION:  # module globals, so tests can pin their own weights
        model_id, weight_sha256 = XLSR_MODEL_ID, XLSR_WEIGHT_SHA256
    elif revision in PINNED_ENCODERS:  # the v3 fine-tuning base snapshot
        model_id, weight_sha256 = PINNED_ENCODERS[revision]
    else:
        raise ValueError(f"M3 only supports the pinned XLS-R revision {XLSR_REVISION}")
    manifest_path = checkpoint / "model_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Pinned model manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("repo_id") != model_id or manifest.get("resolved_revision") != revision:
        raise ValueError("Local XLS-R repository/revision does not match the pinned model")
    if manifest.get("checkpoint_sha256") != weight_sha256 or manifest.get("expected_lfs_sha256") != weight_sha256:
        raise ValueError("XLS-R model manifest does not contain the pinned pretrained weight SHA-256")
    checkpoint_name = manifest.get("checkpoint_file")
    if not isinstance(checkpoint_name, str) or Path(checkpoint_name).name != checkpoint_name:
        raise ValueError("XLS-R model manifest checkpoint_file must be a plain local filename")
    weight_path = checkpoint / checkpoint_name
    if not weight_path.is_file():
        raise FileNotFoundError(f"Local XLS-R checkpoint weight is missing: {weight_path}")
    actual_weight_sha = sha256_file(weight_path)
    if actual_weight_sha != weight_sha256:
        raise ValueError("Local XLS-R checkpoint SHA-256 differs from the pinned pretrained weight")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("XLS-R model manifest is missing its file inventory")
    for entry in files:
        relative = Path(str(entry.get("path", "")))
        if relative.is_absolute() or ".." in relative.parts or "\\" in str(entry.get("path", "")):
            raise ValueError(f"Unsafe path in XLS-R model manifest: {entry.get('path')!r}")
        path = (checkpoint / relative).resolve()
        if checkpoint not in path.parents or not path.is_file():
            raise FileNotFoundError(f"XLS-R manifest file is missing or outside the snapshot: {relative}")
        actual_sha = actual_weight_sha if relative.as_posix() == checkpoint_name else sha256_file(path)
        if path.stat().st_size != entry.get("size_bytes") or actual_sha != entry.get("sha256"):
            raise ValueError(f"XLS-R file differs from model manifest: {relative}")
    config_path = checkpoint / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"XLS-R config.json is missing: {config_path}")
    config_data = json.loads(config_path.read_text(encoding="utf-8"))
    if config_data.get("model_type") != "wav2vec2" or int(config_data.get("hidden_size", 0)) != 1024:
        raise ValueError("Pinned XLS-R model must be wav2vec2 with hidden size 1024")
    preprocessor_path = checkpoint / "preprocessor_config.json"
    if not preprocessor_path.is_file():
        raise FileNotFoundError(f"XLS-R preprocessor_config.json is missing: {preprocessor_path}")
    preprocessor = json.loads(preprocessor_path.read_text(encoding="utf-8"))
    if preprocessor.get("sampling_rate") != 16000:
        raise ValueError("Pinned XLS-R preprocessing configuration must declare 16 kHz audio")
    return {
        "model_id": model_id,
        "resolved_revision": revision,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": weight_sha256,
        "hidden_size": 1024,
        "sample_rate": 16000,
        "manifest_path": str(manifest_path),
    }


def validate_local_xlsr(checkpoint: Path, revision: str, inventory, *, audio_path: Path | None = None, report_path: Path | None = None) -> dict:
    checkpoint=Path(checkpoint).resolve()
    snapshot=verify_local_xlsr_snapshot(checkpoint, revision)
    actual_sha=snapshot["checkpoint_sha256"]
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

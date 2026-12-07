"""Hash-bound disk cache for frozen XLS-R hidden representations."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel

from .audio import AUDIO_PREPROCESSING_FINGERPRINT, load_canonical_audio
from .timing import convolution_geometry, frame_intervals


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encoder_checkpoint_fingerprint(checkpoint: Path) -> str:
    """Fingerprint the exact local encoder weight files consumed for extraction."""
    weight_files = sorted(p for p in checkpoint.glob("*.bin") if p.is_file()) + sorted(p for p in checkpoint.glob("*.safetensors") if p.is_file())
    if not weight_files:
        raise FileNotFoundError(f"No checkpoint weights under {checkpoint}")
    weight_hashes = {p.name: _sha256(p) for p in weight_files}
    return hashlib.sha256(json.dumps(weight_hashes, sort_keys=True).encode()).hexdigest()


def extract_frozen_features(canonical_manifest: Path, checkpoint: Path, revision: str, cache_dir: Path, preprocessing_fingerprint: str, device: str | None = None, *, hidden_state_layer: int | None = None, encoder_model: torch.nn.Module | None = None) -> dict:
    """Extract each canonical WAV once using the same normalization as train/inference."""
    if preprocessing_fingerprint != AUDIO_PREPROCESSING_FINGERPRINT:
        raise ValueError("Feature cache preprocessing fingerprint must match shared load_audio() normalization")
    with canonical_manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Feature extraction requires a canonical audio manifest")
    if encoder_model is None:
        model_manifest_path=checkpoint/"model_manifest.json"
        if not model_manifest_path.is_file():raise FileNotFoundError(f"Pinned XLS-R model manifest is missing: {model_manifest_path}")
        model_manifest=json.loads(model_manifest_path.read_text(encoding="utf-8"))
        if model_manifest.get("repo_id")!="facebook/wav2vec2-xls-r-300m" or model_manifest.get("resolved_revision")!=revision:
            raise ValueError("Feature extraction revision does not match the locally pinned XLS-R model manifest")
        pinned_weight=checkpoint/model_manifest["checkpoint_file"]
        pinned_sha=_sha256(pinned_weight)
        if pinned_sha!=model_manifest.get("checkpoint_sha256") or pinned_sha!=model_manifest.get("expected_lfs_sha256"):
            raise ValueError("Local XLS-R weight hash differs from the model manifest")
    model = (encoder_model or AutoModel.from_pretrained(checkpoint, local_files_only=True)).eval()
    model.requires_grad_(False)
    if hidden_state_layer is not None:
        if isinstance(hidden_state_layer, bool) or not isinstance(hidden_state_layer, int) or hidden_state_layer < 1:
            raise ValueError("hidden_state_layer must be a 1-based transformer layer index")
        layer_count = getattr(model.config, "num_hidden_layers", None)
        if layer_count is not None and hidden_state_layer > int(layer_count):
            raise ValueError(f"hidden_state_layer must be between 1 and {int(layer_count)}")
    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(selected_device)
    checkpoint_fingerprint = encoder_checkpoint_fingerprint(checkpoint)
    cache_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    fallback_attempts = []
    extracted = reused = 0
    start = time.perf_counter()
    per_speaker={}
    for row in rows:
        speaker=row["speaker_id"]
        per_speaker.setdefault(speaker,{"eligible_utterances":0,"extracted":0,"reused":0,"failed":0,"total_feature_frames":0,"cache_bytes":0,"elapsed_seconds":0.0})
        per_speaker[speaker]["eligible_utterances"]+=1
    gpu_tracking_device=selected_device if selected_device.type=="cuda" else None
    if gpu_tracking_device is not None:torch.cuda.reset_peak_memory_stats(gpu_tracking_device)
    geometry = convolution_geometry(model.config)
    for row in rows:
        item_start=time.perf_counter()
        sample_id = row["sample_id"]
        speaker_report=per_speaker[row["speaker_id"]]
        path = Path(row["audio_path"])
        expected_hash = row.get("audio_sha256", "")
        try:
            if not path.is_file():
                raise FileNotFoundError(path)
            actual_hash = _sha256(path)
            if not expected_hash or actual_hash != expected_hash:
                raise ValueError("canonical audio SHA-256 mismatch")
            audio, sample_rate = load_canonical_audio(path, 16000)
            if sample_rate != 16000:
                raise ValueError(f"expected 16 kHz audio; found {sample_rate} Hz")
            cache = cache_dir / f"{sample_id}.npz"
            meta_path = cache_dir / f"{sample_id}.json"
            expected_meta = {"cache_version": 2, "sample_id": sample_id, "speaker_id": row["speaker_id"], "audio_sha256": actual_hash, "model_revision": revision, "checkpoint_fingerprint": checkpoint_fingerprint, "audio_preprocessing_fingerprint": preprocessing_fingerprint, "selected_hidden_state_layer": hidden_state_layer, "sample_rate": sample_rate, "hidden_dimension": int(model.config.hidden_size), "frame_stride_samples": geometry.stride_samples, "receptive_field_samples": geometry.receptive_field_samples, "feature_shape_convention": "[frames, hidden_size]", "frame_timing_type": "receptive_field_intervals_with_center"}
            if cache.is_file() and meta_path.is_file():
                old = json.loads(meta_path.read_text(encoding="utf-8"))
                if all(old.get(key) == value for key, value in expected_meta.items()):
                    with np.load(cache, allow_pickle=False) as stored:
                        feat = stored["features"]
                        old_starts, old_ends = stored["frame_start_seconds"], stored["frame_end_seconds"]
                    if feat.ndim == 2 and feat.shape[1] == expected_meta["hidden_dimension"] and old.get("feature_shape") == list(feat.shape) and old.get("cache_file_sha256") == _sha256(cache):
                        expected_frames = int(model._get_feat_extract_output_lengths(torch.tensor([len(audio)])).item())
                        starts, ends, centers = frame_intervals(expected_frames, len(audio), sample_rate, model.config)
                        old_centers=np.asarray(old.get("frame_centers_seconds", []),dtype=np.float64)
                        if len(feat) == expected_frames and old_starts.shape == starts.shape and old_ends.shape == ends.shape and old_centers.shape == centers.shape and np.allclose(old_starts, starts, atol=1e-9, rtol=0) and np.allclose(old_ends, ends, atol=1e-9, rtol=0) and np.allclose(old_centers, centers, atol=1e-9, rtol=0):
                            reused += 1
                            speaker_report["reused"]+=1
                            speaker_report["total_feature_frames"]+=int(len(feat))
                            speaker_report["cache_bytes"]+=cache.stat().st_size+meta_path.stat().st_size
                            speaker_report["elapsed_seconds"]+=time.perf_counter()-item_start
                            continue
            values = torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0).to(selected_device)
            try:
                with torch.inference_mode():
                    if hidden_state_layer is None:
                        features = model(input_values=values).last_hidden_state[0].float().cpu().numpy()
                    else:
                        output = model(input_values=values, output_hidden_states=True)
                        hidden_states = getattr(output, "hidden_states", None)
                        if hidden_states is None or hidden_state_layer >= len(hidden_states):
                            raise ValueError("Encoder did not return the requested transformer hidden state")
                        features = hidden_states[hidden_state_layer][0].float().cpu().numpy()
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if selected_device.type != "cuda" or "out of memory" not in str(exc).lower():
                    raise
                fallback_attempts.append({"sample_id": sample_id, "device": "cuda", "reason": str(exc), "fallback": "cpu"})
                torch.cuda.empty_cache()
                model.to("cpu")
                selected_device = torch.device("cpu")
                values = values.cpu()
                with torch.inference_mode():
                    if hidden_state_layer is None:
                        features = model(input_values=values).last_hidden_state[0].float().numpy()
                    else:
                        output = model(input_values=values, output_hidden_states=True)
                        hidden_states = getattr(output, "hidden_states", None)
                        if hidden_states is None or hidden_state_layer >= len(hidden_states):
                            raise ValueError("Encoder did not return the requested transformer hidden state")
                        features = hidden_states[hidden_state_layer][0].float().numpy()
            expected_frames = int(model._get_feat_extract_output_lengths(torch.tensor([len(audio)])).item())
            if features.shape[0] != expected_frames:
                raise ValueError(f"model emitted {features.shape[0]} frames but convolution config predicts {expected_frames}")
            if not np.isfinite(features).all():
                raise ValueError("non-finite frozen encoder features")
            starts, ends, centers = frame_intervals(features.shape[0], len(audio), sample_rate, model.config)
            np.savez_compressed(cache, features=features.astype(np.float32), frame_start_seconds=starts, frame_end_seconds=ends)
            expected_meta.update({"feature_shape": list(features.shape), "output_frame_count": int(features.shape[0]), "frame_centers_seconds": centers.tolist(), "duration_seconds": len(audio) / sample_rate, "cache_file_sha256": _sha256(cache)})
            meta_path.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")
            extracted += 1
            speaker_report["extracted"]+=1
            speaker_report["total_feature_frames"]+=int(features.shape[0])
            speaker_report["cache_bytes"]+=cache.stat().st_size+meta_path.stat().st_size
            speaker_report["elapsed_seconds"]+=time.perf_counter()-item_start
        except Exception as exc:
            failed.append({"sample_id": sample_id, "audio_path": str(path), "reason": f"{type(exc).__name__}: {exc}"})
            speaker_report["failed"]+=1
            speaker_report["elapsed_seconds"]+=time.perf_counter()-item_start
    for summary in per_speaker.values():
        summary["average_seconds_per_utterance"]=summary["elapsed_seconds"]/max(1,summary["eligible_utterances"])
    representation = {"model_revision": revision, "checkpoint_fingerprint": checkpoint_fingerprint, "audio_preprocessing_fingerprint": preprocessing_fingerprint, "selected_hidden_state_layer": hidden_state_layer}
    representation_fingerprint = hashlib.sha256(json.dumps(representation, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    report = {"cache_version": 2, "canonical_manifest": str(canonical_manifest.resolve()), "canonical_manifest_sha256": _sha256(canonical_manifest), "model_repo_id":"facebook/wav2vec2-xls-r-300m", "model_revision": revision, "checkpoint_fingerprint": checkpoint_fingerprint, "audio_preprocessing_fingerprint": preprocessing_fingerprint, "selected_hidden_state_layer": hidden_state_layer, "experiment_label": "experimental" if hidden_state_layer is not None else "baseline", "feature_representation_fingerprint": representation_fingerprint, "device": str(selected_device), "fallback_attempts": fallback_attempts, "gpu_peak_memory_bytes":torch.cuda.max_memory_allocated(gpu_tracking_device) if gpu_tracking_device is not None else None, "elapsed_seconds": time.perf_counter() - start, "total_feature_frames":sum(s["total_feature_frames"] for s in per_speaker.values()), "total_cache_bytes":sum(s["cache_bytes"] for s in per_speaker.values()), "per_speaker":per_speaker, "extracted": extracted, "reused": reused, "failed": failed, "status": "complete" if not failed else "partial_with_failures"}
    (cache_dir / "extraction_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if failed:
        raise RuntimeError(f"Feature extraction failed for {len(failed)} sample(s); see {cache_dir / 'extraction_report.json'}")
    return report

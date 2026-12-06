"""Reusable, testable helpers for running ASA M3 training on Google Colab."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml


BYTES_PER_FLOAT32 = 4
XLSR_HIDDEN_SIZE = 1024
XLSR_FRAMES_PER_SECOND = 50
PINNED_XLSR_MODEL_ID = "facebook/wav2vec2-xls-r-300m"
PINNED_XLSR_REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"
PINNED_XLSR_WEIGHT_SHA256 = "d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0"
VIETNAMESE_SPEAKERS = ("HQTV", "PNV", "THV", "TLV")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _existing_parent(path: Path) -> Path:
    current = path.resolve()
    while not current.exists() and current.parent != current:
        current = current.parent
    return current


def inspect_environment(
    *,
    min_python: tuple[int, int] = (3, 12),
    work_dir: Path = Path("/content"),
    drive_dir: Path = Path("/content/drive/MyDrive"),
) -> dict[str, Any]:
    """Inspect Python version, GPU, disk space, and Google Drive mount status."""
    py_ver = sys.version_info[:3]
    py_ok = (py_ver[0], py_ver[1]) >= min_python
    cuda_available = torch.cuda.is_available()
    gpu_info: dict[str, Any] = {"available": cuda_available}
    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        gpu_info.update({
            "name": torch.cuda.get_device_name(0),
            "vram_gb": round(props.total_memory / (1024 ** 3), 2),
            "torch_cuda_version": torch.version.cuda,
        })

    local_usage = shutil.disk_usage(_existing_parent(work_dir))
    drive_mounted = drive_dir.exists()
    drive_usage = shutil.disk_usage(_existing_parent(drive_dir)) if drive_mounted else None

    result: dict[str, Any] = {
        "python_version": platform.python_version(),
        "python_meets_m3_requirement": py_ok,
        "required_python": f">={min_python[0]}.{min_python[1]}",
        "gpu": gpu_info,
        "work_disk_free_gb": round(local_usage.free / (1024 ** 3), 2),
        "drive_mounted": drive_mounted,
        "drive_disk_free_gb": round(drive_usage.free / (1024 ** 3), 2) if drive_usage else None,
    }
    if not py_ok:
        result["recommendation"] = (
            "Python hien tai thap hon >=3.12 trong modules/m3/pyproject.toml. "
            "Khong ha yeu cau pyproject.toml; hay tao moi truong Python 3.12 rieng bang uv "
            "(vi du: `uv venv --python 3.12 /content/venv-m3`) va cai goi vao do. "
            "Rui ro: moi truong /content bi xoa khi mat phien Colab, can cai lai khi khoi dong lai, "
            "va phai chon dung torch khop CUDA."
        )
    return result


def parse_requirements(requirements_path: Path) -> list[str]:
    """Return non-empty, non-comment requirement lines from requirements-ci.txt."""
    lines = []
    for raw in requirements_path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    return lines


def _parse_version_tuple(version_str: str) -> tuple[int, ...]:
    core = version_str.split("+", 1)[0]
    parts = []
    for token in core.split("."):
        match = re.match(r"(\d+)", token)
        if not match:
            break
        parts.append(int(match.group(1)))
    return tuple(parts)


def evaluate_torch_compatibility(
    requirements_path: Path,
    *,
    installed_torch: str | None = None,
    installed_cuda: str | None = None,
    cuda_available: bool | None = None,
    min_torch: tuple[int, int] = (2, 2),
) -> dict[str, Any]:
    """Decide whether to keep Colab's torch+CUDA or install a CUDA-matched build."""
    reqs = parse_requirements(requirements_path)
    pinned_torch = next((r for r in reqs if re.match(r"^torch\s*[=<>!~]", r, re.IGNORECASE)), "torch==2.11.0")
    non_torch_reqs = [r for r in reqs if not re.match(r"^torch\s*([=<>!~]|$)", r, re.IGNORECASE)]

    current_ver = installed_torch if installed_torch is not None else torch.__version__
    current_cuda = installed_cuda if installed_cuda is not None else torch.version.cuda
    has_cuda = cuda_available if cuda_available is not None else torch.cuda.is_available()
    parsed = _parse_version_tuple(current_ver)

    meets_min = len(parsed) >= 2 and (parsed[0], parsed[1]) >= min_torch
    if meets_min and has_cuda and current_cuda:
        action = "keep_colab_torch"
        reason = (
            f"Giu torch hien co ({current_ver}, CUDA {current_cuda}) vi thoa man "
            f"torch>={min_torch[0]}.{min_torch[1]} trong pyproject.toml va ho tro GPU CUDA."
        )
        torch_install_spec = None
    elif meets_min and not has_cuda:
        action = "install_cuda_torch"
        reason = (
            f"Torch hien co ({current_ver}) khong co CUDA hoat dong (cuda_available={has_cuda}). "
            f"Can cai {pinned_torch} tu wheel CUDA phu hop voi driver Colab."
        )
        torch_install_spec = pinned_torch
    else:
        action = "install_cuda_torch"
        reason = (
            f"Torch hien co ({current_ver}) khong dat torch>={min_torch[0]}.{min_torch[1]}. "
            f"Can cai {pinned_torch} khop CUDA."
        )
        torch_install_spec = pinned_torch

    return {
        "action": action,
        "reason": reason,
        "installed_torch": current_ver,
        "installed_cuda": current_cuda,
        "cuda_available": has_cuda,
        "pinned_torch_in_requirements": pinned_torch,
        "torch_install_spec": torch_install_spec,
        "non_torch_requirements": non_torch_reqs,
    }


def _load_sha256_manifest(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        payload = json.loads(text)
        if isinstance(payload, dict):
            return {str(k): str(v).lower() for k, v in payload.items()}
    mapping: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) >= 2:
            mapping[Path(parts[1].lstrip("*")).name] = parts[0].lower()
    return mapping


def inspect_l2arctic_drive(
    source_dir: Path,
    *,
    required_speakers: tuple[str, ...] = VIETNAMESE_SPEAKERS,
    sha256_manifest: Path | None = None,
) -> dict[str, Any]:
    """Inspect user-placed L2-ARCTIC archives on Drive without modifying or downloading."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Khong tim thay thu muc L2-ARCTIC tren Drive: {source_dir}")

    expected_hashes = _load_sha256_manifest(sha256_manifest) if sha256_manifest and sha256_manifest.is_file() else {}
    archives = sorted(source_dir.glob("*.zip"))
    extracted_dirs = sorted(
        p for p in source_dir.iterdir()
        if p.is_dir() and (p / "wav").is_dir() and (p / "annotation").is_dir()
    )

    speaker_reports: list[dict[str, Any]] = []
    total_wavs = 0
    total_annotations = 0
    total_seconds = 0.0
    checksum_failures: list[str] = []

    for archive in archives:
        speaker_id = archive.stem.upper()
        digest = sha256_file(archive)
        expected = expected_hashes.get(archive.name)
        checksum_ok = (digest == expected) if expected else None
        if checksum_ok is False:
            checksum_failures.append(archive.name)
        wav_count = 0
        ann_count = 0
        dur = 0.0
        with ZipFile(archive) as zf:
            for member in zf.namelist():
                low = member.lower()
                if "/wav/" in low and low.endswith(".wav"):
                    wav_count += 1
                    with zf.open(member) as fh:
                        with wave.open(fh) as wf:
                            dur += wf.getnframes() / wf.getframerate()
                elif "/annotation/" in low and low.endswith(".textgrid"):
                    ann_count += 1
        total_wavs += wav_count
        total_annotations += ann_count
        total_seconds += dur
        speaker_reports.append({
            "speaker_id": speaker_id,
            "source_type": "zip",
            "path": str(archive),
            "sha256": digest,
            "checksum_verified": checksum_ok,
            "wav_count": wav_count,
            "manual_annotation_count": ann_count,
            "duration_hours": round(dur / 3600.0, 4),
        })

    found_speakers = {item["speaker_id"] for item in speaker_reports}
    missing_required = sorted(set(required_speakers) - found_speakers)

    return {
        "source_dir": str(source_dir),
        "speaker_count": len(speaker_reports),
        "speakers_found": sorted(found_speakers),
        "missing_required_speakers": missing_required,
        "unzipped_speaker_dirs_found": [p.name for p in extracted_dirs],
        "total_wavs": total_wavs,
        "total_manual_annotations": total_annotations,
        "total_duration_seconds": round(total_seconds, 2),
        "total_duration_hours": round(total_seconds / 3600.0, 4),
        "checksum_failures": checksum_failures,
        "speakers": speaker_reports,
        "ready_for_asa_m3_zip_pipeline": not missing_required and not checksum_failures,
    }


def _manifest_total_hours(canonical_manifest: Path) -> tuple[float, int]:
    with canonical_manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Canonical manifest rong: {canonical_manifest}")
    total_seconds = 0.0
    for row in rows:
        dur_str = row.get("duration_seconds")
        if dur_str:
            total_seconds += float(dur_str)
        else:
            info = sf.info(row["audio_path"])
            total_seconds += info.frames / info.samplerate
    return total_seconds / 3600.0, len(rows)


def estimate_feature_cache_bytes(
    canonical_manifest: Path,
    cache_dir: Path,
    *,
    hidden_size: int = XLSR_HIDDEN_SIZE,
    frames_per_second: int = XLSR_FRAMES_PER_SECOND,
    bytes_per_value: int = BYTES_PER_FLOAT32,
    safety_factor: float = 1.2,
    free_bytes_override: int | None = None,
) -> dict[str, Any]:
    """Estimate XLS-R feature cache size before extraction and verify free Drive space."""
    total_hours, utterance_count = _manifest_total_hours(canonical_manifest)
    raw_bytes = int(round(total_hours * 3600.0 * frames_per_second * hidden_size * bytes_per_value))
    required_bytes = int(round(raw_bytes * safety_factor))
    free_bytes = (
        free_bytes_override
        if free_bytes_override is not None
        else shutil.disk_usage(_existing_parent(cache_dir)).free
    )
    sufficient = free_bytes >= required_bytes
    return {
        "utterance_count": utterance_count,
        "total_audio_hours": round(total_hours, 6),
        "frames_per_second": frames_per_second,
        "hidden_size": hidden_size,
        "bytes_per_value": bytes_per_value,
        "safety_factor": safety_factor,
        "estimated_raw_cache_bytes": raw_bytes,
        "estimated_raw_cache_mb": round(raw_bytes / (1024 ** 2), 2),
        "required_bytes_with_margin": required_bytes,
        "required_mb_with_margin": round(required_bytes / (1024 ** 2), 2),
        "drive_free_bytes": free_bytes,
        "drive_free_gb": round(free_bytes / (1024 ** 3), 2),
        "sufficient": sufficient,
    }


def assert_sufficient_cache_space(
    canonical_manifest: Path,
    cache_dir: Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Raise RuntimeError if Drive lacks sufficient space for the feature cache."""
    estimate = estimate_feature_cache_bytes(canonical_manifest, cache_dir, **kwargs)
    if not estimate["sufficient"]:
        raise RuntimeError(
            "Khong du dung luong Drive cho feature cache! "
            f"Can toi thieu {estimate['required_mb_with_margin']} MB "
            f"(raw={estimate['estimated_raw_cache_mb']} MB), "
            f"con trong {estimate['drive_free_gb']} GB."
        )
    return estimate


def prepare_effective_colab_config(
    base_config_path: Path,
    output_config_path: Path,
    *,
    checkpoint_dir: Path,
    manifest_path: Path,
    split_manifest_path: Path,
    cache_dir: Path,
    checkpoint_out_dir: Path,
    reports_dir: Path,
    predictions_dir: Path,
    overrides: dict[str, Any] | None = None,
) -> Path:
    """Write an absolute-path Colab config YAML on Drive without altering repo configs."""
    cfg = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    cfg["model"]["checkpoint"] = str(checkpoint_dir)
    cfg["data"]["manifest"] = str(manifest_path)
    cfg["data"]["split_manifest"] = str(split_manifest_path)
    cfg["paths"] = {
        "checkpoint_dir": str(checkpoint_out_dir),
        "cache_dir": str(cache_dir),
        "reports_dir": str(reports_dir),
        "predictions_dir": str(predictions_dir),
    }
    if overrides:
        for section, values in overrides.items():
            if isinstance(values, dict) and isinstance(cfg.get(section), dict):
                cfg[section].update(values)
            else:
                cfg[section] = values
    output_config_path.parent.mkdir(parents=True, exist_ok=True)
    output_config_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return output_config_path


def is_fold_seed_complete(fold_root: Path, fold_number: int, seed: int) -> bool:
    """Check whether a LOSO (fold, seed) run completed with a verified best.pt hash."""
    run_dir = fold_root / f"fold_{fold_number}" / f"seed_{seed}"
    meta_path = run_dir / "checkpoint_metadata.json"
    ckpt_path = run_dir / "best.pt"
    if not (meta_path.is_file() and ckpt_path.is_file()):
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return bool(meta.get("complete")) and meta.get("ctc_head_sha256") == sha256_file(ckpt_path)


def write_fold_result_json(fold_root: Path, fold_number: int, seed: int) -> Path:
    """Write an individual per-fold/seed JSON result summarizing status and history."""
    run_dir = fold_root / f"fold_{fold_number}" / f"seed_{seed}"
    meta_path = run_dir / "checkpoint_metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint_metadata.json in {run_dir}")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    history_path = run_dir / "history.jsonl"
    history = []
    if history_path.is_file():
        history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    payload = {
        "fold": fold_number,
        "seed": seed,
        "held_out_speaker": metadata.get("held_out_speaker"),
        "status": metadata.get("status"),
        "complete": metadata.get("complete"),
        "best_epoch": metadata.get("best_epoch"),
        "best_validation_per_percent": metadata.get("best_validation_per"),
        "best_validation_ctc_loss": metadata.get("best_validation_ctc_loss"),
        "completed_epochs": metadata.get("completed_epochs"),
        "duration_seconds": metadata.get("duration_seconds"),
        "ctc_head_sha256": metadata.get("ctc_head_sha256"),
        "history": history,
    }
    out_path = run_dir / "fold_result.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def collected_package_versions() -> dict[str, str]:
    """Collect installed versions of M3 and core dependencies."""
    versions = {"python": platform.python_version(), "torch": torch.__version__}
    for pkg in ("asa-m3", "transformers", "numpy", "scipy", "soundfile", "PyYAML", "huggingface_hub"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def get_git_commit_hash(repo_dir: Path) -> str:
    """Read HEAD commit hash from the cloned repository."""
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()


def write_evaluation_provenance(
    eval_report_path: Path,
    config_path: Path,
    commit_hash: str,
    output_path: Path,
) -> Path:
    """Write companion evaluation provenance JSON with config, seeds, versions, and commit."""
    eval_report = json.loads(eval_report_path.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    payload = {
        "git_commit_hash": commit_hash,
        "package_versions": collected_package_versions(),
        "seeds": eval_report.get("seeds", []),
        "config": cfg,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "evaluation_report_path": str(eval_report_path),
        "evaluation_report_sha256": sha256_file(eval_report_path),
        "speaker_variability": eval_report.get("speaker_variability"),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def package_checkpoint_artifacts(
    checkpoint_path: Path,
    encoder_dir: Path,
    eval_report_path: Path | None,
    output_dir: Path,
    *,
    commit_hash: str,
    config_path: Path,
) -> dict[str, Path]:
    """Compute checkpoint checksums, write package metadata JSON and draft model card."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Khong tim thay checkpoint: {checkpoint_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_sha = sha256_file(checkpoint_path)
    meta_sidecar = checkpoint_path.parent / "checkpoint_metadata.json"
    ckpt_meta = json.loads(meta_sidecar.read_text(encoding="utf-8")) if meta_sidecar.is_file() else {}
    eval_summary = (
        json.loads(eval_report_path.read_text(encoding="utf-8"))
        if eval_report_path and eval_report_path.is_file()
        else None
    )

    encoder_manifest_path = encoder_dir / "model_manifest.json"
    encoder_manifest = (
        json.loads(encoder_manifest_path.read_text(encoding="utf-8"))
        if encoder_manifest_path.is_file()
        else {}
    )

    package_meta = {
        "artifact_kind": "asa_m3_ctc_checkpoint_package",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
        "checkpoint_metadata": ckpt_meta,
        "encoder_model_id": encoder_manifest.get("repo_id", PINNED_XLSR_MODEL_ID),
        "encoder_revision": encoder_manifest.get("resolved_revision", PINNED_XLSR_REVISION),
        "encoder_checkpoint_file": encoder_manifest.get("checkpoint_file"),
        "encoder_checkpoint_sha256": encoder_manifest.get("checkpoint_sha256"),
        "git_commit_hash": commit_hash,
        "config_path": str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "package_versions": collected_package_versions(),
        "evaluation_present": eval_summary is not None,
    }
    meta_out = output_dir / "checkpoint_package_metadata.json"
    meta_out.write_text(json.dumps(package_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if eval_summary and "all_12_fold_seed_runs" in eval_summary:
        runs_info = eval_summary["all_12_fold_seed_runs"]
        eval_text = (
            f"- Completed runs: {runs_info.get('completed')} / {runs_info.get('required')}\n"
            f"- Corpus-micro PER: {runs_info.get('corpus_micro_per'):.2f}%\n"
            f"- Mean fold-seed PER: {runs_info.get('mean_fold_seed_per'):.2f}%\n"
        )
    else:
        eval_text = "- Evaluation: PENDING (chua co evaluation_report.json hoan chinh).\n"

    card_lines = [
        "# ASA M3 CTC Head — Draft Model Card",
        "",
        "> Ban nhap tu dong. Khong commit trong so `.pt` len Git. Cap nhat `docs/model.md` sau khi chon checkpoint cuoi cung.",
        "",
        "## Model Provenance",
        f"- Encoder: `{package_meta['encoder_model_id']}` @ `{package_meta['encoder_revision']}` (frozen)",
        f"- Encoder weight SHA-256: `{package_meta['encoder_checkpoint_sha256']}`",
        "- CTC Head: 40-class linear head (blank ID 0 + 39 CMUdict ARPAbet phones)",
        f"- CTC Checkpoint SHA-256: `{ckpt_sha}`",
        f"- Git commit: `{commit_hash}`",
        "",
        "## Training & Evaluation Summary",
        eval_text.rstrip(),
        "",
        "## Limitations",
        "- Output posteriors are uncalibrated unless separately calibrated in M4.",
        "- Trained/evaluated only on verified manual L2-ARCTIC annotations; Vietnamese student read-aloud validation is separate.",
    ]
    card_out = output_dir / "MODEL_CARD_DRAFT.md"
    card_out.write_text("\n".join(card_lines) + "\n", encoding="utf-8")
    return {"metadata_json": meta_out, "model_card": card_out}


def _select_smoke_subset(
    manifest_path: Path,
    subset_manifest_path: Path,
    *,
    max_speakers: int = 2,
    max_utterances: int = 20,
    utterances_per_speaker: int = 10,
) -> dict[str, Any]:
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Manifest rong, khong the trich tap con smoke test")
    by_speaker: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_speaker.setdefault(row["speaker_id"], []).append(row)
    selected_speakers = sorted(by_speaker)[:max_speakers]
    selected_rows: list[dict[str, str]] = []
    for spk in selected_speakers:
        spk_rows = sorted(by_speaker[spk], key=lambda r: r["sample_id"])[:utterances_per_speaker]
        selected_rows.extend(spk_rows)
    selected_rows = selected_rows[:max_utterances]
    subset_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with subset_manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(selected_rows)
    return {
        "speakers": selected_speakers,
        "utterance_count": len(selected_rows),
        "subset_manifest": str(subset_manifest_path),
    }


def extrapolate_full_training_budget(
    smoke_report: dict[str, Any],
    *,
    full_utterance_count: int = 466,
    full_folds: int = 4,
    full_seeds: int = 3,
    full_max_epochs: int = 30,
) -> dict[str, Any]:
    """Extrapolate full LOSO runtime from measured smoke-test timings (no fabricated values)."""
    timings = smoke_report["step_timings_seconds"]
    smoke_utts = max(1, int(smoke_report["utterance_count"]))
    smoke_epochs = max(1, int(smoke_report["epochs_completed"]))

    sec_per_utt_prep = (timings.get("prepare_data", 0.0) + timings.get("canonical_audio", 0.0)) / smoke_utts
    sec_per_utt_feat = timings.get("extract_features", 0.0) / smoke_utts
    sec_per_epoch_per_utt_train = timings.get("train", 0.0) / (smoke_epochs * smoke_utts)

    est_prep_s = sec_per_utt_prep * full_utterance_count
    est_feat_s = sec_per_utt_feat * full_utterance_count
    total_runs = full_folds * full_seeds
    # Worst-case upper bound assumes full_max_epochs without early stopping.
    est_train_upper_s = sec_per_epoch_per_utt_train * full_utterance_count * full_max_epochs * total_runs
    est_total_upper_s = est_prep_s + est_feat_s + est_train_upper_s

    return {
        "estimate_basis": "measured_smoke_test_linear_extrapolation",
        "assumptions": {
            "full_utterance_count": full_utterance_count,
            "full_folds": full_folds,
            "full_seeds": full_seeds,
            "full_max_epochs_worst_case": full_max_epochs,
        },
        "estimated_prepare_and_canonical_seconds": round(est_prep_s, 1),
        "estimated_extract_features_seconds": round(est_feat_s, 1),
        "estimated_training_upper_bound_seconds": round(est_train_upper_s, 1),
        "estimated_total_upper_bound_minutes": round(est_total_upper_s / 60.0, 2),
    }


def run_colab_smoke_test(
    *,
    archives: list[Path],
    work_dir: Path,
    xlsr_dir: Path,
    preset_config_path: Path,
    revision: str = PINNED_XLSR_REVISION,
    max_speakers: int = 2,
    max_utterances: int = 20,
    utterances_per_speaker: int = 10,
    max_epochs: int = 2,
    model_factory: Any = None,
    encoder_model: Any = None,
    skip_model_validation: bool = False,
) -> dict[str, Any]:
    """Run an end-to-end M3 Colab smoke test on 1-2 speakers (~20 utterances, few epochs)."""
    from asa_m3.audio import AUDIO_PREPROCESSING_FINGERPRINT, load_audio
    from asa_m3.cached_training import train_cached
    from asa_m3.canonical_audio import prepare_canonical_manifest
    from asa_m3.cli import inventory as load_inventory
    from asa_m3.ctc import greedy_decode
    from asa_m3.dataset import audit_archives, prepare_archives
    from asa_m3.feature_cache import extract_frozen_features
    from asa_m3.metrics import align_counts
    from asa_m3.model import FrozenXLSRCTC
    from asa_m3.model_validation import validate_local_xlsr

    if not archives:
        raise ValueError("Can it nhat 1 file .zip L2-ARCTIC de chay smoke test")

    selected_archives = sorted(archives)[:max_speakers]
    inv = load_inventory()
    work_dir.mkdir(parents=True, exist_ok=True)
    smoke_data = work_dir / "data"
    smoke_canonical_dir = work_dir / "canonical_audio"
    smoke_cache_dir = work_dir / "features"
    smoke_run_dir = work_dir / "checkpoints" / "smoke_fold"
    smoke_reports = work_dir / "reports"
    smoke_reports.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}

    # 1. Audit + prepare raw manifests (reusing existing prepared data if idempotent)
    t0 = time.perf_counter()
    audit_report = audit_archives(selected_archives, inv)
    (smoke_reports / "smoke_dataset_audit.json").write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    raw_manifest = smoke_data / "actual_phone_manifest.csv"
    if not raw_manifest.is_file():
        prepare_archives(selected_archives, smoke_data, inv)
    subset_info = _select_smoke_subset(
        raw_manifest,
        smoke_data / "smoke_actual_phone_manifest.csv",
        max_speakers=max_speakers,
        max_utterances=max_utterances,
        utterances_per_speaker=utterances_per_speaker,
    )
    timings["prepare_data"] = round(time.perf_counter() - t0, 3)

    # 2. Canonical audio
    t0 = time.perf_counter()
    canonical_manifest = smoke_reports / "smoke_canonical_manifest.csv"
    if not canonical_manifest.is_file():
        prepare_canonical_manifest(Path(subset_info["subset_manifest"]), smoke_canonical_dir, canonical_manifest)
    timings["canonical_audio"] = round(time.perf_counter() - t0, 3)

    # 3. Validate encoder (when using real XLS-R directory)
    t0 = time.perf_counter()
    if not skip_model_validation:
        validate_local_xlsr(xlsr_dir, revision, inv, report_path=smoke_reports / "smoke_model_validation.json")
    timings["validate_model"] = round(time.perf_counter() - t0, 3)

    # 4. Cache size check + extract features
    cache_check = assert_sufficient_cache_space(canonical_manifest, smoke_cache_dir)
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extract_frozen_features(
        canonical_manifest,
        xlsr_dir,
        revision,
        smoke_cache_dir,
        AUDIO_PREPROCESSING_FINGERPRINT,
        device,
        encoder_model=encoder_model,
    )
    timings["extract_features"] = round(time.perf_counter() - t0, 3)

    # 5. Train & evaluate smoke test
    cfg = yaml.safe_load(preset_config_path.read_text(encoding="utf-8"))
    cfg["model"]["checkpoint"] = str(xlsr_dir)
    cfg["model"]["revision"] = revision
    cfg["training"]["max_epochs"] = max_epochs

    with canonical_manifest.open(encoding="utf-8-sig", newline="") as stream:
        canon_rows = list(csv.DictReader(stream))
    speakers = sorted({r["speaker_id"] for r in canon_rows})

    t0 = time.perf_counter()
    eval_result: dict[str, Any]
    if len(speakers) >= 2:
        held_out = speakers[0]
        trainval_rows = [r for r in canon_rows if r["speaker_id"] != held_out]
        random.Random(42).shuffle(trainval_rows)
        n_val = max(1, round(len(trainval_rows) * 0.2))
        val_ids = {r["sample_id"] for r in trainval_rows[:n_val]}
        split_rows = []
        for row in canon_rows:
            copied = dict(row)
            if row["speaker_id"] == held_out:
                copied["split"] = "test"
            elif row["sample_id"] in val_ids:
                copied["split"] = "validation"
            else:
                copied["split"] = "train"
            split_rows.append(copied)
        fold_dir = work_dir / "folds" / "fold_1"
        fold_dir.mkdir(parents=True, exist_ok=True)
        split_csv = fold_dir / "split.csv"
        with split_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(split_rows[0]))
            writer.writeheader()
            writer.writerows(split_rows)
        fold_meta = {
            "fold": 1,
            "test_speaker": held_out,
            "canonical_manifest_sha256": sha256_file(canonical_manifest),
            "inventory_fingerprint": inv.fingerprint(),
        }
        (fold_dir / "fold_manifest.json").write_text(json.dumps(fold_meta, indent=2), encoding="utf-8")
        last_pt = smoke_run_dir / "last.pt"
        best_pt = train_cached(
            cfg,
            split_csv,
            smoke_run_dir,
            inv,
            smoke_cache_dir,
            split_policy="loso_with_utterance_level_validation",
            held_out_speaker=held_out,
            model_factory=model_factory,
            fold_id=1,
            resume_from=last_pt if last_pt.is_file() else None,
            max_epochs_this_invocation=max_epochs,
        )
        timings["train"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        state = torch.load(best_pt, map_location="cpu", weights_only=False)
        factory = model_factory or FrozenXLSRCTC
        model = factory(str(xlsr_dir), revision, inv.num_classes)
        model.head.load_state_dict(state["head"])
        model.to(torch.device(device)).eval()
        subs = dels = ins = refs = 0
        test_rows = [r for r in split_rows if r["split"] == "test"]
        with torch.inference_mode():
            for row in test_rows:
                audio, _ = load_audio(Path(row["audio_path"]), 16000)
                logits = model(torch.from_numpy(audio).unsqueeze(0).to(device))[0]
                hyp, _ = greedy_decode(logits.float().cpu().numpy(), inv.blank_id)
                ref = [int(i) for i in json.loads(row["phone_ids"])]
                s, d, i = align_counts(ref, hyp)
                subs += s
                dels += d
                ins += i
                refs += len(ref)
        timings["evaluate"] = round(time.perf_counter() - t0, 3)
        eval_result = {
            "mode": "two_speaker_smoke_loso",
            "held_out_speaker": held_out,
            "test_utterances": len(test_rows),
            "per_percent": round(100.0 * (subs + dels + ins) / max(1, refs), 2),
            "best_checkpoint": str(best_pt),
            "note": "SMOKE TEST ONLY — khong dung lam ket qua nghien cuu.",
        }
    else:
        # Single-speaker smoke verification: do not bypass M3's multi-speaker split gate.
        # Verify one forward/backward CTC step on cached features directly.
        first = canon_rows[0]
        with np.load(smoke_cache_dir / f"{first['sample_id']}.npz", allow_pickle=False) as arr:
            feats = torch.from_numpy(arr["features"]).unsqueeze(0).to(device)
        factory = model_factory or FrozenXLSRCTC
        model = factory(str(xlsr_dir), revision, inv.num_classes).to(device)
        opt = torch.optim.AdamW(model.head.parameters(), lr=cfg["training"]["learning_rate"])
        target = [int(i) for i in json.loads(first["phone_ids"])]
        logits = model.classify_hidden_states(feats)
        loss = F.ctc_loss(
            F.log_softmax(logits, dim=-1).transpose(0, 1),
            torch.tensor(target, dtype=torch.long, device=device),
            torch.tensor([feats.shape[1]], device=device),
            torch.tensor([len(target)], device=device),
            blank=inv.blank_id,
            zero_infinity=False,
        )
        loss.backward()
        opt.step()
        timings["train"] = round(time.perf_counter() - t0, 3)
        timings["evaluate"] = 0.0
        eval_result = {
            "mode": "single_speaker_forward_backward_only",
            "speaker": speakers[0],
            "single_step_ctc_loss": round(float(loss.detach().cpu()), 4),
            "note": "Chi co 1 nguoi noi; khong vuot rao split nhieu nguoi noi cua M3. Can >=2 (smoke LOSO) hoac 4 nguoi noi (full LOSO).",
        }

    report = {
        "smoke_test_only": True,
        "speakers": speakers,
        "utterance_count": len(canon_rows),
        "epochs_completed": max_epochs if len(speakers) >= 2 else 1,
        "device": device,
        "cache_estimate": cache_check,
        "step_timings_seconds": timings,
        "evaluation": eval_result,
    }
    report["full_run_extrapolation"] = extrapolate_full_training_budget(report)
    (smoke_reports / "smoke_test_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint so Colab cells can invoke helpers under ASA_PYTHON_BIN."""
    import argparse

    parser = argparse.ArgumentParser(description="ASA M3 Colab helper CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("smoke-test", help="Run small Colab smoke test (1-2 speakers, ~20 utterances)")
    smoke.add_argument("--archive", type=Path, nargs="+", required=True)
    smoke.add_argument("--work-dir", type=Path, required=True)
    smoke.add_argument("--xlsr-dir", type=Path, required=True)
    smoke.add_argument("--preset", type=Path, required=True)
    smoke.add_argument("--revision", default=PINNED_XLSR_REVISION)
    smoke.add_argument("--max-speakers", type=int, default=2)
    smoke.add_argument("--max-utterances", type=int, default=20)
    smoke.add_argument("--utterances-per-speaker", type=int, default=10)
    smoke.add_argument("--max-epochs", type=int, default=2)
    args = parser.parse_args(argv)

    if args.command == "smoke-test":
        report = run_colab_smoke_test(
            archives=args.archive,
            work_dir=args.work_dir,
            xlsr_dir=args.xlsr_dir,
            preset_config_path=args.preset,
            revision=args.revision,
            max_speakers=args.max_speakers,
            max_utterances=args.max_utterances,
            utterances_per_speaker=args.utterances_per_speaker,
            max_epochs=args.max_epochs,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())


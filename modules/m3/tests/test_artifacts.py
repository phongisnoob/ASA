from __future__ import annotations

import hashlib
import json
import stat
import zipfile
from pathlib import Path

import pytest

from asa_m3.artifacts import (
    discover_loso_checkpoints,
    inspect_checkpoint_zip,
    list_zip_members,
    safe_extract_members,
    select_m3_inference_members,
    sha256_file,
    verify_checkpoint_metadata,
)


def _zip(path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return path


def test_zip_inspection_counts_trained_and_smoke_checkpoints(tmp_path: Path):
    archive = _zip(
        tmp_path / "bundle.zip",
        {
            "asa-m3/checkpoints/fold_1/seed_42/best.pt": b"best",
            "asa-m3/checkpoints/fold_1/seed_42/last.pt": b"last",
            "asa-m3/smoke_test/checkpoints/smoke_fold/best.pt": b"smoke best",
            "asa-m3/smoke_test/checkpoints/smoke_fold/last.pt": b"smoke last",
            "asa-m3/models/xls-r-300m/model_manifest.json": b"{}",
        },
    )

    result = inspect_checkpoint_zip(archive, verify_crc=True)

    assert result["best_count"] == 1
    assert result["last_count"] == 1
    assert len(result["missing_checkpoint_pairs"]) == 11
    assert len(result["other_best_or_last"]) == 2
    assert result["has_model_manifest"] is True
    assert result["crc_check"] == "passed"
    members = list_zip_members(archive)
    assert len(members) == result["member_count"]
    assert any(member["name"].endswith("best.pt") and member["size_bytes"] == 4 for member in members)


@pytest.mark.parametrize(
    "name",
    [
        "../outside.txt",
        "asa-m3/safe/../outside.txt",
        "C:/outside.txt",
        "/outside.txt",
        "asa-m3\\..\\outside.txt",
        "asa-m3/file:stream",
    ],
)
def test_zip_inspection_rejects_traversal_and_absolute_paths(tmp_path: Path, name: str):
    archive = _zip(tmp_path / "unsafe.zip", {name: b"unsafe"})

    with pytest.raises(ValueError, match="Unsafe ZIP member"):
        inspect_checkpoint_zip(archive)


def test_zip_inspection_rejects_symlink_members(tmp_path: Path):
    archive_path = tmp_path / "symlink.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        member = zipfile.ZipInfo("asa-m3/link")
        member.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(member, "../../outside")

    with pytest.raises(ValueError, match="Unsafe ZIP member"):
        inspect_checkpoint_zip(archive_path)


def test_safe_extraction_strips_archive_prefix_and_refuses_overwrite(tmp_path: Path):
    archive = _zip(
        tmp_path / "bundle.zip",
        {"asa-m3/checkpoints/fold_1/seed_42/best.pt": b"checkpoint-bytes"},
    )
    destination = tmp_path / "staging"
    member = "asa-m3/checkpoints/fold_1/seed_42/best.pt"

    extracted = safe_extract_members(archive, destination, [member], strip_prefix="asa-m3/")

    target = destination / "checkpoints/fold_1/seed_42/best.pt"
    assert target.read_bytes() == b"checkpoint-bytes"
    assert extracted["checkpoints/fold_1/seed_42/best.pt"] == hashlib.sha256(b"checkpoint-bytes").hexdigest()
    with pytest.raises(FileExistsError, match="not empty"):
        safe_extract_members(archive, destination, [member], strip_prefix="asa-m3/")


def test_safe_extraction_refuses_executable_members(tmp_path: Path):
    archive = _zip(tmp_path / "bundle.zip", {"asa-m3/scripts/run.py": b"print('no')"})

    with pytest.raises(ValueError, match="Refusing to extract executable"):
        safe_extract_members(archive, tmp_path / "staging", ["asa-m3/scripts/run.py"], strip_prefix="asa-m3/")


def test_selection_excludes_datasets_feature_cache_and_smoke_runs(tmp_path: Path):
    archive = _zip(
        tmp_path / "bundle.zip",
        {
            "asa-m3/checkpoints/fold_1/seed_42/best.pt": b"best",
            "asa-m3/checkpoints/fold_1/seed_42/last.pt": b"last",
            "asa-m3/checkpoints/fold_1/seed_42/checkpoint_metadata.json": b"{}",
            "asa-m3/checkpoints/fold_1/seed_42/effective_config.json": b"{}",
            "asa-m3/checkpoints/folds/fold_1/fold_manifest.json": b"{}",
            "asa-m3/smoke_test/checkpoints/smoke_fold/best.pt": b"smoke",
            "asa-m3/data/private.csv": b"data",
            "asa-m3/feature_cache/features.npy": b"features",
            "asa-m3/canonical_audio/S001.wav": b"audio",
            "asa-m3/reports/evaluation_report.md": b"report",
            "asa-m3/reports/canonical_audio_manifest.csv": b"manifest",
            "asa-m3/packaged_checkpoint/MODEL_CARD_DRAFT.md": b"card",
        },
    )

    selected = select_m3_inference_members(archive)

    assert "asa-m3/checkpoints/fold_1/seed_42/best.pt" in selected
    assert "asa-m3/checkpoints/fold_1/seed_42/effective_config.json" in selected
    assert "asa-m3/reports/evaluation_report.md" in selected
    assert "asa-m3/packaged_checkpoint/MODEL_CARD_DRAFT.md" in selected
    assert all(not any(part in name for part in ("/data/", "/feature_cache/", "/canonical_audio/", "/smoke_test/")) for name in selected)
    assert not any("canonical_audio_manifest.csv" in name for name in selected)


def test_checkpoint_discovery_and_sidecar_sha_verification(tmp_path: Path):
    checkpoint = tmp_path / "local-models/m3/checkpoints/fold_1/seed_42/best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"trained-head")
    (checkpoint.parent / "last.pt").write_bytes(b"last")
    sha = sha256_file(checkpoint)
    metadata = {
        "fold_id": 1,
        "seed": 42,
        "status": "complete",
        "complete": True,
        "encoder_frozen": True,
        "resolved_model_revision": "1a640f32ac3e39899438a2931f9924c02f080a54",
        "inventory_fingerprint": "d2571bc2d7523a20dfbb684a4648c5dfde854789859cc1ee46d14524c6852b7f",
        "trainable_parameter_count": 41000,
        "ctc_head_sha256": sha,
    }
    (checkpoint.parent / "checkpoint_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    discovered = discover_loso_checkpoints(tmp_path / "local-models/m3")

    assert discovered[(1, 42)] == {"best": checkpoint, "last": checkpoint.parent / "last.pt"}
    assert verify_checkpoint_metadata(checkpoint)["sha256"] == sha
    metadata["ctc_head_sha256"] = "0" * 64
    (checkpoint.parent / "checkpoint_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        verify_checkpoint_metadata(checkpoint)

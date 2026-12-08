"""Pinned and integrity-checked XLS-R snapshot download."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_xlsr(destination: Path, requested_revision: str = "main") -> dict:
    from huggingface_hub import HfApi, snapshot_download

    repo_id = "facebook/wav2vec2-xls-r-300m"
    api = HfApi()
    info = api.model_info(repo_id, revision=requested_revision, files_metadata=True)
    revision = info.sha
    if not revision or len(revision) != 40:
        raise RuntimeError(f"Hub did not return an immutable commit for {repo_id}@{requested_revision}")
    destination.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, revision=revision, local_dir=destination)
    expected = {item.rfilename: getattr(getattr(item, "lfs", None), "sha256", None) for item in info.siblings}
    required = [name for name in ("config.json", "pytorch_model.bin", "model.safetensors") if name in expected]
    if "config.json" not in required or not any(name in required for name in ("pytorch_model.bin", "model.safetensors")):
        raise RuntimeError("The resolved XLS-R snapshot is missing config or encoder weights")
    files = []
    for name in sorted(expected):
        path = destination / name
        if not path.is_file():
            raise RuntimeError(f"Snapshot is missing expected repository file: {name}")
        checksum = _sha256(path)
        if expected[name] and checksum != expected[name]:
            raise RuntimeError(f"SHA-256 mismatch for {name}: expected {expected[name]}, got {checksum}")
        files.append({"path": name, "size_bytes": path.stat().st_size, "sha256": checksum, "expected_lfs_sha256": expected[name]})
    weight_entry = next(
        (entry for name in ("pytorch_model.bin", "model.safetensors") for entry in files if entry["path"] == name),
        None,
    )
    if weight_entry is None:
        raise RuntimeError("The resolved XLS-R snapshot is missing encoder weights")
    manifest = {
        "repo_id": repo_id,
        "requested_revision": requested_revision,
        "resolved_revision": revision,
        "snapshot_path": str(destination.resolve()),
        "checkpoint_file": weight_entry["path"],
        "checkpoint_sha256": weight_entry["sha256"],
        "expected_lfs_sha256": weight_entry["expected_lfs_sha256"],
        "files": files,
        "status": "downloaded_and_integrity_verified",
    }
    (destination / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

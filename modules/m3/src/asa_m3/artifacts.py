"""Safe inspection and import helpers for packaged M3 inference artifacts."""

from __future__ import annotations

import hashlib
import json
import re
import stat
import zipfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath, PureWindowsPath

EXPECTED_FOLDS = (1, 2, 3, 4)
EXPECTED_SEEDS = (42, 52, 62)
XLSR_MODEL_ID = "facebook/wav2vec2-xls-r-300m"
XLSR_REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"
XLSR_WEIGHT_SHA256 = "d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0"
INVENTORY_FINGERPRINT = "d2571bc2d7523a20dfbb684a4648c5dfde854789859cc1ee46d14524c6852b7f"
# v3 fine-tuned checkpoints start from the eSpeak phoneme model (scripts/multidataset/
# colab_finetune_encoder.py, PRETRAINED["espeak"]); its snapshot is pinned the same way.
V3_ESPEAK_MODEL_ID = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
V3_ESPEAK_REVISION = "2c733782da5604684829819a5eb744c193fe9398"
V3_ESPEAK_WEIGHT_SHA256 = "04366b6c8d24099ef313cf02f0e58d26f5dddfda16edbfc8eb2c713d94a9f551"
# revision -> (repository id, pretrained weight SHA-256) of every encoder M3 may load
PINNED_ENCODERS = {
    XLSR_REVISION: (XLSR_MODEL_ID, XLSR_WEIGHT_SHA256),
    V3_ESPEAK_REVISION: (V3_ESPEAK_MODEL_ID, V3_ESPEAK_WEIGHT_SHA256),
}

_CHECKPOINT_RE = re.compile(r"^asa-m3/checkpoints/fold_(\d+)/seed_(\d+)/(best|last)\.pt$")
_CHECKPOINT_SIDECAR_RE = re.compile(
    r"^checkpoints/fold_\d+/seed_\d+/(checkpoint_metadata|effective_config)\.json$"
)
_FOLD_MANIFEST_RE = re.compile(r"^asa-m3/checkpoints/folds/fold_\d+/fold_manifest\.json$")
_REPORTS = {
    "confusion_matrix.csv",
    "dataset_audit.md",
    "evaluation_metrics.json",
    "evaluation_provenance.json",
    "evaluation_report.json",
    "evaluation_report.md",
    "inventory_mapping.md",
    "label_validation.md",
    "model_validation_report.json",
    "per_fold_seed_results.csv",
    "per_phone_results.csv",
    "per_speaker_results.csv",
}
_UNSAFE_SUFFIXES = {".py", ".pyc", ".pyd", ".exe", ".dll", ".bat", ".cmd", ".ps1", ".sh"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_members(infos: Iterable[zipfile.ZipInfo]) -> list[zipfile.ZipInfo]:
    result: list[zipfile.ZipInfo] = []
    seen: dict[str, str] = {}
    for info in infos:
        name = info.filename
        if not name or "\x00" in name or "\\" in name:
            raise ValueError(f"Unsafe ZIP member path: {name!r}")
        posix = PurePosixPath(name)
        windows = PureWindowsPath(name)
        components = name.rstrip("/").split("/")
        mode = (info.external_attr >> 16) & 0xFFFF
        if (
            posix.is_absolute()
            or windows.is_absolute()
            or windows.drive
            or any(part in {"", ".", ".."} for part in components)
            or any(":" in part or part.endswith((" ", ".")) for part in components)
            or any(part.split(".", 1)[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))} for part in components)
            or (mode and stat.S_ISLNK(mode))
        ):
            raise ValueError(f"Unsafe ZIP member path or file type: {name!r}")
        key = "/".join(components).casefold()
        previous = seen.get(key)
        if previous is not None:
            raise ValueError(f"Duplicate or case-colliding ZIP paths: {previous!r}, {name!r}")
        seen[key] = name
        result.append(info)
    return result


def inspect_checkpoint_zip(archive: str | Path, *, verify_crc: bool = False) -> dict:
    """Inspect names and sizes without extracting or deserializing archive files."""
    archive = Path(archive)
    with zipfile.ZipFile(archive) as source:
        infos = _validate_members(source.infolist())
        files = {info.filename: info for info in infos if not info.is_dir()}
        checkpoints: dict[tuple[int, int], set[str]] = {}
        extra_checkpoints: list[str] = []
        for name in files:
            match = _CHECKPOINT_RE.fullmatch(name)
            if match:
                fold, seed, kind = int(match.group(1)), int(match.group(2)), match.group(3)
                checkpoints.setdefault((fold, seed), set()).add(kind)
            elif name.lower().endswith(("/best.pt", "/last.pt")):
                extra_checkpoints.append(name)
        expected = {(fold, seed) for fold in EXPECTED_FOLDS for seed in EXPECTED_SEEDS}
        missing = [
            {"fold": fold, "seed": seed, "best": "best" not in checkpoints.get((fold, seed), set()),
             "last": "last" not in checkpoints.get((fold, seed), set())}
            for fold, seed in sorted(expected)
            if checkpoints.get((fold, seed), set()) != {"best", "last"}
        ]
        model_prefix = "asa-m3/models/xls-r-300m/"
        reports = sorted(name for name in files if name.startswith("asa-m3/reports/") and Path(name).name in _REPORTS)
        result = {
            "archive": str(archive),
            "archive_size_bytes": archive.stat().st_size,
            "member_count": len(infos),
            "expanded_size_bytes": sum(info.file_size for info in infos),
            "best_count": sum("best" in kinds for kinds in checkpoints.values()),
            "last_count": sum("last" in kinds for kinds in checkpoints.values()),
            "checkpoint_pairs": [
                {"fold": fold, "seed": seed, "best": "best" in checkpoints[(fold, seed)],
                 "last": "last" in checkpoints[(fold, seed)]}
                for fold, seed in sorted(checkpoints)
            ],
            "missing_checkpoint_pairs": missing,
            "other_best_or_last": [
                {"name": name, "size_bytes": files[name].file_size} for name in extra_checkpoints
            ],
            "xlsr_files": [
                {"name": name, "size_bytes": info.file_size}
                for name, info in sorted(files.items()) if name.startswith(model_prefix)
            ],
            "has_model_manifest": f"{model_prefix}model_manifest.json" in files,
            "checkpoint_metadata_count": sum(Path(name).name == "checkpoint_metadata.json" for name in files),
            "has_checkpoint_package_metadata": "asa-m3/packaged_checkpoint/checkpoint_package_metadata.json" in files,
            "evaluation_reports": [
                {"name": name, "size_bytes": files[name].file_size} for name in reports
            ],
            "model_cards": [name for name in files if "model_card" in Path(name).name.lower() or Path(name).name.lower().startswith("model_card") or Path(name).name == "MODEL_CARD_DRAFT.md"],
            "safe_paths": True,
            "crc_check": "not_run",
        }
        if verify_crc:
            bad_member = source.testzip()
            if bad_member is not None:
                raise zipfile.BadZipFile(f"CRC mismatch in ZIP member: {bad_member}")
            result["crc_check"] = "passed"
        return result


def list_zip_members(archive: str | Path) -> list[dict]:
    """Return every validated file/directory name, size, and central-directory CRC."""
    with zipfile.ZipFile(archive) as source:
        infos = _validate_members(source.infolist())
        return [
            {
                "name": info.filename,
                "is_directory": info.is_dir(),
                "size_bytes": info.file_size,
                "compressed_size_bytes": info.compress_size,
                "crc32": f"{info.CRC:08x}",
            }
            for info in infos
        ]


def select_m3_inference_members(archive: str | Path) -> list[str]:
    """Choose inference and evaluation artifacts; omit datasets, feature caches and smoke runs."""
    with zipfile.ZipFile(archive) as source:
        infos = _validate_members(source.infolist())
        selected: list[str] = []
        for info in infos:
            name = info.filename
            if info.is_dir() or not name.startswith("asa-m3/"):
                continue
            relative = name.removeprefix("asa-m3/")
            parts = relative.split("/")
            if parts[0] == "models" and len(parts) >= 3 and parts[1] == "xls-r-300m":
                if ".cache" not in parts:
                    selected.append(name)
            elif (
                _CHECKPOINT_RE.fullmatch(name)
                or _CHECKPOINT_SIDECAR_RE.fullmatch(relative)
                or _FOLD_MANIFEST_RE.fullmatch(name)
                or parts[0] in {"configs", "splits", "packaged_checkpoint"}
                or (parts[0] == "reports" and Path(name).name in _REPORTS)
            ):
                selected.append(name)
        return sorted(selected)


def safe_extract_members(
    archive: str | Path,
    destination: str | Path,
    members: Iterable[str],
    *,
    strip_prefix: str = "",
) -> dict[str, str]:
    """Extract selected files into a new/empty directory without following links or overwriting."""
    archive = Path(archive)
    destination = Path(destination)
    selected = list(members)
    if len(selected) != len(set(selected)):
        raise ValueError("Selected ZIP members contain duplicates")
    if destination.is_symlink():
        raise ValueError(f"Extraction destination cannot be a symlink: {destination}")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Extraction destination is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    extracted: dict[str, str] = {}
    with zipfile.ZipFile(archive) as source:
        infos = _validate_members(source.infolist())
        by_name = {info.filename: info for info in infos}
        for name in selected:
            info = by_name.get(name)
            if info is None or info.is_dir():
                raise FileNotFoundError(f"Selected ZIP file is missing: {name}")
            if strip_prefix and not name.startswith(strip_prefix):
                raise ValueError(f"ZIP member does not start with the configured prefix: {name}")
            relative = name[len(strip_prefix):] if strip_prefix else name
            relative_path = PurePosixPath(relative)
            if not relative or relative_path.is_absolute() or not relative_path.parts:
                raise ValueError(f"Unsafe output path for ZIP member: {name}")
            if Path(relative_path.name).suffix.lower() in _UNSAFE_SUFFIXES:
                raise ValueError(f"Refusing to extract executable or bytecode member: {name}")
            target = destination.joinpath(*relative_path.parts)
            resolved = target.resolve()
            if root not in resolved.parents:
                raise ValueError(f"ZIP member would escape extraction destination: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            try:
                with source.open(info, "r") as input_stream, target.open("xb") as output_stream:
                    for block in iter(lambda: input_stream.read(1 << 20), b""):
                        output_stream.write(block)
                        digest.update(block)
            except FileExistsError:
                raise FileExistsError(f"Refusing to overwrite extracted artifact: {target}") from None
            extracted[relative_path.as_posix()] = digest.hexdigest()
    return extracted


def discover_loso_checkpoints(root: str | Path) -> dict[tuple[int, int], dict[str, Path]]:
    """Find trained fold/seed checkpoints, excluding smoke tests and packaged singletons."""
    root = Path(root)
    discovered: dict[tuple[int, int], dict[str, Path]] = {}
    pattern = re.compile(r"^fold_(\d+)$")
    seed_pattern = re.compile(r"^seed_(\d+)$")
    for fold_dir in sorted((root / "checkpoints").glob("fold_*")):
        fold_match = pattern.fullmatch(fold_dir.name)
        if not fold_match or not fold_dir.is_dir():
            continue
        fold = int(fold_match.group(1))
        for seed_dir in sorted(fold_dir.glob("seed_*")):
            seed_match = seed_pattern.fullmatch(seed_dir.name)
            if not seed_match or not seed_dir.is_dir():
                continue
            seed = int(seed_match.group(1))
            files = {kind: seed_dir / f"{kind}.pt" for kind in ("best", "last")}
            present = {kind: path for kind, path in files.items() if path.is_file()}
            if present:
                discovered[(fold, seed)] = present
    return discovered


def verify_checkpoint_metadata(checkpoint: str | Path, inventory=None) -> dict:
    """Verify the selected best.pt against its unchanged training sidecar and path identity."""
    checkpoint = Path(checkpoint).resolve()
    if checkpoint.name != "best.pt" or not checkpoint.is_file():
        raise ValueError(f"An existing LOSO best.pt is required: {checkpoint}")
    try:
        fold = int(checkpoint.parent.parent.name.removeprefix("fold_"))
        seed = int(checkpoint.parent.name.removeprefix("seed_"))
    except ValueError as exc:
        raise ValueError("Checkpoint must be stored under checkpoints/fold_N/seed_N/best.pt") from exc
    if fold not in EXPECTED_FOLDS or seed not in EXPECTED_SEEDS:
        raise ValueError(f"Unsupported LOSO checkpoint identity: fold {fold}, seed {seed}")
    metadata_path = checkpoint.parent / "checkpoint_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Checkpoint metadata is missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    actual_sha256 = sha256_file(checkpoint)
    if metadata.get("ctc_head_sha256") != actual_sha256:
        raise ValueError("Checkpoint SHA-256 differs from checkpoint_metadata.json ctc_head_sha256")
    checks = {
        "fold_id": fold,
        "seed": seed,
        "status": "complete",
        "complete": True,
        "encoder_frozen": True,
        "resolved_model_revision": XLSR_REVISION,
        "inventory_fingerprint": INVENTORY_FINGERPRINT,
        "trainable_parameter_count": 41000,
    }
    if metadata.get("encoder_frozen") is False:
        # v3 fine-tuned encoder: the whole model is trained, so there is no fixed head-only
        # parameter count; the encoder must still be one of the pinned pretrained snapshots.
        del checks["trainable_parameter_count"]
        checks["encoder_frozen"] = False
        if metadata.get("resolved_model_revision") not in PINNED_ENCODERS:
            raise ValueError(
                "Checkpoint metadata resolved_model_revision is not a pinned encoder revision: "
                f"{metadata.get('resolved_model_revision')!r}"
            )
        checks["resolved_model_revision"] = metadata["resolved_model_revision"]
    for key, expected in checks.items():
        if metadata.get(key) != expected:
            raise ValueError(f"Checkpoint metadata mismatch for {key}: {metadata.get(key)!r} != {expected!r}")
    if inventory is not None and (
        inventory.num_classes != 40
        or inventory.blank_id != 0
        or inventory.fingerprint() != INVENTORY_FINGERPRINT
    ):
        raise ValueError("Active M2 inventory does not match the checkpoint inventory provenance")
    return {"fold": fold, "seed": seed, "sha256": actual_sha256, "metadata": metadata}


def extract_m3_deployment_bundle(archive: str | Path, destination: str | Path) -> dict:
    """Import only local inference/evaluation assets into a staging `local-models/m3` directory."""
    archive = Path(archive)
    destination = Path(destination)
    inspection = inspect_checkpoint_zip(archive, verify_crc=True)
    if inspection["missing_checkpoint_pairs"]:
        raise ValueError(f"ZIP is missing required fold/seed best.pt or last.pt files: {inspection['missing_checkpoint_pairs']}")
    required_names = {
        "asa-m3/models/xls-r-300m/model_manifest.json",
        "asa-m3/models/xls-r-300m/config.json",
        "asa-m3/models/xls-r-300m/preprocessor_config.json",
        "asa-m3/models/xls-r-300m/pytorch_model.bin",
        "asa-m3/packaged_checkpoint/checkpoint_package_metadata.json",
    }
    with zipfile.ZipFile(archive) as source:
        files = {info.filename for info in _validate_members(source.infolist()) if not info.is_dir()}
    missing = sorted(required_names - files)
    if missing:
        raise ValueError(f"ZIP is missing required M3 deployment files: {missing}")
    selected = select_m3_inference_members(archive)
    extracted = safe_extract_members(archive, destination, selected, strip_prefix="asa-m3/")
    model_dir = destination / "models" / "xls-r-300m"
    model_manifest = json.loads((model_dir / "model_manifest.json").read_text(encoding="utf-8"))
    if model_manifest.get("repo_id") != XLSR_MODEL_ID or model_manifest.get("resolved_revision") != XLSR_REVISION:
        raise ValueError("XLS-R package manifest does not match the pinned model revision")
    if model_manifest.get("checkpoint_sha256") != XLSR_WEIGHT_SHA256 or model_manifest.get("expected_lfs_sha256") != XLSR_WEIGHT_SHA256:
        raise ValueError("XLS-R package manifest does not match the pinned pretrained weight SHA-256")
    for entry in model_manifest.get("files", []):
        relative = PurePosixPath(entry.get("path", ""))
        if not relative.parts or relative.is_absolute() or ".." in relative.parts or "\\" in entry.get("path", ""):
            raise ValueError(f"Unsafe path in XLS-R model manifest: {entry.get('path')!r}")
        path = model_dir.joinpath(*relative.parts)
        extracted_sha = extracted.get((PurePosixPath("models/xls-r-300m") / relative).as_posix())
        actual_sha = extracted_sha or (sha256_file(path) if path.is_file() else None)
        if not path.is_file() or path.stat().st_size != entry.get("size_bytes") or actual_sha != entry.get("sha256"):
            raise ValueError(f"XLS-R file differs from model manifest: {entry.get('path')}")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "wav2vec2" or config.get("hidden_size") != 1024:
        raise ValueError("XLS-R model config is not the expected 1024-dimensional wav2vec2 model")
    checkpoint_records = []
    discovered = discover_loso_checkpoints(destination)
    expected_keys = {(fold, seed) for fold in EXPECTED_FOLDS for seed in EXPECTED_SEEDS}
    if set(discovered) != expected_keys or any(set(discovered[key]) != {"best", "last"} for key in expected_keys):
        raise ValueError("Extracted checkpoints do not contain the complete 4-fold by 3-seed best/last matrix")
    for fold, seed in sorted(expected_keys):
        best = discovered[(fold, seed)]["best"]
        if not (best.parent / "last.pt").is_file():
            raise FileNotFoundError(f"last.pt is missing for fold {fold}, seed {seed}")
        verified = verify_checkpoint_metadata(best)
        metadata = verified["metadata"]
        checkpoint_records.append({
            "fold": fold,
            "seed": seed,
            "held_out_speaker": metadata["held_out_speaker"],
            "best_sha256": verified["sha256"],
            "last_sha256": sha256_file(best.parent / "last.pt"),
            "status": metadata["status"],
        })
    package_metadata = json.loads((destination / "packaged_checkpoint" / "checkpoint_package_metadata.json").read_text(encoding="utf-8"))
    packaged_best = destination / "checkpoints" / "fold_1" / "seed_42" / "best.pt"
    if package_metadata.get("checkpoint_sha256") != sha256_file(packaged_best):
        raise ValueError("Packaged checkpoint metadata hash does not match fold_1/seed_42/best.pt")
    if package_metadata.get("encoder_checkpoint_sha256") != XLSR_WEIGHT_SHA256 or package_metadata.get("encoder_revision") != XLSR_REVISION:
        raise ValueError("Packaged checkpoint provenance does not match the pinned local XLS-R snapshot")
    archive_sha256 = sha256_file(archive)
    archive_inventory_path = destination / "archive_inventory.json"
    archive_inventory = {
        "archive_name": archive.name,
        "archive_size_bytes": archive.stat().st_size,
        "archive_sha256": archive_sha256,
        "member_count": inspection["member_count"],
        "expanded_size_bytes": inspection["expanded_size_bytes"],
        "crc_check": inspection["crc_check"],
        "safe_paths": True,
        "members": list_zip_members(archive),
    }
    archive_inventory_path.write_text(json.dumps(archive_inventory, indent=2) + "\n", encoding="utf-8")
    import_manifest = {
        "schema_version": "1.0",
        "kind": "asa_m3_local_deployment_import",
        "source_archive_name": archive.name,
        "source_archive_sha256": archive_sha256,
        "archive_member_count": inspection["member_count"],
        "archive_crc_check": inspection["crc_check"],
        "archive_inventory": {
            "path": archive_inventory_path.name,
            "sha256": sha256_file(archive_inventory_path),
            "size_bytes": archive_inventory_path.stat().st_size,
            "member_count": inspection["member_count"],
        },
        "imported_file_count": len(extracted),
        "excluded_archive_groups": ["canonical_audio", "data", "feature_cache", "smoke_test"],
        "xlsr": {
            "model_id": XLSR_MODEL_ID,
            "revision": XLSR_REVISION,
            "weight_sha256": XLSR_WEIGHT_SHA256,
            "hidden_size": 1024,
        },
        "inventory_fingerprint": INVENTORY_FINGERPRINT,
        "checkpoints": checkpoint_records,
        "files": {name: {"sha256": digest, "size_bytes": (destination / name).stat().st_size} for name, digest in sorted(extracted.items())},
    }
    (destination / "import_manifest.json").write_text(json.dumps(import_manifest, indent=2) + "\n", encoding="utf-8")
    return import_manifest

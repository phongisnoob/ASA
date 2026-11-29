"""Speaker-held-out Vietnamese folds with utterance-level validation subsets."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from pathlib import Path


SPEAKERS = ("HQTV", "PNV", "THV", "TLV")


def _is_blocked_placeholder(path: Path) -> bool:
    """Recognize only the known pending-data sentinel, never a generated split."""
    if not path.is_file():
        return False
    try:
        if path.suffix.lower() == ".json":
            value = json.loads(path.read_text(encoding="utf-8-sig"))
            return (
                value.get("status") == "blocked_missing_authorized_speakers"
                and value.get("protocol") == "four-fold leave-one-Vietnamese-speaker-out"
                and value.get("required_speakers") == list(SPEAKERS)
                and value.get("verified_local_speakers") == ["HQTV"]
                and set(value.get("missing_speakers", [])) == {"PNV", "THV", "TLV"}
                and value.get("folds") == []
                and value.get("experiment_started") is False
            )
        if path.suffix.lower() == ".md":
            current = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()
            expected = (
                "# Vietnamese LOSO split status\n\n"
                "Blocked pending authorized PNV, THV, TLV archives. HQTV only is verified locally. "
                "No fold assignment was created or experiment started."
            )
            return current == expected
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return False


def _assert_write_allowed(path: Path, payload: bytes, *, allow_blocked_placeholder: bool = False) -> None:
    if not path.is_file() or path.read_bytes() == payload:
        return
    if allow_blocked_placeholder and _is_blocked_placeholder(path):
        return
    raise FileExistsError(f"Refusing to overwrite existing split artifact with different content: {path}")


def _write_new_or_identical(path: Path, payload: bytes, *, allow_blocked_placeholder: bool = False) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file():
        if path.read_bytes()!=payload:
            if not (allow_blocked_placeholder and _is_blocked_placeholder(path)):
                raise FileExistsError(f"Refusing to overwrite existing split artifact with different content: {path}")
        else:
            return
    fd,name=tempfile.mkstemp(prefix=f".{path.name}.",suffix=".tmp",dir=path.parent)
    os.close(fd);temporary=Path(name)
    try:
        temporary.write_bytes(payload)
        os.replace(temporary,path)
    finally:
        if temporary.exists():temporary.unlink()


def materialize_loso_folds(manifest: Path, folds_json: Path, fold_root: Path, inventory_fingerprint: str) -> list[Path]:
    """Join LOSO assignments to full canonical rows and write immutable fold CSVs."""
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    folds = json.loads(folds_json.read_text(encoding="utf-8"))
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if folds.get("manifest_sha256") != manifest_sha:
        raise ValueError("LOSO assignments were generated from a different canonical manifest")
    if folds.get("speakers") != list(SPEAKERS) or folds.get("protocol") != "4-fold leave-one-Vietnamese-speaker-out":
        raise ValueError("LOSO file does not declare the required four-speaker Vietnamese protocol")
    by_id = {row["sample_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Canonical manifest has duplicate sample IDs")
    output_paths = []
    held_out = []
    for fold in folds.get("folds", []):
        number = int(fold["fold"])
        test_speaker = fold["test_speaker"]
        if test_speaker not in SPEAKERS or test_speaker in held_out:
            raise ValueError("Each Vietnamese speaker must be held out exactly once")
        assignments = fold.get("samples", [])
        assignment_ids = [a.get("sample_id") for a in assignments]
        if len(set(assignment_ids)) != len(assignment_ids) or set(assignment_ids) != set(by_id):
            raise ValueError(f"Fold {number} sample IDs do not exactly match the canonical manifest")
        materialized = []
        for assignment in assignments:
            row = dict(by_id[assignment["sample_id"]])
            if row["speaker_id"] != assignment["speaker_id"] or row.get("l1") != "Vietnamese":
                raise ValueError(f"Fold {number} speaker/L1 identity mismatch for {row['sample_id']}")
            if row.get("verified_actual_phones") != "true" or row.get("label_provenance") != "l2arctic_manual_annotation":
                raise ValueError(f"Fold {number} has unverified target {row['sample_id']}")
            row["split"] = assignment["split"]
            materialized.append(row)
        validate_loso_fold_rows(materialized, test_speaker)
        directory = fold_root / f"fold_{number}"
        directory.mkdir(parents=True, exist_ok=True)
        csv_path = directory / "split.csv"
        import io
        buffer=io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]) + (["split"] if "split" not in rows[0] else []))
        writer.writeheader(); writer.writerows(materialized)
        _write_new_or_identical(csv_path,buffer.getvalue().encode("utf-8"))
        metadata = {"fold": number, "test_speaker": test_speaker, "train_speakers": sorted({r["speaker_id"] for r in materialized if r["split"] == "train"}), "validation_sample_ids": sorted(r["sample_id"] for r in materialized if r["split"] == "validation"), "test_sample_ids": sorted(r["sample_id"] for r in materialized if r["split"] == "test"), "seed": fold["seed"], "inventory_fingerprint": inventory_fingerprint, "canonical_manifest_sha256": manifest_sha, "split_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(), "split_policy": "loso_with_utterance_level_validation"}
        _write_new_or_identical(directory / "fold_manifest.json",json.dumps(metadata,indent=2).encode("utf-8"))
        output_paths.append(csv_path); held_out.append(test_speaker)
    if set(held_out) != set(SPEAKERS) or len(output_paths) != 4:
        raise ValueError("LOSO file must contain four folds with each required test speaker exactly once")
    return output_paths


def validate_loso_fold_rows(rows: list[dict[str, str]], held_out_speaker: str) -> None:
    splits = {name: [r for r in rows if r.get("split") == name] for name in ("train", "validation", "test")}
    if any(not splits[name] for name in splits):
        raise ValueError("Every LOSO fold requires non-empty train, validation, and test utterances")
    ids = {name: {r["sample_id"] for r in rs} for name, rs in splits.items()}
    if ids["train"] & ids["validation"] or ids["train"] & ids["test"] or ids["validation"] & ids["test"]:
        raise ValueError("LOSO sample IDs must be disjoint across all splits")
    trainval_speakers = {r["speaker_id"] for name in ("train", "validation") for r in splits[name]}
    test_speakers = {r["speaker_id"] for r in splits["test"]}
    if test_speakers != {held_out_speaker} or held_out_speaker in trainval_speakers:
        raise ValueError("Held-out test speaker must be exclusive to the test split")
    if not trainval_speakers <= set(SPEAKERS):
        raise ValueError("Unexpected speaker in training/validation")
    for row in rows:
        if row.get("verified_actual_phones") != "true" or row.get("label_provenance") != "l2arctic_manual_annotation":
            raise ValueError(f"Unverified actual-phone row: {row.get('sample_id')}")


def make_vietnamese_loso(manifest: Path, json_path: Path, summary_path: Path, seed: int = 42, validation_fraction: float = 0.12) -> dict:
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Vietnamese LOSO requires a non-empty actual-phone manifest")
    if not 0.05 <= validation_fraction <= 0.20:
        raise ValueError("validation_fraction must be between 0.05 and 0.20")
    ids = [row.get("sample_id", "") for row in rows]
    if any(not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Manifest must have unique, non-empty sample IDs")
    if any(row.get("l1") != "Vietnamese" for row in rows):
        raise ValueError("Primary experiment accepts Vietnamese rows only")
    speakers = {row.get("speaker_id", "") for row in rows}
    if speakers != set(SPEAKERS):
        raise ValueError(f"LOSO requires exactly {list(SPEAKERS)}; found {sorted(speakers)}")
    for row in rows:
        if row.get("verified_actual_phones") != "true" or row.get("label_provenance") != "l2arctic_manual_annotation":
            raise ValueError(f"Unverified actual-phone target in {row.get('sample_id')}")
        if not row.get("audio_sha256"):
            raise ValueError(f"Canonical audio hash is missing for {row.get('sample_id')}")
    hashes = [row["audio_sha256"] for row in rows]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate canonical audio hashes detected")

    folds = []
    for fold_index, test_speaker in enumerate(SPEAKERS, start=1):
        eligible = [row for row in rows if row["speaker_id"] != test_speaker]
        validation_ids = set()
        validation_coverage = Counter()
        for speaker in SPEAKERS:
            speaker_rows = [row for row in eligible if row["speaker_id"] == speaker]
            if not speaker_rows:
                continue
            # Deterministic per-speaker shuffle; only allowed (non-test) utterances
            # contribute to validation, while speaker identity may also be in train.
            order = sorted(speaker_rows, key=lambda r: r["sample_id"])
            random.Random(f"{seed}:{fold_index}:{speaker}").shuffle(order)
            n_validation = max(1, round(len(order) * validation_fraction))
            validation_ids.update(r["sample_id"] for r in order[:n_validation])
            for row in order[:n_validation]:
                validation_coverage.update(json.loads(row.get("phone_labels", "[]")))
        fold_rows = []
        for row in rows:
            if row["speaker_id"] == test_speaker:
                split = "test"
            elif row["sample_id"] in validation_ids:
                split = "validation"
            else:
                split = "train"
            fold_rows.append({"sample_id": row["sample_id"], "speaker_id": row["speaker_id"], "split": split})
        train_ids = {r["sample_id"] for r in fold_rows if r["split"] == "train"}
        val_ids = {r["sample_id"] for r in fold_rows if r["split"] == "validation"}
        test_ids = {r["sample_id"] for r in fold_rows if r["split"] == "test"}
        train_speakers = {r["speaker_id"] for r in fold_rows if r["split"] == "train"}
        val_speakers = {r["speaker_id"] for r in fold_rows if r["split"] == "validation"}
        if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
            raise RuntimeError("Utterance leakage detected")
        if test_speaker in train_speakers | val_speakers or len(test_ids) == 0:
            raise RuntimeError("Held-out speaker leakage detected")
        folds.append({
            "fold": fold_index,
            "test_speaker": test_speaker,
            "train_speakers": sorted(train_speakers),
            "validation_speakers": sorted(val_speakers),
            "seed": seed,
            "validation_fraction_per_training_speaker": validation_fraction,
            "validation_phone_coverage": dict(sorted(validation_coverage.items())),
            "samples": fold_rows,
        })
    result = {
        "protocol": "4-fold leave-one-Vietnamese-speaker-out",
        "l1": "Vietnamese",
        "speakers": list(SPEAKERS),
        "seed": seed,
        "validation_fraction_per_training_speaker": validation_fraction,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "validation_note": "Validation utterances are disjoint from training utterances but share allowed training-speaker identities; held-out test speaker is absent from train and validation.",
        "folds": folds,
    }
    json_payload = json.dumps(result, indent=2).encode("utf-8")
    lines = ["# Vietnamese 4-fold LOSO split summary", "", f"- Seed: {seed}", "- Test speakers: HQTV, PNV, THV, TLV (once each).", "- Validation: utterance-disjoint 12% from each permitted training speaker.", "- Test speaker is fully absent from both train and validation.", ""]
    for fold in folds:
        counts = Counter(r["split"] for r in fold["samples"])
        lines.append(f"- Fold {fold['fold']}: test {fold['test_speaker']}; train speakers {', '.join(fold['train_speakers'])}; samples {dict(counts)}.")
    summary_payload = ("\n".join(lines) + "\n").encode("utf-8")
    # Validate both destinations first so a protected user artifact cannot leave a
    # half-updated JSON/summary pair. Only the exact pending-data sentinels may move.
    _assert_write_allowed(json_path, json_payload, allow_blocked_placeholder=True)
    _assert_write_allowed(summary_path, summary_payload, allow_blocked_placeholder=True)
    _write_new_or_identical(json_path, json_payload, allow_blocked_placeholder=True)
    _write_new_or_identical(summary_path, summary_payload, allow_blocked_placeholder=True)
    return result

"""Unified multi-dataset manifest: one row per utterance, one schema for every corpus.

Columns follow the multi-dataset plan, plus ``text`` (needed by M2 G2P/MFA), ``audio_sha256``, ``source`` and
``meta_json`` (dataset-specific provenance such as speaker age or the phone-map audit).
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable
from pathlib import Path

import soundfile as sf

from ..artifacts import sha256_file
from .phoneme_maps import CMU39

COLUMNS = (
    "utterance_id", "dataset", "speaker_id", "l1", "audio_path", "duration_sec", "text",
    "canonical_phones", "actual_phones", "actual_phones_verified", "phone_scores_json", "split_role",
    "audio_sha256", "source", "meta_json",
)
M3_TRAINING_ROLES = frozenset({"m3_stage1_train", "vn_loso"})
MIN_SECONDS = 0.3
MAX_TRAIN_SECONDS = 30.0
MAX_SECONDS = 90.0


def make_row(**values: object) -> dict[str, str]:
    """Build a row with every column; list/dict values are JSON-encoded, booleans lower-cased."""
    unknown = set(values) - set(COLUMNS)
    if unknown:
        raise ValueError(f"Unknown manifest columns: {sorted(unknown)}")
    row: dict[str, str] = {}
    for column in COLUMNS:
        value = values.get(column, "")
        if isinstance(value, bool):
            row[column] = "true" if value else "false"
        elif isinstance(value, (list, dict)):
            row[column] = json.dumps(value, ensure_ascii=False, sort_keys=isinstance(value, dict))
        elif isinstance(value, float):
            row[column] = f"{value:.6f}"
        else:
            row[column] = str(value)
    return row


def write_manifest(rows: Iterable[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path} does not have the unified manifest columns")
        return list(reader)


def validate_row(row: dict[str, str], *, check_audio: bool = True) -> None:
    """Raise ValueError if a row breaks the schema; audio checks open and hash the WAV."""
    uid = row.get("utterance_id", "")
    for column in ("utterance_id", "dataset", "speaker_id", "l1", "audio_path", "text"):
        if not row.get(column, "").strip() or row[column].strip().lower() == "nan":
            raise ValueError(f"{uid}: empty or NaN {column}")
    duration = float(row["duration_sec"])
    if not math.isfinite(duration) or not MIN_SECONDS <= duration <= MAX_SECONDS:
        raise ValueError(f"{uid}: duration {duration} s outside [{MIN_SECONDS}, {MAX_SECONDS}]")
    if row["actual_phones_verified"] not in {"true", "false"}:
        raise ValueError(f"{uid}: actual_phones_verified must be true or false")
    verified = row["actual_phones_verified"] == "true"
    canonical = json.loads(row["canonical_phones"])
    actual = json.loads(row["actual_phones"])
    if not isinstance(canonical, list) or not isinstance(actual, list):
        raise ValueError(f"{uid}: phone columns must be JSON lists")
    if any(p not in CMU39 for p in canonical):
        raise ValueError(f"{uid}: canonical phones outside CMU-39")
    if verified and (not actual or any(p not in CMU39 for p in actual)):
        raise ValueError(f"{uid}: verified actual phones must be a non-empty CMU-39 list")
    if row["split_role"] in M3_TRAINING_ROLES:
        if not verified:
            raise ValueError(f"{uid}: role {row['split_role']} requires verified actual phones")
        if duration > MAX_TRAIN_SECONDS:
            raise ValueError(f"{uid}: {duration} s is too long for CTC training")
    json.loads(row["phone_scores_json"] or "null")
    json.loads(row["meta_json"] or "null")
    if check_audio:
        path = Path(row["audio_path"])
        info = sf.info(str(path))
        if info.samplerate != 16000 or info.channels != 1:
            raise ValueError(f"{uid}: audio must be 16 kHz mono, got {info.samplerate} Hz x{info.channels}")
        if abs(info.duration - duration) > 0.01:
            raise ValueError(f"{uid}: duration_sec {duration} differs from audio {info.duration}")
        if sha256_file(path) != row["audio_sha256"]:
            raise ValueError(f"{uid}: audio SHA-256 mismatch")


def validate_manifest(rows: list[dict[str, str]], *, check_audio: bool = True) -> None:
    seen: set[str] = set()
    for row in rows:
        if row["utterance_id"] in seen:
            raise ValueError(f"Duplicate utterance_id {row['utterance_id']}")
        seen.add(row["utterance_id"])
        validate_row(row, check_audio=check_audio)

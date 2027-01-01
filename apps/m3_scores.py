"""Read an M3 ``<id>.m3.json`` + ``<id>.m3.npz`` pair for display (M3 service, demo, demo CLI).

The rules for ``scores_sha256`` are those of M4's adapter (contracts/m3/README.md): a recorded
digest must be well-formed and match; only an absent field is a legacy file, which is read and
reported as not verified. The NPZ is read once, and the arrays come from the hashed bytes.

Only NumPy and the standard library are used: the demo image has no module package, and M4's
adapter stays M4's own. ``tests/integration/test_m3_artifact_readers.py`` holds both to one table.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

NUM_CLASSES = 40


class M3ArtifactError(ValueError):
    """The pair is damaged, or its files do not belong together. The message is for the user."""


@dataclass(frozen=True)
class M3Pair:
    metadata: dict[str, Any]
    scores: np.ndarray  # [T, 40]
    frame_centers: np.ndarray  # [T], seconds
    decoded_phones: list[str]
    integrity_verified: bool  # False: the metadata records no digest


def _metadata(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_bytes().decode("utf-8"))
        # NaN and lone surrogates pass json.loads, but no reply could carry them.
        json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except OSError as exc:
        raise M3ArtifactError(f"Cannot read M3 metadata {path.name}") from exc
    except (ValueError, RecursionError) as exc:
        raise M3ArtifactError(f"M3 metadata {path.name} is not valid JSON") from exc
    if not isinstance(data, dict):
        raise M3ArtifactError(f"M3 metadata {path.name} must be a JSON object")
    if data.get("kind") != "asa_m3_phone_posteriors":
        raise M3ArtifactError(f"M3 metadata {path.name} has an unexpected kind")
    for key in ("sample_id", "scores_key", "frame_timing_key"):
        if not isinstance(data.get(key), str) or not data[key]:
            raise M3ArtifactError(f"M3 field {key!r} must be a non-empty string")
    if type(data.get("num_frames")) is not int or data["num_frames"] < 1:
        raise M3ArtifactError("M3 field 'num_frames' must be a positive integer")
    order = data.get("class_order")
    if (
        not isinstance(order, list)
        or len(order) != NUM_CLASSES
        or not all(isinstance(name, str) for name in order)
        or len(set(order)) != NUM_CLASSES
        or order[0] != "<blank>"
    ):
        raise M3ArtifactError("M3 field 'class_order' must be '<blank>' and 39 different phones")
    if "phone_to_id" in data and data["phone_to_id"] != {
        phone: index for index, phone in enumerate(order) if index
    }:
        raise M3ArtifactError("M3 fields 'class_order' and 'phone_to_id' contradict each other")
    return data


def _check_digest(metadata: dict[str, Any], raw: bytes, name: str) -> bool:
    """True when the recorded digest matches ``raw``, False when none is recorded."""
    if "scores_sha256" not in metadata:
        return False
    recorded = metadata["scores_sha256"]
    if not isinstance(recorded, str) or not re.fullmatch(r"[0-9a-f]{64}", recorded):
        raise M3ArtifactError(
            "M3 field 'scores_sha256' must be 64 lower-case hexadecimal characters"
        )
    if hashlib.sha256(raw).hexdigest() != recorded:
        raise M3ArtifactError(
            f"M3 scores file {name} does not match scores_sha256 in its metadata: it was changed "
            "or belongs to another export"
        )
    return True


def _array(npz: Any, key: str, name: str) -> np.ndarray:
    if key not in npz.files:
        raise M3ArtifactError(f"NPZ {name} is missing array {key!r}")
    try:
        return np.asarray(npz[key])
    except Exception as exc:  # NumPy and zipfile raise many types; pickled arrays: ValueError
        raise M3ArtifactError(f"Cannot read NPZ array {key!r} in {name}") from exc


def _numbers(npz: Any, key: str, name: str, shape: tuple[int, ...]) -> np.ndarray:
    array = _array(npz, key, name)
    if array.dtype.kind not in "fiu" or array.shape != shape:
        raise M3ArtifactError(
            f"NPZ array {key!r} in {name} must be numbers of the declared shape {list(shape)}"
        )
    if not np.isfinite(array).all():
        raise M3ArtifactError(f"NPZ array {key!r} in {name} must be finite")
    return array


def read_m3_pair(json_path: Path, scores_path: Path) -> M3Pair:
    """Load the pair, or raise :class:`M3ArtifactError`. ``scores_path`` is the caller's choice;
    the metadata's ``scores_file`` must name that same file and is never opened itself."""
    metadata = _metadata(json_path)
    name = scores_path.name
    if metadata.get("scores_file") != name:
        raise M3ArtifactError(f"M3 field 'scores_file' must name the scores file {name}")
    try:
        raw = scores_path.read_bytes()
    except OSError as exc:
        raise M3ArtifactError(f"Cannot read NPZ {name}") from exc
    verified = _check_digest(metadata, raw, name)
    try:
        npz = np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception as exc:
        raise M3ArtifactError(f"Cannot read NPZ {name}") from exc
    if not isinstance(npz, np.lib.npyio.NpzFile):
        raise M3ArtifactError(f"Cannot read NPZ {name}: it holds one array, not an archive")
    frames = metadata["num_frames"]
    with npz:
        scores = _numbers(npz, metadata["scores_key"], name, (frames, NUM_CLASSES))
        centers = _numbers(npz, metadata["frame_timing_key"], name, (frames,)).astype(np.float64)
        decoded = _array(npz, "decoded_phones", name)
    if ((scores < 0) | (scores > 1 + 1e-4)).any():  # shown as confidence
        raise M3ArtifactError(f"NPZ array 'scores' in {name} must be probabilities")
    if (np.diff(centers) <= 0).any():
        raise M3ArtifactError(f"NPZ frame times in {name} must be strictly increasing")
    labels = decoded.tolist()
    if decoded.ndim != 1 or not all(label in metadata["class_order"][1:] for label in labels):
        raise M3ArtifactError(f"NPZ array 'decoded_phones' in {name} must list known phones")
    return M3Pair(
        metadata=metadata,
        scores=scores.astype(np.float32),
        frame_centers=centers,
        decoded_phones=labels,
        integrity_verified=verified,
    )

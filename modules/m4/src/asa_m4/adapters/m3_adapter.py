"""M3 adapter: ``<id>.m3.json`` + ``<id>.m3.npz`` -> :class:`M3Evidence`.

Everything needed to interpret the scores must be declared explicitly: score
type, class count, CTC blank id, inventory id/version and how frame timing is
defined.  Ambiguous or missing metadata is rejected - M4 never guesses a frame
stride, receptive field or timestamp offset.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..acoustic.posterior_processor import process_scores
from ..config import M4Config
from ..exceptions import (
    FrameTimingError,
    InventoryMismatchError,
    M3InputMissingError,
    M3SchemaError,
)
from ..hashing import normalise_sha256
from ..inventory import PhoneInventory
from ..schemas.m3_input import (
    M3_KIND,
    M3_TIMING_TYPES,
    NPZ_DECODED_CONF,
    NPZ_DECODED_END,
    NPZ_DECODED_IDS,
    NPZ_DECODED_PHONES,
    NPZ_DECODED_START,
    NPZ_FRAME_END,
    NPZ_FRAME_START,
    REQUIRED_M3_FIELDS,
    DecodedSequence,
    FrameTiming,
    M3Evidence,
    M3Metadata,
)

CONTRACT_HELP = (
    "M4 needs M3 output in the versioned adapter contract (see docs/data_contract.md): "
    "<id>.m3.json (metadata) + <id>.m3.npz (scores [T,40], frame_start_seconds, "
    "frame_end_seconds). M4 will not fabricate M3 predictions."
)


def _model_provenance(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise M3SchemaError("M3 model_provenance must be an object when present")
    return dict(raw)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise M3SchemaError(f"M3 field {name!r} must be an integer, got {value!r}")
    return value


def _as_pos_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise M3SchemaError(f"M3 field {name!r} must be a number, got {value!r}")
    v = float(value)
    if not np.isfinite(v) or v <= 0:
        raise M3SchemaError(f"M3 field {name!r} must be finite and > 0, got {value!r}")
    return v


def _checked_sha(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return normalise_sha256(value)
    except ValueError as exc:
        raise M3SchemaError(f"M3 field 'audio_sha256': {exc}") from exc


def parse_m3_metadata(
    data: Any, cfg: M4Config, *, source_name: str, source_sha256: str | None = None
) -> M3Metadata:
    if not isinstance(data, dict):
        raise M3SchemaError("M3 metadata root must be a JSON object")
    missing = [k for k in REQUIRED_M3_FIELDS if k not in data]
    if missing:
        raise M3SchemaError(f"M3 metadata missing required field(s): {missing}. {CONTRACT_HELP}")
    if data["kind"] != M3_KIND:
        raise M3SchemaError(f"M3 kind must be {M3_KIND!r}, got {data['kind']!r}")
    if str(data["schema_version"]) not in cfg.schema.m3_schema_versions:
        raise M3SchemaError(
            f"Unsupported M3 schema_version {data['schema_version']!r}; "
            f"supported: {list(cfg.schema.m3_schema_versions)}"
        )
    if not isinstance(data["sample_id"], str) or not data["sample_id"]:
        raise M3SchemaError("M3 sample_id must be a non-empty string")
    timing_type = data["frame_timing_type"]
    if timing_type not in M3_TIMING_TYPES:
        raise FrameTimingError(
            f"frame_timing_type {timing_type!r} is ambiguous/unsupported; use one of "
            f"{list(M3_TIMING_TYPES)}. M4 does not reconstruct timing from a frame shift."
        )
    timing_key = data.get("frame_timing_key")
    if timing_type == "centers" and not isinstance(timing_key, str):
        raise FrameTimingError("frame_timing_type='centers' requires 'frame_timing_key'.")
    sr = data.get("audio_sample_rate_hz")
    sha = data.get("audio_sha256")
    return M3Metadata(
        schema_version=str(data["schema_version"]),
        sample_id=data["sample_id"],
        speaker_id=None if data.get("speaker_id") is None else str(data["speaker_id"]),
        phone_inventory_id=str(data["phone_inventory_id"]),
        phone_inventory_version=str(data["phone_inventory_version"]),
        ctc_blank_id=_as_int(data["ctc_blank_id"], "ctc_blank_id"),
        num_classes=_as_int(data["num_classes"], "num_classes"),
        num_frames=_as_int(data["num_frames"], "num_frames"),
        scores_type=str(data["scores_type"]),
        scores_file=str(data["scores_file"]),
        scores_key=str(data["scores_key"]),
        audio_duration_seconds=_as_pos_float(
            data["audio_duration_seconds"], "audio_duration_seconds"
        ),
        audio_sample_rate_hz=None if sr is None else _as_int(sr, "audio_sample_rate_hz"),
        audio_sha256=_checked_sha(sha),
        model_name=str(data["model_name"]),
        model_revision=None if data.get("model_revision") is None else str(data["model_revision"]),
        frame_timing_type=timing_type,
        frame_timing_key=timing_key if isinstance(timing_key, str) else None,
        decoding_mode=None if data.get("decoding_mode") is None else str(data["decoding_mode"]),
        source_name=source_name,
        source_sha256=source_sha256,
        model_provenance=_model_provenance(data.get("model_provenance")),
    )


def _get_array(npz: Any, key: str, what: str) -> np.ndarray:
    if key not in npz.files:
        raise M3SchemaError(f"NPZ is missing array {key!r} ({what}). Present: {sorted(npz.files)}")
    return np.asarray(npz[key])


def build_frame_timing(npz: Any, meta: M3Metadata, cfg: M4Config) -> FrameTiming:
    T = meta.num_frames
    tol = cfg.timing.monotonic_tolerance_seconds
    dur_tol = cfg.timing.audio_duration_tolerance_seconds
    dur = meta.audio_duration_seconds

    def _check_1d(a: np.ndarray, name: str) -> np.ndarray:
        if a.ndim != 1 or a.shape[0] != T:
            raise FrameTimingError(
                f"{name} must have shape [{T}] (one entry per frame); got {a.shape}."
            )
        if a.dtype.kind not in "fiu":
            raise FrameTimingError(f"{name} must be numeric; got {a.dtype}.")
        f = a.astype(np.float64)
        if not np.isfinite(f).all():
            raise FrameTimingError(f"{name} contains NaN/Inf.")
        return f

    if meta.frame_timing_type == "intervals":
        starts = _check_1d(_get_array(npz, NPZ_FRAME_START, "frame start times"), NPZ_FRAME_START)
        ends = _check_1d(_get_array(npz, NPZ_FRAME_END, "frame end times"), NPZ_FRAME_END)
        if (ends <= starts).any():
            raise FrameTimingError("Every frame must satisfy end > start.")
        if T > 1:
            if (np.diff(starts) <= 0).any():
                raise FrameTimingError(
                    "frame_start_seconds must be strictly increasing (duplicate or "
                    "out-of-order frame timestamps)."
                )
            if (ends[:-1] > starts[1:] + tol).any():
                raise FrameTimingError("Frames overlap each other; timing is ambiguous.")
        if starts[0] < -dur_tol or ends[-1] > dur + dur_tol:
            raise FrameTimingError(
                f"Frame timing [{starts[0]:.4f}, {ends[-1]:.4f}] s lies outside the audio "
                f"duration {dur:.4f} s (tolerance {dur_tol} s)."
            )
        return FrameTiming("intervals", starts, ends, (starts + ends) / 2.0)

    centers = _check_1d(_get_array(npz, meta.frame_timing_key or "", "frame centres"), "centers")
    if T > 1 and (np.diff(centers) <= 0).any():
        raise FrameTimingError("Frame centres must be strictly increasing (no duplicates).")
    if centers[0] < -dur_tol or centers[-1] > dur + dur_tol:
        raise FrameTimingError("Frame centres lie outside the audio duration.")
    return FrameTiming("centers", None, None, centers)


def _build_decoded(
    npz: Any, meta: M3Metadata, inventory: PhoneInventory, cfg: M4Config
) -> DecodedSequence | None:
    if NPZ_DECODED_IDS not in npz.files:
        return None
    if meta.decoding_mode is None:
        raise M3SchemaError(
            "NPZ contains decoded_phone_ids but metadata has no 'decoding_mode'. M4 cannot "
            "establish that the sequence is independent of the M2 target (not forced)."
        )
    if meta.decoding_mode not in cfg.sequence.allowed_decoding_modes:
        raise M3SchemaError(
            f"decoding_mode {meta.decoding_mode!r} not allowed "
            f"({list(cfg.sequence.allowed_decoding_modes)}); target-constrained decoding "
            "cannot be used for mispronunciation diagnosis."
        )
    ids = _get_array(npz, NPZ_DECODED_IDS, "decoded ids").astype(np.int64)
    if ids.ndim != 1:
        raise M3SchemaError("decoded_phone_ids must be 1-D")
    valid = set(inventory.id_to_phone)
    bad = sorted({int(i) for i in ids if int(i) not in valid})
    if bad:
        raise InventoryMismatchError(
            f"decoded_phone_ids contain ids not in the inventory (or the blank id): {bad}"
        )
    if NPZ_DECODED_PHONES in npz.files:
        labels = [str(x) for x in npz[NPZ_DECODED_PHONES]]
        expected = [inventory.id_to_phone[int(i)] for i in ids]
        if [lab.upper() for lab in labels] != expected:
            raise InventoryMismatchError("decoded_phones labels disagree with decoded_phone_ids.")
    starts = ends = conf = None
    if NPZ_DECODED_START in npz.files or NPZ_DECODED_END in npz.files:
        starts = _get_array(npz, NPZ_DECODED_START, "decoded starts").astype(np.float64)
        ends = _get_array(npz, NPZ_DECODED_END, "decoded ends").astype(np.float64)
        if starts.shape != ids.shape or ends.shape != ids.shape:
            raise M3SchemaError("decoded start/end arrays must match decoded_phone_ids length")
        if not (np.isfinite(starts).all() and np.isfinite(ends).all()) or (ends < starts).any():
            raise M3SchemaError("decoded timing must be finite with end >= start")
    if NPZ_DECODED_CONF in npz.files:
        conf = _get_array(npz, NPZ_DECODED_CONF, "decoded confidence").astype(np.float64)
        if conf.shape != ids.shape:
            raise M3SchemaError("decoded_confidence must match decoded_phone_ids length")
    return DecodedSequence(ids, starts, ends, conf, "m3", meta.decoding_mode)


def load_m3(
    json_path: str | Path | None,
    scores_path: str | Path | None,
    cfg: M4Config,
    inventory: PhoneInventory,
) -> M3Evidence:
    if json_path is None or not Path(json_path).is_file():
        raise M3InputMissingError(f"M3 metadata file not found: {json_path}. {CONTRACT_HELP}")
    jp = Path(json_path)
    raw = jp.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise M3SchemaError(f"M3 metadata {jp} is not valid JSON: {exc}") from exc
    meta = parse_m3_metadata(
        data, cfg, source_name=jp.name, source_sha256=hashlib.sha256(raw).hexdigest()
    )

    sp = Path(scores_path) if scores_path else jp.parent / meta.scores_file
    if not sp.is_file():
        raise M3InputMissingError(f"M3 scores file not found: {sp}. {CONTRACT_HELP}")

    # --- inventory consistency (never assume ids mean the same phone) -----------------
    if meta.phone_inventory_id != inventory.inventory_id or (
        meta.phone_inventory_version != inventory.version
    ):
        raise InventoryMismatchError(
            f"M3 inventory {meta.phone_inventory_id}@{meta.phone_inventory_version} != "
            f"M4/M2 inventory {inventory.inventory_id}@{inventory.version}."
        )
    if meta.ctc_blank_id != inventory.blank_id:
        raise InventoryMismatchError(
            f"M3 ctc_blank_id={meta.ctc_blank_id} != inventory blank id {inventory.blank_id}."
        )
    if meta.num_classes != inventory.num_classes:
        raise InventoryMismatchError(
            f"M3 num_classes={meta.num_classes} != inventory num_classes={inventory.num_classes}."
        )
    declared_map = data.get("phone_to_id")
    if (
        declared_map is not None
        and {k.upper(): v for k, v in declared_map.items() if v != meta.ctc_blank_id}
        != inventory.phone_to_id
    ):
        raise InventoryMismatchError("M3 'phone_to_id' differs from the M2/M4 inventory map.")

    try:
        npz = np.load(sp, allow_pickle=False)
    except (ValueError, OSError) as exc:
        raise M3SchemaError(f"Cannot read NPZ {sp}: {exc}") from exc
    with npz:
        scores = _get_array(npz, meta.scores_key, "score matrix")
        if scores.shape != (meta.num_frames, meta.num_classes):
            raise M3SchemaError(
                f"scores shape {scores.shape} != declared (num_frames, num_classes)="
                f"({meta.num_frames}, {meta.num_classes})"
            )
        processed = process_scores(
            scores, meta.scores_type, cfg.scores, expected_classes=inventory.num_classes
        )
        timing = build_frame_timing(npz, meta, cfg)
        decoded = _build_decoded(npz, meta, inventory, cfg)

    return M3Evidence(
        meta=meta,
        probs=processed.probs,
        log_probs=processed.log_probs,
        timing=timing,
        decoded=decoded,
        scores_file_sha256=_sha256(sp),
        warnings=list(processed.warnings),
        processing={
            "scores_type_declared": meta.scores_type,
            "softmax_applied": processed.softmax_applied,
        },
    )

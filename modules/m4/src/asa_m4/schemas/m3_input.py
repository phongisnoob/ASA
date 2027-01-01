"""M3 input contract (adapter contract v1.0).

NOTE: this is a *proposed* contract.  No real M3 implementation was available
when M4 was written; if an actual M3 schema exists, write a dedicated adapter
that produces :class:`M3Evidence` rather than changing M3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

M3_KIND = "asa_m3_phone_posteriors"
M3_SCORE_TYPES = ("logits", "probabilities", "log_probabilities")
M3_TIMING_TYPES = ("intervals", "centers")

# Fixed NPZ array names of the contract (scores / timing key names are declared in the JSON).
NPZ_FRAME_START = "frame_start_seconds"
NPZ_FRAME_END = "frame_end_seconds"
NPZ_DECODED_IDS = "decoded_phone_ids"
NPZ_DECODED_PHONES = "decoded_phones"
NPZ_DECODED_START = "decoded_start_seconds"
NPZ_DECODED_END = "decoded_end_seconds"
NPZ_DECODED_CONF = "decoded_confidence"

REQUIRED_M3_FIELDS = (
    "schema_version",
    "kind",
    "sample_id",
    "phone_inventory_id",
    "phone_inventory_version",
    "ctc_blank_id",
    "num_classes",
    "num_frames",
    "scores_type",
    "scores_file",
    "scores_key",
    "audio_duration_seconds",
    "frame_timing_type",
    "model_name",
)


@dataclass(frozen=True)
class M3Metadata:
    schema_version: str
    sample_id: str
    speaker_id: str | None
    phone_inventory_id: str
    phone_inventory_version: str
    ctc_blank_id: int
    num_classes: int
    num_frames: int
    scores_type: str
    scores_file: str
    scores_key: str
    audio_duration_seconds: float
    audio_sample_rate_hz: int | None
    audio_sha256: str | None
    model_name: str
    model_revision: str | None
    frame_timing_type: str
    frame_timing_key: str | None
    decoding_mode: str | None
    source_name: str
    source_sha256: str | None = None
    model_provenance: dict[str, Any] | None = None
    scores_sha256: str | None = None  # recorded NPZ digest; None for metadata without one


@dataclass(frozen=True)
class FrameTiming:
    kind: str  # "intervals" | "centers"
    starts: np.ndarray | None
    ends: np.ndarray | None
    centers: np.ndarray

    @property
    def n_frames(self) -> int:
        return int(self.centers.shape[0])


@dataclass(frozen=True)
class DecodedSequence:
    phone_ids: np.ndarray  # collapsed, blank-free
    starts: np.ndarray | None
    ends: np.ndarray | None
    confidences: np.ndarray | None
    source: str  # "m3" | "m4_greedy_from_m3_posteriors"
    decoding_mode: str

    @property
    def has_timing(self) -> bool:
        return self.starts is not None and self.ends is not None

    def __len__(self) -> int:
        return int(self.phone_ids.shape[0])


@dataclass
class M3Evidence:
    meta: M3Metadata
    probs: np.ndarray  # [T, C] float64 probabilities
    log_probs: np.ndarray  # [T, C] float64 log-probabilities
    timing: FrameTiming
    decoded: DecodedSequence | None
    scores_file_sha256: str | None = None  # computed from the bytes that were loaded
    # True only when the metadata recorded that digest; unrelated to the calibration scope.
    scores_integrity_verified: bool = False
    warnings: list[str] = field(default_factory=list)
    processing: dict[str, Any] = field(default_factory=dict)

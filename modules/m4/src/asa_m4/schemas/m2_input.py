"""In-memory representation of the M2 v1.0 JSON contract (fields M4 needs).

Only fields documented in the ASA M2 data contract are read.  ``realized_phone``
is intentionally NOT represented: M2 sets it to null with status
``not_determined_by_forced_alignment`` and M4 must never read or infer from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class M2Interval:
    """One entry of ``phone_alignments`` (phone *or* silence)."""

    list_position: int
    label_role: str
    start_time: float | None
    end_time: float | None
    phone_index: int | None = None
    interval_index: int | None = None
    word_index: int | None = None
    aligned_label: str | None = None
    aligned_base_phone: str | None = None
    aligned_phone_id: int | None = None
    canonical_phone_index: int | None = None
    canonical_target_phone: str | None = None
    canonical_target_stress: int | None = None
    source_tier: str | None = None
    realized_phone_status: str | None = None
    realized_phone_nonnull_ignored: bool = False

    @property
    def is_phone(self) -> bool:
        return self.label_role == "phone"


@dataclass(frozen=True)
class M2Flag:
    code: str
    severity: str | None
    message: str | None = None
    word_index: int | None = None


@dataclass(frozen=True)
class M2CanonicalPhone:
    """One expected (target) phone of M2 ``canonical_phones``.

    Real M2 v1.0 items carry ``index, word_index, token, variant_id, base_phone, phone_id,
    stress`` (+ optional ``ipa_display``, ``selection_method``); older/looser shapes populate
    only the first four fields.  ``phone`` is always the stress-free base label.
    """

    index: int
    phone: str
    stress: int | None = None
    word_index: int | None = None
    phone_id: int | None = None
    token: str | None = None
    variant_id: str | None = None
    ipa_display: str | None = None
    selection_method: str | None = None


@dataclass
class M2Record:
    schema_version: str
    sample_id: str
    speaker_id: str | None
    reference_text: str | None
    alignment_status: str
    qc_summary: Any
    flags: list[M2Flag]
    word_texts: dict[int, str]
    intervals: list[M2Interval]
    canonical_phones: list[M2CanonicalPhone] | None
    audio_sha256: str | None
    source_name: str
    source_sha256: str | None = None
    parse_warnings: list[str] = field(default_factory=list)

    @property
    def phone_intervals(self) -> list[M2Interval]:
        """Only ``label_role == 'phone'`` records (silence is never a phoneme)."""
        return [iv for iv in self.intervals if iv.is_phone]

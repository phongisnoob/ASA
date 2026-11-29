"""Assess whether an M2 alignment can support acoustic diagnosis.

M2 ``success`` only means MFA produced an alignment for the *expected* transcript;
it never proves the learner pronounced anything correctly, and M2 boundaries are
approximate.  This module decides which records M4 may analyse at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ..config import AlignmentQCConfig
from ..inventory import PhoneInventory, split_stress
from ..schemas.m2_input import M2CanonicalPhone, M2Record
from ..schemas.m4_output import Reason


@dataclass
class AlignmentAssessment:
    usable: bool
    fatal_reasons: list[str] = field(default_factory=list)
    flags: list[dict[str, Any]] = field(default_factory=list)
    phone_issues: dict[int, list[str]] = field(default_factory=dict)  # key: interval list_position
    missing_targets: list[M2CanonicalPhone] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "ok" if self.usable else Reason.INSUFFICIENT_ALIGNMENT_QUALITY


def _flag(code: str, severity: str, message: str, source: str = "m4") -> dict[str, Any]:
    return {"code": code, "severity": severity, "message": message, "source": source}


def assess_alignment(
    m2: M2Record,
    inventory: PhoneInventory,
    qc: AlignmentQCConfig,
    *,
    audio_duration: float | None = None,
    duration_tolerance: float = 0.0,
) -> AlignmentAssessment:
    out = AlignmentAssessment(usable=True)

    # ---- record-level -----------------------------------------------------------------
    if m2.alignment_status not in qc.accepted_statuses:
        out.fatal_reasons.append(f"alignment_status={m2.alignment_status!r}_not_accepted")

    blocked_words: set[int] = set()
    for f in m2.flags:
        sev = f.severity or "unspecified"
        if f.code in qc.info_flag_codes:
            out.flags.append(_flag(f.code, "info", f.message or "", "m2"))
            continue
        if f.code in qc.word_blocking_flag_codes and f.word_index is not None:
            blocked_words.add(f.word_index)
            out.flags.append(_flag(f.code, "warning", f.message or "", "m2"))
            continue
        is_error = (
            f.severity in qc.error_severities
            or f.code in qc.error_flag_codes
            or f.code in qc.word_blocking_flag_codes  # word-blocking flag without a word index
        )
        if is_error:
            out.fatal_reasons.append(f"m2_error_flag:{f.code}")
            out.flags.append(_flag(f.code, "error", f.message or "", "m2"))
        else:
            out.flags.append(
                _flag(f.code, "warning" if sev != "info" else "info", f.message or "", "m2")
            )

    for w in m2.parse_warnings:
        out.flags.append(
            _flag(w, "warning", "M2 parsing was tolerant here; verify against M2 docs", "m4")
        )

    phones = m2.phone_intervals
    if not phones:
        out.fatal_reasons.append("no_phone_intervals")

    seen_idx: set[int] = set()
    for iv in phones:
        if iv.phone_index in seen_idx:
            out.fatal_reasons.append(f"duplicate_phone_index:{iv.phone_index}")
        if iv.phone_index is not None:
            seen_idx.add(iv.phone_index)
        if iv.realized_phone_nonnull_ignored:
            out.flags.append(
                _flag(
                    "m2_realized_phone_present_ignored",
                    "warning",
                    f"phone_index={iv.phone_index}: M2 realized_phone is non-null (contract says "
                    "null). M4 ignores it.",
                    "m4",
                )
            )

    # ---- per phone interval -------------------------------------------------------------
    tol = qc.interval_tolerance_seconds
    prev_end: float | None = None
    overlap_seen = False
    for iv in phones:
        issues: list[str] = []
        s, e = iv.start_time, iv.end_time
        if iv.canonical_target_phone is None:
            issues.append(Reason.NO_CANONICAL_TARGET)
        else:
            try:
                base, _ = split_stress(iv.canonical_target_phone)
                if base not in inventory.phone_to_id:
                    issues.append(Reason.UNSUPPORTED_PHONE)
            except ValueError:
                issues.append(Reason.UNSUPPORTED_PHONE)
        if s is None or e is None or not (math.isfinite(s) and math.isfinite(e)) or s < 0 or e < s:
            issues.append(Reason.INVALID_TIMESTAMPS)
        else:
            if e == s:
                issues.append(Reason.ZERO_DURATION)
            if audio_duration is not None and e > audio_duration + duration_tolerance:
                issues.append(Reason.OUTSIDE_AUDIO)
            if prev_end is not None and s < prev_end - tol:
                overlap_seen = True
            prev_end = e
        if iv.aligned_label is not None and iv.aligned_label.strip() == "":
            issues.append(Reason.EMPTY_ALIGNED_LABEL)
        if iv.word_index is not None and iv.word_index in blocked_words:
            issues.append(Reason.WORD_BLOCKED)
        if issues:
            out.phone_issues[iv.list_position] = issues
    if overlap_seen:
        out.flags.append(
            _flag(
                "overlapping_or_unordered_phone_intervals",
                "warning",
                "M2 phone intervals overlap or are unordered",
            )
        )

    # ---- canonical targets: availability, consistency, completeness -----------------------
    if m2.canonical_phones is None:
        out.flags.append(
            _flag(
                "canonical_phones_unavailable_missing_target_check_skipped",
                "warning",
                "M2 canonical_phones could not be used, so missing-target detection and the "
                "interval/target consistency check were NOT performed for this record.",
            )
        )
    else:
        by_index = {cp.index: cp for cp in m2.canonical_phones}
        indices = sorted(by_index)
        if indices and indices != list(range(indices[0], indices[0] + len(indices))):
            out.flags.append(
                _flag(
                    "canonical_phone_indices_not_contiguous",
                    "warning",
                    f"canonical phone indices {indices[:6]}... have gaps; a target phone may have "
                    "been lost upstream",
                )
            )
        n_inconsistent = 0
        for iv in phones:
            if iv.canonical_phone_index is None:
                continue
            cp = by_index.get(iv.canonical_phone_index)
            bad = cp is None
            if cp is not None and iv.canonical_target_phone is not None:
                try:
                    bad = split_stress(iv.canonical_target_phone)[0] != cp.phone
                except ValueError:
                    bad = False  # reported as unsupported_target_phone already
            if bad:
                n_inconsistent += 1
                out.phone_issues.setdefault(iv.list_position, []).append(
                    Reason.CANONICAL_INCONSISTENT
                )
            elif cp is not None and cp.word_index is not None and iv.word_index != cp.word_index:
                out.flags.append(
                    _flag(
                        "interval_word_index_differs_from_canonical_phone",
                        "warning",
                        f"phone_index={iv.phone_index}: word_index {iv.word_index} != "
                        f"canonical word_index {cp.word_index}",
                    )
                )
        if n_inconsistent:
            out.flags.append(
                _flag(
                    "interval_target_inconsistent_with_canonical_phones",
                    "warning",
                    f"{n_inconsistent} phone interval(s) name a target different from (or an index "
                    "absent from) canonical_phones; they are not evaluated",
                )
            )
        have = {iv.canonical_phone_index for iv in phones if iv.canonical_phone_index is not None}
        out.missing_targets = [cp for cp in m2.canonical_phones if cp.index not in have]
        if out.missing_targets:
            out.flags.append(
                _flag(
                    "target_phones_without_interval",
                    "warning",
                    f"{len(out.missing_targets)} canonical phone(s) have no M2 phone interval",
                )
            )

    # ---- is anything evaluable at all? ---------------------------------------------------
    if phones and all(iv.list_position in out.phone_issues for iv in phones):
        out.fatal_reasons.append("no_evaluable_phone_intervals")

    out.usable = not out.fatal_reasons
    return out

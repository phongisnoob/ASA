"""M4 output contract (schema_version 1.0): constants + structural validator."""

from __future__ import annotations

import math
from typing import Any

SCHEMA_VERSION = "1.0"
KIND = "asa_m4_mdd_result"

DECISIONS = ("correct", "substitution", "deletion", "insertion", "uncertain", "not_evaluated")
ERROR_TYPES = ("substitution", "deletion", "insertion")
ANALYSIS_STATUSES = ("scored_uncalibrated", "scored_calibrated", "insufficient_alignment_quality")

PHONE_FIELDS = (
    "phone_index",
    "canonical_phone_index",
    "word_index",
    "word",
    "target_phone",
    "target_phone_id",
    "target_stress",
    "start_time",
    "end_time",
    "duration",
    "frames_used",
    "target_posterior_mean",
    "target_mean_log_posterior",
    "best_competing_phone",
    "best_competing_phone_id",
    "best_competing_posterior_mean",
    "log_margin",
    "blank_posterior_mean",
    "posterior_entropy",
    "predicted_phone_hypothesis",
    "error_candidate",
    "decision",
    "error_type",
    "calibrated_confidence",
    "calibrated_error_probability",
    "evidence",
    "reason_codes",
)

TOP_LEVEL_FIELDS = (
    "schema_version",
    "kind",
    "sample_id",
    "speaker_id",
    "reference_text",
    "m2_source",
    "m3_source",
    "phone_inventory",
    "analysis_status",
    "phone_results",
    "insertion_candidates",
    "word_results",
    "summary",
    "calibration",
    "quality_flags",
    "provenance",
)


class Reason:
    """Machine-readable reason codes (stable vocabulary, documented in docs/algorithm.md)."""

    NOT_CALIBRATED = "not_calibrated"
    CALIBRATION_SPEAKER_IN_DEVELOPMENT = "calibration_speaker_in_development_set"
    INSUFFICIENT_ALIGNMENT_QUALITY = "insufficient_alignment_quality"
    INSUFFICIENT_ACOUSTIC_EVIDENCE = "insufficient_acoustic_evidence"
    ZERO_DURATION = "zero_duration_interval"
    INVALID_TIMESTAMPS = "invalid_interval_timestamps"
    OUTSIDE_AUDIO = "interval_outside_audio"
    UNSUPPORTED_PHONE = "unsupported_target_phone"
    NO_CANONICAL_TARGET = "no_canonical_target"
    MISSING_PHONE_INTERVAL = "missing_phone_interval"
    EMPTY_ALIGNED_LABEL = "empty_aligned_label"
    WORD_BLOCKED = "word_blocked_by_m2_flag"
    CANONICAL_INCONSISTENT = "canonical_target_inconsistent"
    SHORT_INTERVAL = "interval_shorter_than_frame"
    MARGIN_NOT_APPLIED = "margin_not_applied_interval_too_short"
    BLANK_TOP_CLASS = "blank_is_top_class_in_segment"
    ALIGNER_LABEL_DIFFERS = "aligner_label_differs_from_canonical"
    COMPETITOR_BETTER = "competitor_better_supported"
    TARGET_BETTER = "target_better_supported"
    SEQ_SUBSTITUTION = "sequence_alignment_substitution"
    SEQ_DELETION = "sequence_alignment_deletion"
    SEQ_MATCH = "sequence_alignment_match"
    SEQ_UNAVAILABLE = "sequence_evidence_unavailable"
    SCORE_BELOW_THRESHOLD = "score_below_calibrated_threshold"
    SCORE_ABOVE_THRESHOLD = "score_above_calibrated_threshold"
    IN_UNCERTAIN_BAND = "score_within_uncertain_band"
    CONFLICT = "conflicting_detection_and_sequence_evidence"
    ACOUSTIC_ONLY_DIAGNOSIS = "acoustic_only_diagnosis"
    TYPE_UNDETERMINED = "error_detected_type_undetermined"
    INSERTION_NOT_CALIBRATED = "insertion_not_calibrated"
    INSERTION_NO_TIMING = "insertion_detection_unavailable_no_decoded_timing"


def _bad_number(x: Any) -> bool:
    return isinstance(x, float) and not math.isfinite(x)


def _walk_numbers(obj: Any, path: str, problems: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _walk_numbers(v, f"{path}.{k}", problems)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _walk_numbers(v, f"{path}[{i}]", problems)
    elif _bad_number(obj):
        problems.append(f"{path}: non-finite number")


def validate_output(result: dict[str, Any]) -> list[str]:
    """Return a list of structural problems (empty list = valid)."""
    problems: list[str] = []
    for key in TOP_LEVEL_FIELDS:
        if key not in result:
            problems.append(f"missing top-level field {key!r}")
    if problems:
        return problems
    if result["kind"] != KIND:
        problems.append("kind mismatch")
    if result["schema_version"] != SCHEMA_VERSION:
        problems.append("schema_version mismatch")
    if result["analysis_status"] not in ANALYSIS_STATUSES:
        problems.append(f"bad analysis_status {result['analysis_status']!r}")
    calibrated = bool(result["calibration"].get("applied"))
    for i, pr in enumerate(result["phone_results"]):
        where = f"phone_results[{i}]"
        for f in PHONE_FIELDS:
            if f not in pr:
                problems.append(f"{where}: missing field {f!r}")
        if any(f not in pr for f in ("decision", "error_type", "calibrated_confidence")):
            continue
        d, et = pr["decision"], pr["error_type"]
        if d not in DECISIONS:
            problems.append(f"{where}: bad decision {d!r}")
        if et is not None and et not in ERROR_TYPES:
            problems.append(f"{where}: bad error_type {et!r}")
        if d in ("substitution", "deletion", "insertion") and et != d:
            problems.append(f"{where}: error_type must equal decision for error decisions")
        if d in ("correct", "uncertain", "not_evaluated") and et is not None:
            problems.append(f"{where}: error_type must be null for decision {d!r}")
        if not calibrated and d in ("correct", "substitution", "deletion", "insertion"):
            problems.append(f"{where}: definitive decision {d!r} without calibration")
        if not calibrated and pr["calibrated_confidence"] is not None:
            problems.append(f"{where}: calibrated_confidence set without calibration")
        if not isinstance(pr["reason_codes"], list):
            problems.append(f"{where}: reason_codes must be a list")
    _check_insertion_counts(result, problems)
    _walk_numbers(result, "$", problems)
    return problems


def _check_insertion_counts(result: dict[str, Any], problems: list[str]) -> None:
    summary = result.get("summary") or {}
    if "n_insertion_candidates_detected" not in summary:
        return  # written before the field existed
    listed = len(result.get("insertion_candidates") or [])
    if summary.get("n_insertion_candidates") != listed:
        problems.append("summary.n_insertion_candidates must equal len(insertion_candidates)")
    timed = summary.get("n_insertion_candidates_with_timestamp", 0)
    untimed = summary.get("n_insertion_candidates_without_timestamp", 0)
    if timed + untimed != summary["n_insertion_candidates_detected"]:
        problems.append(
            "summary insertion counts: with_timestamp + without_timestamp must equal detected"
        )

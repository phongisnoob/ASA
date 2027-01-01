"""Deterministic, escaped presentation helpers for ASA M4 results."""

from __future__ import annotations

import html
import math
from collections import defaultdict
from typing import Any

REASON_LABELS = {
    "not_calibrated": "No validated calibration is applied",
    "insufficient_alignment_quality": "Alignment quality is insufficient",
    "insufficient_acoustic_evidence": "Too little acoustic evidence",
    "zero_duration_interval": "Target interval has zero duration",
    "invalid_interval_timestamps": "Target timing is invalid",
    "interval_outside_audio": "Target interval falls outside the recording",
    "unsupported_target_phone": "Target phone is unsupported",
    "no_canonical_target": "No canonical target is available",
    "missing_phone_interval": "Alignment interval is missing",
    "empty_aligned_label": "Alignment label is empty",
    "word_blocked_by_m2_flag": "M2 flagged this word for review",
    "canonical_target_inconsistent": "Canonical target is inconsistent",
    "interval_shorter_than_frame": "Target interval is shorter than one frame",
    "margin_not_applied_interval_too_short": "Score margin was skipped for a short interval",
    "blank_is_top_class_in_segment": "Blank is the strongest frame class",
    "aligner_label_differs_from_canonical": "Aligned label differs from canonical target",
    "competitor_better_supported": "Another phone has stronger acoustic support",
    "target_better_supported": "Target has stronger acoustic support",
    "sequence_alignment_substitution": "Decoded sequence suggests a substitution",
    "sequence_alignment_deletion": "Decoded sequence suggests a deletion",
    "sequence_alignment_match": "Decoded sequence matches the target",
    "sequence_evidence_unavailable": "Sequence evidence is unavailable",
    "score_below_calibrated_threshold": "Score is below the calibrated threshold",
    "score_above_calibrated_threshold": "Score is above the calibrated threshold",
    "score_within_uncertain_band": "Score falls in the calibrated uncertain band",
    "conflicting_detection_and_sequence_evidence": "Acoustic and sequence evidence conflict",
    "acoustic_only_diagnosis": "Diagnosis is based on acoustic evidence only",
    "error_detected_type_undetermined": "An error candidate was found, type undetermined",
    "insertion_not_calibrated": "Insertion candidates are not calibrated",
    "insertion_detection_unavailable_no_decoded_timing": "Insertion timing is unavailable",
}

DECISION_LABELS = {
    "correct": "Correct",
    "substitution": "Substitution",
    "deletion": "Deletion",
    "insertion": "Insertion",
    "uncertain": "Uncertain",
    "not_evaluated": "Not evaluated",
}


def _decision_label(decision: Any) -> str:
    return DECISION_LABELS.get(str(decision), str(decision))


STATUS_COPY = {
    "scored_calibrated": (
        "A calibration artifact was applied. This research prototype is not a validated language "
        "assessment."
    ),
    "scored_uncalibrated": (
        "No calibration artifact was applied, so phone decisions remain uncertain. Raw error "
        "candidates are shown for review. "
        "This research prototype is not a validated language assessment."
    ),
    "insufficient_alignment_quality": (
        "M2 alignment quality was insufficient for scored phone decisions. Review the timing and "
        "technical flags below. "
        "This research prototype is not a validated language assessment."
    ),
}


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and not math.isfinite(value):
        return "—"
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else str(value)


def _candidate(phone: dict[str, Any]) -> str:
    candidate = phone.get("error_candidate") or {}
    target = phone.get("target_phone")
    if phone.get("decision") == "deletion" or candidate.get("candidate_type") == "deletion":
        return f"{_e(target)} → ∅"
    if phone.get("decision") == "correct" and not candidate:
        return _e(target)
    hypothesis = candidate.get("hypothesis_phone") or phone.get("predicted_phone_hypothesis")
    if hypothesis:
        return f"{_e(target)} → {_e(hypothesis)}"
    competitor = phone.get("best_competing_phone")
    return f"{_e(target)} vs {_e(competitor)}" if competitor else "—"


def _phone_class(phone: dict[str, Any]) -> str:
    decision = phone.get("decision")
    if decision in {"correct", "substitution", "deletion"}:
        return str(decision)
    return "uncertain"


def _reason_text(codes: Any) -> str:
    if not isinstance(codes, list) or not codes:
        return "—"
    pieces = []
    for code in codes:
        label = REASON_LABELS.get(str(code), "Additional review reason")
        pieces.append(f'<span class="reason-item">{_e(label)} <code>{_e(code)}</code></span>')
    return "".join(pieces)


def _word_key(row: dict[str, Any]) -> tuple[int | None, int | None]:
    """(sentence, word). The sentence keeps phones without a word apart; one sentence: None."""
    index = row.get("word_index")
    return row.get("sentence_index"), int(index) if index is not None else None


def _word_cards(result: dict[str, Any]) -> str:
    phones_by_word: dict[tuple[int | None, int | None], list[dict[str, Any]]] = defaultdict(list)
    for phone in result.get("phone_results", []):
        phones_by_word[_word_key(phone)].append(phone)

    cards = []
    words = list(result.get("word_results", []))
    with_card = {_word_key(word) for word in words}
    for sentence, index in phones_by_word:
        if index is None and (sentence, None) not in with_card:
            words.append({"sentence_index": sentence, "word_index": None})

    no_phone_detail = '<span class="muted">No phone detail</span>'
    for word in words:
        phones = phones_by_word.get(_word_key(word), [])
        states = {_phone_class(phone) for phone in phones}
        if "substitution" in states:
            state = "substitution"
        elif "deletion" in states:
            state = "deletion"
        elif states == {"correct"} and phones:
            state = "correct"
        else:
            state = "uncertain"
        chips = []
        for phone in phones:
            status = _phone_class(phone)
            chips.append(
                f'<span class="phone-pill {status}" '
                f'title="{_e(_decision_label(phone.get("decision")))}">'
                f"{_candidate(phone)}</span>"
            )
        insertion_count = int(word.get("n_insertion_candidates") or 0)
        candidate_noun = "candidate" if insertion_count == 1 else "candidates"
        insertion = (
            f'<span class="word-insertion">+{insertion_count} insertion {candidate_noun}</span>'
            if insertion_count
            else ""
        )
        assigned = word.get("word_index") is not None
        word_label = word.get("word", "(unassigned)") if assigned else "(unassigned)"
        cards.append(
            f'<article class="word-card {state}"><div class="word-heading">'
            f"<strong>{_e(word_label)}</strong>"
            f'<span class="decision-label">{_e(DECISION_LABELS.get(state, "Uncertain"))}</span>'
            "</div>"
            f'<div class="phone-pills">{"".join(chips) or no_phone_detail}</div>'
            f"{insertion}</article>"
        )
    if not cards:
        return '<p class="empty-note">M4 did not return word-level results.</p>'
    return f'<div class="word-grid">{"".join(cards)}</div>'


def _phone_table(result: dict[str, Any], view: str) -> str:
    phones = result.get("phone_results", [])
    if view == "Errors only":
        phones = [
            p for p in phones if p.get("decision") in {"substitution", "deletion", "insertion"}
        ]
    elif view == "Uncertain & candidates":
        phones = [
            p
            for p in phones
            if p.get("decision") in {"uncertain", "not_evaluated"} or p.get("error_candidate")
        ]
    if not phones:
        return '<p class="empty-note">No phone rows match this filter.</p>'
    rows = []
    for phone in phones:
        start, end = phone.get("start_time"), phone.get("end_time")
        timing = "—" if start is None or end is None else f"{_fmt(start)}–{_fmt(end)} s"
        decision = phone.get("decision", "not_evaluated")
        rows.append(
            f"<tr><td>{_e(phone.get('word', '—'))}</td><td><strong>"
            f"{_e(phone.get('target_phone', '—'))}</strong></td>"
            f'<td>{_e(timing)}</td><td><span class="decision-tag {_e(decision)}">'
            f"{_e(DECISION_LABELS.get(decision, decision))}</span></td>"
            f"<td>{_candidate(phone)}</td><td>{_e(_fmt(phone.get('log_margin')))}</td>"
            f'<td><div class="reason-list">{_reason_text(phone.get("reason_codes"))}</div></td>'
            "</tr>"
        )
    return (
        '<div class="table-scroll"><table class="phone-table"><thead><tr>'
        "<th>Word</th><th>Target</th><th>Time (s)</th><th>Decision</th><th>Candidate / "
        "competitor</th>"
        "<th>Log margin</th><th>Reason</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def render_overview(result: dict[str, Any] | None) -> str:
    """Render the status, summary cards, legend, and word-level M4 feedback."""
    if not isinstance(result, dict):
        return (
            '<p class="empty-note">Add a WAV recording and transcript, then analyze to see '
            "results.</p>"
        )
    if result.get("status") == "unavailable":
        return (
            '<div class="status-banner unavailable"><strong>Analysis unavailable</strong><p>'
            f"{_e(result.get('message', 'The run could not be completed.'))}</p></div>"
        )

    status = str(result.get("analysis_status", ""))
    titles = {
        "scored_calibrated": "Calibrated",
        "scored_uncalibrated": "Uncalibrated",
        "insufficient_alignment_quality": "Insufficient alignment",
    }
    title = titles.get(status, "Analysis status unavailable")
    summary = result.get("summary") or {}
    counts = summary.get("decision_counts") or {}
    words = result.get("word_results") or []
    errors = int(counts.get("substitution", 0) or 0) + int(counts.get("deletion", 0) or 0)
    insertion_count = len(result.get("insertion_candidates") or [])
    kpis = (
        ("Words", len(words)),
        ("Correct phones", counts.get("correct", 0)),
        ("Pronunciation errors", errors),
        ("Review", counts.get("uncertain", 0) + counts.get("not_evaluated", 0)),
        ("Insertion candidates", insertion_count),
    )
    cards = "".join(
        f'<div class="kpi"><span>{_e(label)}</span><strong>{_e(value)}</strong></div>'
        for label, value in kpis
    )
    return (
        f'<section class="status-banner {_e(status)}"><div><strong>{_e(title)}</strong>'
        f"<p>{_e(STATUS_COPY.get(status, 'M4 did not provide a recognized analysis status.'))}</p>"
        "</div>"
        f"<code>{_e(status or 'missing')}</code></section>"
        f'<div class="kpi-grid">{cards}</div>'
        '<div class="section-heading"><div><h3>Word and phone feedback</h3>'
        "<p>Phone candidates describe model evidence; they are not confirmed speech "
        "errors.</p></div></div>"
        '<div class="legend"><span class="legend-dot correct"></span> Correct '
        '<span class="legend-dot substitution"></span> Substitution '
        '<span class="legend-dot deletion"></span> Deletion '
        '<span class="legend-dot uncertain"></span> Uncertain / review</div>'
        f"{_word_cards(result)}"
    )


def render_phone_table(result: dict[str, Any] | None, view: str = "All phones") -> str:
    """Render only the filtered phone-detail table for a completed analysis."""
    if not isinstance(result, dict) or result.get("status") == "unavailable":
        return ""
    return (
        '<div class="section-heading detail-heading"><div><h3>Phone details</h3>'
        "<p>Log margin is an uncalibrated evidence score, not a probability.</p></div></div>"
        f"{_phone_table(result, view)}"
    )


def render_analysis(result: dict[str, Any] | None, view: str = "All phones") -> str:
    """Compatibility wrapper rendering both the overview and filtered phone details."""
    return render_overview(result) + render_phone_table(result, view)

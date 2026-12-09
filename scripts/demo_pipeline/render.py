"""Vietnamese terminal rendering of checks, headers and per-phone evidence."""

from __future__ import annotations

from typing import Any

from .core import (
    UNCALIBRATED_NOTE,
    Preflight,
)


def render_preflight(report: Preflight) -> str:
    rows = ["| Kiểm tra | Trạng thái | Chi tiết |", "|---|---|---|"]
    for check in report.checks:
        detail = check.detail.replace("|", "\\|").replace("\n", " ")
        rows.append(f"| {check.name} | {check.status} | {detail} |")
    return "\n".join(rows)


def _calibration_speakers(calibration: dict[str, Any] | None) -> str:
    if not calibration:
        return ""
    speakers = calibration.get("development_speakers") or []
    return ",".join(str(value) for value in speakers) if speakers else "unknown"


def analysis_header(analysis_status: str, calibration: dict[str, Any] | None) -> str:
    if calibration:
        return (
            f"analysis_status={analysis_status} | calibration_id={calibration.get('id', 'unknown')} | "
            f"calibrated_on_speakers={_calibration_speakers(calibration)}"
        )
    return f"analysis_status={analysis_status} | {UNCALIBRATED_NOTE}"


def _fmt_number(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return str(value)


def render_evidence_table(
    result: dict[str, Any],
    *,
    m2_record: dict[str, Any] | None = None,
    synthetic_fixture: bool = False,
) -> str:
    provenance = result.get("provenance") or {}
    synthetic_fixture = synthetic_fixture or bool(
        result.get("synthetic")
        or provenance.get("synthetic")
        or str(result.get("speaker_id", "")).upper().startswith("SYNTHETIC")
    )
    columns = [
        "Từ",
        "Âm chuẩn",
        "Bắt đầu (s)",
        "Kết thúc (s)",
        "Âm máy nghe được",
        "logP(âm chuẩn)",
        "log margin",
        "Decision",
        "Candidate",
    ]
    if synthetic_fixture:
        columns.insert(0, "fixture")
    rows = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]

    phone_results = list(result.get("phone_results", []))
    canonical = list((m2_record or {}).get("canonical_phones") or [])
    if canonical:
        by_index: dict[int, dict[str, Any]] = {}
        for position, phone in enumerate(phone_results):
            index = phone.get("canonical_phone_index")
            if index is None and position < len(canonical):
                index = canonical[position].get(
                    "index", canonical[position].get("canonical_phone_index", position)
                )
            if index is not None:
                by_index.setdefault(int(index), phone)
        interval_by_index = {
            item.get("canonical_phone_index"): item
            for item in (m2_record.get("phone_alignments") or [])
            if item.get("canonical_phone_index") is not None
        }
        tokens = m2_record.get("tokens") or []
        rendered: list[dict[str, Any]] = []
        for position, target in enumerate(canonical):
            index = int(
                target.get("index", target.get("canonical_phone_index", position))
            )
            scored = by_index.get(index)
            interval = interval_by_index.get(index, {})
            word_index = target.get("word_index")
            word_value = target.get("word") or target.get("token")
            if (
                not word_value
                and isinstance(word_index, int)
                and word_index < len(tokens)
            ):
                token = tokens[word_index]
                word_value = (
                    token.get("normalized_token") or token.get("token")
                    if isinstance(token, dict)
                    else token
                )
            target_phone = target.get("base_phone") or target.get(
                "canonical_target_phone"
            )
            rendered.append(
                {
                    **interval,
                    **(scored or {}),
                    "canonical_phone_index": index,
                    "word": (scored or {}).get("word") or word_value,
                    "target_phone": (scored or {}).get("target_phone") or target_phone,
                    "start_time": (scored or {}).get(
                        "start_time", interval.get("start_time")
                    ),
                    "end_time": (scored or {}).get(
                        "end_time", interval.get("end_time")
                    ),
                    "decision": (scored or {}).get("decision") or "not_evaluated",
                }
            )
        known = {int(item.get("canonical_phone_index")) for item in rendered}
        rendered.extend(
            phone
            for phone in phone_results
            if phone.get("canonical_phone_index") is not None
            and int(phone["canonical_phone_index"]) not in known
        )
        phone_results = rendered

    def append_row(values: list[str]) -> None:
        if synthetic_fixture:
            values.insert(0, "SYNTHETIC_FIXTURE_TEST_ONLY")
        rows.append(
            "| " + " | ".join(value.replace("|", "\\|") for value in values) + " |"
        )

    for phone in phone_results:
        candidate = phone.get("error_candidate")
        if isinstance(candidate, dict):
            candidate_text = ":".join(
                str(value)
                for value in (
                    candidate.get("candidate_type"),
                    candidate.get("hypothesis_phone"),
                )
                if value
            )
        else:
            candidate_text = "—"
        values = [
            str(phone.get("word") or "—"),
            str(phone.get("target_phone") or "—"),
            _fmt_number(phone.get("start_time")),
            _fmt_number(phone.get("end_time")),
            str(phone.get("predicted_phone_hypothesis") or "—"),
            _fmt_number(phone.get("target_mean_log_posterior")),
            _fmt_number(phone.get("log_margin")),
            str(phone.get("decision") or "—"),
            candidate_text,
        ]
        append_row(values)

    for candidate in result.get("insertion_candidates", []):
        values = [
            str(candidate.get("word") or "—"),
            "∅ (chèn)",
            _fmt_number(candidate.get("start_time")),
            _fmt_number(candidate.get("end_time")),
            str(candidate.get("decoded_phone") or "—"),
            _fmt_number(candidate.get("decoded_confidence")),
            "—",
            str(candidate.get("decision") or "uncertain"),
            f"insertion:{candidate.get('decoded_phone', '—')}",
        ]
        append_row(values)
    return "\n".join(rows)


def canonical_phone_sequence(m2_record: dict[str, Any]) -> list[str]:
    phones = m2_record.get("canonical_phones") or []
    indexed: list[tuple[int, str]] = []
    for position, phone in enumerate(phones):
        label = phone.get("base_phone") or phone.get("canonical_target_phone")
        if label:
            index = phone.get("index", phone.get("canonical_phone_index", position))
            indexed.append((int(index), str(label)))
    indexed.sort(key=lambda item: item[0])
    return [label for _, label in indexed]


def _print_timing(timings: dict[str, Any]) -> None:
    print("Thời gian thực:")
    for name, details in timings.items():
        seconds = details if isinstance(details, (int, float)) else details["seconds"]
        print(f"  {name}: {seconds:.3f}s")

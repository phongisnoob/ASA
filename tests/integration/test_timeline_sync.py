"""The demo's M2 timeline and its merged M4 phone table must show the same phones at the same
times: both now come from the sentence alignments (M2 ``timeline_record``, demo
``merge_sentences``)."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("gradio")

from apps.demo import app as demo_app  # noqa: E402
from apps.services import m2_api  # noqa: E402


def _sentence(words: list[tuple[str, list[tuple[str, float, float]]]], lead: float) -> dict:
    """An M2 record of one sentence clip: a leading silence, then each word's phones."""
    tokens, word_rows = [], []
    phones: list[dict[str, Any]] = [
        {
            "interval_index": 0,
            "label_role": "silence",
            "aligned_label": "",
            "start_time": 0.0,
            "end_time": lead,
            "phone_index": None,
            "word_index": None,
        }
    ]
    for w, (word, word_phones) in enumerate(words):
        tokens.append({"word_index": w, "original_token": word})
        word_rows.append(
            {
                "word_index": w,
                "interval_index": w,
                "label": word,
                "label_role": "word",
                "start_time": word_phones[0][1],
                "end_time": word_phones[-1][2],
            }
        )
        for label, start, end in word_phones:
            index = sum(isinstance(p.get("phone_index"), int) for p in phones)
            phones.append(
                {
                    "interval_index": len(phones),
                    "phone_index": index,
                    "canonical_phone_index": index,
                    "word_index": w,
                    "aligned_label": label,
                    "canonical_target_phone": label,
                    "label_role": "phone",
                    "start_time": start,
                    "end_time": end,
                }
            )
    return {
        "sample_id": "s",
        "tokens": tokens,
        "canonical_phones": [
            {"index": p["canonical_phone_index"], "base_phone": p["canonical_target_phone"]}
            for p in phones[1:]
        ],
        "word_alignments": word_rows,
        "phone_alignments": phones,
        "alignment_metadata": {"status": "success"},
    }


def _m4_like(record: dict) -> dict:
    """What M4 reports per sentence: one result per target phone at its M2 interval."""
    phones = [p for p in record["phone_alignments"] if isinstance(p.get("phone_index"), int)]
    return {
        "sample_id": record["sample_id"],
        "analysis_status": "scored_uncalibrated",
        "calibration": {"calibration_version": None},
        "phone_results": [
            {
                "phone_index": p["phone_index"],
                "canonical_phone_index": p["canonical_phone_index"],
                "word_index": p["word_index"],
                "target_phone": p["canonical_target_phone"],
                "start_time": p["start_time"],
                "end_time": p["end_time"],
                "evidence": {"interval_used": [p["start_time"], p["end_time"]]},
            }
            for p in phones
        ],
        "word_results": [{"word_index": w["word_index"]} for w in record["word_alignments"]],
        "insertion_candidates": [],
        "summary": {"n_phone_intervals": len(phones)},
    }


def test_timeline_record_matches_the_merged_m4_phone_table() -> None:
    first = _sentence(
        [
            (
                "hello",
                [("HH", 0.13, 0.2), ("AH", 0.2, 0.27), ("L", 0.27, 0.33), ("OW", 0.33, 0.41)],
            ),
            ("there", [("DH", 0.5, 0.58), ("EH", 0.58, 0.7), ("R", 0.7, 0.81)]),
        ],
        0.13,
    )
    second = _sentence(
        [
            ("good", [("G", 0.31, 0.39), ("UH", 0.39, 0.47), ("D", 0.47, 0.55)]),
            ("bye", [("B", 0.71, 0.77), ("AY", 0.77, 0.97)]),
        ],
        0.31,
    )
    parts = [
        {"m2_record": first, "offset_seconds": 0.0, "text": "Hello there."},
        {"m2_record": second, "offset_seconds": 0.8812, "text": "Good bye."},
    ]
    parts = m2_api.with_index_offsets(parts)
    full = {"sample_id": "demo_1", "reference_text": "Hello there. Good bye.", **first}
    timeline = m2_api.timeline_record(full, parts)

    _, merged = demo_app.merge_sentences(
        {"sample_id": "demo_1"},
        parts,
        [{"frame_max_posteriors": [], "decoded_phones": []}] * 2,
        [_m4_like(first), _m4_like(second)],
    )

    def key(row: dict) -> tuple:
        return (
            row["phone_index"],
            row["canonical_phone_index"],
            row["word_index"],
            row["start_time"],
            row["end_time"],
        )

    drawn = [p for p in timeline["phone_alignments"] if p["label_role"] == "phone"]
    assert [key(p) for p in drawn] == [key(p) for p in merged["phone_results"]]
    assert [p["canonical_target_phone"] for p in drawn] == [
        p["target_phone"] for p in merged["phone_results"]
    ]
    assert [w["word_index"] for w in merged["word_results"]] == [
        w["word_index"] for w in timeline["word_alignments"]
    ]
    # every interval index is unique and in order across the two sentences
    indices = [p["interval_index"] for p in timeline["phone_alignments"]]
    assert indices == list(range(len(indices)))
    # the second sentence's phones moved by its clip offset, exactly as M4's were
    assert drawn[7]["start_time"] == round(0.31 + 0.8812, 6)
    # the text-side fields stay those of the whole transcript
    assert timeline["reference_text"] == "Hello there. Good bye."
    assert "sentence-by-sentence" in timeline["alignment_metadata"]["notes"][-1]
    svg = demo_app._render_alignment(timeline)
    assert "AY" in svg and f"{drawn[-1]['end_time']:.2f}s" in svg


def _gap_rows(n_phones: int, duration: float) -> list[dict]:
    """One opt-in insertion gap score per gap of a sentence: -1 .. n_phones - 1."""
    step = duration / (n_phones + 1)
    return [
        {
            "after_phone_index": gap,
            "start_time": round((gap + 1) * step, 6),
            "end_time": round((gap + 2) * step, 6),
            "insertion_score": 0.1,
            "predicted_phone": None,
        }
        for gap in range(-1, n_phones)
    ]


def _two_sentence_parts() -> tuple[list[dict], list[dict]]:
    first = _sentence([("hi", [("HH", 0.1, 0.2), ("AY", 0.2, 0.4)])], 0.1)
    second = _sentence([("go", [("G", 0.2, 0.3), ("OW", 0.3, 0.5)])], 0.2)
    parts = [
        {"m2_record": first, "offset_seconds": 0.0, "text": "Hi."},
        {"m2_record": second, "offset_seconds": 0.75, "text": "Go."},
    ]
    return m2_api.with_index_offsets(parts), [_m4_like(first), _m4_like(second)]


def test_merged_insertion_gap_scores_move_with_each_sentence() -> None:
    parts, m4 = _two_sentence_parts()
    m4[0]["insertion_gap_scores"] = _gap_rows(2, 0.6)
    m4[1]["insertion_gap_scores"] = _gap_rows(2, 0.6)
    _, merged = demo_app.merge_sentences(
        {"sample_id": "demo_1"}, parts, [{"frame_max_posteriors": []}] * 2, m4
    )
    gaps = merged["insertion_gap_scores"]
    assert [(g["sentence_index"], g["after_phone_index"]) for g in gaps] == [
        (0, -1), (0, 0), (0, 1), (1, 1), (1, 2), (1, 3),
    ]  # fmt: skip
    # the (sentence, gap) pair is unique even where two sentences meet
    assert len({(g["sentence_index"], g["after_phone_index"]) for g in gaps}) == len(gaps)
    second = gaps[3:]
    assert [g["start_time"] for g in second] == [
        round(r["start_time"] + 0.75, 6) for r in _gap_rows(2, 0.6)
    ]
    assert all(g["end_time"] >= g["start_time"] for g in gaps)
    # every gap index points at a merged phone (or the recording start)
    n_phones = len(merged["phone_results"])
    assert all(-1 <= g["after_phone_index"] < n_phones for g in gaps)


def test_merged_result_has_no_gap_scores_when_no_sentence_has_them() -> None:
    parts, m4 = _two_sentence_parts()
    _, merged = demo_app.merge_sentences(
        {"sample_id": "demo_1"}, parts, [{"frame_max_posteriors": []}] * 2, m4
    )
    assert "insertion_gap_scores" not in merged


def test_merged_gap_scores_from_only_some_sentences() -> None:
    parts, m4 = _two_sentence_parts()
    m4[1]["insertion_gap_scores"] = _gap_rows(2, 0.6)
    _, merged = demo_app.merge_sentences(
        {"sample_id": "demo_1"}, parts, [{"frame_max_posteriors": []}] * 2, m4
    )
    assert [g["after_phone_index"] for g in merged["insertion_gap_scores"]] == [1, 2, 3]

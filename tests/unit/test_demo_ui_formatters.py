from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "asa_ui_formatters", ROOT / "apps/demo/ui_formatters.py"
)
assert SPEC and SPEC.loader
formatters = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = formatters
SPEC.loader.exec_module(formatters)


def _result(status: str, decision: str = "uncertain") -> dict:
    return {
        "analysis_status": status,
        "calibration": {"applied": status == "scored_calibrated"},
        "summary": {"decision_counts": {decision: 1}},
        "word_results": [{"word_index": 0, "word": "think", "n_insertion_candidates": 0}],
        "phone_results": [
            {
                "word_index": 0,
                "word": "think",
                "target_phone": "TH",
                "start_time": 0.1,
                "end_time": 0.2,
                "decision": decision,
                "predicted_phone_hypothesis": "D",
                "best_competing_phone": "D",
                "error_candidate": {"candidate_type": "substitution", "hypothesis_phone": "D"},
                "log_margin": -0.2,
                "reason_codes": ["not_calibrated", "sequence_alignment_substitution"],
            }
        ],
        "insertion_candidates": [],
    }


def test_all_analysis_statuses_render_truthfully() -> None:
    for status in ("scored_calibrated", "scored_uncalibrated", "insufficient_alignment_quality"):
        rendered = formatters.render_analysis(_result(status))
        assert status in rendered
        assert "not a validated language assessment" in rendered
        if status == "scored_uncalibrated":
            assert "decisions remain uncertain" in rendered


def test_decisions_candidates_insertions_and_filters_render() -> None:
    for decision in ("substitution", "deletion", "uncertain", "insertion"):
        rendered = formatters.render_analysis(_result("scored_calibrated", decision))
        assert decision.title() in rendered or decision in rendered
        if decision == "deletion":
            assert "TH → ∅" in rendered
        else:
            assert "TH → D" in rendered
    result = _result("scored_calibrated", "uncertain")
    result["phone_results"][0]["error_candidate"] = None
    assert "No phone rows match" in formatters.render_analysis(result, "Errors only")
    result["insertion_candidates"] = [{"decoded_phone": "D", "start_time": 0.1, "end_time": 0.2}]
    assert "Insertion candidates" in formatters.render_analysis(result)


def test_transcript_derived_fields_are_html_escaped() -> None:
    result = _result("scored_uncalibrated")
    result["word_results"][0]["word"] = '<img src=x onerror="alert(1)">'
    rendered = formatters.render_analysis(result)
    assert "&lt;img" in rendered
    assert "<img" not in rendered


def test_deletion_without_hypothesis_renders_empty_target() -> None:
    result = _result("scored_calibrated", "deletion")
    phone = result["phone_results"][0]
    phone["error_candidate"] = {"candidate_type": "deletion", "hypothesis_phone": None}
    phone["predicted_phone_hypothesis"] = None
    phone["best_competing_phone"] = "D"

    rendered = formatters.render_phone_table(result)

    assert "TH → ∅" in rendered
    assert " vs " not in rendered


def test_unassigned_phone_has_its_own_word_card() -> None:
    result = _result("scored_uncalibrated")
    result["phone_results"].append(
        {
            **result["phone_results"][0],
            "word_index": None,
            "target_phone": "Q",
        }
    )

    rendered = formatters.render_overview(result)

    assert "<strong>think</strong>" in rendered
    assert "<strong>(unassigned)</strong>" in rendered
    assert rendered.count('<span class="phone-pill ') == 2


def test_non_finite_log_margin_and_insertion_pluralization() -> None:
    result = _result("scored_uncalibrated")
    result["phone_results"][0]["log_margin"] = float("nan")
    result["word_results"][0]["n_insertion_candidates"] = 1

    singular = formatters.render_overview(result)
    assert "+1 insertion candidate</span>" in singular

    result["word_results"][0]["n_insertion_candidates"] = 2

    rendered = formatters.render_analysis(result)

    assert "—" in rendered
    assert "nan" not in rendered.lower()
    assert "+2 insertion candidates" in rendered

    result["phone_results"][0]["log_margin"] = float("inf")
    assert "<td>—</td>" in formatters.render_phone_table(result)


def test_overview_and_phone_table_render_independently() -> None:
    result = _result("scored_calibrated")

    overview = formatters.render_overview(result)
    phone_table = formatters.render_phone_table(result)

    assert "Calibrated" in overview
    assert "<table" not in overview
    assert "Phone details" not in overview
    assert "Phone details" in phone_table
    assert "<table" in phone_table

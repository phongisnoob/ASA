from __future__ import annotations

from pathlib import Path

from tools.paper1_text.common import (
    load_cmudict_backend,
    load_config,
    load_rules,
    load_spelling_lists,
)
from tools.paper1_text.select_anchor_sentences import (
    build_parser,
    select_anchors,
    validate_anchor_sentence,
)

ROOT = Path(__file__).resolve().parents[3]
TOOL_DIR = ROOT / "tools" / "paper1_text"
FIXTURES = TOOL_DIR / "tests" / "fixtures"


def context():
    config, config_dir = load_config(TOOL_DIR / "config.yaml")
    return (
        load_cmudict_backend(),
        load_spelling_lists(config, config_dir),
        load_rules(config, config_dir),
    )


def test_synthetic_shared_100_has_exactly_100_lines_and_all_selected_pass_r1_to_r5():
    lookup, spelling_lists, rules = context()
    sentences = [
        line.strip()
        for line in (FIXTURES / "arctic_shared_100.synthetic.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(sentences) == 100
    report = select_anchors(
        sentences,
        lookup=lookup,
        spelling_lists=spelling_lists,
        rules=rules,
        data_label="synthetic",
    )
    assert report["status"] == "selected_20"
    assert len(report["selected"]) == 20
    assert all(not item["failures"] for item in report["selected"])
    assert report["data_label"] == "synthetic"


def test_anchor_selection_is_deterministic_and_reports_eligible_rejections():
    lookup, spelling_lists, rules = context()
    sentences = [
        line.strip()
        for line in (FIXTURES / "arctic_shared_100.synthetic.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    first = select_anchors(sentences, lookup=lookup, spelling_lists=spelling_lists, rules=rules)
    second = select_anchors(sentences, lookup=lookup, spelling_lists=spelling_lists, rules=rules)
    assert [item["line_number"] for item in first["selected"]] == [
        item["line_number"] for item in second["selected"]
    ]
    assert len(first["rejected"]) == 80
    assert all("outside the 20-sentence budget" in item["reason"] for item in first["rejected"])
    assert "per-group minimum" in first["algorithm"]
    assert first["minimum_group_occurrences"] == 3
    assert len(first["group_occurrence_counts"]) == 12
    assert all(
        {"occurrences", "initial", "medial", "final", "status"} <= set(item)
        for item in first["group_occurrence_counts"]
    )


def test_anchor_rule_gate_accepts_clean_sentence_and_rejects_each_r1_to_r5_violation():
    lookup, _, rules = context()
    assert (
        validate_anchor_sentence(
            "The teacher reads the tiny book inside a quiet place.", lookup=lookup, rules=rules
        )
        == []
    )
    cases = [
        ("The teacher reads the blorf inside a quiet place.", "R1"),
        ("The teacher reads 5 small books in a bright room.", "R2"),
        ("The teacher don't read the tiny book in a quiet place.", "R3"),
        ("The singer has a red hat.", "R4"),
        ("The children take a bus stop every day after school.", "R5"),
    ]
    for sentence, expected in cases:
        assert expected in {
            failure["rule_id"]
            for failure in validate_anchor_sentence(sentence, lookup=lookup, rules=rules)
        }

    r5_without_target = [
        item
        for item in validate_anchor_sentence(
            "The children take a bus stop every day after school.",
            lookup=lookup,
            rules=rules,
        )
        if item["rule_id"] == "R5"
    ]
    assert r5_without_target
    assert all(item["severity"] == "warning" for item in r5_without_target)

    r5_targeted = [
        item
        for item in validate_anchor_sentence(
            "The children take a bus stop every day after school.",
            lookup=lookup,
            rules=rules,
            target_words={"bus"},
        )
        if item["rule_id"] == "R5"
    ]
    assert any(
        item["severity"] == "error" and item["details"]["pair_has_target_word"]
        for item in r5_targeted
    )


def test_anchor_selector_balances_group_opportunities_and_reports_below_minimum():
    lookup, spelling_lists, rules = context()
    sentences = [
        line.strip()
        for line in (FIXTURES / "arctic_shared_100.synthetic.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    report = select_anchors(
        sentences,
        lookup=lookup,
        spelling_lists=spelling_lists,
        rules=rules,
        minimum_group_occurrences=3,
        data_label="synthetic",
    )
    by_group = {item["group"]: item for item in report["group_occurrence_counts"]}
    assert any(item["occurrences"] >= 3 for item in by_group.values())
    assert any(item["occurrences"] < 3 for item in by_group.values())
    assert report["groups_below_minimum_occurrences"] == [
        item["group"] for item in report["group_occurrence_counts"] if item["occurrences"] < 3
    ]

    lower_floor = select_anchors(
        sentences,
        lookup=lookup,
        spelling_lists=spelling_lists,
        rules=rules,
        minimum_group_occurrences=1,
        data_label="synthetic",
    )
    assert lower_floor["minimum_group_occurrences"] == 1
    assert all(item["minimum"] == 1 for item in lower_floor["group_occurrence_counts"])


def test_anchor_minimum_group_occurrences_is_configurable_from_cli():
    args = build_parser().parse_args(["--minimum-group-occurrences", "2"])
    assert args.minimum_group_occurrences == 2

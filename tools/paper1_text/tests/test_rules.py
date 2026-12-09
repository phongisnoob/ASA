from __future__ import annotations

import math
from pathlib import Path

from tools.paper1_text.check_passages import evaluate_passages, post_target_balance
from tools.paper1_text.common import (
    frequency_zipf_values,
    is_contraction,
    load_cmudict_backend,
    load_config,
    load_passages,
    load_rules,
    load_spelling_lists,
    target_words_for_row,
)

ROOT = Path(__file__).resolve().parents[3]
TOOL_DIR = ROOT / "tools" / "paper1_text"
FIXTURES = TOOL_DIR / "tests" / "fixtures"


def context():
    config, config_dir = load_config(TOOL_DIR / "config.yaml")
    rules = load_rules(config, config_dir)
    spelling_lists = load_spelling_lists(config, config_dir)
    frequencies, source = frequency_zipf_values(FIXTURES / "subtlex.synthetic.csv")
    return rules, spelling_lists, frequencies, source, load_cmudict_backend()


def row(
    text: str,
    *,
    passage_id: str = "A1",
    sentence_id: str = "test",
    block: str = "A",
    target_word: str | None = None,
):
    result = {"passage_id": passage_id, "sentence_id": sentence_id, "text": text, "block": block}
    if target_word is not None:
        result["target_word"] = target_word
    return result


def codes(report):
    return {issue["rule_id"] for issue in report["issues"]}


def check(text: str, *, passage_id="A1", block="A", frequencies=None, target_word=None):
    rules, spelling_lists, default_frequencies, source, lookup = context()
    report = evaluate_passages(
        [row(text, passage_id=passage_id, block=block, target_word=target_word)],
        frequencies or default_frequencies,
        frequency_source=source,
        rules=rules,
        spelling_lists=spelling_lists,
        lookup=lookup,
        data_label="synthetic",
    )
    return report


def test_rules_file_declares_all_nine_rules_and_severities():
    rules, *_ = context()
    assert set(rules) == {f"R{i}" for i in range(1, 10)}
    assert all(rule["severity"] in {"error", "warning"} for rule in rules.values())
    assert rules["R9"]["severity"] == "warning"
    assert rules["R5"]["target_pair_severity"] == "error"
    assert rules["R5"]["non_target_pair_severity"] == "warning"
    assert rules["R5"]["missing_target_column_severity"] == "warning"


def test_r1_cmudict_pass_and_oov_violation():
    assert "R1" not in codes(check("The teacher reads the tiny book inside a quiet place."))
    assert "R1" in codes(check("The teacher reads the blorf inside a quiet place."))


def test_r2_no_digit_or_abbreviation():
    assert "R2" not in codes(check("The teacher reads the tiny book inside a quiet place."))
    assert "R2" in codes(check("Dr. Smith reads a book in the room today."))
    assert "R2" in codes(check("The teacher reads 5 small books in a bright room."))


def test_r3_contractions_are_separate_from_normal_forms():
    assert "R3" not in codes(check("The teacher reads the tiny book inside a quiet place."))
    assert "R3" in codes(check("The teacher don't read the tiny book in a quiet place."))
    assert is_contraction("it's")
    assert not is_contraction("student's")


def test_r4_sentence_length_7_to_14_pass_and_fail():
    assert "R4" not in codes(check("The teacher reads the tiny book inside a quiet place."))
    assert "R4" in codes(check("The singer has a red hat."))
    assert "R4" in codes(
        check(
            "The teacher reads the tiny book inside a quiet place while the kind singer waits by "
            "the door."
        )
    )


def test_r5_same_place_boundary_pair_pass_and_fail():
    assert "R5" not in codes(check("The teacher reads the tiny book inside a quiet place."))
    text = "The children take the bus stop every day after school."
    no_target_column = check(text, passage_id="C2", block="C")
    warning = next(
        issue
        for issue in no_target_column["issues"]
        if issue["rule_id"] == "R5" and issue["word"] == "bus stop"
    )
    assert warning["severity"] == "warning"
    assert not any(
        issue["rule_id"] == "R5" and issue["severity"] == "error"
        for issue in no_target_column["issues"]
    )
    assert "every R5 finding is a warning" in no_target_column["r5_policy"]["note"]

    targeted = check(text, passage_id="C2", block="C", target_word="bus")
    issue = next(
        issue
        for issue in targeted["issues"]
        if issue["rule_id"] == "R5" and issue["word"] == "bus stop"
    )
    assert issue["severity"] == "error"
    assert issue["details"]["pair_has_target_word"] is True
    assert {pair["place"] for pair in issue["details"]["boundary_phones"]} == {"alveolar"}
    assert any(
        item["rule_id"] == "R5"
        and item["severity"] == "warning"
        and not item["details"]["pair_has_target_word"]
        for item in targeted["issues"]
    )


def test_r5_target_word_column_controls_severity_in_synthetic_passages():
    rules, spelling_lists, frequencies, source, lookup = context()
    rows = load_passages(FIXTURES / "passages.synthetic.csv")
    target_row = next(item for item in rows if item["sentence_id"] == "C2-01")
    assert target_row["data_label"] == "synthetic"
    assert target_row["target_word"] == "bus"
    assert target_words_for_row({"target_word": "BUS | stop"}) == {"bus", "stop"}

    targeted = evaluate_passages(
        [target_row],
        frequencies,
        frequency_source=source,
        rules=rules,
        spelling_lists=spelling_lists,
        lookup=lookup,
        data_label="synthetic",
    )
    target_issue = next(
        issue
        for issue in targeted["issues"]
        if issue["rule_id"] == "R5" and issue["word"] == "bus stop"
    )
    assert target_issue["severity"] == "error"

    row_without_column = dict(target_row)
    row_without_column.pop("target_word")
    missing = evaluate_passages(
        [row_without_column],
        frequencies,
        frequency_source=source,
        rules=rules,
        spelling_lists=spelling_lists,
        lookup=lookup,
        data_label="synthetic",
    )
    missing_issue = next(
        issue
        for issue in missing["issues"]
        if issue["rule_id"] == "R5" and issue["word"] == "bus stop"
    )
    assert missing_issue["severity"] == "warning"


def test_r6_zipf_threshold_and_subtlwf_formula():
    rules, spelling_lists, frequencies, source, lookup = context()
    assert "R6" not in codes(
        evaluate_passages(
            [row("The teacher reads the tiny book inside a quiet place.")],
            frequencies,
            frequency_source=source,
            rules=rules,
            spelling_lists=spelling_lists,
            lookup=lookup,
        )
    )
    assert "R6" in codes(check("The xylophone made a bright sound in the room."))
    assert "log10(SUBTLWF) + 3" in source
    assert frequencies["teacher"] == 8.0
    assert math.log10(100000) + 3 == 8.0


def test_r7_block_b_uses_9_to_12_word_range():
    assert "R7" not in codes(
        check("The teacher reads the tiny book inside a quiet place.", passage_id="B1", block="B")
    )
    assert "R7" in codes(check("The singer has a red hat.", passage_id="B3", block="B"))


def test_r8_d1_only_base_words_error_and_proposed_expansion_warning():
    assert "R8" not in codes(
        check("The knife came through a quiet place today.", passage_id="D1", block="D1")
    )
    outside = check(
        "The teacher reads the knife book inside a quiet place.", passage_id="B1", block="B"
    )
    assert any(
        issue["rule_id"] == "R8" and issue["severity"] == "error" for issue in outside["issues"]
    )
    proposed = check("The night came after a long day in spring.", passage_id="F1", block="F")
    r8 = [issue for issue in proposed["issues"] if issue["rule_id"] == "R8"]
    assert r8 and all(issue["severity"] == "warning" for issue in r8)
    assert r8[0]["details"]["list_status"] == "đề xuất, chờ duyệt"


def _balance_rows(targets: list[str]):
    rows = []
    for index, word in enumerate(targets):
        rows.extend(
            [
                {
                    "passage_id": "D1",
                    "sentence_id": f"v{index}",
                    "text": f"{word} apple",
                    "block": "D1",
                    "target_word": word,
                },
                {
                    "passage_id": "D1",
                    "sentence_id": f"c{index}",
                    "text": f"{word} book",
                    "block": "D1",
                    "target_word": word,
                },
                {
                    "passage_id": "D1",
                    "sentence_id": f"p{index}",
                    "text": word,
                    "block": "D1",
                    "target_word": word,
                },
            ]
        )
    return rows


def test_r9_reports_cells_and_warns_under_eight_distinct_words():
    *_unused, lookup = context()
    eight = ["dog", "cat", "book", "game", "teacher", "singer", "father", "mother"]
    cells, warnings, unclassified = post_target_balance(_balance_rows(eight), lookup)
    assert unclassified == []
    assert all(cell["distinct_target_words"] == 8 for cell in cells)
    assert warnings == []
    _, warnings, _ = post_target_balance(_balance_rows(eight[:7]), lookup)
    assert len(warnings) == 3
    assert all(item["rule_id"] == "R9" for item in warnings)


def test_manual_review_lists_each_sentence_and_does_not_infer_spelling_score():
    report = check("The teacher reads the tiny book inside a quiet place.")
    assert report["manual_review_sentences"][0]["reason"].startswith("Instructor review")
    assert report["spelling_consistency_metric"] is None
    assert "not scored or inferred" in report["spelling_consistency_note"]

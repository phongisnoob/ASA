"""CLI and rule engine for checking Paper #1 reading passages."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:  # support `python tools/paper1_text/check_passages.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.paper1_text.common import (  # noqa: E402
    DIGIT_RE,
    InputConfigurationError,
    abbreviations_in,
    configured_path,
    default_config_path,
    frequency_zipf_values,
    has_boundary_pause,
    is_contraction,
    load_cmudict_backend,
    load_config,
    load_passages,
    load_phone_inventory,
    load_rules,
    load_spelling_lists,
    lookup_pronunciations,
    markdown_escape,
    normalize_word,
    phone_base,
    spelling_word_sets,
    target_words_for_row,
    token_spans,
    tokenize,
    write_json,
    write_markdown,
)

FOLLOWING_CONDITIONS = ("vowel", "consonant", "pause")


def _block_code(row: dict[str, str]) -> str:
    block = row.get("block", "").strip().upper()
    return block[:1] if block else row["passage_id"][:1]


def _threshold(rules: dict[str, dict[str, Any]], rule_id: str, key: str, default: Any) -> Any:
    return rules.get(rule_id, {}).get("threshold", {}).get(key, default)


def _severity(rules: dict[str, dict[str, Any]], rule_id: str, fallback: str = "error") -> str:
    return str(rules.get(rule_id, {}).get("severity", fallback))


def _make_issue(
    row: dict[str, str],
    rule_id: str,
    severity: str,
    message: str,
    *,
    word: str | None = None,
    word_index: int | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "severity": severity,
        "passage_id": row["passage_id"],
        "sentence_id": row["sentence_id"],
        "block": row["block"],
        "word": word,
        "word_index": word_index,
        "text": row["text"],
        "message": message,
        "details": details or {},
    }


def _boundary_matches(
    left: list[list[str]],
    right: list[list[str]],
    inventory: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    matches: set[tuple[str, str, str]] = set()
    for left_pron in left:
        if not left_pron:
            continue
        last = phone_base(left_pron[-1])
        last_info = inventory.get(last, {})
        if last_info.get("category") != "consonant":
            continue
        last_place = last_info.get("articulatory", {}).get("place")
        if not last_place:
            continue
        for right_pron in right:
            if not right_pron:
                continue
            first = phone_base(right_pron[0])
            first_info = inventory.get(first, {})
            if first_info.get("category") != "consonant":
                continue
            first_place = first_info.get("articulatory", {}).get("place")
            if first_place == last_place:
                matches.add((last, first, str(last_place)))
    return [
        {"left_phone": left, "right_phone": right, "place": place}
        for left, right, place in sorted(matches)
    ]


def post_target_balance(
    rows: list[dict[str, str]],
    lookup: Any,
    *,
    minimum_distinct_words: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Count unique target lexemes by block and following vowel/consonant/pause."""
    cells: dict[tuple[str, str], set[str]] = defaultdict(set)
    unclassified: list[dict[str, Any]] = []
    for row in rows:
        spans = token_spans(row["text"])
        words = [span[0] for span in spans]
        selected = target_words_for_row(row) or None
        block = row.get("block", "").strip() or row["passage_id"]
        for index, word in enumerate(words):
            normalized = normalize_word(word)
            if selected is not None and normalized not in selected:
                continue
            if index == len(words) - 1 or has_boundary_pause(
                row["text"], spans[index][2], spans[index + 1][1]
            ):
                conditions: set[str] = {"pause"}
            else:
                next_prons = lookup_pronunciations(words[index + 1], lookup)
                if not next_prons:
                    unclassified.append(
                        {
                            "passage_id": row["passage_id"],
                            "sentence_id": row["sentence_id"],
                            "target_word": word,
                            "following_word": words[index + 1],
                        }
                    )
                    continue
                conditions = set()
                for pronunciation in next_prons:
                    if not pronunciation:
                        continue
                    first_phone = phone_base(pronunciation[0])
                    category = load_phone_inventory().get(first_phone, {}).get("category")
                    if category == "vowel":
                        conditions.add("vowel")
                    elif category == "consonant":
                        conditions.add("consonant")
                if not conditions:
                    continue
            for condition in conditions:
                cells[(block, condition)].add(normalized)

    blocks = sorted({row.get("block", "").strip() or row["passage_id"] for row in rows})
    report: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    for block in blocks:
        for condition in FOLLOWING_CONDITIONS:
            count = len(cells.get((block, condition), set()))
            cell = {
                "block": block,
                "following_condition": condition,
                "distinct_target_words": count,
            }
            report.append(cell)
            if count < minimum_distinct_words:
                warnings.append(
                    {
                        "rule_id": "R9",
                        "severity": "warning",
                        "passage_id": None,
                        "sentence_id": None,
                        "block": block,
                        "word": None,
                        "word_index": None,
                        "text": None,
                        "message": (
                            f"R9 cell has {count} distinct target words; minimum is "
                            f"{minimum_distinct_words}."
                        ),
                        "details": cell,
                    }
                )
    return report, warnings, unclassified


def evaluate_passages(
    rows: list[dict[str, str]],
    frequencies: dict[str, float],
    *,
    frequency_source: str,
    rules: dict[str, dict[str, Any]],
    spelling_lists: dict[str, Any],
    lookup: Any | None = None,
    data_label: str = "user-provided",
    input_paths: dict[str, str] | None = None,
) -> dict[str, Any]:
    backend = lookup or load_cmudict_backend()
    phone_inventory = load_phone_inventory()
    silent_words, hard_words, proposed_words = spelling_word_sets(spelling_lists)
    base_spellings = silent_words | hard_words
    issues: list[dict[str, Any]] = []
    r1_word_count = 0
    r1_oov_count = 0
    r4_min = int(_threshold(rules, "R4", "min_words", 7))
    r4_max = int(_threshold(rules, "R4", "max_words", 14))
    r6_minimum = float(_threshold(rules, "R6", "minimum_zipf", 4.0))
    r7_min = int(_threshold(rules, "R7", "min_words", 9))
    r7_max = int(_threshold(rules, "R7", "max_words", 12))
    r5_rule = rules.get("R5", {})
    r5_target_severity = str(r5_rule.get("target_pair_severity", _severity(rules, "R5")))
    r5_non_target_severity = str(r5_rule.get("non_target_pair_severity", "warning"))
    r5_no_target_column_severity = str(r5_rule.get("missing_target_column_severity", "warning"))

    for row in rows:
        text = row["text"]
        tokens = tokenize(text)
        pronunciations_by_word = [lookup_pronunciations(word, backend) for word in tokens]
        block_code = _block_code(row)

        for index, (word, pronunciations) in enumerate(
            zip(tokens, pronunciations_by_word, strict=True), 1
        ):
            normalized = normalize_word(word)
            is_lexical_word = not DIGIT_RE.search(word)
            if is_lexical_word:
                r1_word_count += 1
                if not pronunciations:
                    r1_oov_count += 1
                    issues.append(
                        _make_issue(
                            row,
                            "R1",
                            _severity(rules, "R1"),
                            "Word is absent from CMUdict.",
                            word=word,
                            word_index=index,
                        )
                    )

            zipf = frequencies.get(normalized) if is_lexical_word else None
            if is_lexical_word and zipf is None:
                issues.append(
                    _make_issue(
                        row,
                        "R6",
                        _severity(rules, "R6"),
                        "No Zipf value is available for this word.",
                        word=word,
                        word_index=index,
                        details={"minimum_zipf": r6_minimum, "zipf": None},
                    )
                )
            elif is_lexical_word and zipf is not None and zipf < r6_minimum:
                issues.append(
                    _make_issue(
                        row,
                        "R6",
                        _severity(rules, "R6"),
                        f"Zipf {zipf:.3f} is below {r6_minimum:.1f}.",
                        word=word,
                        word_index=index,
                        details={"minimum_zipf": r6_minimum, "zipf": zipf},
                    )
                )

            if is_contraction(word):
                issues.append(
                    _make_issue(
                        row,
                        "R3",
                        _severity(rules, "R3"),
                        "Contracted form is not allowed.",
                        word=word,
                        word_index=index,
                    )
                )

            if block_code != "D" and normalized in base_spellings:
                sources = []
                if normalized in silent_words:
                    sources.append("SILENT_LETTER")
                if normalized in hard_words:
                    sources.append("HARD_SPELLING")
                issues.append(
                    _make_issue(
                        row,
                        "R8",
                        _severity(rules, "R8"),
                        "Listed spelling-challenge word appears outside D1.",
                        word=word,
                        word_index=index,
                        details={"list_status": "provided_for_researcher_review", "lists": sources},
                    )
                )
            elif block_code != "D" and normalized in proposed_words:
                issues.append(
                    _make_issue(
                        row,
                        "R8",
                        "warning",
                        "Proposed spelling-list addition appears outside D1; pending review.",
                        word=word,
                        word_index=index,
                        details={"list_status": "đề xuất, chờ duyệt"},
                    )
                )

        if DIGIT_RE.search(text):
            for match in DIGIT_RE.finditer(text):
                digits = match.group(0)
                issues.append(
                    _make_issue(
                        row,
                        "R2",
                        _severity(rules, "R2"),
                        "Digit is not allowed.",
                        word=digits,
                        word_index=None,
                        details={"character_offset": match.start()},
                    )
                )
        for abbreviation in abbreviations_in(text):
            issues.append(
                _make_issue(
                    row,
                    "R2",
                    _severity(rules, "R2"),
                    "Abbreviation or initialism is not allowed.",
                    word=abbreviation,
                    details={"abbreviation": abbreviation},
                )
            )

        count = len(tokens)
        if count < r4_min or count > r4_max:
            issues.append(
                _make_issue(
                    row,
                    "R4",
                    _severity(rules, "R4"),
                    f"Sentence has {count} words; allowed range is {r4_min}-{r4_max}.",
                    details={"word_count": count, "minimum": r4_min, "maximum": r4_max},
                )
            )
        if block_code == "B" and (count < r7_min or count > r7_max):
            issues.append(
                _make_issue(
                    row,
                    "R7",
                    _severity(rules, "R7"),
                    f"Block B sentence has {count} words; allowed range is {r7_min}-{r7_max}.",
                    details={"word_count": count, "minimum": r7_min, "maximum": r7_max},
                )
            )

        spans = token_spans(text)
        target_words = target_words_for_row(row)
        target_column_present = "target_word" in row
        for index in range(len(tokens) - 1):
            if has_boundary_pause(text, spans[index][2], spans[index + 1][1]):
                continue
            left_prons, right_prons = pronunciations_by_word[index : index + 2]
            if not left_prons or not right_prons:
                continue
            matches = _boundary_matches(left_prons, right_prons, phone_inventory)
            if matches:
                pair_has_target = target_column_present and bool(
                    {normalize_word(tokens[index]), normalize_word(tokens[index + 1])}
                    & target_words
                )
                if pair_has_target:
                    r5_severity = r5_target_severity
                elif target_column_present:
                    r5_severity = r5_non_target_severity
                else:
                    r5_severity = r5_no_target_column_severity
                issues.append(
                    _make_issue(
                        row,
                        "R5",
                        r5_severity,
                        "Adjacent word-boundary consonants share place of articulation.",
                        word=f"{tokens[index]} {tokens[index + 1]}",
                        word_index=index + 2,
                        details={
                            "boundary_phones": matches,
                            "pair_has_target_word": pair_has_target,
                            "target_word_column_present": target_column_present,
                            "target_words": sorted(target_words),
                        },
                    )
                )

    r9_minimum = int(_threshold(rules, "R9", "minimum_distinct_words", 8))
    balance, r9_issues, unclassified = post_target_balance(
        rows, backend, minimum_distinct_words=r9_minimum
    )
    issues.extend(r9_issues)
    issues.sort(
        key=lambda item: (
            item.get("passage_id") or "",
            item.get("sentence_id") or "",
            item["rule_id"],
            item.get("word_index") or 0,
            item.get("word") or "",
        )
    )
    errors = sum(issue["severity"] == "error" for issue in issues)
    warnings = sum(issue["severity"] == "warning" for issue in issues)
    manual_review = [
        {
            "passage_id": row["passage_id"],
            "sentence_id": row["sentence_id"],
            "block": row["block"],
            "text": row["text"],
            "reason": (
                "Instructor review required for idioms and overly familiar sentences; no "
                "automatic detector is used."
            ),
        }
        for row in rows
    ]
    return {
        "report_version": "1.0",
        "data_label": data_label,
        "status": "pass" if errors == 0 else "violations_found",
        "inputs": input_paths or {},
        "frequency_source": frequency_source,
        "r5_policy": {
            "target_word_column_present": bool(rows) and all("target_word" in row for row in rows),
            "target_pair_severity": r5_target_severity,
            "non_target_pair_severity": r5_non_target_severity,
            "missing_target_column_severity": r5_no_target_column_severity,
            "note": (
                "R5 pairs involving a target_word are errors; other matching pairs are warnings. "
                "Without a target_word column, every R5 finding is a warning."
            ),
        },
        "spelling_consistency_metric": None,
        "spelling_consistency_note": (
            "No researcher-supplied metric; spelling ease is not scored or inferred."
        ),
        "summary": {
            "passage_count": len(rows),
            "lexical_word_count": r1_word_count,
            "oov_word_count": r1_oov_count,
            "oov_rate_percent": (100 * r1_oov_count / r1_word_count) if r1_word_count else 0.0,
            "error_count": errors,
            "warning_count": warnings,
        },
        "issues": issues,
        "r9_balance_cells": balance,
        "r9_unclassified_target_contexts": unclassified,
        "manual_review_sentences": manual_review,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Paper #1 passage check",
        "",
        f"- Data label: **{markdown_escape(report['data_label'])}**",
        f"- Status: **{report['status']}**",
        f"- Passages: {report['summary']['passage_count']}",
        f"- CMUdict OOV rate: {report['summary']['oov_rate_percent']:.3f}% "
        f"({report['summary']['oov_word_count']} / {report['summary']['lexical_word_count']})",
        f"- Errors: {report['summary']['error_count']} · warnings: "
        f"{report['summary']['warning_count']}",
        f"- Frequency source: `{markdown_escape(report['frequency_source'])}`",
        f"- R5 policy: {markdown_escape(report['r5_policy']['note'])}",
        "- Spelling consistency metric: not supplied; no score was fabricated.",
        "",
        "## Violations",
        "",
        "| Passage | Sentence | Block | Rule | Severity | Word | Details |",
        "|---|---|---|---|---|---|---|",
    ]
    if report["issues"]:
        for issue in report["issues"]:
            detail = issue["message"]
            if issue.get("details"):
                detail += " " + json.dumps(issue["details"], ensure_ascii=False, sort_keys=True)
            lines.append(
                "| "
                + " | ".join(
                    markdown_escape(issue.get(key))
                    for key in ("passage_id", "sentence_id", "block", "rule_id", "severity", "word")
                )
                + f" | {markdown_escape(detail)} |"
            )
    else:
        lines.append("| — | — | — | — | — | — | No violations. |")
    lines.extend(
        [
            "",
            "## R9 distinct target-word counts",
            "",
            "| Block | Following condition | Distinct words |",
            "|---|---|---:|",
        ]
    )
    for cell in report["r9_balance_cells"]:
        lines.append(
            f"| {cell['block']} | {cell['following_condition']} | {cell['distinct_target_words']} |"
        )
    lines.extend(
        [
            "",
            "## Instructor manual review",
            "",
            "Every sentence is listed because idioms and overly familiar sentences require human "
            "judgment.",
            "",
            "| Passage | Sentence | Block | Text |",
            "|---|---|---|---|",
        ]
    )
    for row in report["manual_review_sentences"]:
        lines.append(
            "| "
            + " | ".join(
                markdown_escape(row[key]) for key in ("passage_id", "sentence_id", "block", "text")
            )
            + " |"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check Paper #1 reading passages against R1-R9.")
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--passages", type=Path, help="CSV/YAML input override")
    parser.add_argument(
        "--frequency", type=Path, help="SUBTLEX-US table (Zipf or SUBTLWF) override"
    )
    parser.add_argument("--json-out", type=Path, default=Path("paper1_text_report.json"))
    parser.add_argument("--markdown-out", type=Path, default=Path("paper1_text_report.md"))
    parser.add_argument("--data-label", help="For example: synthetic")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config, config_dir = load_config(args.config)
        passages_path = configured_path(
            config, config_dir, "passages", args.passages, display_name="passages CSV/YAML"
        )
        frequency_path = configured_path(
            config, config_dir, "subtlex", args.frequency, display_name="SUBTLEX-US frequency table"
        )
        rows = load_passages(passages_path)
        frequencies, source = frequency_zipf_values(frequency_path)
        rules = load_rules(config, config_dir)
        spelling_lists = load_spelling_lists(config, config_dir)
        report = evaluate_passages(
            rows,
            frequencies,
            frequency_source=source,
            rules=rules,
            spelling_lists=spelling_lists,
            data_label=args.data_label or config.get("data_label", "user-provided"),
            input_paths={"passages": str(passages_path), "subtlex": str(frequency_path)},
        )
        write_json(args.json_out, report)
        write_markdown(args.markdown_out, render_markdown(report))
        print(f"JSON report: {args.json_out.resolve()}")
        print(f"Markdown report: {args.markdown_out.resolve()}")
        print(
            f"{report['summary']['error_count']} errors; {report['summary']['warning_count']} "
            "warnings"
        )
        return 1 if report["summary"]["error_count"] else 0
    except (InputConfigurationError, ValueError, OSError) as exc:
        print(f"paper1-text-check: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

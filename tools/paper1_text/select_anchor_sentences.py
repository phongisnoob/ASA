"""Deterministically select 20 eligible sentences from the supplied shared-100 list."""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:  # support `python tools/paper1_text/select_anchor_sentences.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.paper1_text.check_passages import _boundary_matches  # noqa: E402
from tools.paper1_text.common import (  # noqa: E402
    InputConfigurationError,
    abbreviations_in,
    configured_path,
    default_config_path,
    has_boundary_pause,
    is_contraction,
    load_cmudict_backend,
    load_config,
    load_phone_inventory,
    load_rules,
    load_spelling_lists,
    lookup_pronunciations,
    markdown_escape,
    phone_base,
    token_spans,
    tokenize,
    write_json,
    write_markdown,
)
from tools.paper1_text.phonology import PROVISIONAL_DEFINITION_NOTE, group_evidence_for_word

TARGET_GROUP_CODES = ["C1", "C2", "C3", "C4", "K1", "K2", "K3", "K4", "V1", "V2", "O1", "P1"]


ANCHOR_ALGORITHM = (
    "Greedy opportunity-balanced selection over R1-R5-eligible sentences. For each slot, "
    "maximize additional target-group occurrences toward the configured per-group minimum, "
    "then newly covered ARPAbet phones. Ties go to the earliest original line. "
    "CMUdict pronunciation variants are unioned without counting the same word twice."
)


def validate_anchor_sentence(
    sentence: str,
    *,
    lookup: Any,
    rules: dict[str, dict[str, Any]],
    target_words: set[str] | None = None,
) -> list[dict[str, Any]]:
    tokens = tokenize(sentence)
    failures: list[dict[str, Any]] = []
    for index, word in enumerate(tokens, 1):
        if word.isdigit():
            continue
        if not lookup_pronunciations(word, lookup):
            failures.append(
                {"rule_id": "R1", "word": word, "word_index": index, "reason": "not in CMUdict"}
            )
        if any(char.isdigit() for char in word):
            failures.append(
                {"rule_id": "R2", "word": word, "word_index": index, "reason": "contains a digit"}
            )
        if is_contraction(word):
            failures.append(
                {"rule_id": "R3", "word": word, "word_index": index, "reason": "contracted form"}
            )
    if any(char.isdigit() for char in sentence) or abbreviations_in(sentence):
        failures.append(
            {
                "rule_id": "R2",
                "word": None,
                "word_index": None,
                "reason": "sentence contains a digit, abbreviation, or initialism",
            }
        )
    r4 = rules.get("R4", {}).get("threshold", {})
    minimum = int(r4.get("min_words", 7))
    maximum = int(r4.get("max_words", 14))
    if not minimum <= len(tokens) <= maximum:
        failures.append(
            {
                "rule_id": "R4",
                "word": None,
                "word_index": None,
                "reason": f"{len(tokens)} words; expected {minimum}-{maximum}",
            }
        )
    inventory = load_phone_inventory()
    spans = token_spans(sentence)
    for index in range(len(tokens) - 1):
        if has_boundary_pause(sentence, spans[index][2], spans[index + 1][1]):
            continue
        left = lookup_pronunciations(tokens[index], lookup)
        right = lookup_pronunciations(tokens[index + 1], lookup)
        if not left or not right:
            continue
        matches = _boundary_matches(left, right, inventory)
        if matches:
            pair_has_target = target_words is not None and bool(
                {word.casefold() for word in tokens[index : index + 2]} & target_words
            )
            r5_rule = rules.get("R5", {})
            if pair_has_target:
                severity = str(
                    r5_rule.get("target_pair_severity", r5_rule.get("severity", "error"))
                )
            else:
                severity = str(
                    r5_rule.get(
                        "non_target_pair_severity"
                        if target_words is not None
                        else "missing_target_column_severity",
                        "warning",
                    )
                )
            failures.append(
                {
                    "rule_id": "R5",
                    "severity": severity,
                    "word": f"{tokens[index]} {tokens[index + 1]}",
                    "word_index": index + 2,
                    "reason": "same place of articulation at adjacent word boundary",
                    "details": {
                        "boundary_phones": matches,
                        "pair_has_target_word": pair_has_target,
                    },
                }
            )
    return failures


def _candidate_coverage(
    sentence: str,
    lookup: Any,
    spelling_lists: dict[str, Any],
) -> tuple[dict[str, int], list[dict[str, Any]], set[str]]:
    group_counts: Counter[str] = Counter()
    target_word_evidence: list[dict[str, Any]] = []
    phones: set[str] = set()
    for word_index, word in enumerate(tokenize(sentence), 1):
        pronunciations = lookup_pronunciations(word, lookup)
        groups = group_evidence_for_word(word, pronunciations, spelling_lists, lookup)
        if groups:
            target_word_evidence.append({"word": word, "word_index": word_index, "groups": groups})
            group_counts.update({item["group"]: item["occurrence_count"] for item in groups})
        for pronunciation in pronunciations:
            phones.update(phone_base(phone) for phone in pronunciation)
    return dict(group_counts), target_word_evidence, phones


def select_anchors(
    sentences: list[str],
    *,
    lookup: Any,
    spelling_lists: dict[str, Any],
    rules: dict[str, dict[str, Any]],
    requested_count: int = 20,
    minimum_group_occurrences: int = 3,
    input_path: str = "",
    data_label: str = "user-provided",
) -> dict[str, Any]:
    if minimum_group_occurrences < 1:
        raise ValueError("minimum_group_occurrences must be at least 1")
    entries: list[dict[str, Any]] = []
    for line_number, sentence in enumerate(sentences, 1):
        findings = validate_anchor_sentence(sentence, lookup=lookup, rules=rules)
        failures = [item for item in findings if item.get("severity", "error") == "error"]
        warnings = [item for item in findings if item.get("severity") == "warning"]
        group_counts, target_word_evidence, phones = _candidate_coverage(
            sentence, lookup, spelling_lists
        )
        entries.append(
            {
                "line_number": line_number,
                "sentence": sentence,
                "eligible": not failures,
                "failures": failures,
                "warnings": warnings,
                "groups": sorted(group for group, count in group_counts.items() if count > 0),
                "group_occurrence_counts": group_counts,
                "target_word_evidence": target_word_evidence,
                "phones": sorted(phones),
            }
        )

    remaining = [entry for entry in entries if entry["eligible"]]
    selected: list[dict[str, Any]] = []
    selected_group_counts: Counter[str] = Counter()
    selected_group_positions: dict[str, Counter[str]] = defaultdict(Counter)
    covered_phones: set[str] = set()
    while remaining and len(selected) < requested_count:
        ranked = []
        for entry in remaining:
            phones = set(entry["phones"])
            group_counts = entry["group_occurrence_counts"]
            toward_minimum = sum(
                min(
                    group_counts.get(group, 0),
                    max(minimum_group_occurrences - selected_group_counts[group], 0),
                )
                for group in TARGET_GROUP_CODES
            )
            score = (
                toward_minimum,
                len(phones - covered_phones),
                -entry["line_number"],
            )
            ranked.append((score, entry))
        score, choice = max(ranked, key=lambda pair: pair[0])
        choice = dict(choice)
        choice["selection_reason"] = (
            f"Adds {score[0]} target-group occurrences toward minimum {minimum_group_occurrences}; "
            f"covers {score[1]} new phones; "
            "stable original-line tie break."
        )
        selected.append(choice)
        selected_group_counts.update(choice["group_occurrence_counts"])
        for word_entry in choice["target_word_evidence"]:
            for group_entry in word_entry["groups"]:
                selected_group_positions[group_entry["group"]].update(group_entry["positions"])
        covered_phones.update(choice["phones"])
        remaining = [entry for entry in remaining if entry["line_number"] != choice["line_number"]]

    selected_numbers = {entry["line_number"] for entry in selected}
    rejected = []
    for entry in entries:
        if entry["line_number"] in selected_numbers:
            continue
        rejected.append(
            {
                "line_number": entry["line_number"],
                "sentence": entry["sentence"],
                "reason": (
                    "; ".join(
                        f"{failure['rule_id']}: {failure['reason']}"
                        for failure in entry["failures"]
                    )
                    if entry["failures"]
                    else (
                        f"Eligible but outside the {requested_count}-sentence budget under the "
                        "stated greedy criterion."
                    )
                ),
                "failures": entry["failures"],
            }
        )

    phone_inventory = sorted(load_phone_inventory())
    eligible_pool_counts: Counter[str] = Counter()
    for entry in entries:
        if entry["eligible"]:
            eligible_pool_counts.update(entry["group_occurrence_counts"])
    group_occurrence_table = [
        {
            "group": group,
            "occurrences": selected_group_counts[group],
            "initial": selected_group_positions[group]["initial"],
            "medial": selected_group_positions[group]["medial"],
            "final": selected_group_positions[group]["final"],
            "whole_word": selected_group_positions[group]["whole_word"],
            "minimum": minimum_group_occurrences,
            "status": "met"
            if selected_group_counts[group] >= minimum_group_occurrences
            else "below_minimum",
        }
        for group in TARGET_GROUP_CODES
    ]
    covered_groups = [group for group in TARGET_GROUP_CODES if selected_group_counts[group] > 0]
    return {
        "report_version": "1.0",
        "data_label": data_label,
        "input": input_path,
        "status": "selected_20"
        if len(selected) == requested_count
        else "fewer_than_requested_eligible",
        "requested_count": requested_count,
        "selected_count": len(selected),
        "algorithm": ANCHOR_ALGORITHM,
        "minimum_group_occurrences": minimum_group_occurrences,
        "r5_policy_note": (
            "The shared-100 text has no target_word column, so all R5 findings are warnings and "
            "do not exclude sentences."
        ),
        "provisional_group_definition_note": PROVISIONAL_DEFINITION_NOTE,
        "covered_target_groups": sorted(covered_groups),
        "uncovered_target_groups": sorted(set(TARGET_GROUP_CODES) - set(covered_groups)),
        "groups_below_minimum_occurrences": [
            item["group"] for item in group_occurrence_table if item["status"] == "below_minimum"
        ],
        "target_groups_unavailable_in_eligible_pool": sorted(
            group for group in TARGET_GROUP_CODES if eligible_pool_counts[group] == 0
        ),
        "group_occurrence_counts": group_occurrence_table,
        "covered_arpabet_phones": sorted(covered_phones),
        "arpabet_inventory_39": phone_inventory,
        "missing_arpabet_phones": sorted(set(phone_inventory) - covered_phones),
        "selected": selected,
        "rejected": rejected,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Paper #1 anchor sentence selection",
        "",
        f"- Data label: **{markdown_escape(report['data_label'])}**",
        f"- Status: **{report['status']}** · selected {report['selected_count']} / "
        f"{report['requested_count']}",
        f"- Input: `{markdown_escape(report['input'])}`",
        f"- Covered groups: {', '.join(report['covered_target_groups']) or 'none'}",
        f"- Minimum occurrences per group: {report['minimum_group_occurrences']}",
        "- Groups below minimum: "
        f"{', '.join(report['groups_below_minimum_occurrences']) or 'none'}",
        f"- Covered phones: {len(report['covered_arpabet_phones'])} / 39",
        f"- R5 policy: {markdown_escape(report['r5_policy_note'])}",
        "- Spelling consistency metric: not supplied; no spelling-ease score was fabricated.",
        f"- {report['provisional_group_definition_note']}",
        "",
        "## Deterministic optimization criterion",
        "",
        report["algorithm"],
        "",
        "## Selected group opportunities",
        "",
        "| Group | Occurrences | Initial | Medial | Final | Whole word | Minimum | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in report["group_occurrence_counts"]:
        lines.append(
            f"| {item['group']} | {item['occurrences']} | {item['initial']} | {item['medial']} | "
            f"{item['final']} | {item['whole_word']} | {item['minimum']} | {item['status']} |"
        )
    lines.extend(
        [
            "",
            "## Selected sentences",
            "",
            "| Original line | Sentence | Error groups | Target word: group, position, count | "
            "ARPAbet phones | Reason |",
            "|---:|---|---|---|---|---|",
        ]
    )
    for item in report["selected"]:
        evidence = []
        for word_item in item["target_word_evidence"]:
            for group_item in word_item["groups"]:
                positions = ", ".join(
                    f"{position}:{count}" for position, count in group_item["positions"].items()
                )
                evidence.append(
                    f"{word_item['word']}[{word_item['word_index']}] {group_item['group']} "
                    f"({positions}; n={group_item['occurrence_count']})"
                )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item["line_number"]),
                    markdown_escape(item["sentence"]),
                    ", ".join(item["groups"]),
                    markdown_escape("; ".join(evidence)),
                    ", ".join(item["phones"]),
                    markdown_escape(item["selection_reason"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Excluded sentences and reasons",
            "",
            "| Original line | Sentence | Reason |",
            "|---:|---|---|",
        ]
    )
    for item in report["rejected"]:
        lines.append(
            f"| {item['line_number']} | {markdown_escape(item['sentence'])} | "
            f"{markdown_escape(item['reason'])} |"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select 20 deterministic anchor sentences from shared-100 text."
    )
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument(
        "--sentences",
        type=Path,
        help="One sentence per line; overrides configured arctic_shared_100",
    )
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--minimum-group-occurrences", type=int, default=3)
    parser.add_argument("--json-out", type=Path, default=Path("paper1_anchor_selection.json"))
    parser.add_argument("--markdown-out", type=Path, default=Path("paper1_anchor_selection.md"))
    parser.add_argument("--data-label", help="For example: synthetic")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config, config_dir = load_config(args.config)
        input_path = configured_path(
            config,
            config_dir,
            "arctic_shared_100",
            args.sentences,
            display_name="arctic_shared_100.txt",
        )
        lines = [
            line.strip()
            for line in input_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        if len(lines) != 100:
            raise InputConfigurationError(
                f"arctic_shared_100 must contain exactly 100 non-empty lines; found {len(lines)}: "
                f"{input_path}"
            )
        report = select_anchors(
            lines,
            lookup=load_cmudict_backend(),
            spelling_lists=load_spelling_lists(config, config_dir),
            rules=load_rules(config, config_dir),
            requested_count=args.count,
            minimum_group_occurrences=args.minimum_group_occurrences,
            input_path=str(input_path),
            data_label=args.data_label or config.get("data_label", "user-provided"),
        )
        write_json(args.json_out, report)
        write_markdown(args.markdown_out, render_markdown(report))
        print(f"JSON report: {args.json_out.resolve()}")
        print(f"Markdown report: {args.markdown_out.resolve()}")
        print(f"Selected {report['selected_count']} / {report['requested_count']} sentences")
        return 0 if report["selected_count"] == report["requested_count"] else 1
    except (InputConfigurationError, ValueError, OSError) as exc:
        print(f"paper1-anchor-select: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

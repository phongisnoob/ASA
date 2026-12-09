"""Annotate D1 words and list pronunciation-matched control candidates for review."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:  # support `python tools/paper1_text/match_controls.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.paper1_text.common import (  # noqa: E402
    InputConfigurationError,
    configured_path,
    default_config_path,
    frequency_zipf_values,
    has_boundary_pause,
    load_cmudict_backend,
    load_config,
    load_passages,
    load_phone_inventory,
    load_spelling_lists,
    lookup_pronunciations,
    markdown_escape,
    normalize_word,
    phone_base,
    tokenize,
    token_spans,
    write_json,
    write_markdown,
)
from tools.paper1_text.phonology import (  # noqa: E402
    PROVISIONAL_DEFINITION_NOTE,
    VOWEL_PHONES,
    group_evidence_for_word,
    group_codes,
    labels_for_word,
)

TH_PHONES = {"TH", "DH"}
LNR_PHONES = {"L", "N", "R"}
TARGET_GROUPS = ["C1", "C2", "C3", "C4", "K1", "K2", "K3", "K4", "V1", "V2", "O1", "P1"]
MAX_CANDIDATES_PER_WORD = 10

SPECIFIC_REVIEW_REASONS = {
    "could": "May have a weak form in ordinary connected speech.",
    "does": "May have a weak form in ordinary connected speech.",
    "through": "Contains /θ/ (K4), which may introduce a confound.",
    "though": "Contains /ð/ (K4), which may introduce a confound.",
    "thought": "Contains /θ/ (K4), which may introduce a confound.",
    "friend": "Final consonant cluster; also relevant to C3.",
    "yacht": "Check Zipf against the learner A1–B2 range; low-frequency concern was noted by the researcher.",
    "colonel": "Check Zipf against the learner A1–B2 range; low-frequency concern was noted by the researcher.",
    "choir": "Check Zipf against the learner A1–B2 range; low-frequency concern was noted by the researcher.",
    "aisle": "Check Zipf against the learner A1–B2 range; low-frequency concern was noted by the researcher.",
    "queue": "Check Zipf against the learner A1–B2 range; low-frequency concern was noted by the researcher.",
    "sword": "Check Zipf against the learner A1–B2 range; low-frequency concern was noted by the researcher.",
}


def _base_sequence(pronunciation: list[str]) -> tuple[str, ...]:
    return tuple(phone_base(phone) for phone in pronunciation)


def _syllable_count(phones: tuple[str, ...]) -> int:
    return sum(phone in VOWEL_PHONES for phone in phones)


def _rhyme_signature(phones: tuple[str, ...]) -> tuple[str, ...]:
    vowel_indices = [index for index, phone in enumerate(phones) if phone in VOWEL_PHONES]
    return phones[vowel_indices[-1] :] if vowel_indices else ()


def _lnr_sequence(phones: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(phone for phone in phones if phone in LNR_PHONES)


def build_candidate_index(
    frequencies: dict[str, float],
    *,
    lookup: Any,
    minimum_zipf: float = 4.0,
) -> tuple[dict[tuple[Any, ...], set[str]], dict[tuple[Any, ...], set[str]]]:
    """Index frequent, non-dental pronunciations by exact form and rhyme/structure."""
    exact: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    rhymes: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    for word, zipf in frequencies.items():
        if zipf < minimum_zipf:
            continue
        for pronunciation in lookup_pronunciations(word, lookup):
            phones = _base_sequence(pronunciation)
            if not phones or set(phones) & TH_PHONES:
                continue
            syllables = _syllable_count(phones)
            lnr = _lnr_sequence(phones)
            exact[(phones, lnr, syllables)].add(word)
            rhyme = _rhyme_signature(phones)
            if rhyme:
                rhymes[(rhyme, lnr, syllables)].add(word)
    return exact, rhymes


def find_control_candidates(
    target_word: str,
    target_pronunciations: list[list[str]],
    frequencies: dict[str, float],
    exact_index: dict[tuple[Any, ...], set[str]],
    rhyme_index: dict[tuple[Any, ...], set[str]],
    *,
    minimum_zipf: float = 4.0,
    limit: int = MAX_CANDIDATES_PER_WORD,
) -> list[dict[str, Any]]:
    ranked: dict[str, str] = {}
    for pronunciation in target_pronunciations:
        phones = _base_sequence(pronunciation)
        if not phones:
            continue
        syllables = _syllable_count(phones)
        lnr = _lnr_sequence(phones)
        exact_key = (phones, lnr, syllables)
        rhyme_key = (_rhyme_signature(phones), lnr, syllables)
        for candidate in exact_index.get(exact_key, set()):
            if candidate != target_word and frequencies.get(candidate, 0) >= minimum_zipf:
                ranked[candidate] = "homophone"
        for candidate in rhyme_index.get(rhyme_key, set()):
            if (
                candidate != target_word
                and candidate not in ranked
                and frequencies.get(candidate, 0) >= minimum_zipf
            ):
                ranked[candidate] = "same_rhyme_and_syllable_count"

    return [
        {
            "candidate_word": word,
            "match_type": ranked[word],
            "zipf": round(frequencies[word], 3),
            "spelling_ease": "not_assessed_no_consistency_metric",
            "reviewer_decision": "",
        }
        for word in sorted(
            ranked,
            key=lambda candidate: (
                0 if ranked[candidate] == "homophone" else 1,
                -frequencies[candidate],
                candidate,
            ),
        )[:limit]
    ]


def _context_for_following(
    text: str,
    spans: list[tuple[str, int, int]],
    index: int,
    lookup: Any,
) -> set[str]:
    words = [span[0] for span in spans]
    if index == len(words) - 1:
        return {"pause"}
    if has_boundary_pause(text, spans[index][2], spans[index + 1][1]):
        return {"pause"}
    next_pronunciations = lookup_pronunciations(words[index + 1], lookup)
    conditions: set[str] = set()
    for pronunciation in next_pronunciations:
        if not pronunciation:
            continue
        first = phone_base(pronunciation[0])
        category = load_phone_inventory().get(first, {}).get("category")
        if category == "vowel":
            conditions.add("vowel")
        elif category == "consonant":
            conditions.add("consonant")
    return conditions


def _is_d1(row: dict[str, str]) -> bool:
    return (
        row.get("block", "").strip().upper().startswith("D")
        or row.get("passage_id", "").upper() == "D1"
    )


def analyze_controls(
    rows: list[dict[str, str]],
    frequencies: dict[str, float],
    *,
    frequency_source: str,
    lookup: Any,
    spelling_lists: dict[str, Any],
    data_label: str = "user-provided",
    input_paths: dict[str, str] | None = None,
    minimum_zipf: float = 4.0,
) -> dict[str, Any]:
    d1_rows = [row for row in rows if _is_d1(row)]
    if not d1_rows:
        raise InputConfigurationError("passages input contains no D1 rows")
    exact_index, rhyme_index = build_candidate_index(
        frequencies, lookup=lookup, minimum_zipf=minimum_zipf
    )
    unique_words: set[str] = set()
    target_context_counts: dict[tuple[str, str], set[str]] = defaultdict(set)
    token_count = 0
    for row in d1_rows:
        spans = token_spans(row["text"])
        words = [span[0] for span in spans]
        token_count += len(words)
        for index, word in enumerate(words):
            normalized = normalize_word(word)
            unique_words.add(normalized)
            pronunciations = lookup_pronunciations(normalized, lookup)
            broad_groups = group_codes(
                labels_for_word(normalized, pronunciations, spelling_lists, lookup)
            )
            for context in _context_for_following(row["text"], spans, index, lookup):
                for group in broad_groups:
                    target_context_counts[(group, context)].add(normalized)

    words_report: list[dict[str, Any]] = []
    for word in sorted(unique_words):
        pronunciations = lookup_pronunciations(word, lookup)
        labels = labels_for_word(word, pronunciations, spelling_lists, lookup)
        group_evidence = group_evidence_for_word(word, pronunciations, spelling_lists, lookup)
        review_reasons = []
        if word in SPECIFIC_REVIEW_REASONS:
            review_reasons.append(SPECIFIC_REVIEW_REASONS[word])
        zipf = frequencies.get(word)
        if zipf is None:
            review_reasons.append("No Zipf value found; frequency eligibility cannot be confirmed.")
        elif zipf < minimum_zipf:
            review_reasons.append(
                f"Zipf {zipf:.3f} is below the {minimum_zipf:.1f} candidate threshold."
            )
        candidates = find_control_candidates(
            word,
            pronunciations,
            frequencies,
            exact_index,
            rhyme_index,
            minimum_zipf=minimum_zipf,
        )
        words_report.append(
            {
                "d1_word": word,
                "pronunciations": pronunciations,
                "frequency_zipf": round(zipf, 3) if zipf is not None else None,
                "error_labels": labels,
                "error_groups": group_codes(labels),
                "group_evidence": group_evidence,
                "review_reasons": review_reasons,
                "candidate_count": len(candidates),
                "candidates": candidates,
            }
        )

    low_budget = 63
    high_budget = 195
    cells = []
    for group in TARGET_GROUPS:
        for context in ("vowel", "consonant", "pause"):
            words = sorted(target_context_counts.get((group, context), set()))
            count = len(words)
            status = "in_range" if 8 <= count <= 10 else "outside_8_10"
            cells.append(
                {
                    "error_group": group,
                    "following_condition": context,
                    "distinct_d1_words": count,
                    "words": words,
                    "status": status,
                }
            )
    count_status = "in_range" if low_budget <= token_count <= high_budget else "outside_63_195"
    return {
        "report_version": "1.0",
        "data_label": data_label,
        "status": "candidate_review_required",
        "inputs": input_paths or {},
        "frequency_source": frequency_source,
        "minimum_candidate_zipf": minimum_zipf,
        "spelling_consistency_metric": None,
        "spelling_consistency_note": "No spelling-consistency metric was supplied; spelling ease is not scored or inferred.",
        "control_selection_policy": "Candidates are suggestions only. No control word is selected automatically.",
        "provisional_group_definition_note": PROVISIONAL_DEFINITION_NOTE,
        "summary": {
            "d1_sentence_count": len(d1_rows),
            "d1_word_token_count": token_count,
            "d1_distinct_word_count": len(unique_words),
            "d1_word_budget": {
                "minimum_approx_words": low_budget,
                "maximum_approx_words": high_budget,
                "status": count_status,
            },
            "control_cell_target": "8–10 distinct D1 words per error-group × following-condition cell",
            "outside_8_10_cells": sum(cell["status"] != "in_range" for cell in cells),
        },
        "d1_words": words_report,
        "candidate_table": [
            {
                "d1_word": item["d1_word"],
                "error_groups": item["error_groups"],
                "group_evidence": item["group_evidence"],
                **candidate,
            }
            for item in words_report
            for candidate in (
                item["candidates"]
                or [
                    {
                        "candidate_word": None,
                        "match_type": "none_found",
                        "zipf": None,
                        "spelling_ease": "not_assessed_no_consistency_metric",
                        "reviewer_decision": "",
                    }
                ]
            )
        ],
        "budget_cells": cells,
    }


def render_markdown(report: dict[str, Any]) -> str:
    budget = report["summary"]["d1_word_budget"]
    lines = [
        "# Paper #1 D1 control candidates",
        "",
        f"- Data label: **{markdown_escape(report['data_label'])}**",
        f"- Status: **{report['status']}**",
        f"- Frequency source: `{markdown_escape(report['frequency_source'])}`",
        f"- D1 word tokens: {report['summary']['d1_word_token_count']} ({budget['status']}; target ~63–195)",
        f"- Error-group × following-condition cells outside 8–10 words: {report['summary']['outside_8_10_cells']}",
        "- Spelling consistency metric: not supplied; spelling ease is not scored or inferred.",
        f"- {report['provisional_group_definition_note']}",
        "- Candidate rows are for reviewer selection; no controls are selected automatically.",
        "",
        "## Candidate table",
        "",
        "| D1 word | Group labels | Group positions / counts | Candidate | Match | Zipf | Spelling ease | Reviewer decision | Review note |",
        "|---|---|---|---|---|---:|---|---|---|",
    ]
    for item in report["d1_words"]:
        evidence = "; ".join(
            f"{group['group']} "
            + ", ".join(f"{position}:{count}" for position, count in group["positions"].items())
            + f" (n={group['occurrence_count']})"
            for group in item["group_evidence"]
        )
        if not item["candidates"]:
            lines.append(
                "| "
                + " | ".join(
                    [
                        markdown_escape(item["d1_word"]),
                        ", ".join(item["error_groups"]),
                        markdown_escape(evidence),
                        "—",
                        "none found",
                        "—",
                        "not assessed",
                        "",
                        markdown_escape("; ".join(item["review_reasons"])),
                    ]
                )
                + " |"
            )
        else:
            for candidate in item["candidates"]:
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            markdown_escape(item["d1_word"]),
                            ", ".join(item["error_groups"]),
                            markdown_escape(evidence),
                            markdown_escape(candidate["candidate_word"]),
                            candidate["match_type"],
                            str(candidate["zipf"]),
                            candidate["spelling_ease"],
                            "",
                            markdown_escape("; ".join(item["review_reasons"])),
                        ]
                    )
                    + " |"
                )
    lines.extend(
        [
            "",
            "## D1 balance and reading-time budget",
            "",
            "| Error group | Following condition | Distinct D1 words | Status |",
            "|---|---|---:|---|",
        ]
    )
    for cell in report["budget_cells"]:
        lines.append(
            f"| {cell['error_group']} | {cell['following_condition']} | {cell['distinct_d1_words']} | {cell['status']} |"
        )
    lines.extend(
        [
            "",
            "## Temporary group definitions",
            "",
            report["provisional_group_definition_note"],
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Annotate D1 words and suggest control-word candidates."
    )
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--passages", type=Path, help="CSV/YAML input override")
    parser.add_argument(
        "--frequency", type=Path, help="SUBTLEX-US table (Zipf or SUBTLWF) override"
    )
    parser.add_argument("--json-out", type=Path, default=Path("paper1_controls.json"))
    parser.add_argument("--markdown-out", type=Path, default=Path("paper1_controls.md"))
    parser.add_argument("--data-label", help="For example: synthetic")
    parser.add_argument("--minimum-zipf", type=float, default=4.0)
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
        report = analyze_controls(
            rows,
            frequencies,
            frequency_source=source,
            lookup=load_cmudict_backend(),
            spelling_lists=load_spelling_lists(config, config_dir),
            data_label=args.data_label or config.get("data_label", "user-provided"),
            input_paths={"passages": str(passages_path), "subtlex": str(frequency_path)},
            minimum_zipf=args.minimum_zipf,
        )
        write_json(args.json_out, report)
        write_markdown(args.markdown_out, render_markdown(report))
        print(f"JSON report: {args.json_out.resolve()}")
        print(f"Markdown report: {args.markdown_out.resolve()}")
        print(
            f"D1 words: {report['summary']['d1_word_token_count']}; candidate rows: {len(report['candidate_table'])}"
        )
        return 0
    except (InputConfigurationError, ValueError, OSError) as exc:
        print(f"paper1-match-controls: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

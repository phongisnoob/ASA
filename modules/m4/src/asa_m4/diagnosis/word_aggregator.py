"""Aggregate phone-level decisions to words.  No numeric pronunciation score is produced."""

from __future__ import annotations

from typing import Any

ERROR_DECISIONS = ("substitution", "deletion", "insertion")


def aggregate_words(
    phone_results: list[dict[str, Any]],
    insertion_candidates: list[dict[str, Any]],
    word_texts: dict[int, str],
    calibrated: bool,
) -> list[dict[str, Any]]:
    by_word: dict[int | None, list[dict[str, Any]]] = {}
    for pr in phone_results:
        by_word.setdefault(pr["word_index"], []).append(pr)

    ins_by_word: dict[int | None, int] = {}
    for ins in insertion_candidates:
        ins_by_word[ins.get("word_index")] = ins_by_word.get(ins.get("word_index"), 0) + 1

    out: list[dict[str, Any]] = []
    for widx in sorted(by_word, key=lambda k: (k is None, k if k is not None else 0)):
        prs = by_word[widx]
        decisions = [p["decision"] for p in prs]
        n_not_eval = decisions.count("not_evaluated")
        n_analyzed = len(prs) - n_not_eval
        n_correct = decisions.count("correct")
        n_error = sum(decisions.count(d) for d in ERROR_DECISIONS)
        n_uncertain = decisions.count("uncertain")
        n_candidates = sum(1 for p in prs if p.get("error_candidate") is not None)
        if n_analyzed == 0:
            status = "not_evaluated"
        elif not calibrated:
            status = "scored_uncalibrated"
        elif n_error:
            status = "contains_error"
        elif n_uncertain or n_not_eval:
            status = "uncertain" if n_uncertain else "partially_evaluated"
        else:
            status = "all_correct"
        text = word_texts.get(widx) if widx is not None else None
        out.append(
            {
                "word_index": widx,
                "word": text if text is not None else (prs[0].get("word")),
                "n_expected_phones": len(prs),
                "n_analyzed_phones": n_analyzed,
                "n_correct": n_correct,
                "n_error_decisions": n_error,
                "n_error_candidates": n_candidates,
                "n_uncertain": n_uncertain,
                "n_not_evaluated": n_not_eval,
                "n_insertion_candidates": ins_by_word.get(widx, 0),
                "status": status,
            }
        )
    return out

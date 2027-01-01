"""One target phone has one identity in M2's timeline, in M4's merged result and on screen.

``phone_index`` counts every phone-tier entry except silence, so an OOV marker uses a number
although M4 never reports it. The M2 records are written by hand (and checked by M2's own model),
the scores come from M3's real exporter, and the real M4 analyses each sentence.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from synthetic_artifacts import PHONE_TO_ID, ROOT, export_posteriors, inventory, write_tone

sys.path.insert(0, str(ROOT))

from apps.demo import app as demo_app  # noqa: E402
from apps.demo.ui_formatters import _word_cards  # noqa: E402
from apps.services import m2_api  # noqa: E402
from asa_m2.schemas import SampleRecord  # noqa: E402
from asa_m4.config import load_config  # noqa: E402
from asa_m4.inventory import load_inventory  # noqa: E402
from asa_m4.pipeline import analyze_sample  # noqa: E402

STEP = 0.1  # seconds per interval
HI, GO, BYE = ("hi", ["HH", "AY"]), ("go", ["G", "OW"]), ("bye", ["B", "AY"])
OOV = ("zzyx", ["spn"])
ODD = ("odd", ["??"])  # a label outside the inventory: role "unknown"
SILENCE = (None, [""])
AMBIGUOUS = ("the", ["DH", "AH"])  # several variants fit, none selected: no canonical phones
LOST = ("lost", [])  # canonical phones, but the aligner gave no interval
MISMATCH = ("lost", ["S"])  # the aligned phones are not those of the selected variant


def m2_record(sample_id: str, words: list[tuple[str | None, list[str]]]) -> dict[str, Any]:
    """What M2's exporter writes for these phone-tier entries, one every ``STEP`` seconds."""
    tokens: list[dict] = []
    canonical: list[dict] = []
    word_rows: list[dict] = []
    phone_rows: list[dict] = []
    phone_index = 0
    for word, labels in words:
        start = round(len(phone_rows) * STEP, 6)
        w = None if word is None else len(tokens)
        known = word not in (None, "zzyx", "odd")
        targets = ["L", "AO"] if word == "lost" else labels
        if word is not None:
            variant = {
                "variant_id": f"{word}#1", "source": "cmudict", "raw_arpabet": targets,
                "base_phones": targets, "stress": [None] * len(targets),
                "phone_ids": [inventory().phone_to_id[p] for p in targets],
                "ipa_display": targets,
            } if known else None  # fmt: skip
            selected = known and word != "the"
            tokens.append({
                "word_index": w, "original_token": word, "normalized_token": word,
                "original_span": {"start": 0, "end": len(word)}, "token_kind": "word",
                "variants": [variant] if variant else [],
                "selected_variant_id": f"{word}#1" if selected else None,
                "resolution_status": "resolved" if known else "unresolved",
            })  # fmt: skip
        first_target = len(canonical)
        if word is not None and known and word != "the":
            canonical += [
                {"index": first_target + k, "word_index": w, "token": word,
                 "variant_id": f"{word}#1", "base_phone": p,
                 "phone_id": inventory().phone_to_id[p], "stress": None, "ipa_display": p,
                 "selection_method": "sole_variant"}
                for k, p in enumerate(targets)
            ]  # fmt: skip
        for k, label in enumerate(labels):
            role = {"": "silence", "spn": "oov_marker", "??": "unknown"}.get(label, "phone")
            begin = round(len(phone_rows) * STEP, 6)
            row = {
                "interval_index": len(phone_rows), "label_role": role, "aligned_label": label,
                "start_time": begin, "end_time": round(begin + STEP, 6), "source_tier": "phones",
                "phone_index": None if role == "silence" else phone_index, "word_index": w,
            }  # fmt: skip
            phone_index += role != "silence"
            if role == "phone":
                row |= {"aligned_base_phone": label,
                        "aligned_phone_id": inventory().phone_to_id[label]}  # fmt: skip
                if word != "the" and labels == targets:
                    row |= {"canonical_phone_index": first_target + k,
                            "canonical_target_phone": label}  # fmt: skip
            phone_rows.append(row)
        if word is not None and labels:
            word_rows.append({
                "word_index": w, "interval_index": len(word_rows), "label": word,
                "label_role": "oov_marker" if word == "zzyx" else "word", "start_time": start,
                "end_time": round(len(phone_rows) * STEP, 6), "source_tier": "words",
            })  # fmt: skip
    record = {
        "sample_id": sample_id,
        "reference_text": " ".join(word for word, _ in words if word),
        "tokens": tokens,
        "canonical_phones": canonical,
        "word_alignments": word_rows,
        "phone_alignments": phone_rows,
        "alignment_metadata": {"status": "success", "granularity": "phone"},
    }
    return SampleRecord.model_validate(record).model_dump(mode="json")


def run(tmp_path: Path, *sentences) -> tuple[dict, dict, list[dict], list[dict]]:
    """(M2 timeline, merged M4 result, sentence records, sentence results) of one recording."""
    parts, m3_results, m4_results, offset = [], [], [], 0.0
    for k, words in enumerate(sentences):
        name = f"S{k}"
        record = m2_record(name, words)
        m2_path = tmp_path / f"{name}.json"
        m2_path.write_text(SampleRecord.model_validate(record).model_dump_json(), "utf-8")
        seconds = len(record["phone_alignments"]) * STEP
        audio = write_tone(tmp_path / f"{name}.wav", seconds)
        intervals = [p for p in record["phone_alignments"] if p["label_role"] == "phone"]

        def phone_at(time: float, intervals=intervals) -> str | None:
            hits = [p for p in intervals if p["start_time"] <= time < p["end_time"]]
            return hits[0]["aligned_label"] if hits else None

        m3_json, m3_scores = export_posteriors(audio, tmp_path, phone_at, sample_id=name)
        m4_results.append(
            analyze_sample(
                m2_path, m3_json, m3_scores, load_config(None),
                inventory=load_inventory(PHONE_TO_ID),
            )
        )  # fmt: skip
        m3_results.append({"decoded_phones": [], "frame_max_posteriors": []})
        parts.append({"m2_record": record, "offset_seconds": round(offset, 6), "text": name})
        offset += seconds
    parts = m2_api.with_index_offsets(parts)
    whole = m2_record("whole", [word for words in sentences for word in words])
    timeline = m2_api.timeline_record(whole, parts)
    _, merged = demo_app.merge_sentences({"sample_id": "whole"}, parts, m3_results, m4_results)
    return timeline, merged, [part["m2_record"] for part in parts], m4_results


CASES = {
    "no OOV": ([HI, GO], [BYE]),
    "OOV at the end": ([HI, OOV], [BYE]),
    "OOV at the start": ([OOV, HI], [BYE, OOV]),
    "OOV in the middle": ([HI, OOV, GO], [BYE]),
    "several OOV words": ([OOV, HI, OOV, GO, OOV], [OOV, BYE]),
    "silence between words": ([SILENCE, HI, SILENCE, GO, SILENCE], [SILENCE, BYE]),
    "silence and OOV": ([SILENCE, HI, OOV, SILENCE], [SILENCE, OOV, BYE]),
    "unknown label": ([HI, ODD], [BYE]),
    "target without an interval": ([HI, LOST, GO], [BYE]),
    "phones of no known variant": ([HI, MISMATCH, GO], [BYE]),
    "word without a selected variant": ([AMBIGUOUS, HI], [BYE]),
    "three sentences": ([HI, OOV], [OOV, GO, LOST], [AMBIGUOUS, BYE]),
}


@pytest.mark.parametrize("sentences", CASES.values(), ids=CASES.keys())
def test_every_phone_keeps_one_identity(tmp_path, sentences) -> None:
    timeline, merged, _, _ = run(tmp_path, *sentences)
    keys = ("phone_index", "canonical_phone_index", "word_index", "start_time", "end_time")

    intervals = timeline["phone_alignments"]
    drawn = {p["phone_index"]: p for p in intervals if p["label_role"] == "phone"}
    scored = {
        p["phone_index"]: p for p in merged["phone_results"] if p["phone_index"] is not None
    }
    assert drawn.keys() == scored.keys() and drawn
    for index, phone in scored.items():
        assert [phone[k] for k in keys] == [drawn[index][k] for k in keys]
        if phone["target_phone"] is not None:
            assert phone["target_phone"] == drawn[index]["canonical_target_phone"]

    # One numbering per recording: what M2 would have written for the sentences as one record.
    whole = m2_record("whole", [word for words in sentences for word in words])
    for key in ("phone_index", "canonical_phone_index", "word_index"):
        assert [p[key] for p in timeline["phone_alignments"]] == [
            p[key] for p in whole["phone_alignments"]
        ], key
    assert timeline["canonical_phones"] == whole["canonical_phones"]

    # Each canonical index names the same phone in the record, and no target is counted twice.
    by_index = {c["index"]: c for c in timeline["canonical_phones"]}
    with_target = [p for p in merged["phone_results"] if p["canonical_phone_index"] is not None]
    for phone in with_target:
        target = by_index[phone["canonical_phone_index"]]
        assert (target["base_phone"], target["word_index"]) == (
            phone["target_phone"], phone["word_index"],
        )  # fmt: skip
    assert sorted(p["canonical_phone_index"] for p in with_target) == sorted(by_index)

    # Every sentence of the result agrees with the words of the transcript.
    words = {t["word_index"]: t["original_token"] for t in whole["tokens"]}
    assert all(words[w["word_index"]] == w["word"] for w in merged["word_results"])
    indices = [w["word_index"] for w in merged["word_results"]]
    assert len(indices) == len(set(indices))


def test_an_oov_word_does_not_put_phones_on_another_words_card(tmp_path) -> None:
    """The first word of a sentence used to get the number of the previous sentence's last word."""
    _, merged, _, _ = run(tmp_path, [OOV, HI], [BYE])
    phones = {w["word"]: [] for w in merged["word_results"]}
    for phone in merged["phone_results"]:
        phones[phone["word"]].append(phone["word_index"])
    assert phones == {"hi": [1, 1], "bye": [2, 2]}
    html = str(_word_cards(merged))
    assert html.index("hi") < html.index("bye")


def test_neighbour_indices_follow_the_phone_they_name(tmp_path) -> None:
    timeline, _, records, results = run(tmp_path, [HI, OOV], [OOV, GO])
    shifted = m2_api.with_index_offsets(
        [{"m2_record": r, "offset_seconds": 0.0, "text": ""} for r in records]
    )
    results[1]["insertion_candidates"] = [
        {"after_phone_index": 1, "before_phone_index": 2, "after_canonical_phone_index": 0,
         "word_index": 1, "start_time": 0.1, "end_time": 0.2}
    ]  # fmt: skip
    results[1]["insertion_gap_scores"] = [{"after_phone_index": 2}]
    _, merged = demo_app.merge_sentences({"sample_id": "x"}, shifted, [{}, {}], results)
    by_phone = {p["phone_index"]: p for p in timeline["phone_alignments"]}
    (candidate,) = merged["insertion_candidates"]
    after = by_phone[candidate["after_phone_index"]]
    before = by_phone[candidate["before_phone_index"]]
    assert (after["aligned_label"], before["aligned_label"]) == ("G", "OW")
    assert candidate["after_canonical_phone_index"] == after["canonical_phone_index"]
    assert candidate["word_index"] == after["word_index"]
    (gap,) = merged["insertion_gap_scores"]
    assert by_phone[gap["after_phone_index"]]["aligned_label"] == "OW"


def test_timeline_tokens_select_the_variants_of_its_canonical_phones() -> None:
    """The aligner may choose another variant in the sentence than in the whole recording."""

    def record(name: str, words: list, chosen: str) -> dict:
        data = m2_record(name, words)
        for token in data["tokens"]:
            token["variants"] = [{**token["variants"][0], "variant_id": v} for v in ("v1", "v2")]
            token |= {"selected_variant_id": chosen, "selection_method": "alignment_match"}
        for phone in data["canonical_phones"]:
            phone["variant_id"] = chosen
        flag = {"code": "variant_resolved_by_alignment", "message": chosen, "word_index": 0,
                "phone_index": None}  # fmt: skip
        return {**data, "quality_flags": [flag]}

    parts = [
        {"m2_record": record(f"S{k}", [words], "v2"), "offset_seconds": 0.2 * k}
        for k, words in enumerate((HI, BYE))
    ]
    whole = record("whole", [HI, BYE], "v1")
    whole["tokens"][1]["original_span"] = {"start": 4, "end": 7}
    timeline = m2_api.timeline_record(whole, m2_api.with_index_offsets(parts))
    selected = {t["word_index"]: t["selected_variant_id"] for t in timeline["tokens"]}
    assert selected == {0: "v2", 1: "v2"}
    assert all(selected[c["word_index"]] == c["variant_id"] for c in timeline["canonical_phones"])
    assert [(f["word_index"], f["message"]) for f in timeline["quality_flags"]] == [
        (0, "v2"), (1, "v2"),
    ]  # fmt: skip
    assert timeline["tokens"][1]["original_span"] == {"start": 4, "end": 7}  # of the whole text
    assert whole["tokens"][0]["selected_variant_id"] == "v1"  # the input is not changed


def test_phones_without_a_word_are_shown_once(tmp_path) -> None:
    _, merged, _, _ = run(tmp_path, [HI, GO], [BYE])
    for phone in merged["phone_results"]:
        if phone["word"] in ("hi", "bye"):
            phone.update(word=None, word_index=None)
    merged["word_results"] = [
        {**w, "word_index": None, "word": None} if w["word"] in ("hi", "bye") else w
        for w in merged["word_results"]
    ]
    assert str(_word_cards(merged)).count('"phone-pill ') == len(merged["phone_results"])


def test_timeline_flags_name_the_phone_of_the_timeline(tmp_path) -> None:
    def flag(scope: str, phone_index: int | None, start: float | None) -> dict:
        return {"code": "phone_too_short" if scope == "phone" else "note", "severity": "warning",
                "scope": scope, "message": "", "word_index": None, "phone_index": phone_index,
                "start_time": start, "end_time": start, "details": {}}  # fmt: skip

    parts = [
        {"m2_record": m2_record("S0", [HI, OOV]), "offset_seconds": 0.0},
        {"m2_record": m2_record("S1", [BYE]), "offset_seconds": 0.3},
    ]
    word = parts[1]["m2_record"]["word_alignments"][0]
    parts[1]["m2_record"]["quality_flags"] = [
        flag("phone", 1, 0.07),
        {**flag("word", None, word["start_time"] - 0.03), "word_index": 0},
        {**flag("word", None, None), "word_index": 0},  # names a word, but no time
        flag("sample", None, None),
    ]
    # M2 wrote the flags before the service kept the phone (0.1 s) and word inside the sentence.
    whole = m2_record("whole", [HI, OOV, BYE])
    whole["quality_flags"] = [flag("phone", 0, 0.0), flag("sample", None, None)]
    timeline = m2_api.timeline_record(whole, m2_api.with_index_offsets(parts))
    # The whole-recording alignment's own phone intervals are not in the timeline, nor its flags.
    assert [(f["scope"], f["phone_index"], f["start_time"]) for f in timeline["quality_flags"]] == [
        ("sample", None, None), ("phone", 4, 0.4),
        ("word", None, round(0.3 + word["start_time"], 6)), ("word", None, None),
    ]  # fmt: skip


def test_demo_refuses_sentences_without_offsets(tmp_path) -> None:
    """An M2 service from before this field must not be merged with guessed numbers."""
    with pytest.raises(RuntimeError, match="index_offsets"):
        demo_app.merge_sentences(
            {"sample_id": "x"}, [{"offset_seconds": 0.0}] * 2, [{}, {}], [{}, {}]
        )

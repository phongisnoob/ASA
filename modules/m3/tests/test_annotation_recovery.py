from __future__ import annotations

import io
import json
import wave
import zipfile
from collections import Counter

import pytest

from asa_m3.annotations import parse_manual_phone_label
from asa_m3.cli import inventory as load_inventory
from asa_m3.dataset import audit_archive, build_annotation_audit_summary


COUNTS = {
    "HQTV": (113, 37, 3497, 43),
    "PNV": (125, 25, 3928, 28),
    "THV": (110, 40, 3400, 53),
    "TLV": (118, 32, 3579, 38),
}


def speaker_audit(speaker: str, values: tuple[int, int, int, int], stem="arctic_a0010"):
    eligible_count, excluded_count, phone_count, rejected_count = values
    samples = [{"sample_id": f"{speaker}_{stem}", "speaker_id": speaker, "phones": ["AA"] * phone_count}]
    samples.extend(
        {"sample_id": f"{speaker}_extra_{i:04d}", "speaker_id": speaker, "phones": []}
        for i in range(eligible_count - 1)
    )
    excluded = [
        {"sample_id": f"{speaker}_excluded_{i:04d}", "speaker_id": speaker,
         "original_sample_id": f"excluded_{i:04d}", "source_archive_sha256": "a" * 64,
         "source_annotation_member": f"{speaker}/annotation/excluded_{i:04d}.TextGrid",
         "exclusion_reasons": ["Uncertain or noncanonical perceived phone"]}
        for i in range(excluded_count)
    ]
    events = [
        {"speaker_id": speaker, "sample_id": excluded[i % excluded_count]["sample_id"],
         "original_sample_id": excluded[i % excluded_count]["original_sample_id"],
         "source_textgrid": excluded[i % excluded_count]["source_annotation_member"],
         "phone_tier_interval_index": i, "original_label_text": "AH,err,s",
         "reason": "Uncertain or noncanonical perceived phone", "event_type": "invalid_annotation_label"}
        for i in range(rejected_count)
    ]
    return {
        "source": f"{speaker}.zip", "source_sha256": "a" * 64, "speaker_ids": [speaker],
        "l1_distribution": {"Vietnamese": 1}, "manual_annotation_textgrids": 150,
        "successfully_parsed_manual_textgrids": 150, "manual_textgrid_parse_failures": 0,
        "verified_samples": samples,
        "verified_actual_phone_frequency_eligible_utterances": {"AA": phone_count},
        "verified_actual_phone_labels_eligible_utterances": phone_count,
        "excluded_manual_sample_records": excluded,
        "rejected_annotation_events": events,
        "rejected_annotation_counts": {"Uncertain or noncanonical perceived phone": rejected_count},
        "label_status_counts": {"reviewed_correct": phone_count},
    }


def textgrid(labels: list[str]) -> bytes:
    lines = [
        'File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0", "xmax = 1",
        "tiers? <exists>", "size = 1", "item []:", "    item [1]:", '        class = "IntervalTier"',
        '        name = "phones"', "        xmin = 0", "        xmax = 1", f"        intervals: size = {len(labels)}",
    ]
    duration = 1 / max(1, len(labels))
    for i, label in enumerate(labels, 1):
        lines += [f"        intervals [{i}]:", f"            xmin = {(i - 1) * duration}",
                  f"            xmax = {i * duration}", f'            text = "{label}"']
    return ("\n".join(lines) + "\n").encode()


def wav_bytes() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\0\0" * 1600)
    return output.getvalue()


def test_four_speaker_aggregation_reconciles_expected_totals():
    reports = [speaker_audit(s, values) for s, values in COUNTS.items()]
    result = build_annotation_audit_summary(reports, set(COUNTS))
    assert result["combined_eligible_utterances"] == 466
    assert result["combined_excluded_utterances"] == 134
    assert result["combined_actual_phone_labels"] == 14_404
    assert result["combined_rejected_annotation_rows"] == 162
    assert result["combined_manual_textgrids"] == 600


def test_missing_speaker_cannot_masquerade_as_complete_report():
    reports = [speaker_audit(s, values) for s, values in list(COUNTS.items())[1:]]
    with pytest.raises(ValueError, match="Incomplete speaker set"):
        build_annotation_audit_summary(reports, set(COUNTS))


def test_same_original_stem_across_speakers_keeps_qualified_ids():
    reports = [speaker_audit(s, (1, 0, 1, 0), stem="arctic_a0010") for s in ("HQTV", "PNV", "THV")]
    result = build_annotation_audit_summary(reports, {"HQTV", "PNV", "THV"})
    assert result["eligible_manual_sample_ids"] == ["HQTV_arctic_a0010", "PNV_arctic_a0010", "THV_arctic_a0010"]


def test_duplicate_qualified_id_is_rejected():
    report = speaker_audit("HQTV", (2, 1, 2, 1))
    report["verified_samples"][1]["sample_id"] = report["verified_samples"][0]["sample_id"]
    with pytest.raises(ValueError, match="Duplicate qualified eligible sample ID"):
        build_annotation_audit_summary([report], {"HQTV"})


def test_excluded_identity_requires_speaker_reason_and_provenance():
    report = speaker_audit("HQTV", (1, 1, 1, 1))
    report["excluded_manual_sample_records"][0].pop("source_annotation_member")
    with pytest.raises(ValueError, match="missing identity, reason, or annotation provenance"):
        build_annotation_audit_summary([report], {"HQTV"})


def test_manual_actual_phone_semantics_and_uncertain_utterance_exclusion(tmp_path):
    inventory = load_inventory()
    assert parse_manual_phone_label("K", set(inventory.phone_to_id)).phone == "K"
    assert parse_manual_phone_label("K,T,s", set(inventory.phone_to_id)).phone == "T"
    assert parse_manual_phone_label("K,sil,d", set(inventory.phone_to_id)).phone is None
    assert parse_manual_phone_label("sil,W,a", set(inventory.phone_to_id)).phone == "W"
    with pytest.raises(ValueError, match="Uncertain or noncanonical"):
        parse_manual_phone_label("AH,err,s", set(inventory.phone_to_id))

    archive_path = tmp_path / "HQTV.zip"
    with zipfile.ZipFile(archive_path, "w") as z:
        for stem in ("arctic_good", "arctic_uncertain"):
            z.writestr(f"HQTV/wav/{stem}.wav", wav_bytes())
            z.writestr(f"HQTV/transcript/{stem}.txt", "a short transcript")
        z.writestr("HQTV/annotation/arctic_good.TextGrid", textgrid(["K", "K,T,s", "K,sil,d", "sil,W,a"]))
        z.writestr("HQTV/annotation/arctic_uncertain.TextGrid", textgrid(["AA", "AH,err,s"]))
    report = audit_archive(archive_path, inventory)
    assert report["verified_actual_phone_labels_eligible_utterances"] == 3
    assert [sample["sample_id"] for sample in report["verified_samples"]] == ["HQTV_arctic_good"]
    assert report["excluded_manual_sample_records"][0]["sample_id"] == "HQTV_arctic_uncertain"
    assert report["excluded_manual_sample_records"][0]["source_annotation_member"] == "HQTV/annotation/arctic_uncertain.TextGrid"


def test_rejected_rows_are_distinct_from_excluded_utterances():
    report = speaker_audit("HQTV", (1, 1, 1, 2))
    summary = build_annotation_audit_summary([report], {"HQTV"})
    assert summary["combined_excluded_utterances"] == 1
    assert summary["combined_rejected_annotation_rows"] == 2
    assert len(summary["excluded_manual_sample_ids"]) == 1
    assert len(summary["rejected_annotation_events"]) == 2

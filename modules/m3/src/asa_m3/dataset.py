"""Create verified targets from manually annotated L2-ARCTIC TextGrids."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import wave
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from .annotations import parse_manual_phone_label
from .inventory import PhoneInventory
from .textgrid import parse_textgrid

L1_BY_SPEAKER={"ABA":"Arabic","SKA":"Arabic","YBAA":"Arabic","ZHAA":"Arabic","BWC":"Mandarin","LXC":"Mandarin","NCC":"Mandarin","TXHC":"Mandarin","ASI":"Hindi","RRBI":"Hindi","SVBI":"Hindi","TNI":"Hindi","HJK":"Korean","HKK":"Korean","YDCK":"Korean","YKWK":"Korean","EBVS":"Spanish","ERMS":"Spanish","MBMPS":"Spanish","NJS":"Spanish","HQTV":"Vietnamese","PNV":"Vietnamese","THV":"Vietnamese","TLV":"Vietnamese"}

def _member_map(names: list[str], folder: str, suffix: str) -> dict[str, str]:
    return {Path(n).stem: n for n in names if f"/{folder}/" in n.lower() and n.lower().endswith(suffix)}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _path_from_base(path: Path, base: Path) -> str:
    try:return os.path.relpath(path.resolve(),base.resolve())
    except ValueError:return str(path.resolve())


def audit_archive(archive_path: Path, inventory: PhoneInventory) -> dict[str, object]:
    speaker_id=archive_path.stem.upper(); l1=L1_BY_SPEAKER.get(speaker_id,"unknown")
    archive_hash = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    with ZipFile(archive_path) as zf:
        names = zf.namelist()
        wavs = _member_map(names, "wav", ".wav")
        annotations = _member_map(names, "annotation", ".textgrid")
        transcripts = _member_map(names, "transcript", ".txt")
        annotation_ids = [Path(n).stem for n in names if "/annotation/" in n.lower() and n.lower().endswith(".textgrid")]
        duplicate_ids = sorted(k for k,v in Counter(annotation_ids).items() if v > 1)
        duration = 0.0
        for member in wavs.values():
            with zf.open(member) as fh:
                raw = fh.read()
            import io
            with wave.open(io.BytesIO(raw)) as wf: duration += wf.getnframes() / wf.getframerate()
        roots = {name.split("/", 1)[0].upper() for name in names if "/annotation/" in name.lower()}
        if roots and roots != {speaker_id}:
            raise ValueError(f"Archive filename speaker {speaker_id} disagrees with internal roots {sorted(roots)}")
        parsed_phones = Counter(); verified_phones = Counter(); tags = Counter(); examples = {k: [] for k in ("correct", "substitution", "deletion", "insertion")}
        rows = 0; invalid_intervals = 0; unknown = Counter(); rejected = Counter(); all_samples = []; excluded = {}; rejection_events = []

        def exclude(stem: str, reason: str, annotation_member: str | None) -> None:
            item = excluded.setdefault(stem, {"sample_id": f"{speaker_id}_{stem}", "speaker_id": speaker_id,
                "original_sample_id": stem, "source_archive_sha256": archive_hash,
                "source_annotation_member": annotation_member, "exclusion_reasons": []})
            if reason not in item["exclusion_reasons"]:
                item["exclusion_reasons"].append(reason)

        for stem, member in sorted(annotations.items()):
            text = zf.read(member).decode("utf-8-sig")
            tiers = parse_textgrid(text)
            if "phones" not in tiers:
                rejected["Missing phone tier"] += 1
                exclude(stem, "Missing phone tier", member)
                rejection_events.append({"speaker_id": speaker_id, "sample_id": f"{speaker_id}_{stem}", "original_sample_id": stem,
                    "source_textgrid": member, "phone_tier_interval_index": None, "original_label_text": None,
                    "reason": "Missing phone tier", "event_type": "missing_tier"})
                continue
            labels = []; sample_rejected = False
            for interval_index, interval in enumerate(tiers["phones"]):
                rows += 1
                if interval.start < 0 or interval.end <= interval.start:
                    reason = "Invalid phone-tier interval"
                    invalid_intervals += 1; sample_rejected = True; rejected[reason] += 1
                    exclude(stem, reason, member)
                    rejection_events.append({"speaker_id": speaker_id, "sample_id": f"{speaker_id}_{stem}", "original_sample_id": stem,
                        "source_textgrid": member, "phone_tier_interval_index": interval_index, "original_label_text": interval.text,
                        "start": interval.start, "end": interval.end, "reason": reason, "event_type": "invalid_interval"})
                if not interval.text.strip() or interval.text.lower() in {"sil", "sp"}: continue
                try: label = parse_manual_phone_label(interval.text, set(inventory.phone_to_id))
                except ValueError as exc:
                    sample_rejected = True
                    reason = str(exc).split(":", 1)[0]
                    rejected[reason] += 1
                    exclude(stem, reason, member)
                    rejection_events.append({"speaker_id": speaker_id, "sample_id": f"{speaker_id}_{stem}", "original_sample_id": stem,
                        "source_textgrid": member, "phone_tier_interval_index": interval_index, "original_label_text": interval.text,
                        "start": interval.start, "end": interval.end, "reason": reason, "event_type": "invalid_annotation_label"})
                    for token in interval.text.split(","):
                        candidate = token.strip().upper().rstrip("012")
                        if candidate and candidate.lower() not in {"sil", "sp", "s", "d", "a"} and candidate not in inventory.phone_to_id:
                            unknown[candidate] += 1
                    continue
                tags[label.status] += 1
                if label.phone is not None:
                    parsed_phones[label.phone] += 1; labels.append(label.phone)
                bucket = {"reviewed_correct":"correct", "verified_substitution":"substitution", "verified_deletion":"deletion", "verified_insertion":"insertion"}[label.status]
                if len(examples[bucket]) < 5: examples[bucket].append({"sample_id": stem, "label": interval.text, "actual_phone": label.phone})
            if stem in wavs and labels and not sample_rejected:
                verified_phones.update(labels)
                transcript=zf.read(transcripts[stem]).decode("utf-8-sig").strip() if stem in transcripts else ""
                if not transcript:
                    exclude(stem, "Missing transcript", member)
                    verified_phones.subtract(labels)
                    continue
                all_samples.append({"sample_id": f"{speaker_id}_{stem}", "source_stem":stem,"speaker_id":speaker_id,"l1":l1,"phones":labels,"reference_text":transcript,"source_audio_member":wavs[stem],"source_annotation_member":member})
            else:
                if stem not in wavs:
                    exclude(stem, "Missing source audio", member)
                elif not sample_rejected and not labels:
                    exclude(stem, "No reconstructible actual-phone targets", member)
        missing_audio = sorted(set(annotations) - set(wavs))
        return {
            "source": str(archive_path), "source_sha256": archive_hash,
            "speaker_ids": [speaker_id] if wavs else [], "total_audio_recordings_in_archive": len(wavs),
            "speakers_represented": 1 if wavs else 0, "l1_distribution": {l1: 1} if wavs else {},
            "total_audio_duration_seconds": round(duration, 3), "transcript_files": len(transcripts),
            "forced_alignment_textgrids": len(_member_map(names, "textgrid", ".textgrid")),
            "manual_annotation_textgrids": len(annotations), "manual_phone_annotation_rows": rows,
            "successfully_parsed_manual_textgrids": len(annotations), "manual_textgrid_parse_failures": 0,
            "audio_without_selected_manual_annotation": max(0,len(wavs)-len(annotations)),
            "parsed_phone_frequency_all_manual_annotations": dict(sorted(parsed_phones.items())),
            "parsed_phone_labels_all_manual_annotations": sum(parsed_phones.values()),
            "verified_actual_phone_frequency_eligible_utterances": dict(sorted(verified_phones.items())),
            "verified_actual_phone_labels_eligible_utterances": sum(verified_phones.values()),
            "excluded_utterance_count": len(excluded),
            "excluded_partial_phone_count": sum(parsed_phones.values())-sum(verified_phones.values()),
            "actual_phone_frequency": dict(sorted(verified_phones.items())), "unique_actual_phones": sorted(verified_phones),
            "label_status_counts": dict(tags), "rejected_annotation_counts": dict(rejected),
            "unknown_phone_symbols": dict(unknown), "examples": examples,
            "invalid_intervals": invalid_intervals, "duplicate_sample_ids": duplicate_ids,
            "missing_audio_for_manual_annotation": missing_audio,
            "excluded_manual_sample_ids_due_to_uncertain_or_invalid_labels": sorted(item["sample_id"] for item in excluded.values()),
            "excluded_manual_sample_records": sorted(excluded.values(), key=lambda item: item["sample_id"]),
            "rejected_annotation_events": rejection_events,
            "rejected_annotation_row_count": sum(event["phone_tier_interval_index"] is not None for event in rejection_events),
            "verified_training_samples": len(all_samples),
            "annotation_provenance": "Official L2-ARCTIC manual /annotation TextGrids. Manual tier: unchanged phone labels mean reviewed correct; CPL,PPL,s uses PPL as actual; CPL,sil,d is omitted; sil,PPL,a uses PPL. Uncertain err and noncanonical * labels rejected. Forced /textgrid tiers are not used.",
            "training_gate": "manual phones are verified for this single speaker, but no speaker-independent split is possible from the available archive; training blocked until additional speakers are provided.",
            "verified_samples": all_samples,
        }


def build_annotation_audit_summary(
    speaker_reports: list[dict[str, object]],
    required_speakers: set[str] | None = None,
    canonical_manifest: Path | None = None,
) -> dict[str, object]:
    """Aggregate verified archive audits, requiring a complete declared speaker set."""
    required = required_speakers or set()
    by_speaker: dict[str, dict[str, object]] = {}
    for report in speaker_reports:
        ids = set(report.get("speaker_ids", []))
        if len(ids) != 1:
            raise ValueError(f"Each archive audit must identify exactly one speaker; got {sorted(ids)}")
        speaker = next(iter(ids))
        if speaker in by_speaker:
            raise ValueError(f"Duplicate speaker audit: {speaker}")
        if report.get("l1_distribution", {}).get("Vietnamese") != 1:
            raise ValueError(f"Speaker {speaker} is not verified as Vietnamese")
        by_speaker[speaker] = report
    found = set(by_speaker)
    if required and found != required:
        raise ValueError(f"Incomplete speaker set: expected {sorted(required)}, found {sorted(found)}")

    speaker_audits = {}
    eligible_samples = []
    excluded_records = []
    rejection_events = []
    combined_phone_frequency = Counter()
    combined_tags = Counter()
    combined_rejection_reasons = Counter()
    parsed_annotation_files = {}
    for speaker, report in sorted(by_speaker.items()):
        samples = report.get("verified_samples", [])
        excluded = report.get("excluded_manual_sample_records", [])
        for sample in samples:
            sid = sample.get("sample_id", "")
            if sample.get("speaker_id") != speaker or not sid.startswith(f"{speaker}_"):
                raise ValueError(f"Eligible sample has an unqualified or inconsistent ID: {sid}")
            eligible_samples.append(sample)
        for record in excluded:
            sid = record.get("sample_id", "")
            if record.get("speaker_id") != speaker or not sid.startswith(f"{speaker}_"):
                raise ValueError(f"Excluded sample has an unqualified or inconsistent ID: {sid}")
            if not record.get("original_sample_id") or not record.get("source_annotation_member") or not record.get("exclusion_reasons"):
                raise ValueError(f"Excluded sample is missing identity, reason, or annotation provenance: {sid}")
            excluded_records.append(record)
        events = report.get("rejected_annotation_events", [])
        rejection_events.extend(events)
        event_reasons = Counter(event["reason"] for event in events)
        # Keep archive-level summary counts too (e.g. file-level validation failures).
        for reason, count in report.get("rejected_annotation_counts", {}).items():
            combined_rejection_reasons[reason] += count
        combined_phone_frequency.update(report.get("verified_actual_phone_frequency_eligible_utterances", {}))
        combined_tags.update(report.get("label_status_counts", {}))
        labels = sum(len(sample.get("phones", [])) for sample in samples)
        if labels != report.get("verified_actual_phone_labels_eligible_utterances"):
            raise ValueError(f"Per-phone labels do not reconcile for {speaker}")
        speaker_audits[speaker] = {
            "eligible_utterances": len(samples),
            "excluded_utterances": len(excluded),
            "actual_phone_labels": labels,
            "manual_textgrids": report.get("manual_annotation_textgrids", 0),
            "successfully_parsed": report.get("successfully_parsed_manual_textgrids", 0),
            "textgrid_parse_failures": report.get("manual_textgrid_parse_failures", 0),
            "rejection_reasons": dict(sorted(event_reasons.items())),
            "rejected_annotation_rows": sum(event.get("phone_tier_interval_index") is not None for event in events),
            "label_status_counts": report.get("label_status_counts", {}),
            "archive_path": report.get("source"),
            "archive_sha256": report.get("source_sha256"),
        }
        parsed_annotation_files[speaker] = {
            "manual_textgrids": report.get("manual_annotation_textgrids", 0),
            "successfully_parsed": report.get("successfully_parsed_manual_textgrids", 0),
            "textgrid_parse_failures": report.get("manual_textgrid_parse_failures", 0),
        }

    eligible_ids = [sample["sample_id"] for sample in eligible_samples]
    excluded_ids = [record["sample_id"] for record in excluded_records]
    if len(eligible_ids) != len(set(eligible_ids)):
        raise ValueError("Duplicate qualified eligible sample ID")
    if len(excluded_ids) != len(set(excluded_ids)):
        raise ValueError("Duplicate qualified excluded sample ID")
    if set(eligible_ids) & set(excluded_ids):
        raise ValueError("An utterance is both eligible and excluded")
    sample_phone_frequency = Counter(phone for sample in eligible_samples for phone in sample.get("phones", []))
    if dict(sorted(sample_phone_frequency.items())) != dict(sorted(combined_phone_frequency.items())):
        raise ValueError("Actual-phone frequency does not reconcile with eligible sample targets")
    if len(sample_phone_frequency) and sum(sample_phone_frequency.values()) != sum(len(s["phones"]) for s in eligible_samples):
        raise ValueError("Actual-phone label arithmetic mismatch")

    manifest_hash = None
    if canonical_manifest is not None:
        manifest_hash = hashlib.sha256(canonical_manifest.read_bytes()).hexdigest()
        with canonical_manifest.open(encoding="utf-8-sig", newline="") as stream:
            manifest_rows = list(csv.DictReader(stream))
        manifest_by_id = {row["sample_id"]: row for row in manifest_rows}
        if len(manifest_by_id) != len(manifest_rows):
            raise ValueError("Canonical manifest contains duplicate sample IDs")
        if set(manifest_by_id) != set(eligible_ids):
            raise ValueError("Eligible archive samples do not exactly match the canonical manifest IDs")
        for sample in eligible_samples:
            row = manifest_by_id[sample["sample_id"]]
            row_labels = json.loads(row["phone_labels"])
            if row.get("speaker_id") != sample["speaker_id"] or row_labels != sample["phones"]:
                raise ValueError(f"Canonical manifest phone labels or speaker differ for {sample['sample_id']}")

    excluded_samples = sorted(excluded_records, key=lambda row: row["sample_id"])
    rejection_row_count = sum(event.get("phone_tier_interval_index") is not None for event in rejection_events)
    return {
        "schema_version": "2.0",
        "source": "independent per-speaker audit_archive results; manual /annotation TextGrids only",
        "required_speakers": sorted(required),
        "speaker_ids": sorted(found),
        "speaker_audits": speaker_audits,
        "combined_eligible_utterances": len(eligible_samples),
        "combined_excluded_utterances": len(excluded_samples),
        "combined_actual_phone_labels": sum(len(sample["phones"]) for sample in eligible_samples),
        "combined_actual_phone_frequency": dict(sorted(sample_phone_frequency.items())),
        "combined_rejection_reasons": dict(sorted(combined_rejection_reasons.items())),
        "combined_rejected_annotation_rows": rejection_row_count,
        "combined_rejection_event_count": len(rejection_events),
        "combined_manual_textgrids": sum(r.get("manual_annotation_textgrids", 0) for r in by_speaker.values()),
        "excluded_manual_sample_ids": [record["sample_id"] for record in excluded_samples],
        "excluded_manual_sample_records": excluded_samples,
        "eligible_manual_sample_ids": sorted(eligible_ids),
        "rejected_annotation_events": rejection_events,
        "label_status_counts": dict(sorted(combined_tags.items())),
        "parsed_annotation_files_by_speaker": parsed_annotation_files,
        "canonical_manifest_path": str(canonical_manifest) if canonical_manifest else None,
        "canonical_manifest_sha256": manifest_hash,
        "verified_target_provenance": "l2arctic_manual_annotation",
        "canonical_g2p_target_substitution": False,
        "aggregation": "generic sum over complete, unique per-speaker audit records",
    }


def prepare_archive(archive_path: Path, output_dir: Path, inventory: PhoneInventory) -> int:
    report = audit_archive(archive_path, inventory)
    manifest=output_dir / "actual_phone_manifest.csv"
    existing=[]
    if manifest.exists():
        with manifest.open(encoding="utf-8-sig",newline="") as fh: existing=list(csv.DictReader(fh))
    existing_speakers={row.get("speaker_id") for row in existing}
    archive_speaker=archive_path.stem.upper()
    if archive_speaker in existing_speakers:
        raise ValueError(f"Speaker {archive_speaker} already has prepared rows in {manifest}; refusing to overwrite or duplicate")
    with ZipFile(archive_path) as zf:
        names = zf.namelist()
        wavs = _member_map(names, "wav", ".wav"); annotations = _member_map(names, "annotation", ".textgrid")
        output_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for sample in report["verified_samples"]:
            sid = sample["sample_id"]
            source_stem=sample["source_stem"]
            wav_bytes=zf.read(wavs[source_stem]); annotation_bytes=zf.read(annotations[source_stem])
            for folder,suffix in (("audio",".wav"),("annotations",".TextGrid")):
                target=output_dir/folder/(sid+suffix)
                if target.exists(): raise FileExistsError(f"Refusing to overwrite prepared data: {target}")
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(wav_bytes if folder=="audio" else annotation_bytes)
            archive_rel=_path_from_base(archive_path,output_dir)
            rows.append({"sample_id": sid, "speaker_id": sample["speaker_id"], "l1": sample["l1"], "audio_path": f"audio/{sid}.wav", "annotation_path": f"annotations/{sid}.TextGrid", "phone_ids": json.dumps([inventory.phone_to_id[p] for p in sample["phones"]]), "phone_labels": json.dumps(sample["phones"]), "reference_text":sample["reference_text"], "source_audio_sha256":_sha256_bytes(wav_bytes), "annotation_sha256":_sha256_bytes(annotation_bytes), "source_archive_path":archive_rel,"source_archive_sha256":report["source_sha256"],"source_audio_member":sample["source_audio_member"],"source_annotation_member":sample["source_annotation_member"],"annotation_source":"L2-ARCTIC-manual-annotation-tier","label_provenance": "l2arctic_manual_annotation", "verified_actual_phones": "true"})
        known={r["sample_id"] for r in existing}
        duplicate=known & {r["sample_id"] for r in rows}
        if duplicate: raise ValueError(f"Refusing to overwrite duplicate prepared sample IDs: {sorted(duplicate)[:5]}")
        all_rows=existing+rows
        with manifest.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(all_rows[0]) if all_rows else ["sample_id", "speaker_id", "l1", "audio_path", "annotation_path", "phone_ids", "phone_labels", "reference_text", "source_audio_sha256", "annotation_sha256","source_archive_path","source_archive_sha256","source_audio_member","source_annotation_member","annotation_source", "label_provenance", "verified_actual_phones"])
            writer.writeheader(); writer.writerows(all_rows)
        m2_manifest=output_dir/"m2_input_manifest.csv"
        m2_rows=[{"sample_id":r["sample_id"],"audio_path":r["audio_path"],"reference_text":r["reference_text"],"speaker_id":r["speaker_id"]} for r in all_rows]
        with m2_manifest.open("w",newline="",encoding="utf-8") as fh:
            writer=csv.DictWriter(fh,fieldnames=["sample_id","audio_path","reference_text","speaker_id"]);writer.writeheader();writer.writerows(m2_rows)
    return len(rows)


def audit_archives(paths: list[Path], inventory: PhoneInventory) -> dict[str, object]:
    reports=[audit_archive(path,inventory) for path in paths]
    if not reports: raise ValueError("At least one speaker archive is required")
    from collections import Counter as C
    phone=C(); tags=C(); rejected=C(); unknown=C(); examples={key:[] for key in reports[0]["examples"]}
    for report in reports:
        phone.update(report["actual_phone_frequency"]);tags.update(report["label_status_counts"]);rejected.update(report["rejected_annotation_counts"]);unknown.update(report["unknown_phone_symbols"])
        for key in examples: examples[key].extend(report["examples"][key][:max(0,5-len(examples[key]))])
    verified=[sample for report in reports for sample in report["verified_samples"]]
    speakers=sorted({s for report in reports for s in report["speaker_ids"]})
    l1={}
    for report in reports:
        for group,count in report["l1_distribution"].items():l1[group]=l1.get(group,0)+count
    ids=[s["sample_id"] for s in verified]
    dup=sorted(k for k,v in C(ids).items() if v>1)
    parsed_phone_counts=C();verified_phone_counts=C()
    for report in reports:
        parsed_phone_counts.update(report["parsed_phone_frequency_all_manual_annotations"]);verified_phone_counts.update(report["verified_actual_phone_frequency_eligible_utterances"])
    return {"sources":[{"path":r["source"],"sha256":r["source_sha256"]} for r in reports],"speaker_ids":speakers,"speakers_represented":len(speakers),"l1_distribution":l1,"total_audio_recordings_in_archives":sum(r["total_audio_recordings_in_archive"] for r in reports),"total_audio_duration_seconds":round(sum(r["total_audio_duration_seconds"] for r in reports),3),"manual_annotation_textgrids":sum(r["manual_annotation_textgrids"] for r in reports),"manual_phone_annotation_rows":sum(r["manual_phone_annotation_rows"] for r in reports),"forced_alignment_textgrids":sum(r["forced_alignment_textgrids"] for r in reports),"transcript_files":sum(r["transcript_files"] for r in reports),"audio_without_selected_manual_annotation":sum(r["audio_without_selected_manual_annotation"] for r in reports),"parsed_phone_frequency_all_manual_annotations":dict(sorted(parsed_phone_counts.items())),"parsed_phone_labels_all_manual_annotations":sum(parsed_phone_counts.values()),"verified_actual_phone_frequency_eligible_utterances":dict(sorted(verified_phone_counts.items())),"verified_actual_phone_labels_eligible_utterances":sum(verified_phone_counts.values()),"excluded_utterance_count":sum(r["excluded_utterance_count"] for r in reports),"excluded_partial_phone_count":sum(r["excluded_partial_phone_count"] for r in reports),"actual_phone_frequency":dict(sorted(verified_phone_counts.items())),"unique_actual_phones":sorted(verified_phone_counts),"label_status_counts":dict(tags),"rejected_annotation_counts":dict(rejected),"unknown_phone_symbols":dict(unknown),"examples":examples,"invalid_intervals":sum(r["invalid_intervals"] for r in reports),"duplicate_sample_ids":dup,"missing_audio_for_manual_annotation":[i for r in reports for i in r["missing_audio_for_manual_annotation"]],"excluded_manual_sample_ids_due_to_uncertain_or_invalid_labels":[i for r in reports for i in r["excluded_manual_sample_ids_due_to_uncertain_or_invalid_labels"]],"verified_training_samples":len(verified),"annotation_provenance":"Official L2-ARCTIC manual /annotation TextGrids only; forced-alignment tiers excluded. Correct unchanged labels are reviewed; CPL,PPL,s -> PPL; CPL,sil,d -> no phone; sil,PPL,a -> PPL. Uncertain err, starred deviation, malformed labels and utterances with invalid intervals are excluded as whole utterances.","training_gate":"verified annotations available, but speaker-independent split is blocked unless at least three distinct speaker archives are supplied.","sample_id_policy":"<UPPERCASE_SPEAKER_ID>_<source_recording_stem>; for example HQTV_arctic_a0005. Use the same ID in the M2 manifest/alignment and the M3 prediction.","verified_samples":verified}


def prepare_archives(paths: list[Path], output_dir: Path, inventory: PhoneInventory) -> int:
    return sum(prepare_archive(path,output_dir,inventory) for path in paths)

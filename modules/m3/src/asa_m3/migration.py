"""Explicit, reversible migration from pre-speaker-prefixed M3 sample IDs."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

from .dataset import _member_map, _path_from_base, audit_archive
from .inventory import PhoneInventory


def migrate_legacy_sample_ids(archive_path: Path, manifest_path: Path, inventory: PhoneInventory, migration_report: Path) -> int:
    """Back up the legacy manifest, copy files to policy IDs, then update references explicitly."""
    root=manifest_path.parent
    with manifest_path.open(encoding="utf-8-sig",newline="") as fh: legacy=list(csv.DictReader(fh))
    if not legacy: raise ValueError("Legacy sample manifest has no rows")
    backup=manifest_path.with_name("actual_phone_manifest.legacy.csv")
    if backup.exists(): raise FileExistsError(f"Migration backup already exists; refusing another migration: {backup}")
    m2_input=manifest_path.parent/"m2_input_manifest.csv"
    if m2_input.exists():raise FileExistsError(f"Refusing to overwrite existing M2 input manifest: {m2_input}")
    if migration_report.exists():raise FileExistsError(f"Refusing to overwrite sample ID migration report: {migration_report}")
    audit=audit_archive(archive_path,inventory)
    by_stem={s["source_stem"]:s for s in audit["verified_samples"]}
    prepared=[]; copies=[]
    with ZipFile(archive_path) as zf:
        names=zf.namelist(); wavs=_member_map(names,"wav",".wav"); annotations=_member_map(names,"annotation",".textgrid"); transcripts=_member_map(names,"transcript",".txt")
        for row in legacy:
            old_id=row["sample_id"]
            stem=old_id.removeprefix(archive_path.stem.upper()+"_")
            sample=by_stem.get(stem)
            if not sample: raise ValueError(f"Legacy row {old_id!r} has no eligible manual annotation in {archive_path.name}")
            target_labels=sample["phones"]
            if json.loads(row["phone_labels"])!=target_labels or [int(x) for x in json.loads(row["phone_ids"])]!=[inventory.phone_to_id[p] for p in target_labels]:
                raise ValueError(f"Legacy manifest targets disagree with source manual annotation: {old_id}")
            sid=sample["sample_id"]
            for kind,old_field,suffix in (("audio","audio_path",".wav"),("annotations","annotation_path",".TextGrid")):
                old_path=root/row[old_field]
                if not old_path.is_file(): raise FileNotFoundError(old_path)
                member=(wavs if kind=="audio" else annotations)[stem]
                original_bytes=zf.read(member)
                if old_path.read_bytes()!=original_bytes: raise ValueError(f"Prepared {kind} differs from source archive for {old_id}")
                new_path=root/kind/(sid+suffix)
                if new_path.exists(): raise FileExistsError(f"Refusing to overwrite migrated file: {new_path}")
                copies.append((old_path,new_path))
            wav_bytes=zf.read(wavs[stem]); annotation_bytes=zf.read(annotations[stem])
            reference=zf.read(transcripts[stem]).decode("utf-8-sig").strip()
            prepared.append({"sample_id":sid,"speaker_id":sample["speaker_id"],"l1":sample["l1"],"audio_path":f"audio/{sid}.wav","annotation_path":f"annotations/{sid}.TextGrid","phone_ids":json.dumps([inventory.phone_to_id[p] for p in target_labels]),"phone_labels":json.dumps(target_labels),"reference_text":reference,"source_audio_sha256":hashlib.sha256(wav_bytes).hexdigest(),"annotation_sha256":hashlib.sha256(annotation_bytes).hexdigest(),"source_archive_path":_path_from_base(archive_path,root),"source_archive_sha256":audit["source_sha256"],"source_audio_member":sample["source_audio_member"],"source_annotation_member":sample["source_annotation_member"],"annotation_source":"L2-ARCTIC-manual-annotation-tier","label_provenance":"l2arctic_manual_annotation","verified_actual_phones":"true"})
    for old_path,new_path in copies:
        new_path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(old_path,new_path)
    shutil.copy2(manifest_path,backup)
    fields=list(prepared[0])
    temp=manifest_path.with_suffix(".migrating.tmp")
    with temp.open("w",newline="",encoding="utf-8") as fh:
        writer=csv.DictWriter(fh,fieldnames=fields);writer.writeheader();writer.writerows(prepared)
    temp.replace(manifest_path)
    with (root/"m2_input_manifest.csv").open("w",newline="",encoding="utf-8") as fh:
        writer=csv.DictWriter(fh,fieldnames=["sample_id","audio_path","reference_text","speaker_id"]);writer.writeheader()
        writer.writerows({k:r[k] for k in ("sample_id","audio_path","reference_text","speaker_id")} for r in prepared)
    migration_report.parent.mkdir(parents=True,exist_ok=True)
    with migration_report.open("w",newline="",encoding="utf-8") as fh:
        writer=csv.DictWriter(fh,fieldnames=["old_sample_id","new_sample_id","old_audio_path","new_audio_path","old_annotation_path","new_annotation_path","migration_policy"]);writer.writeheader()
        for old,row in zip(legacy,prepared,strict=True):writer.writerow({"old_sample_id":old["sample_id"],"new_sample_id":row["sample_id"],"old_audio_path":old["audio_path"],"new_audio_path":row["audio_path"],"old_annotation_path":old["annotation_path"],"new_annotation_path":row["annotation_path"],"migration_policy":"speaker-prefixed ID, source files preserved; source_audio_sha256 hashes original archive WAV, never M2 canonical WAV"})
    return len(prepared)


def upgrade_manifest_annotation_provenance(archive_path: Path, manifest_path: Path, inventory: PhoneInventory, report_path: Path) -> int:
    """Bind packaged target rows to exact members of the source speaker archive."""
    root=manifest_path.parent;backup=root/"actual_phone_manifest.pre_provenance.csv"
    if backup.exists() or report_path.exists():raise FileExistsError("Provenance migration output already exists; refusing to overwrite it")
    with manifest_path.open(encoding="utf-8-sig",newline="") as fh:rows=list(csv.DictReader(fh))
    audit=audit_archive(archive_path,inventory);samples={r["sample_id"]:r for r in audit["verified_samples"]}
    with ZipFile(archive_path) as zf:
        names=zf.namelist();wavs=_member_map(names,"wav",".wav");annotations=_member_map(names,"annotation",".textgrid")
        for row in rows:
            sample=samples.get(row["sample_id"])
            if not sample:raise ValueError(f"Manifest sample is absent from verified manual annotations: {row['sample_id']}")
            if [int(i) for i in json.loads(row["phone_ids"])]!=[inventory.phone_to_id[p] for p in sample["phones"]] or json.loads(row["phone_labels"])!=sample["phones"]:raise ValueError(f"Manifest target differs from original manual annotation: {row['sample_id']}")
            audio_member=wavs[sample["source_stem"]];annotation_member=annotations[sample["source_stem"]]
            audio_bytes=zf.read(audio_member);annotation_bytes=zf.read(annotation_member)
            if hashlib.sha256(audio_bytes).hexdigest()!=row.get("source_audio_sha256") or hashlib.sha256(annotation_bytes).hexdigest()!=row.get("annotation_sha256"):raise ValueError(f"Extracted file hashes disagree with source archive for {row['sample_id']}")
            row.update({"source_archive_path":_path_from_base(archive_path,root),"source_archive_sha256":audit["source_sha256"],"source_audio_member":audio_member,"source_annotation_member":annotation_member,"annotation_source":"L2-ARCTIC-manual-annotation-tier"})
    shutil.copy2(manifest_path,backup);tmp=manifest_path.with_suffix(".provenance-migration.tmp")
    with tmp.open("w",newline="",encoding="utf-8") as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    tmp.replace(manifest_path)
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps({"status":"completed","rows":len(rows),"source_archive":str(archive_path),"archive_sha256":audit["source_sha256"],"new_fields":["source_archive_path","source_archive_sha256","source_audio_member","source_annotation_member","annotation_source"],"note":"Manual training labels now resolve to exact /annotation TextGrid members in the source archive; forced-alignment /textgrid members are rejected."},indent=2),encoding="utf-8")
    return len(rows)

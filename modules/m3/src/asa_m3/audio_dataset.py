"""Audio/actual-phone dataset with explicit annotation provenance checks."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from torch.utils.data import Dataset

from .audio import load_audio
from .annotations import parse_manual_phone_label
from .inventory import PhoneInventory
from .textgrid import parse_textgrid

_ARCHIVE_HASH_CACHE:dict[tuple[str,int,int],str]={}
_MEMBER_HASH_CACHE:dict[tuple[str,int,int,str],str]={}


def sha256_file(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda:fh.read(1<<20),b""): digest.update(chunk)
    return digest.hexdigest()


def parse_actual_phone_ids(annotation_path: Path, inventory: PhoneInventory) -> tuple[list[str],list[int]]:
    tiers=parse_textgrid(annotation_path.read_text(encoding="utf-8-sig"))
    if "phones" not in tiers: raise ValueError(f"Manual annotation has no phones tier: {annotation_path}")
    labels=[]
    for interval in tiers["phones"]:
        if interval.start<0 or interval.end<=interval.start: raise ValueError(f"Invalid manual phone interval in {annotation_path}")
        if not interval.text.strip() or interval.text.lower() in {"sil","sp"}: continue
        label=parse_manual_phone_label(interval.text,set(inventory.phone_to_id))
        if label.phone is not None: labels.append(label.phone)
    return labels,[inventory.phone_to_id[p] for p in labels]


def verify_manifest_row(row: dict[str,str], base: Path, inventory: PhoneInventory) -> None:
    audio=Path(row["audio_path"]); audio=audio if audio.is_absolute() else base/audio
    source_audio=Path(row.get("source_audio_path") or row["audio_path"]); source_audio=source_audio if source_audio.is_absolute() else base/source_audio
    annotation=Path(row["annotation_path"]); annotation=annotation if annotation.is_absolute() else base/annotation
    if not audio.is_file(): raise FileNotFoundError(f"Missing canonical audio for {row.get('sample_id')}: {audio}")
    if not source_audio.is_file(): raise FileNotFoundError(f"Missing source audio for {row.get('sample_id')}: {source_audio}")
    if not annotation.is_file(): raise FileNotFoundError(f"Missing annotation for {row.get('sample_id')}: {annotation}")
    if sha256_file(source_audio)!=row.get("source_audio_sha256"): raise ValueError(f"Source-audio hash mismatch for {row.get('sample_id')}")
    if row.get("audio_sha256") and sha256_file(audio)!=row.get("audio_sha256"): raise ValueError(f"Canonical-audio hash mismatch for {row.get('sample_id')}")
    if not row.get("audio_sha256") and audio.resolve()!=source_audio.resolve(): raise ValueError(f"Canonical audio hash is missing for distinct source/canonical audio in {row.get('sample_id')}")
    if sha256_file(annotation)!=row.get("annotation_sha256"): raise ValueError(f"Annotation hash mismatch for {row.get('sample_id')}")
    if row.get("annotation_source")!="L2-ARCTIC-manual-annotation-tier":raise ValueError(f"Actual-phone source is not the verified manual annotation tier for {row.get('sample_id')}")
    audio_member=row.get("source_audio_member","").replace("\\","/");annotation_member=row.get("source_annotation_member","").replace("\\","/")
    audio_parts=audio_member.split("/");annotation_parts=annotation_member.split("/")
    speaker=row.get("speaker_id","").upper();sample_id=row.get("sample_id","")
    if len(audio_parts)<3 or len(annotation_parts)<3 or audio_parts[0].upper()!=speaker or annotation_parts[0].upper()!=speaker or audio_parts[1].lower()!="wav" or annotation_parts[1].lower()!="annotation" or not annotation_member.lower().endswith(".textgrid"):
        raise ValueError(f"Source member paths do not identify audio plus a manual annotation tier (/annotation TextGrid) for {row.get('sample_id')}")
    audio_stem=Path(audio_parts[-1]).stem;annotation_stem=Path(annotation_parts[-1]).stem
    if audio_stem!=annotation_stem or sample_id!=f"{speaker}_{audio_stem}" or row.get("l1")!="Vietnamese":
        raise ValueError(f"Sample/speaker identity does not match the source WAV and manual TextGrid member for {sample_id}")
    archive=Path(row.get("source_archive_path", ""));archive=archive if archive.is_absolute() else base/archive;archive=archive.resolve()
    if not archive.is_file():raise FileNotFoundError(f"Source annotation archive is missing for {row.get('sample_id')}: {archive}")
    if archive.stem.upper()!=speaker:raise ValueError(f"Speaker ID does not match source archive filename for {sample_id}")
    stat=archive.stat();cache_key=(str(archive),stat.st_size,stat.st_mtime_ns)
    archive_hash=_ARCHIVE_HASH_CACHE.get(cache_key)
    if archive_hash is None:archive_hash=sha256_file(archive);_ARCHIVE_HASH_CACHE[cache_key]=archive_hash
    if archive_hash!=row.get("source_archive_sha256"):raise ValueError(f"Source archive hash mismatch for {row.get('sample_id')}")
    audio_cache=(str(archive),stat.st_size,stat.st_mtime_ns,audio_member);annotation_cache=(str(archive),stat.st_size,stat.st_mtime_ns,annotation_member)
    with ZipFile(archive) as zf:
        if audio_member not in zf.namelist() or annotation_member not in zf.namelist():raise ValueError(f"Source audio or annotation member missing for {row.get('sample_id')}")
        if audio_cache not in _MEMBER_HASH_CACHE:_MEMBER_HASH_CACHE[audio_cache]=hashlib.sha256(zf.read(audio_member)).hexdigest()
        if annotation_cache not in _MEMBER_HASH_CACHE:_MEMBER_HASH_CACHE[annotation_cache]=hashlib.sha256(zf.read(annotation_member)).hexdigest()
    if _MEMBER_HASH_CACHE[audio_cache]!=row.get("source_audio_sha256"):raise ValueError(f"Manifest source audio hash differs from the source archive for {row.get('sample_id')}")
    if _MEMBER_HASH_CACHE[annotation_cache]!=row.get("annotation_sha256"):raise ValueError(f"Manifest annotation hash differs from the manual source archive for {row.get('sample_id')}")
    labels,ids=parse_actual_phone_ids(annotation,inventory)
    if labels!=json.loads(row["phone_labels"]): raise ValueError(f"Manifest phone labels disagree with manual TextGrid for {row.get('sample_id')}")
    if ids!=[int(i) for i in json.loads(row["phone_ids"])]: raise ValueError(f"Manifest phone IDs disagree with manual TextGrid/inventory for {row.get('sample_id')}")
    if row.get("label_provenance")!="l2arctic_manual_annotation" or row.get("verified_actual_phones")!="true": raise ValueError(f"Unverified phone provenance for {row.get('sample_id')}")


class ActualPhoneDataset(Dataset):
    def __init__(self, manifest_path: Path, rows: list[dict[str, str]], inventory: PhoneInventory, sample_rate: int = 16000, verified_manifest_sha256: str | None = None):
        self.manifest_path=manifest_path
        self.base=manifest_path.parent.parent
        self.rows=rows
        self.inventory=inventory
        self.sample_rate=sample_rate
        self.manifest_sha256=sha256_file(manifest_path)
        if verified_manifest_sha256 is not None:
            if verified_manifest_sha256 != self.manifest_sha256:
                raise ValueError("Verified manifest fingerprint changed before dataset construction")
        else:
            for row in rows:
                verify_manifest_row(row,self.base,inventory)

    def __len__(self) -> int: return len(self.rows)

    def __getitem__(self,index: int) -> dict[str, object]:
        row=self.rows[index]
        path=Path(row["audio_path"]); path=path if path.is_absolute() else self.base/path
        audio,sr=load_audio(path,self.sample_rate)
        return {"sample_id":row["sample_id"],"speaker_id":row["speaker_id"],"audio_path":path,"audio":torch.from_numpy(audio),"sample_rate":sr,"phone_ids":[int(i) for i in json.loads(row["phone_ids"])],"row":row}

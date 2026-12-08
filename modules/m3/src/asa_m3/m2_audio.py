"""Resolve and verify the exact canonical WAV recorded by the M2 corpus manifest."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda:fh.read(1<<20),b""):digest.update(chunk)
    return digest.hexdigest()


def verify_m2_audio(corpus_manifest: Path, sample_id: str, supplied_audio: Path, speaker_id: str | None = None) -> tuple[Path,str,str,str | None]:
    if not corpus_manifest.is_file():raise FileNotFoundError(f"M2 corpus manifest not found: {corpus_manifest}")
    raw=corpus_manifest.read_bytes();data=json.loads(raw.decode("utf-8"))
    if data.get("kind")!="asa_m2_corpus_manifest" or data.get("target_sample_rate")!=16000:
        raise ValueError("M2 manifest must describe the canonical 16 kHz prepared corpus")
    samples=[row for row in data.get("samples",[]) if row.get("sample_id")==sample_id]
    if len(samples)!=1:raise ValueError(f"M2 corpus manifest must contain exactly one sample {sample_id!r}; found {len(samples)}")
    item=samples[0];audio=item.get("audio",{});canonical=(corpus_manifest.parent/audio["output_wav"]).resolve()
    supplied=supplied_audio.resolve()
    if os.path.normcase(str(supplied))!=os.path.normcase(str(canonical)):
        raise ValueError(f"M3 audio path is not the exact canonical M2 WAV for {sample_id}: expected {canonical}")
    if not canonical.is_file():raise FileNotFoundError(f"Canonical M2 WAV is missing: {canonical}")
    digest=sha256_file(canonical)
    if digest!=audio.get("output_sha256"):raise ValueError(f"Canonical M2 WAV checksum mismatch for {sample_id}")
    if audio.get("output_sample_rate")!=16000:raise ValueError("M2 canonical WAV is not 16 kHz")
    manifest_speaker = item.get("speaker_id")
    if speaker_id is not None and manifest_speaker is not None and speaker_id != manifest_speaker:
        raise ValueError(f"M3 speaker_id {speaker_id!r} differs from M2 manifest speaker_id {manifest_speaker!r}")
    return canonical,digest,hashlib.sha256(raw).hexdigest(),manifest_speaker or speaker_id

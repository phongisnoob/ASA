"""Prepare corpus WAVs with the exact M2 downmix/resample/write implementation."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import soundfile as sf

from .audio import preprocess_waveform
from .module_paths import M2_ROOT, M4_ROOT

M2_CANONICAL_AUDIO_SPEC = {
    "downmix": "arithmetic mean across channels (M2 stereo_to_mono=mean)",
    "resampling": "asa_m2.audio.resampler.prepare_audio; scipy.signal.resample_poly Kaiser beta=5.0",
    "target_sample_rate_hz": 16000,
    "container": "WAV",
    "subtype": "PCM_16",
    "post_resample_clipping": "clip only values outside [-1,1], as M2",
    "version": "asa_m2_audio_config_default",
}
M2_CANONICAL_AUDIO_FINGERPRINT = hashlib.sha256(
    json.dumps(M2_CANONICAL_AUDIO_SPEC, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_canonical_manifest(source_manifest: Path, output_dir: Path, destination: Path) -> int:
    """Generate non-overwriting PCM16 mono/16 kHz WAVs and a hash-bound CSV."""
    m2_src = M2_ROOT / "src"
    if not m2_src.is_dir():
        raise FileNotFoundError(f"M2 source package is unavailable: {m2_src}")
    sys.path.insert(0, str(m2_src))
    from asa_m2.audio.loader import load_audio
    from asa_m2.config import AudioConfig
    from .audio_dataset import verify_manifest_row
    from .inventory import PhoneInventory

    inventory = PhoneInventory.load(
        M2_ROOT / "src/asa_m2/resources/phone_to_id.json",
        M2_ROOT / "src/asa_m2/resources/id_to_phone.json",
        M2_ROOT / "src/asa_m2/resources/phoneme_inventory.json",
        M4_ROOT / "src/asa_m4/resources/default_phone_inventory.json",
    )

    config = AudioConfig()
    with source_manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Cannot prepare canonical audio from an empty manifest")
    output_dir.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output_rows = []
    seen = set()
    for row in rows:
        verify_manifest_row(row, source_manifest.parent, inventory)
        sample_id = row["sample_id"]
        if sample_id in seen:
            raise ValueError(f"Duplicate sample ID {sample_id}")
        seen.add(sample_id)
        source = Path(row["audio_path"])
        source = source if source.is_absolute() else (source_manifest.parent / source).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Missing source audio for {sample_id}: {source}")
        source_hash = _sha256(source)
        if row.get("source_audio_sha256") and source_hash != row["source_audio_sha256"]:
            raise ValueError(f"Source WAV hash mismatch for {sample_id}")
        target = output_dir / f"{sample_id}.wav"
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite canonical M2 audio: {target}")
        source_audio=load_audio(source)
        prepared=preprocess_waveform(source_audio.samples,source_audio.info.sample_rate,config.target_sample_rate,normalize=False,output_dtype="float64",clip=True)
        sf.write(str(target),prepared,config.target_sample_rate,subtype=config.subtype,format="WAV")
        info = sf.info(target)
        if info.samplerate != 16000 or info.channels != 1:
            raise ValueError(f"M2 canonical audio format check failed for {sample_id}")
        output_rows.append({
            "sample_id": sample_id,
            "speaker_id": row["speaker_id"],
            "l1": row.get("l1", ""),
            "source_audio_path": str(source),
            "source_audio_sha256": source_hash,
            "audio_path": str(target.resolve()),
            "audio_sha256": _sha256(target),
            "canonical_audio_preprocessing_fingerprint": M2_CANONICAL_AUDIO_FINGERPRINT,
            "sample_rate": 16000,
            "channels": 1,
            "duration_seconds": info.frames / info.samplerate,
            "annotation_path": str((source_manifest.parent / row["annotation_path"]).resolve()) if not Path(row["annotation_path"]).is_absolute() else row["annotation_path"],
            "annotation_sha256": row["annotation_sha256"],
            "phone_ids": row["phone_ids"],
            "phone_labels": row["phone_labels"],
            "annotation_events": row.get("annotation_events", "[]"),
            "label_provenance": row["label_provenance"],
            "verified_actual_phones": row["verified_actual_phones"],
            "source_archive_path": str((source_manifest.parent / row["source_archive_path"]).resolve()) if not Path(row["source_archive_path"]).is_absolute() else row["source_archive_path"],
            "source_archive_sha256": row["source_archive_sha256"],
            "source_audio_member": row["source_audio_member"],
            "source_annotation_member": row["source_annotation_member"],
            "annotation_source": row["annotation_source"],
        })
    fields = list(output_rows[0])
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    return len(output_rows)

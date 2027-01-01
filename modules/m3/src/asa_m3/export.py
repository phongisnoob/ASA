"""Validated JSON+NPZ exporter for the existing M4 v1 contract."""

from __future__ import annotations

import hashlib
import io
import json
import os
import uuid
import wave
from pathlib import Path

import numpy as np

from .ctc import greedy_decode
from .inventory import PhoneInventory


def _publish(npz_path: Path, npz_bytes: bytes, json_path: Path, json_bytes: bytes) -> None:
    """Replace the pair so that an interruption never leaves metadata for other scores.

    Both files are written in full first, so a full disk keeps the previous export. Then the old
    metadata goes, the scores are moved into place, and the new metadata comes last. Two exports
    of one sample at the same time are not coordinated; M4 refuses a pair they mix up.
    """
    new_npz, new_json = (npz_path.with_name(f".{uuid.uuid4().hex}.tmp") for _ in range(2))
    try:
        new_npz.write_bytes(npz_bytes)
        new_json.write_bytes(json_bytes)
        json_path.unlink(missing_ok=True)
        os.replace(new_npz, npz_path)
        os.replace(new_json, json_path)
    finally:
        new_npz.unlink(missing_ok=True)
        new_json.unlink(missing_ok=True)


def export_m4(
    sample_id: str,
    speaker_id: str | None,
    audio_path: Path,
    sample_rate: int,
    probabilities: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    inventory: PhoneInventory,
    output_dir: Path,
    model_name: str,
    model_revision: str | None = None,
    audio_provenance: dict[str, str] | None = None,
    model_provenance: dict[str, object] | None = None,
) -> tuple[Path, Path]:
    probs=np.asarray(probabilities,dtype=np.float32);starts=np.asarray(starts,dtype=np.float64);ends=np.asarray(ends,dtype=np.float64)
    if inventory.num_classes!=40 or inventory.blank_id!=0:raise ValueError("M4 export requires 40 classes and CTC blank ID 0")
    if probs.ndim!=2 or probs.shape[0]==0 or probs.shape[1]!=40 or not np.isfinite(probs).all():raise ValueError("Posterior matrix must be non-empty, finite and exactly [T,40]")
    if starts.shape!=(len(probs),) or ends.shape!=starts.shape or not np.isfinite(starts).all() or not np.isfinite(ends).all() or (ends<=starts).any() or (np.diff(starts)<=0).any():raise ValueError("Frame timing must be finite, increasing, positive [T] intervals")
    if (probs<0).any() or not np.allclose(probs.sum(axis=1),1,atol=1e-4):raise ValueError("Posterior rows must be finite normalized probabilities")
    with wave.open(str(audio_path),"rb") as wf:
        duration=wf.getnframes()/wf.getframerate();actual_rate=wf.getframerate();channels=wf.getnchannels()
    if actual_rate!=sample_rate or channels!=1:raise ValueError(f"Export audio must be mono at declared sample rate; got {channels} ch/{actual_rate} Hz")
    if (starts<0).any() or (ends>duration+1e-6).any():raise ValueError("Frame timing lies outside the audio duration")
    ids,first_frames=greedy_decode(probs,inventory.blank_id)
    if any(i==inventory.blank_id or i not in inventory.id_to_phone for i in ids):raise ValueError("Decoded IDs contain blank or out-of-inventory class")
    labels=[inventory.id_to_phone[i] for i in ids]
    if [inventory.phone_to_id[label] for label in labels]!=ids:raise ValueError("Decoded phones disagree with canonical mapping")
    if len(probs)!=len(starts) or len(probs)!=len(ends):raise ValueError("Posterior frame count differs from timing arrays")
    path=probs.argmax(axis=1);decoded_ends=[]
    for frame in first_frames:
        nxt=frame+1
        while nxt<len(path) and path[nxt]==path[frame]:nxt+=1
        decoded_ends.append(ends[min(nxt-1,len(ends)-1)])
    centers=(starts+ends)/2.0
    if not np.isfinite(centers).all() or (np.diff(centers)<=0).any():raise ValueError("Frame centers must be finite and strictly increasing")
    decoded_starts=[starts[f] for f in first_frames]
    confidence=[float(probs[f,ids[k]]) for k,f in enumerate(first_frames)]
    digest=hashlib.sha256()
    with audio_path.open("rb") as fh:
        for chunk in iter(lambda:fh.read(1<<20),b""):digest.update(chunk)
    output_dir.mkdir(parents=True,exist_ok=True);npz_path=output_dir/f"{sample_id}.m3.npz";json_path=output_dir/f"{sample_id}.m3.json"
    buffer=io.BytesIO()
    np.savez_compressed(buffer,scores=probs,frame_start_seconds=starts,frame_end_seconds=ends,frame_centers_seconds=centers,decoded_phone_ids=np.asarray(ids,dtype=np.int64),decoded_phones=np.asarray(labels),decoded_start_seconds=np.asarray(decoded_starts),decoded_end_seconds=np.asarray(decoded_ends),decoded_confidence=np.asarray(confidence))
    npz_bytes=buffer.getvalue()
    metadata={"schema_version":"1.0","kind":"asa_m3_phone_posteriors","sample_id":sample_id,"speaker_id":speaker_id,"phone_inventory_id":inventory.inventory_id,"phone_inventory_version":inventory.version,"ctc_blank_id":inventory.blank_id,"num_classes":40,"num_frames":len(probs),"scores_type":"probabilities","scores_file":npz_path.name,"scores_sha256":hashlib.sha256(npz_bytes).hexdigest(),"scores_key":"scores","audio_duration_seconds":duration,"audio_sample_rate_hz":sample_rate,"audio_sha256":digest.hexdigest(),"audio_hash_semantics":"sha256_of_exact_m2_canonical_wav_supplied_to_m3" if audio_provenance else "sha256_of_supplied_wav; m2_canonical_unverified","audio_provenance":audio_provenance,"model_name":model_name,"model_revision":model_revision,"frame_timing_type":"centers","frame_timing_key":"frame_centers_seconds","decoding_mode":"ctc_greedy","phone_to_id":inventory.phone_to_id,"phone_class_order":"blank at class 0, remaining columns indexed by M2 phone IDs","class_order":["<blank>"]+[inventory.id_to_phone[i] for i in range(1,40)],"decoded_confidence_type":"uncalibrated_frame_posterior"}
    if model_provenance is not None:
        metadata["model_provenance"] = model_provenance
    metadata_bytes=json.dumps(metadata,indent=2).encode("utf-8")
    _publish(npz_path,npz_bytes,json_path,metadata_bytes)
    return json_path,npz_path

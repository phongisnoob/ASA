from __future__ import annotations

import json
import math
import os
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .common import WORK_ROOT, checked_identifier, checked_run_id, run_cli, work_path

app = FastAPI(title="ASA M3 service", docs_url=None, redoc_url=None)
M3_ROOT = Path(__file__).resolve().parents[2] / "modules" / "m3"
ASA_ROOT = M3_ROOT.parent.parent


def _repo_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ASA_ROOT / path
    return path.resolve()


checkpoint_value = os.environ.get("ASA_M3_CTC_CHECKPOINT", "").strip()
CHECKPOINT = _repo_path(checkpoint_value) if checkpoint_value else None
XLSR_DIR = _repo_path(
    os.environ.get("ASA_M3_XLSR_DIR")
    or os.environ.get("ASA_XLSR_MODEL_DIR")
    or str(ASA_ROOT / "local-models/m3/models/xls-r-300m")
)
PINNED_REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"


@lru_cache(maxsize=4)
def _cached_xlsr_validation(path: str, size: int, mtime_ns: int, revision: str) -> dict:
    from asa_m3.model_validation import verify_local_xlsr_snapshot

    return verify_local_xlsr_snapshot(Path(path), revision)


class PredictRequest(BaseModel):
    request_id: str
    sample_id: str
    speaker_id: str | None = None
    canonical_audio_path: str
    m2_corpus_manifest_path: str


class BatchSample(BaseModel):
    sample_id: str
    canonical_audio_path: str


class PredictBatchRequest(BaseModel):
    """Several samples of one M2 corpus (e.g. the sentences of one recording), one model load."""

    request_id: str
    speaker_id: str | None = None
    m2_corpus_manifest_path: str
    samples: list[BatchSample]


def readiness() -> list[str]:
    missing: list[str] = []
    if not shutil.which("asa-m3"):
        missing.append("asa-m3 CLI")
    if CHECKPOINT is None:
        missing.append("select one LOSO best.pt using ASA_M3_CTC_CHECKPOINT")
    elif not CHECKPOINT.is_file():
        missing.append(f"selected CTC checkpoint is missing: {CHECKPOINT}")
    else:
        try:
            from asa_m3.artifacts import verify_checkpoint_metadata

            verify_checkpoint_metadata(CHECKPOINT)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            missing.append(f"selected checkpoint metadata/hash is invalid: {exc}")
    if not XLSR_DIR.is_dir():
        missing.append(f"local XLS-R snapshot directory is missing: {XLSR_DIR}")
    else:
        try:
            weight_path = XLSR_DIR / "pytorch_model.bin"
            _cached_xlsr_validation(
                str(XLSR_DIR.resolve()),
                weight_path.stat().st_size,
                weight_path.stat().st_mtime_ns,
                PINNED_REVISION,
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            missing.append(f"local XLS-R manifest/revision/weight hash is invalid: {exc}")
    return missing


@app.get("/health")
def health() -> dict:
    missing = readiness()
    return {
        "service": "m3",
        "process": "ok",
        "ready": not missing,
        "missing": missing,
        "encoder_revision": PINNED_REVISION,
    }


@app.post("/v1/predict")
def predict(request: PredictRequest) -> dict:
    batch = PredictBatchRequest(
        request_id=request.request_id,
        speaker_id=request.speaker_id,
        m2_corpus_manifest_path=request.m2_corpus_manifest_path,
        samples=[
            BatchSample(
                sample_id=request.sample_id, canonical_audio_path=request.canonical_audio_path
            )
        ],
    )
    return predict_batch(batch)["results"][0]


@app.post("/v1/predict_batch")
def predict_batch(request: PredictBatchRequest) -> dict:
    request_id = checked_run_id(request.request_id)
    if not request.samples:
        raise HTTPException(status_code=422, detail="samples must not be empty")
    for sample in request.samples:
        checked_identifier(sample.sample_id, "sample_id")
    if request.speaker_id:
        checked_identifier(request.speaker_id, "speaker_id")
    missing = readiness()
    if missing:
        raise HTTPException(status_code=503, detail={"stage": "M3 preflight", "missing": missing})
    audio = [work_path(sample.canonical_audio_path) for sample in request.samples]
    corpus_manifest = work_path(request.m2_corpus_manifest_path)
    output_dir = WORK_ROOT / request_id / "m3"
    output_dir.mkdir(parents=True, exist_ok=True)
    command = ["asa-m3", "predict", "--m2-corpus-manifest", str(corpus_manifest)]
    for sample, path in zip(request.samples, audio, strict=True):
        command.extend(["--audio", str(path), "--sample-id", sample.sample_id])
    if request.speaker_id:
        command.extend(["--speaker-id", request.speaker_id])
    command.extend(
        ["--checkpoint", str(CHECKPOINT), "--xlsr-dir", str(XLSR_DIR), "--output", str(output_dir)]
    )
    run_cli(
        command,
        timeout=1800,
        cwd=M3_ROOT,
    )
    return {
        "results": [
            _prediction(request_id, sample.sample_id, output_dir) for sample in request.samples
        ]
    }


def _prediction(request_id: str, sample_id: str, output_dir: Path) -> dict:
    metadata_path = output_dir / f"{sample_id}.m3.json"
    scores_path = output_dir / f"{sample_id}.m3.npz"
    if not metadata_path.is_file() or not scores_path.is_file():
        raise HTTPException(
            status_code=422, detail="M3 predict did not write its JSON+NPZ contract pair"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(scores_path, allow_pickle=False) as arrays:
        scores = np.asarray(arrays[metadata["scores_key"]], dtype=np.float32)
        decoded = arrays["decoded_phones"].astype(str).tolist()
        centers = np.asarray(arrays["frame_centers_seconds"], dtype=np.float64)
    if scores.ndim != 2 or scores.shape != (metadata["num_frames"], 40):
        raise HTTPException(
            status_code=422, detail="M3 posterior array does not match its declared [T,40] shape"
        )
    class_order = metadata["class_order"]
    step = max(1, math.ceil(len(scores) / 600))
    frames = [
        {
            "time_seconds": round(float(centers[i]), 4),
            "phone": class_order[int(np.argmax(scores[i]))],
            "confidence": round(float(np.max(scores[i])), 6),
        }
        for i in range(0, len(scores), step)
    ]
    return {
        "request_id": request_id,
        "sample_id": sample_id,
        "m3_json_path": str(metadata_path),
        "m3_scores_path": str(scores_path),
        "metadata": metadata,
        "decoded_phones": decoded,
        "frame_max_posteriors": frames,
        "note": (
            "Frame posteriors are experimental and uncalibrated; they are not correctness "
            "probabilities."
        ),
    }

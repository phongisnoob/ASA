from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .common import WORK_ROOT, checked_run_id, run_cli, work_path

app = FastAPI(title="ASA M3 service", docs_url=None, redoc_url=None)
M3_ROOT = Path(__file__).resolve().parents[2] / "modules" / "m3"
CHECKPOINT = Path(os.environ.get("ASA_M3_CTC_CHECKPOINT", "/models/ctc/best.pt"))
XLSR_DIR = Path(os.environ.get("ASA_XLSR_MODEL_DIR", str(M3_ROOT / "models/pretrained/xls-r-300m")))
PINNED_REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"


class PredictRequest(BaseModel):
    request_id: str
    sample_id: str
    speaker_id: str | None = None
    canonical_audio_path: str
    m2_corpus_manifest_path: str


def readiness() -> list[str]:
    missing: list[str] = []
    if not shutil.which("asa-m3"):
        missing.append("asa-m3 CLI")
    if not CHECKPOINT.is_file():
        missing.append("selected fine-tuned 40-class CTC checkpoint (ASA_M3_CTC_CHECKPOINT)")
    manifest_path = XLSR_DIR / "model_manifest.json"
    if not manifest_path.is_file():
        missing.append("pinned XLS-R encoder snapshot (model_manifest.json)")
    else:
        try:
            model = json.loads(manifest_path.read_text(encoding="utf-8"))
            if model.get("repo_id") != "facebook/wav2vec2-xls-r-300m" or model.get("resolved_revision") != PINNED_REVISION:
                missing.append("XLS-R manifest does not match the pinned model revision")
            if not (XLSR_DIR / model.get("checkpoint_file", "pytorch_model.bin")).is_file():
                missing.append("XLS-R encoder weight file")
        except (OSError, ValueError, TypeError):
            missing.append("readable XLS-R model manifest")
    return missing


@app.get("/health")
def health() -> dict:
    missing = readiness()
    return {"service": "m3", "process": "ok", "ready": not missing, "missing": missing, "encoder_revision": PINNED_REVISION}


@app.post("/v1/predict")
def predict(request: PredictRequest) -> dict:
    request_id = checked_run_id(request.request_id)
    missing = readiness()
    if missing:
        raise HTTPException(status_code=503, detail={"stage": "M3 preflight", "missing": missing})
    audio = work_path(request.canonical_audio_path)
    corpus_manifest = work_path(request.m2_corpus_manifest_path)
    output_dir = WORK_ROOT / request_id / "m3"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_cli(
        ["asa-m3", "predict", "--audio", str(audio), "--m2-corpus-manifest", str(corpus_manifest),
         "--sample-id", request.sample_id, "--speaker-id", request.speaker_id or "DEMO_ANONYMOUS",
         "--checkpoint", str(CHECKPOINT), "--output", str(output_dir)],
        timeout=1800,
        cwd=M3_ROOT,
    )
    metadata_path = output_dir / f"{request.sample_id}.m3.json"
    scores_path = output_dir / f"{request.sample_id}.m3.npz"
    if not metadata_path.is_file() or not scores_path.is_file():
        raise HTTPException(status_code=422, detail="M3 predict did not write its JSON+NPZ contract pair")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(scores_path, allow_pickle=False) as arrays:
        scores = np.asarray(arrays[metadata["scores_key"]], dtype=np.float32)
        decoded = arrays["decoded_phones"].astype(str).tolist()
        centers = np.asarray(arrays["frame_centers_seconds"], dtype=np.float64)
    if scores.ndim != 2 or scores.shape != (metadata["num_frames"], 40):
        raise HTTPException(status_code=422, detail="M3 posterior array does not match its declared [T,40] shape")
    class_order = metadata["class_order"]
    step = max(1, math.ceil(len(scores) / 600))
    frames = [
        {"time_seconds": round(float(centers[i]), 4), "phone": class_order[int(np.argmax(scores[i]))],
         "confidence": round(float(np.max(scores[i])), 6)}
        for i in range(0, len(scores), step)
    ]
    return {
        "request_id": request_id,
        "sample_id": request.sample_id,
        "m3_json_path": str(metadata_path),
        "m3_scores_path": str(scores_path),
        "metadata": metadata,
        "decoded_phones": decoded,
        "frame_max_posteriors": frames,
        "note": "Frame posteriors are experimental and uncalibrated; they are not correctness probabilities.",
    }

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ..m3_scores import M3ArtifactError, read_m3_pair
from .common import checked_identifier, checked_run_id, use_workspace, work_path

log = logging.getLogger("asa.m3_api")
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
# base snapshot of the v3 eSpeak fine-tuned checkpoints (asa_m3.artifacts.V3_ESPEAK_REVISION)
V3_ESPEAK_REVISION = "2c733782da5604684829819a5eb744c193fe9398"
# A v3 fine-tuned checkpoint runs on its own pinned base snapshot (ASA_M3_MODEL_REVISION).
REVISION_FROM_ENV = os.environ.get("ASA_M3_MODEL_REVISION", "").strip()
ENCODER_REVISION = REVISION_FROM_ENV or PINNED_REVISION


def _revision_mismatch(metadata: dict) -> str | None:
    """Explain how to set ASA_M3_MODEL_REVISION when the checkpoint needs another encoder."""
    wanted = metadata.get("resolved_model_revision")
    if not isinstance(wanted, str) or wanted == ENCODER_REVISION:
        return None
    model = "the eSpeak phoneme model" if wanted == V3_ESPEAK_REVISION else "an encoder"
    if REVISION_FROM_ENV:
        return (
            f"ASA_M3_MODEL_REVISION={REVISION_FROM_ENV} does not match the selected checkpoint, "
            f"which was fine-tuned from {model} revision {wanted}; set "
            f"ASA_M3_MODEL_REVISION={wanted}"
        )
    return (
        f"the selected checkpoint was fine-tuned from {model} revision {wanted}, but "
        f"ASA_M3_MODEL_REVISION is not set (default {PINNED_REVISION}); set "
        f"ASA_M3_MODEL_REVISION={wanted} and point ASA_M3_XLSR_DIR at that snapshot"
    )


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
    if importlib.util.find_spec("asa_m3") is None:
        missing.append("asa_m3 Python package")
    if CHECKPOINT is None:
        missing.append("select one LOSO best.pt using ASA_M3_CTC_CHECKPOINT")
    elif not CHECKPOINT.is_file():
        missing.append(f"selected CTC checkpoint is missing: {CHECKPOINT}")
    else:
        try:
            from asa_m3.artifacts import verify_checkpoint_metadata

            checked = verify_checkpoint_metadata(CHECKPOINT)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            missing.append(f"selected checkpoint metadata/hash is invalid: {exc}")
        else:
            mismatch = _revision_mismatch(checked.get("metadata", {}))
            if mismatch:
                missing.append(mismatch)
    if not XLSR_DIR.is_dir():
        missing.append(f"local XLS-R snapshot directory is missing: {XLSR_DIR}")
    else:
        try:
            weight_path = XLSR_DIR / "pytorch_model.bin"
            _cached_xlsr_validation(
                str(XLSR_DIR.resolve()),
                weight_path.stat().st_size,
                weight_path.stat().st_mtime_ns,
                ENCODER_REVISION,
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            missing.append(f"local XLS-R manifest/revision/weight hash is invalid: {exc}")
    return missing


# The selected checkpoint stays loaded in this process (XLS-R takes ~12 s to load on a CPU);
# requests reuse it. Loading is serialised, so concurrent first requests load it once.
_predictor: Any = None
# Why the last load failed. /health reports it; the next request still retries the load.
_load_error: str | None = None
_predictor_lock = threading.Lock()


def _load_predictor() -> Any:
    """Build the in-process predictor for the configured checkpoint (what ``asa-m3 predict``
    loads on every call)."""
    from asa_m3.inference import M3Predictor
    from asa_m3.inventory import PhoneInventory
    from asa_m3.module_paths import M2_ROOT, M4_ROOT

    inventory = PhoneInventory.load(
        M2_ROOT / "src/asa_m2/resources/phone_to_id.json",
        M2_ROOT / "src/asa_m2/resources/id_to_phone.json",
        M2_ROOT / "src/asa_m2/resources/phoneme_inventory.json",
        M4_ROOT / "src/asa_m4/resources/default_phone_inventory.json",
    )
    return M3Predictor(
        CHECKPOINT,
        inventory,
        "facebook/wav2vec2-xls-r-300m",
        revision=ENCODER_REVISION,
        xlsr_dir=XLSR_DIR,
    )


def get_predictor() -> Any:
    """The loaded predictor; loads it on first use (also when the lifespan did not run)."""
    global _predictor, _load_error
    with _predictor_lock:
        if _predictor is None:
            missing = readiness()
            if missing:
                raise HTTPException(
                    status_code=503, detail={"stage": "M3 preflight", "missing": missing}
                )
            try:
                predictor = _load_predictor()
                if os.environ.get("ASA_M3_WARMUP", "1").strip() != "0":
                    predictor.warm_up()
            except Exception as exc:  # any failure leaves the service without a model
                _load_error = f"M3 model could not be loaded: {type(exc).__name__}: {exc}"
                log.exception("M3 model load failed")
                raise HTTPException(status_code=503, detail=_load_error) from exc
            _predictor = predictor
            _load_error = None
        return _predictor


def _preload() -> None:
    try:
        get_predictor()
    except HTTPException as exc:
        log.warning("M3 model not preloaded: %s", exc.detail)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # Load in the background: /health answers while XLS-R loads; a request waits for it.
    threading.Thread(target=_preload, daemon=True).start()
    yield


app = FastAPI(title="ASA M3 service", docs_url=None, redoc_url=None, lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    missing = readiness()
    predictor, load_error = _predictor, _load_error
    if predictor is None and load_error is not None:
        missing.append(load_error)
    response: dict[str, Any] = {
        "service": "m3",
        "process": "ok",
        "ready": not missing,
        "missing": missing,
        "encoder_revision": ENCODER_REVISION,
        "model_loaded": predictor is not None,
    }
    if predictor is not None:
        response["model"] = predictor.describe()
    return response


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
    with use_workspace(request_id) as run_dir:
        audio = [work_path(sample.canonical_audio_path) for sample in request.samples]
        corpus_manifest = work_path(request.m2_corpus_manifest_path)
        output_dir = run_dir / "m3"
        output_dir.mkdir(exist_ok=True)
        predictor = get_predictor()
        pairs = zip(request.samples, audio, strict=True)
        try:
            # FastAPI runs this sync endpoint in its worker thread pool (anyio.to_thread); the
            # predictor's own lock lets one forward pass run at a time.
            predictor.predict_many(
                [(path, sample.sample_id) for sample, path in pairs],
                request.speaker_id,
                output_dir,
                corpus_manifest,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=f"asa-m3 failed: {exc}") from exc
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
    try:
        pair = read_m3_pair(metadata_path, scores_path)
    except M3ArtifactError as exc:
        log.exception("M3 output of sample %s was refused", sample_id)
        raise HTTPException(status_code=422, detail=f"M3 output was refused: {exc}") from exc
    metadata, scores, centers = pair.metadata, pair.scores, pair.frame_centers
    if metadata["sample_id"] != sample_id:
        raise HTTPException(
            status_code=422,
            detail=f"M3 output names sample {metadata['sample_id']}, not {sample_id}",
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
        "scores_integrity_verified": pair.integrity_verified,
        "decoded_phones": pair.decoded_phones,
        "frame_max_posteriors": frames,
        "note": (
            "Frame posteriors are experimental and uncalibrated; they are not correctness "
            "probabilities."
        ),
    }

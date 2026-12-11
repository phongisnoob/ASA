from __future__ import annotations

import csv
import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import anyio
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .common import WORK_ROOT, checked_run_id, run_cli

app = FastAPI(title="ASA M2 service", docs_url=None, redoc_url=None)
MFA_MODEL = os.environ.get("ASA_MFA_ACOUSTIC_MODEL", "").strip()
MAX_SECONDS = float(os.environ.get("ASA_MAX_AUDIO_SECONDS", "90"))
MAX_BYTES = int(float(os.environ.get("ASA_MAX_UPLOAD_MB", "30")) * 1024 * 1024)
MAX_WORDS = int(os.environ.get("ASA_MAX_TRANSCRIPT_WORDS", "150"))
M2_ROOT = Path(__file__).resolve().parents[2] / "modules" / "m2"
M2_CONFIGS = (
    M2_ROOT / "src" / "asa_m2" / "resources" / "default.yaml",
    Path(__file__).resolve().parent / "m2_service.yaml",
)
TRANSCRIPT_MISMATCH = {
    "code": "transcript_mismatch",
    "message": (
        "The recording could not be aligned to the transcript. Check that the transcript is "
        "exactly what was said in the recording, and that the speech is clear."
    ),
}


@app.get("/health")
def health() -> dict:
    return {
        "service": "m2",
        "process": "ok",
        "ready": bool(shutil.which("asa-m2") and shutil.which("mfa") and MFA_MODEL),
        "missing": [
            name
            for name, present in (
                ("asa-m2 CLI", bool(shutil.which("asa-m2"))),
                ("MFA CLI", bool(shutil.which("mfa"))),
                ("ASA_MFA_ACOUSTIC_MODEL", bool(MFA_MODEL)),
            )
            if not present
        ],
    }


@contextmanager
def claim_workspace(run_dir: Path) -> Iterator[Path]:
    """Create ``run_dir`` for this request only, and remove it if the request does not succeed.

    ``mkdir(exist_ok=False)`` is the ownership test: a request whose directory already exists
    gets 409 before it owns anything, so it can never delete another request's workspace.
    Cleanup runs on any exit that is not a normal return, including task cancellation when a
    client disconnects (``CancelledError`` is not an ``Exception``).
    """
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise HTTPException(status_code=409, detail="request workspace already exists") from None
    succeeded = False
    try:
        yield run_dir
        succeeded = True
    finally:
        if not succeeded:
            shutil.rmtree(run_dir, ignore_errors=True)


@app.post("/v1/align")
async def align(
    request_id: Annotated[str, Form()],
    transcript: Annotated[str, Form()],
    audio: Annotated[UploadFile, File()],
    speaker_id: Annotated[str, Form()] = "DEMO_ANONYMOUS",
) -> dict:
    request_id = checked_run_id(request_id)
    if not transcript.strip() or len(transcript) > 2000:
        raise HTTPException(
            status_code=422, detail="transcript must contain 1–2000 non-whitespace characters"
        )
    if len(transcript.split()) > MAX_WORDS:
        raise HTTPException(status_code=422, detail=f"transcript is limited to {MAX_WORDS} words")
    if not MFA_MODEL:
        raise HTTPException(
            status_code=503,
            detail=(
                "M2 is not ready: set ASA_MFA_ACOUSTIC_MODEL to an installed MFA English acoustic "
                "model"
            ),
        )
    if Path(audio.filename or "upload.wav").suffix.lower() != ".wav":
        raise HTTPException(status_code=415, detail="upload a WAV file")

    with claim_workspace(WORK_ROOT / request_id) as run_dir:
        inbox = run_dir / "input"
        inbox.mkdir()
        audio_path = inbox / "upload.wav"
        size = 0
        with audio_path.open("wb") as stream:
            while chunk := await audio.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"WAV exceeds the {MAX_BYTES // (1024 * 1024)} MiB upload limit",
                    )
                stream.write(chunk)
        await audio.close()

        try:
            info = sf.info(str(audio_path))
        except Exception as exc:
            raise HTTPException(
                status_code=415, detail=f"file is not a readable WAV: {exc}"
            ) from exc
        if info.format != "WAV" or info.channels < 1 or info.samplerate < 8000:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Use a readable WAV with at least one audio channel and a sample rate of 8 "
                    "kHz or higher."
                ),
            )
        if info.duration <= 0 or info.duration > MAX_SECONDS:
            raise HTTPException(
                status_code=422,
                detail=f"WAV duration must be greater than 0 and at most {MAX_SECONDS:g} seconds",
            )

        sample_id = f"demo_{request_id[:12]}"
        manifest = run_dir / "input_manifest.csv"
        with manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=("sample_id", "audio_path", "reference_text", "speaker_id")
            )
            writer.writeheader()
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "audio_path": str(audio_path),
                    "reference_text": transcript.strip(),
                    "speaker_id": speaker_id,
                }
            )

        corpus = run_dir / "m2_corpus"
        aligned = run_dir / "m2_alignment"
        await anyio.to_thread.run_sync(
            lambda: run_cli(
                [
                    "asa-m2",
                    "prepare-corpus",
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(corpus),
                    "--text-field",
                    "reference_text",
                    "--target-sample-rate",
                    "16000",
                ],
                cwd=M2_ROOT,
            )
        )
        validation = await anyio.to_thread.run_sync(
            lambda: run_cli(
                ["asa-m2", "validate-corpus", "--corpus", str(corpus), "--json"], cwd=M2_ROOT
            )
        )
        validation_data = json.loads(validation.stdout)
        if not validation_data.get("ok"):
            raise HTTPException(
                status_code=422,
                detail={"stage": "M2 validate-corpus", "issues": validation_data.get("issues", [])},
            )
        env_model = ["--mode", "legacy", "--acoustic-model", MFA_MODEL]
        try:
            await anyio.to_thread.run_sync(
                lambda: run_cli(
                    [
                        "asa-m2",
                        "align-mfa",
                        *(arg for path in M2_CONFIGS for arg in ("--config", str(path))),
                        "--corpus",
                        str(corpus),
                        "--output",
                        str(aligned),
                        *env_model,
                    ],
                    timeout=3600,
                    cwd=M2_ROOT,
                )
            )
        except HTTPException as exc:
            # MFA raises NoAlignmentsError when the audio cannot be fitted to the transcript.
            if exc.status_code == 422 and "NoAlignmentsError" in str(exc.detail):
                raise HTTPException(status_code=422, detail=TRANSCRIPT_MISMATCH) from exc
            raise

        corpus_manifest = corpus / "corpus_manifest.json"
        manifest_data = json.loads(corpus_manifest.read_text(encoding="utf-8"))
        rows = [
            item for item in manifest_data.get("samples", []) if item.get("sample_id") == sample_id
        ]
        if len(rows) != 1:
            raise HTTPException(
                status_code=422,
                detail="M2 corpus manifest did not contain exactly one uploaded sample",
            )
        canonical_audio = (corpus / rows[0]["audio"]["output_wav"]).resolve()
        m2_json = aligned / "json" / f"{sample_id}.json"
        if not canonical_audio.is_file() or not m2_json.is_file():
            raise HTTPException(
                status_code=422,
                detail="M2 did not produce the expected canonical WAV and alignment JSON",
            )
        record = json.loads(m2_json.read_text(encoding="utf-8"))
        if (
            record.get("sample_id") != sample_id
            or record.get("alignment_metadata", {}).get("status") != "success"
        ):
            raise HTTPException(
                status_code=422,
                detail={
                    **TRANSCRIPT_MISMATCH,
                    "stage": "M2 alignment",
                    "quality_flags": record.get("quality_flags", []),
                },
            )
        return {
            "request_id": request_id,
            "sample_id": sample_id,
            "speaker_id": rows[0]["speaker_id"],
            "canonical_audio_path": str(canonical_audio),
            "m2_corpus_manifest_path": str(corpus_manifest),
            "m2_json_path": str(m2_json),
            "audio_sha256": rows[0]["audio"]["output_sha256"],
            "audio_duration_seconds": rows[0]["audio"]["output_duration_s"],
            "m2_record": record,
            "note": (
                "M2 intervals are canonical targets and approximate timing, not actual-phone "
                "evidence."
            ),
        }


@app.delete("/v1/work/{request_id}")
def cleanup(request_id: str) -> dict:
    request_id = checked_run_id(request_id)
    run_dir = (WORK_ROOT / request_id).resolve()
    try:
        run_dir.relative_to(WORK_ROOT)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="invalid request workspace") from exc
    shutil.rmtree(run_dir, ignore_errors=True)
    return {"cleaned": True, "request_id": request_id}

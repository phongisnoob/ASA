from __future__ import annotations

import csv
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Annotated

import anyio
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .common import WORK_ROOT, checked_run_id, run_cli

log = logging.getLogger("asa.m2_api")
MFA_MODEL = os.environ.get("ASA_MFA_ACOUSTIC_MODEL", "").strip()
MAX_SECONDS = float(os.environ.get("ASA_MAX_AUDIO_SECONDS", "90"))
MAX_BYTES = int(float(os.environ.get("ASA_MAX_UPLOAD_MB", "30")) * 1024 * 1024)
MAX_WORDS = int(os.environ.get("ASA_MAX_TRANSCRIPT_WORDS", "150"))
M2_ROOT = Path(__file__).resolve().parents[2] / "modules" / "m2"
M2_CONFIGS = (
    M2_ROOT / "src" / "asa_m2" / "resources" / "default.yaml",
    Path(__file__).resolve().parent / "m2_service.yaml",
)
# The MFA worker keeps the acoustic model loaded between requests; m2_service.yaml points
# asa-m2 at this port (alignment.mfa.worker_url).
MFA_WORKER = Path(__file__).resolve().parent / "mfa_worker.py"
MFA_WORKER_PORT = 8765
MFA_WORKER_START_SECONDS = 120.0
_worker: subprocess.Popen[bytes] | None = None
_worker_lock = threading.Lock()
TRANSCRIPT_MISMATCH = {
    "code": "transcript_mismatch",
    "message": (
        "The recording could not be aligned to the transcript. Check that the transcript is "
        "exactly what was said in the recording, and that the speech is clear."
    ),
}


def _worker_answers() -> bool:
    try:
        url = f"http://127.0.0.1:{MFA_WORKER_PORT}/health"
        with urllib.request.urlopen(url, timeout=2) as response:  # noqa: S310 - local worker
            return bool(json.loads(response.read()).get("ready"))
    except (OSError, ValueError):
        return False


def ensure_mfa_worker() -> None:
    """Start the MFA worker if it is not running, and wait until it answers."""
    global _worker
    with _worker_lock:
        if _worker is not None and _worker.poll() is None and _worker_answers():
            return
        if _worker is None or _worker.poll() is not None:
            mfa = shutil.which("mfa")
            if not mfa or not MFA_MODEL:
                raise HTTPException(status_code=503, detail="M2 is not ready: MFA is not installed")
            _worker = subprocess.Popen(
                [
                    str(Path(mfa).parent / "python"),
                    str(MFA_WORKER),
                    "--acoustic-model",
                    MFA_MODEL,
                    "--port",
                    str(MFA_WORKER_PORT),
                ]
            )
        deadline = time.monotonic() + MFA_WORKER_START_SECONDS
        while time.monotonic() < deadline:
            if _worker.poll() is not None:
                raise HTTPException(status_code=503, detail="the MFA worker exited while starting")
            if _worker_answers():
                return
            time.sleep(0.5)
        raise HTTPException(status_code=503, detail="the MFA worker did not start in time")


def _warm_up_worker() -> None:
    try:
        ensure_mfa_worker()
    except HTTPException as exc:
        log.warning("MFA worker not started: %s", exc.detail)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    threading.Thread(target=_warm_up_worker, daemon=True).start()
    yield
    if _worker is not None and _worker.poll() is None:
        _worker.terminate()


app = FastAPI(title="ASA M2 service", docs_url=None, redoc_url=None, lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    # Process state only: the worker answers one request at a time, so an HTTP probe would
    # fail while it aligns a long recording.
    worker = "running" if _worker is not None and _worker.poll() is None else "stopped"
    return {
        "service": "m2",
        "process": "ok",
        "ready": bool(shutil.which("asa-m2") and shutil.which("mfa") and MFA_MODEL),
        "mfa_worker": worker,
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
        text = transcript.strip()
        full = (await _align_samples(run_dir, [(sample_id, audio_path, text)], speaker_id))[0]
        segments = sentence_segments(text, full["m2_record"], full["audio_duration_seconds"])
        if segments:
            segments_dir = run_dir / "segments"
            (segments_dir / "input").mkdir(parents=True)
            audio_data, rate = sf.read(full["canonical_audio_path"], dtype="int16")
            jobs = []
            for k, segment in enumerate(segments, start=1):
                path = segments_dir / "input" / f"{sample_id}_s{k:02d}.wav"
                first, last = round(segment["start"] * rate), round(segment["end"] * rate)
                sf.write(str(path), audio_data[first:last], rate, subtype="PCM_16")
                jobs.append((path.stem, path, segment["text"]))
            aligned = await _align_samples(segments_dir, jobs, speaker_id)
            parts = [
                {
                    **part,
                    "sentence_index": k,
                    "text": segment["text"],
                    "offset_seconds": segment["start"],
                }
                for k, (part, segment) in enumerate(zip(aligned, segments, strict=True))
            ]
        else:
            parts = [{**full, "sentence_index": 0, "text": text, "offset_seconds": 0.0}]
        return {
            "request_id": request_id,
            **full,
            "segments": parts,
            "segments_corpus_manifest_path": parts[0]["m2_corpus_manifest_path"],
            "note": (
                "M2 intervals are canonical targets and approximate timing, not actual-phone "
                "evidence. A transcript of several sentences is also aligned sentence by "
                "sentence (segments); segment times are relative to offset_seconds."
            ),
        }


SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*(?=\s|$)")


def sentence_segments(text: str, record: dict, duration: float) -> list[dict]:
    """Split a multi-sentence recording at the middle of the pause between sentences.

    Sentences end at ``.``, ``!`` or ``?``; their words are located through the token spans
    and word intervals of the full alignment. Returns ``[]`` for a single sentence.
    """
    words = {
        w["word_index"]: w
        for w in record.get("word_alignments", [])
        if w.get("label_role") == "word"
    }
    spans, start = [], 0
    for match in SENTENCE_END.finditer(text):
        spans.append((start, match.end()))
        start = match.end()
    spans.append((start, len(text)))
    groups: list[dict] = []
    pending = ""
    for first_char, end_char in spans:
        sentence = (pending + " " + text[first_char:end_char]).strip()
        indices = [
            t["word_index"]
            for t in record.get("tokens", [])
            if t.get("original_span")
            and first_char <= t["original_span"]["start"] < end_char
            and t.get("word_index") in words
        ]
        if not indices:  # no aligned word (e.g. punctuation only): keep the text with a neighbour
            pending = sentence
            continue
        pending = ""
        groups.append(
            {
                "text": sentence,
                "first": words[min(indices)]["start_time"],
                "last": words[max(indices)]["end_time"],
            }
        )
    if pending and groups:
        groups[-1]["text"] = f"{groups[-1]['text']} {pending}"
    if len(groups) < 2:
        return []
    cuts = (
        [0.0]
        + [(a["last"] + b["first"]) / 2 for a, b in zip(groups, groups[1:], strict=False)]
        + [duration]
    )
    return [
        {"text": g["text"], "start": round(cuts[i], 4), "end": round(cuts[i + 1], 4)}
        for i, g in enumerate(groups)
    ]


async def _align_samples(
    work: Path, samples: list[tuple[str, Path, str]], speaker_id: str
) -> list[dict]:
    """Prepare, validate and align ``(sample_id, wav, transcript)`` samples as one M2 corpus."""
    manifest = work / "input_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("sample_id", "audio_path", "reference_text", "speaker_id")
        )
        writer.writeheader()
        for sample_id, audio_path, text in samples:
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "audio_path": str(audio_path),
                    "reference_text": text,
                    "speaker_id": speaker_id,
                }
            )

    corpus = work / "m2_corpus"
    aligned = work / "m2_alignment"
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
    json_paths = [aligned / "json" / f"{sample_id}.json" for sample_id, _, _ in samples]
    await anyio.to_thread.run_sync(ensure_mfa_worker)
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
        # The worker reports an unaligned sample as a failed record: checked below.
        if not (exc.status_code == 422 and all(path.is_file() for path in json_paths)):
            raise

    corpus_manifest = corpus / "corpus_manifest.json"
    manifest_data = json.loads(corpus_manifest.read_text(encoding="utf-8"))
    results = []
    for (sample_id, _, text), m2_json in zip(samples, json_paths, strict=True):
        rows = [
            item for item in manifest_data.get("samples", []) if item.get("sample_id") == sample_id
        ]
        if len(rows) != 1:
            raise HTTPException(
                status_code=422,
                detail="M2 corpus manifest did not contain exactly one entry per sample",
            )
        canonical_audio = (corpus / rows[0]["audio"]["output_wav"]).resolve()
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
            detail = {
                **TRANSCRIPT_MISMATCH,
                "stage": "M2 alignment",
                "quality_flags": record.get("quality_flags", []),
            }
            if len(samples) > 1:
                detail["sentence"] = text
                detail["message"] = (
                    f'The sentence "{text}" could not be aligned to its part of the recording. '
                    + TRANSCRIPT_MISMATCH["message"]
                )
            raise HTTPException(status_code=422, detail=detail)
        results.append(
            {
                "sample_id": sample_id,
                "speaker_id": rows[0]["speaker_id"],
                "canonical_audio_path": str(canonical_audio),
                "m2_corpus_manifest_path": str(corpus_manifest),
                "m2_json_path": str(m2_json),
                "audio_sha256": rows[0]["audio"]["output_sha256"],
                "audio_duration_seconds": rows[0]["audio"]["output_duration_s"],
                "m2_record": record,
            }
        )
    return results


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

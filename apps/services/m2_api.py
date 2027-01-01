from __future__ import annotations

import asyncio
import csv
import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Annotated

import anyio
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from .common import (
    LEASE_NAME,
    RUN_ID_RE,
    WORK_ROOT,
    checked_run_id,
    keep_lease,
    remove_tree,
    run_cli,
)

log = logging.getLogger("asa.m2_api")
MFA_MODEL = os.environ.get("ASA_MFA_ACOUSTIC_MODEL", "").strip()
MAX_SECONDS = float(os.environ.get("ASA_MAX_AUDIO_SECONDS", "90"))
MAX_BYTES = int(float(os.environ.get("ASA_MAX_UPLOAD_MB", "30")) * 1024 * 1024)
MAX_WORDS = int(os.environ.get("ASA_MAX_TRANSCRIPT_WORDS", "150"))
M2_ROOT = Path(__file__).resolve().parents[2] / "modules" / "m2"
M2_DEFAULT_CONFIG = M2_ROOT / "src" / "asa_m2" / "resources" / "default.yaml"
M2_SERVICE_CONFIG = Path(__file__).resolve().parent / "m2_service.yaml"
# The MFA worker keeps the acoustic model loaded between requests; m2_service.yaml points
# asa-m2 at its default port (alignment.mfa.worker_url). ASA_MFA_WORKER_PORT moves both the
# worker and the URL asa-m2 is given.
MFA_WORKER = Path(__file__).resolve().parent / "mfa_worker.py"
MFA_WORKER_DEFAULT_PORT = 8765
MFA_WORKER_PORT = int(os.environ.get("ASA_MFA_WORKER_PORT", "").strip() or MFA_WORKER_DEFAULT_PORT)
MFA_WORKER_START_SECONDS = 120.0
_worker: subprocess.Popen[bytes] | None = None
_worker_lock = threading.Lock()
# A workspace whose lease was not renewed for this long is a leftover. Renewal takes a minute, and a
# client goes from one service to the next at once.
EXPIRED_HOURS = 2.0
SWEEP_SECONDS = 300.0
SWEPT = ".swept-"  # + request id: a workspace being deleted


def retention_hours(value: str) -> float | None:
    """``ASA_WORKSPACE_RETENTION_HOURS``; None (empty) means report leftovers, delete nothing."""
    if not value.strip():
        return None
    try:
        hours = float(value)
    except ValueError:
        hours = math.nan
    if not EXPIRED_HOURS <= hours < math.inf:
        raise ValueError(
            f"ASA_WORKSPACE_RETENTION_HOURS must be empty or a number of at least {EXPIRED_HOURS:g}"
        )
    return hours


RETENTION_HOURS = retention_hours(os.environ.get("ASA_WORKSPACE_RETENTION_HOURS", ""))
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


def restart_mfa_worker() -> None:
    """Stop a worker that stopped answering (or died) and start a fresh one."""
    global _worker
    with _worker_lock:
        if _worker is not None and _worker.poll() is None:
            _worker.terminate()
            try:
                _worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                _worker.kill()
                _worker.wait()
        _worker = None
    ensure_mfa_worker()


def _worker_unreachable(exc: HTTPException) -> bool:
    """asa-m2 could not reach the MFA worker (not running, or it died during the request)."""
    detail = str(exc.detail)
    return exc.status_code == 422 and "MFA worker" in detail and "is not reachable" in detail


def _base_config() -> str:
    """The file asa-m2 loads without ``--config``, which the service's own files would replace."""
    return os.environ.get("ASA_M2_CONFIG") or str(M2_DEFAULT_CONFIG)


def _worker_url_config(work: Path) -> list[str]:
    """An extra asa-m2 ``--config`` when the worker does not listen on m2_service.yaml's port."""
    if MFA_WORKER_PORT == MFA_WORKER_DEFAULT_PORT:
        return []
    path = work / "mfa_worker.yaml"
    path.write_text(
        f"alignment:\n  mfa:\n    worker_url: http://127.0.0.1:{MFA_WORKER_PORT}\n",
        encoding="utf-8",
    )
    return ["--config", str(path)]


def _warm_up_worker() -> None:
    try:
        ensure_mfa_worker()
    except HTTPException as exc:
        log.warning("MFA worker not started: %s", exc.detail)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    threading.Thread(target=_warm_up_worker, daemon=True).start()
    stopping = threading.Event()
    threading.Thread(target=_sweep_until, args=(stopping,), daemon=True).start()
    yield
    stopping.set()
    if _worker is not None and _worker.poll() is None:
        _worker.terminate()


app = FastAPI(title="ASA M2 service", docs_url=None, redoc_url=None, lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    # Process state only: asa-m2 itself checks the worker's /health before every alignment.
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


# Workspaces an alignment of this process is writing -> whether DELETE asked for them meanwhile.
# The lock also covers creating and removing a workspace, so neither sees the other half done.
_in_use: dict[Path, bool] = {}
_workspaces_lock = threading.Lock()


def _remove_workspace(run_dir: Path) -> bool:
    """:func:`remove_tree`, under a name that lets the sweep finish if this process is killed."""
    if RUN_ID_RE.fullmatch(run_dir.name) and not (run_dir.is_symlink() or run_dir.is_junction()):
        try:
            run_dir = run_dir.rename(WORK_ROOT / f"{SWEPT}{run_dir.name}")
        except OSError as exc:  # for example a file that is open on Windows
            log.warning("%s is deleted in place: %s", run_dir.name, type(exc).__name__)
    return remove_tree(run_dir, WORK_ROOT)


def sweep_workspaces(seen: dict[str, int | None]) -> dict[str, int | None]:
    """Delete workspaces nobody renewed for ``RETENTION_HOURS``; without that setting, report them.

    Returns the leftovers found: name -> lease time, None without a lease. ``seen`` is what the
    previous pass returned. Only a lease that both passes find expired and unchanged is deleted:
    after the computer slept, the lease of a running request looks old until it is renewed.
    A workspace without a lease is from before leases, or its use is unknown: reported, never
    deleted.
    """
    oldest = time.time() - (RETENTION_HOURS or EXPIRED_HOURS) * 3600
    found: dict[str, int | None] = {}
    targets: list[Path] = []
    with _workspaces_lock:
        for run_dir in sorted(WORK_ROOT.iterdir()):
            name = run_dir.name
            swept = name.startswith(SWEPT)
            if (
                not RUN_ID_RE.fullmatch(name.removeprefix(SWEPT))
                or run_dir in _in_use
                or run_dir.is_symlink()
                or run_dir.is_junction()
                or not run_dir.is_dir()
            ):
                continue
            try:
                if swept:  # a deletion was interrupted, or could not delete everything
                    if RETENTION_HOURS is None:
                        found[name] = None
                    else:
                        targets.append(run_dir)
                    continue
                lease = run_dir / LEASE_NAME
                if not lease.exists():
                    found[name] = None
                    continue
                renewed = lease.stat().st_mtime_ns
                if renewed / 1e9 > oldest:
                    continue
                found[name] = renewed
                if RETENTION_HOURS is None or seen.get(name) != renewed:
                    continue
                # Out of reach first: M3 and M4 cannot take a lease any more. One taken since
                # the check above shows in the lease time, and the workspace is given back.
                target = run_dir.rename(WORK_ROOT / f"{SWEPT}{name}")
                if (target / LEASE_NAME).stat().st_mtime_ns != renewed:
                    target.rename(run_dir)  # if this fails, the next pass deletes it
                else:
                    targets.append(target)
                del found[name]
            except OSError as exc:
                log.warning("could not sweep workspace %s: %s", name, type(exc).__name__)
    for target in targets:  # without the lock, which requests need on the event loop
        if remove_tree(target, WORK_ROOT):
            log.warning("deleted leftover workspace %s", target.name.removeprefix(SWEPT))
    new = [name for name in found if name not in seen]
    if new and RETENTION_HOURS is None:
        log.warning(
            "leftover workspaces, which can hold recordings: %s. Set ASA_WORKSPACE_RETENTION_HOURS "
            "to delete those with an expired lease",
            ", ".join(new),
        )
    elif no_lease := [name for name in new if found[name] is None]:
        log.warning("workspaces without a lease are kept: %s", ", ".join(no_lease))
    return found


def _sweep_until(stopping: threading.Event) -> None:
    seen: dict[str, int | None] = {}
    while True:
        try:
            seen = sweep_workspaces(seen)
        except OSError as exc:
            log.warning("could not look for leftover workspaces: %s", type(exc).__name__)
        if stopping.wait(SWEEP_SECONDS):
            return


@contextmanager
def claim_workspace(run_dir: Path) -> Iterator[Path]:
    """Create ``run_dir`` for this request only, and remove it if the request does not succeed.

    While the request runs, DELETE only marks the workspace; it is then removed here at the end.
    A removal that fails is logged and never replaces the request's own error.

    ``mkdir(exist_ok=False)`` is the ownership test: a request whose directory already exists
    gets 409 before it owns anything, so it can never delete another request's workspace.
    Cleanup runs on any exit that is not a normal return, including task cancellation when a
    client disconnects (``CancelledError`` is not an ``Exception``).
    """
    with _workspaces_lock:
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            raise HTTPException(
                status_code=409, detail="request workspace already exists"
            ) from None
        _in_use[run_dir] = False
    succeeded = False
    try:
        with keep_lease(run_dir):
            yield run_dir
        succeeded = True
    finally:
        with _workspaces_lock:
            if _in_use.pop(run_dir) or not succeeded:
                _remove_workspace(run_dir)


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
        duration = float(full["audio_duration_seconds"])
        segments = sentence_segments(text, full["m2_record"], duration)
        if segments:
            segments_dir = run_dir / "segments"
            (segments_dir / "input").mkdir(parents=True)
            audio_data, rate = sf.read(full["canonical_audio_path"], dtype="int16")
            jobs, clips = [], []
            for k, segment in enumerate(segments, start=1):
                clip = padded_clip(segment, duration)
                path = segments_dir / "input" / f"{sample_id}_s{k:02d}.wav"
                first, last = (
                    round(clip["clip_start_seconds"] * rate),
                    round(clip["clip_end_seconds"] * rate),
                )
                sf.write(str(path), audio_data[first:last], rate, subtype="PCM_16")
                jobs.append((path.stem, path, segment["text"]))
                clips.append(clip)
            aligned = await _align_samples(segments_dir, jobs, speaker_id)
            parts = [
                {
                    **_kept_in_sentence(part, clip),
                    "sentence_index": k,
                    "text": segment["text"],
                    **clip,
                    "offset_seconds": clip["clip_start_seconds"],
                }
                for k, (part, segment, clip) in enumerate(
                    zip(aligned, segments, clips, strict=True)
                )
            ]
            parts = with_index_offsets(parts)
            # The UI timeline and M4 both use the sentence alignments; the whole-recording
            # alignment only located the sentences.
            full = {**full, "m2_record": timeline_record(full["m2_record"], parts)}
        else:
            parts = with_index_offsets(
                [{**full, "sentence_index": 0, "text": text, "offset_seconds": 0.0}]
            )
        return {
            "request_id": request_id,
            **full,
            "m2_record_source": "sentence_segments" if segments else "full_alignment",
            "segments": parts,
            "segments_corpus_manifest_path": parts[0]["m2_corpus_manifest_path"],
            "note": (
                "M2 intervals are canonical targets and approximate timing, not actual-phone "
                "evidence. A transcript of several sentences is also aligned sentence by "
                "sentence (segments); segment times are relative to offset_seconds, and "
                "m2_record then holds those sentence alignments on the recording's time axis."
            ),
        }


SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*(?=\s|$)")
# "Dr. Smith", "e.g. this": a full stop after these never ends a sentence (nor after a
# one-letter initial, "J. K. Rowling"). Decimals ("3.14") never match SENTENCE_END.
NON_FINAL_ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "prof", "st", "vs", "e.g", "i.e"})
# These can end a sentence ("... in the U.S. Then"), mostly do not ("the U.S. army"): a
# sentence ends after them only when the next word starts with a capital letter.
MAYBE_FINAL_ABBREVIATIONS = frozenset(
    {"sr", "jr", "etc", "u.s", "u.k", "a.m", "p.m", "u.s.a", "ph.d", "b.a", "m.a", "d.c"}
)
# Any other dotted abbreviation of short letter groups ("B.Sc.", "N.Y.C.") is read the same way.
DOTTED_ABBREVIATION = re.compile(r"(?:[a-z]{1,2}\.)+[a-z]{1,3}")
# A long transcript without sentence punctuation is split at pauses of the first alignment.
PAUSE_SPLIT_MIN_SECONDS = 20.0
PAUSE_SPLIT_MIN_WORDS = 30
PAUSE_SPLIT_MAX_WORDS = 25  # per part
PAUSE_SPLIT_SEARCH_WORDS = 8  # how far from the even split point a cut may move
PAUSE_SECONDS = 0.35  # a gap this long between two words is a pause
# Sentence clips extend this far into the neighbouring audio, so a stop or fricative at a
# sentence edge is never cut off; the alignment is kept inside the sentence afterwards.
SEGMENT_PAD_SECONDS = 0.12


def _ends_sentence(text: str, match: re.Match[str]) -> bool:
    if match.group().rstrip("\"')]") != ".":  # "?", "!", "..." always end a sentence
        return True
    before = text[: match.start()].split()
    word = before[-1].lstrip("\"'([").lower() if before else ""
    if word in NON_FINAL_ABBREVIATIONS or (len(word) == 1 and word.isalpha()):
        return False
    if word in MAYBE_FINAL_ABBREVIATIONS or DOTTED_ABBREVIATION.fullmatch(word):
        following = text[match.end() :].lstrip()
        return not following or following[0].isupper()
    return True


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for match in SENTENCE_END.finditer(text):
        if _ends_sentence(text, match):
            spans.append((start, match.end()))
            start = match.end()
    spans.append((start, len(text)))
    return spans


def _pause_spans(text: str, record: dict, words: dict[int, dict]) -> list[tuple[int, int]]:
    """Split an unpunctuated transcript into parts of at most ~25 words at pauses.

    Each cut starts at the even split point and moves to the nearest pause of at least
    ``PAUSE_SECONDS`` within ``PAUSE_SPLIT_SEARCH_WORDS`` words, else to the longest gap there.
    """
    first_char: dict[int, int] = {}
    for token in record.get("tokens", []):
        index, span = token.get("word_index"), token.get("original_span")
        if index in words and span:
            first_char[index] = min(first_char.get(index, span["start"]), span["start"])
    ordered = sorted(
        (words[i] for i in first_char), key=lambda w: (w["start_time"], w["word_index"])
    )
    n = len(ordered)
    parts = math.ceil(n / PAUSE_SPLIT_MAX_WORDS)

    def gap(k: int) -> float:
        return float(ordered[k]["start_time"]) - float(ordered[k - 1]["end_time"])

    cuts, previous = [], 0
    for j in range(1, parts):
        target = round(j * n / parts)
        window = range(
            max(previous + 1, target - PAUSE_SPLIT_SEARCH_WORDS),
            min(n - 1, target + PAUSE_SPLIT_SEARCH_WORDS) + 1,
        )
        if not window:
            continue
        pauses = [k for k in window if gap(k) >= PAUSE_SECONDS]
        cut = min(pauses, key=lambda k: abs(k - target)) if pauses else max(window, key=gap)
        cuts.append(first_char[ordered[cut]["word_index"]])
        previous = cut
    bounds = [0, *cuts, len(text)]
    return list(zip(bounds, bounds[1:], strict=False))


def sentence_segments(text: str, record: dict, duration: float) -> list[dict]:
    """Split a multi-sentence recording at the middle of the pause between sentences.

    Sentences end at ``.``, ``!`` or ``?`` (not after common abbreviations or initials);
    their words are located through the token spans and word intervals of the full alignment.
    A long recording with no sentence punctuation (over 20 s or 30 words) is split at its
    pauses instead. Returns ``[]`` for a single sentence.
    """
    words = {
        w["word_index"]: w
        for w in record.get("word_alignments", [])
        if w.get("label_role") == "word"
    }
    spans = _sentence_spans(text)
    if len(spans) < 2 and (
        duration > PAUSE_SPLIT_MIN_SECONDS or len(words) > PAUSE_SPLIT_MIN_WORDS
    ):
        spans = _pause_spans(text, record, words)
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


def padded_clip(segment: dict, duration: float) -> dict:
    """Clip bounds of a sentence: ``SEGMENT_PAD_SECONDS`` either side, within the recording."""
    start = max(0.0, float(segment["start"]) - SEGMENT_PAD_SECONDS)
    end = min(duration, float(segment["end"]) + SEGMENT_PAD_SECONDS)
    return {
        "sentence_start_seconds": segment["start"],
        "sentence_end_seconds": segment["end"],
        "clip_start_seconds": round(start, 4),
        "clip_end_seconds": round(end, 4),
        "pad_left_seconds": round(float(segment["start"]) - start, 4),
    }


def _clamped(record: dict, low: float, high: float) -> dict:
    """``record`` with every word and phone interval kept within ``[low, high]``.

    An interval wholly outside keeps its times: targets are never dropped.
    """
    changed = False
    result = dict(record)
    for key in ("word_alignments", "phone_alignments"):
        rows = []
        for row in record.get(key, []):
            start, end = row.get("start_time"), row.get("end_time")
            if (
                row.get("label_role") in ("word", "phone")
                and isinstance(start, (int, float))
                and isinstance(end, (int, float))
            ):
                low_end, high_start = max(start, low), min(end, high)
                if high_start > low_end and (low_end, high_start) != (start, end):
                    row = {**row, "start_time": round(low_end, 6), "end_time": round(high_start, 6)}
                    changed = True
            rows.append(row)
        result[key] = rows
    return result if changed else record


def _kept_in_sentence(part: dict, clip: dict) -> dict:
    """Clamp a sentence clip's alignment to the sentence itself (the clip minus its padding);
    the stored M2 JSON is rewritten when that moves an interval, so M4 reads the same times."""
    low = clip["pad_left_seconds"]
    high = round(float(clip["sentence_end_seconds"]) - float(clip["clip_start_seconds"]), 6)
    record = _clamped(part["m2_record"], low, high)
    if record is part["m2_record"]:
        return part
    Path(part["m2_json_path"]).write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {**part, "m2_record": record}


def _on_timeline(row: dict, seconds: float, shifts: dict[str, int]) -> dict:
    # Same arithmetic as the demo's merge_sentences, so both give identical times.
    row = dict(row)
    for key in ("start_time", "end_time"):
        if isinstance(row.get(key), (int, float)):
            row[key] = round(row[key] + seconds, 6)
    for key, shift in shifts.items():
        if isinstance(row.get(key), int):
            row[key] += shift
    return row


def with_index_offsets(parts: list[dict]) -> list[dict]:
    """``parts`` with the number each sentence's indices move by on the whole recording.

    This is the only place that counts. The demo moves M4's indices by the same numbers: it cannot
    count them from M4's results, which leave out OOV markers and include targets without an
    interval. ``phone_index`` counts all phone entries but silence, ``canonical_phone_index`` the
    targets in ``canonical_phones``, ``word_index`` the transcript's tokens.
    """
    offsets = {"phone_index": 0, "canonical_phone_index": 0, "word_index": 0}
    result = []
    for part in parts:
        result.append({**part, "index_offsets": dict(offsets)})
        record = part["m2_record"]
        offsets["phone_index"] += sum(
            isinstance(row.get("phone_index"), int) for row in record.get("phone_alignments", [])
        )
        offsets["canonical_phone_index"] += len(record.get("canonical_phones", []))
        word_indices = [
            row["word_index"]
            for row in (*record.get("tokens", []), *record.get("word_alignments", []))
            if isinstance(row.get("word_index"), int)
        ]
        offsets["word_index"] += max(word_indices, default=-1) + 1
    return result


def timeline_record(full_record: dict, parts: list[dict]) -> dict:
    """The recording's M2 record with each sentence's own alignment on the recording's time axis.

    Words, phones, canonical phones, each token's selected variant and the flags that name a word
    or a phone come from the sentence alignments, which M3 and M4 score, shifted by each clip's time
    offset and by the ``index_offsets`` of :func:`with_index_offsets`. Text, token spans and the
    flags on the whole sample stay those of the whole transcript.
    """
    words: list[dict] = []
    phones: list[dict] = []
    canonical: list[dict] = []
    tokens = {token["word_index"]: dict(token) for token in full_record.get("tokens", [])}

    def names_a_row(flag: dict) -> bool:
        return flag.get("phone_index") is not None or flag.get("word_index") is not None

    flags = [flag for flag in full_record.get("quality_flags", []) if not names_a_row(flag)]
    for part in parts:
        record, offset, shifts = (
            part["m2_record"], float(part["offset_seconds"]), part["index_offsets"],
        )  # fmt: skip
        words += [
            _on_timeline(row, offset, {**shifts, "interval_index": len(words)})
            for row in record.get("word_alignments", [])
        ]
        phones += [
            _on_timeline(row, offset, {**shifts, "interval_index": len(phones)})
            for row in record.get("phone_alignments", [])
        ]
        canonical += [
            _on_timeline(row, 0.0, {**shifts, "index": shifts["canonical_phone_index"]})
            for row in record.get("canonical_phones", [])
        ]
        for token in record.get("tokens", []):
            whole = tokens.get(token["word_index"] + shifts["word_index"], {})
            for key in ("selected_variant_id", "selection_method", "flags"):
                if key in token:
                    whole[key] = token[key]
        # M2 wrote the flags before _kept_in_sentence moved some of the words and phones.
        times = {
            (index, row[index]): {key: row[key] for key in ("start_time", "end_time")}
            for index, rows in (
                ("phone_index", "phone_alignments"),
                ("word_index", "word_alignments"),
            )
            for row in record.get(rows, [])
            if row.get(index) is not None
        }
        for flag in record.get("quality_flags", []):
            if names_a_row(flag):
                index = "phone_index" if flag.get("phone_index") is not None else "word_index"
                timed = flag.get("start_time") is not None
                row_times = times.get((index, flag[index]), {}) if timed else {}
                flags.append(_on_timeline({**flag, **row_times}, offset, shifts))
    metadata = dict(full_record.get("alignment_metadata", {}))
    metadata["notes"] = [
        *metadata.get("notes", []),
        "word_alignments and phone_alignments are the sentence-by-sentence alignments, "
        "placed on the recording's time axis",
    ]
    return {
        **full_record,
        "tokens": list(tokens.values()),
        "word_alignments": words,
        "phone_alignments": phones,
        "canonical_phones": canonical,
        "quality_flags": flags,
        "alignment_metadata": metadata,
    }


async def _in_thread[T](function: Callable[[], T]) -> T:
    """Run ``function`` in a thread. A cancelled request still waits for it to end.

    The thread cannot be stopped, and asa-m2 writes in the workspace until it does: giving the
    workspace up earlier would let it delete, and then see recreated, the same files.
    """
    running = asyncio.ensure_future(anyio.to_thread.run_sync(function))
    try:
        return await asyncio.shield(running)
    except asyncio.CancelledError:
        while not running.done():
            try:
                await asyncio.wait([running])
            except asyncio.CancelledError:
                continue
        if not running.cancelled():
            running.exception()  # seen; the cancellation is what the request reports
        raise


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
    await _in_thread(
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
    validation = await _in_thread(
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
    align_command = [
        "asa-m2",
        "align-mfa",
        "--config",
        _base_config(),
        "--config",
        str(M2_SERVICE_CONFIG),
        *_worker_url_config(work),
        "--corpus",
        str(corpus),
        "--output",
        str(aligned),
        *env_model,
    ]
    await _in_thread(ensure_mfa_worker)
    for attempt in (1, 2):
        try:
            await _in_thread(
                lambda: run_cli(align_command, timeout=3600, cwd=M2_ROOT)
            )
        except HTTPException as exc:
            # A worker that died (or never answered) is restarted, and the request retried once.
            if attempt == 1 and _worker_unreachable(exc):
                log.warning("MFA worker unreachable; restarting it and retrying: %s", exc.detail)
                if not remove_tree(aligned, WORK_ROOT):
                    raise  # asa-m2 would only complain about the directory that is still there
                await _in_thread(restart_mfa_worker)
                continue
            # MFA raises NoAlignmentsError when the audio cannot be fitted to the transcript.
            if exc.status_code == 422 and "NoAlignmentsError" in str(exc.detail):
                raise HTTPException(status_code=422, detail=TRANSCRIPT_MISMATCH) from exc
            # The worker reports an unaligned sample as a failed record: checked below.
            if not (exc.status_code == 422 and all(path.is_file() for path in json_paths)):
                raise
        break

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
def cleanup(request_id: str) -> JSONResponse:
    """Delete a request's files. ``cleaned`` is true only when none are left.

    M2 cannot see whether M3 or M4 still use them: the client calls this after its last request.
    """
    run_dir = WORK_ROOT / checked_run_id(request_id)  # hex only, so it stays below WORK_ROOT
    swept = WORK_ROOT / f"{SWEPT}{request_id}"
    with _workspaces_lock:
        if run_dir in _in_use:
            _in_use[run_dir] = True
            code, status = 202, "scheduled"
        elif not (left := [path for path in (run_dir, swept) if os.path.lexists(path)]):
            code, status = 200, "absent"
        else:
            removed = all([_remove_workspace(path) for path in left])
            code, status = (200, "removed") if removed else (500, "failed")
    return JSONResponse(
        {"request_id": request_id, "cleaned": code == 200, "status": status}, status_code=code
    )

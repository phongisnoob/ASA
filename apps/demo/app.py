from __future__ import annotations

import html
import json
import logging
import math
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import gradio as gr
import httpx
import numpy as np
import soundfile as sf

if __package__:
    from ..m3_scores import read_m3_pair
    from .ui_formatters import render_overview, render_phone_table
else:  # Running apps/demo/app.py directly in the local Compose demo.
    import sys

    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
    from m3_scores import read_m3_pair  # type: ignore[no-redef]
    from ui_formatters import render_overview, render_phone_table  # type: ignore[no-redef]

log = logging.getLogger("asa.demo")
MAX_UPLOAD_MB = int(os.environ.get("ASA_MAX_UPLOAD_MB", "30"))
MAX_AUDIO_SECONDS = float(os.environ.get("ASA_MAX_AUDIO_SECONDS", "90"))
MAX_TRANSCRIPT_WORDS = int(os.environ.get("ASA_MAX_TRANSCRIPT_WORDS", "150"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
EXAMPLE_BUNDLE = os.environ.get("ASA_DEMO_EXAMPLE_BUNDLE", "").strip()
M2_API = os.environ.get("ASA_M2_API_URL", "http://127.0.0.1:8001")
M3_API = os.environ.get("ASA_M3_API_URL", "http://127.0.0.1:8002")
M4_API = os.environ.get("ASA_M4_API_URL", "http://127.0.0.1:8003")
EXPORT_DIR = Path(tempfile.gettempdir()) / "asa-platform-demo-exports"
EXPORT_TTL_SECONDS = 600


def validate_wav_file(path: str | Path | None) -> tuple[bool, str]:
    if not path:
        return False, "Choose a WAV recording."
    audio_path = Path(path)
    if not audio_path.is_file():
        return False, "The uploaded temporary file is no longer available. Upload it again."
    if audio_path.suffix.lower() != ".wav":
        return False, "Upload a WAV file."
    if audio_path.stat().st_size > MAX_UPLOAD_BYTES:
        return False, f"The file is larger than the {MAX_UPLOAD_MB} MiB limit."
    try:
        info = sf.info(str(audio_path))
    except Exception as exc:
        return False, f"The WAV file could not be read: {exc}"
    if info.format != "WAV" or info.channels < 1 or info.samplerate < 8000:
        return (
            False,
            "Use a readable PCM WAV with at least one audio channel and a sample rate of 8 kHz or "
            "higher.",
        )
    if info.duration <= 0 or info.duration > MAX_AUDIO_SECONDS:
        return False, f"Recording duration must be at most {MAX_AUDIO_SECONDS:g} seconds."
    return True, f"WAV ready · {info.duration:.1f} seconds · {info.samplerate:,} Hz"


def validate_transcript(text: str | None) -> tuple[bool, str]:
    if not text or not text.strip():
        return False, "Enter the transcript to align."
    if len(text) > 2000:
        return False, "Transcript is limited to 2,000 characters."
    if len(text.split()) > MAX_TRANSCRIPT_WORDS:
        return False, f"Transcript is limited to {MAX_TRANSCRIPT_WORDS} words."
    return True, "Transcript ready."


def _cleanup_exports() -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - EXPORT_TTL_SECONDS
    for path in EXPORT_DIR.glob("asa-demo-*.json"):
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            continue


def _export(payload: dict[str, Any]) -> str:
    _cleanup_exports()
    path = EXPORT_DIR / f"asa-demo-{uuid.uuid4().hex}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


class _MissingRoute(RuntimeError):
    """The service has no such endpoint (e.g. an M4 service from before /v1/analyze_batch)."""


def _api_json(client: httpx.Client, url: str, **kwargs: Any) -> dict[str, Any]:
    try:
        response = client.post(url, **kwargs)
        if response.is_error:
            try:
                detail = response.json().get("detail", response.text)
            except Exception:
                detail = response.text
            if isinstance(detail, dict) and detail.get("message"):
                raise RuntimeError(str(detail["message"]))  # written for the user
            if response.status_code == 404 and detail == "Not Found":
                raise _MissingRoute(f"{url.rsplit('/', 1)[-1]} returned HTTP 404: {detail}")
            raise RuntimeError(
                f"{url.rsplit('/', 1)[-1]} returned HTTP {response.status_code}: {detail}"
            )
        value = response.json()
    except httpx.HTTPError as exc:
        raise RuntimeError(f"ASA service is unavailable at {url}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"ASA service returned an invalid response from {url}")
    return value


def _frame_points(m3_data: dict[str, Any]) -> list[dict[str, Any]]:
    return m3_data.get("frame_max_posteriors", [])


def _render_confidence(frames: list[dict[str, Any]]) -> str:
    if not frames:
        return '<p class="empty-note">No frame posterior values are available.</p>'
    width, height = 760, 220
    pad_left, pad_right, pad_top, pad_bottom = 48, 18, 18, 38
    values = [min(1.0, max(0.0, float(row["confidence"]))) for row in frames]
    points = []
    denom = max(1, len(values) - 1)
    for index, value in enumerate(values):
        x = pad_left + index / denom * (width - pad_left - pad_right)
        y = pad_top + (1.0 - value) * (height - pad_top - pad_bottom)
        points.append(f"{x:.1f},{y:.1f}")
    polyline = " ".join(points)
    start = html.escape(str(frames[0].get("time_seconds", 0)))
    end = html.escape(str(frames[-1].get("time_seconds", 0)))
    return (
        '<div class="chart-wrap"><svg viewBox="0 0 760 220" role="img" aria-label="'
        'Uncalibrated maximum CTC frame posterior over time" xmlns="http://www.w3.org/2000/svg">'
        '<line x1="48" y1="18" x2="48" y2="182" stroke="#94a3b8"/>'
        '<line x1="48" y1="182" x2="742" y2="182" stroke="#94a3b8"/>'
        '<line x1="48" y1="100" x2="742" y2="100" stroke="#dbe4ee" stroke-dasharray="4 5"/>'
        '<text x="10" y="24" class="axis-label">1.0</text><text x="18" y="187" class="axis-label">'
        "0</text>"
        '<polyline fill="none" stroke="#2563eb" stroke-width="2.4" stroke-linejoin="round" '
        f'points="{polyline}"/>'
        f'<text x="48" y="208" class="axis-label">{start}s</text>'
        f'<text x="700" y="208" class="axis-label">{end}s</text>'
        '</svg><p class="chart-caption">Maximum frame posterior · uncalibrated · not a '
        "correctness probability</p></div>"
    )


def _render_alignment(m2_record: dict[str, Any]) -> str:
    intervals = [
        row
        for row in m2_record.get("phone_alignments", [])
        if row.get("label_role") == "phone"
        and isinstance(row.get("start_time"), (int, float))
        and isinstance(row.get("end_time"), (int, float))
    ]
    if not intervals:
        return '<p class="empty-note">M2 did not return phone timing intervals.</p>'
    duration = max(float(row["end_time"]) for row in intervals)
    if duration <= 0:
        return '<p class="empty-note">M2 returned no displayable timing range.</p>'
    width, lane_y, lane_h = max(900, len(intervals) * 28), 22, 42
    rects = []
    for row in intervals:
        start = max(0.0, float(row["start_time"]))
        end = min(duration, float(row["end_time"]))
        if end <= start:
            continue
        x, w = 12 + start / duration * (width - 24), max(2, (end - start) / duration * (width - 24))
        label = html.escape(
            str(row.get("canonical_target_phone") or row.get("aligned_label") or "phone")
        )
        rects.append(
            f'<rect x="{x:.1f}" y="{lane_y}" width="{w:.1f}" height="{lane_h}" rx="4" '
            'fill="#dbeafe" stroke="#2563eb"/>'
            f'<text x="{x + 4:.1f}" y="{lane_y + 26}" class="phone-label">{label}</text>'
        )
    return (
        f'<div class="chart-wrap"><svg viewBox="0 0 {width} 86" width="{width}" height="86" '
        f'style="width:{width}px;max-width:none" role="img" aria-label="'
        'M2 canonical phone targets placed on their approximate forced-alignment time intervals" '
        'xmlns="http://www.w3.org/2000/svg">'
        + "".join(rects)
        + (
            f'<text x="12" y="80" class="axis-label">0s</text><text x="{width - 58}" y="80" '
            f'class="axis-label">{duration:.2f}s</text>'
        )
        + (
            '</svg><p class="chart-caption">M2 canonical targets with approximate alignment times '
            "· not actual-phone evidence</p></div>"
        )
    )


def _phone_rows(result: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for phone in result.get("phone_results", []):
        rows.append(
            [
                phone.get("word", ""),
                phone.get("target_phone", ""),
                phone.get("predicted_phone_hypothesis", ""),
                phone.get("decision", ""),
                round(float(phone["start_time"]), 3)
                if phone.get("start_time") is not None
                else None,
                round(float(phone["end_time"]), 3) if phone.get("end_time") is not None else None,
                phone.get("reason_codes", []),
            ]
        )
    return rows


def _insertion_rows(result: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for candidate in result.get("insertion_candidates", []):
        rows.append(
            [
                candidate.get("word") or "—",
                candidate.get("decoded_phone") or "—",
                round(float(candidate["start_time"]), 3)
                if candidate.get("start_time") is not None
                else None,
                round(float(candidate["end_time"]), 3)
                if candidate.get("end_time") is not None
                else None,
                ", ".join(candidate.get("reason_codes", [])) or "insertion_not_calibrated",
            ]
        )
    return rows


def _view_payload(
    *,
    audio_path: str | None,
    m2_record: dict[str, Any],
    m3_data: dict[str, Any],
    m4_result: dict[str, Any],
    provenance: dict[str, Any],
) -> tuple[str, str, list[list[Any]], str, dict[str, Any], str, list[list[Any]], dict[str, Any]]:
    decoded = m3_data.get("decoded_phones", [])
    decoded_text = (
        " · ".join(str(phone) for phone in decoded) if decoded else "No decoded sequence available."
    )
    package = {
        "schema_version": "1.0",
        "kind": "asa_demo_analysis_bundle",
        "synthetic": bool(provenance.get("synthetic", False)),
        "provenance": provenance,
        "m2_alignment": m2_record,
        "m3_metadata": m3_data.get("metadata", {}),
        "m3_decoded_phones": decoded,
        "m3_frame_max_posteriors": _frame_points(m3_data),
        "m4_analysis": m4_result,
        "notice": (
            "M2 alignment is canonical-target timing; M3 posteriors are experimental and "
            "uncalibrated; M4 does not provide a validated aggregate score."
        ),
    }
    return (
        _render_alignment(m2_record),
        _render_confidence(_frame_points(m3_data)),
        _phone_rows(m4_result),
        decoded_text,
        m4_result,
        _export(package),
        _insertion_rows(m4_result),
        {
            "provenance": provenance,
            "m3_metadata": m3_data.get("metadata", {}),
            "m4_calibration": m4_result.get("calibration", {}),
            "m4_provenance": m4_result.get("provenance", {}),
        },
    )


def _error_outputs(
    message: str,
) -> tuple[str, str, list[list[Any]], str, dict[str, str], None, list[list[Any]], dict[str, Any]]:
    details = {"status": "unavailable", "message": message}
    return (
        '<p class="empty-note">Run not completed.</p>',
        '<p class="empty-note">No M3 output.</p>',
        [],
        "",
        details,
        None,
        [],
        details,
    )


def validate_live_inputs(audio: str | None, transcript: str | None) -> list[Any]:
    audio_ok, audio_message = validate_wav_file(audio)
    text_ok, text_message = validate_transcript(transcript)
    return [gr.validate(audio_ok, audio_message), gr.validate(text_ok, text_message)]


def _delete_recording(request_id: str) -> str:
    """Ask M2 to delete this request's files; say what is known about them afterwards."""
    try:
        with httpx.Client(timeout=10) as client:
            reply = client.delete(f"{M2_API}/v1/work/{request_id}")
        status = reply.json().get("status")
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, AttributeError) as exc:
        status = type(exc).__name__
    if status in ("removed", "absent"):
        return "removed from the analysis services"
    if status == "scheduled":
        return "scheduled: the server deletes it when the alignment still running ends"
    log.warning("deletion of workspace %s not confirmed: %s", request_id, status)
    return f"not confirmed: the recording may still be on the server (request {request_id})"


def run_live(audio: str | None, transcript: str | None) -> tuple[Any, ...]:
    ok, audio_message = validate_wav_file(audio)
    if not ok:
        return _error_outputs(audio_message)
    ok, text_message = validate_transcript(transcript)
    if not ok:
        return _error_outputs(text_message)
    assert audio is not None and transcript is not None  # both validators reject None

    request_id = uuid.uuid4().hex
    try:
        outputs = _analyze_live(audio, transcript, request_id)
    finally:
        deletion = _delete_recording(request_id)
    outputs[-1]["recording_deletion"] = deletion
    return outputs


def _analyze_live(audio: str, transcript: str, request_id: str) -> tuple[Any, ...]:
    m2_data: dict[str, Any] | None = None
    try:
        timeout = httpx.Timeout(3600, connect=5)
        with httpx.Client(timeout=timeout) as client:
            with Path(audio).open("rb") as audio_file:
                m2_data = _api_json(
                    client,
                    f"{M2_API}/v1/align",
                    data={
                        "request_id": request_id,
                        "transcript": transcript.strip(),
                        "speaker_id": "DEMO_ANONYMOUS",
                    },
                    files={"audio": ("upload.wav", audio_file, "audio/wav")},
                )
            # A transcript of several sentences is analysed sentence by sentence (M2 cut the
            # recording at the pauses between them); M3 scores all sentences with one model load.
            segments = m2_data.get("segments") or [{**m2_data, "offset_seconds": 0.0}]
            m3_results = _api_json(
                client,
                f"{M3_API}/v1/predict_batch",
                json={
                    "request_id": request_id,
                    "speaker_id": m2_data["speaker_id"],
                    "m2_corpus_manifest_path": segments[0]["m2_corpus_manifest_path"],
                    "samples": [
                        {
                            "sample_id": segment["sample_id"],
                            "canonical_audio_path": segment["canonical_audio_path"],
                        }
                        for segment in segments
                    ],
                },
            )["results"]
            m4_results = _analyze_all(
                client,
                request_id,
                [
                    {
                        "sample_id": segment["sample_id"],
                        "m2_json_path": segment["m2_json_path"],
                        "m3_json_path": m3["m3_json_path"],
                        "m3_scores_path": m3["m3_scores_path"],
                    }
                    for segment, m3 in zip(segments, m3_results, strict=True)
                ],
            )
        if len(segments) == 1:
            m3_data, m4_result = m3_results[0], m4_results[0]
        else:
            m3_data, m4_result = merge_sentences(m2_data, segments, m3_results, m4_results)
        provenance = {
            "sample_id": m2_data["sample_id"],
            "speaker_id": m2_data["speaker_id"],
            "audio_sha256": m2_data["audio_sha256"],
            "m3_model_name": m3_data["metadata"].get("model_name"),
            "m3_model_revision": m3_data["metadata"].get("model_revision"),
            "synthetic": False,
        }
        return _view_payload(
            audio_path=audio,
            m2_record=m2_data["m2_record"],
            m3_data=m3_data,
            m4_result=m4_result,
            provenance=provenance,
        )
    except Exception as exc:
        return _error_outputs(str(exc))


def _analyze_all(
    client: httpx.Client, request_id: str, items: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """M4 results for every sentence from one /v1/analyze_batch call, in sentence order.

    An M4 service without that endpoint gets one /v1/analyze call per sentence instead.
    """
    try:
        batch = _api_json(
            client,
            f"{M4_API}/v1/analyze_batch",
            json={"request_id": request_id, "items": items},
        )
    except _MissingRoute:
        return [
            _api_json(client, f"{M4_API}/v1/analyze", json={"request_id": request_id, **item})[
                "result"
            ]
            for item in items
        ]
    results = batch.get("results")
    if not isinstance(results, list) or [r.get("sample_id") for r in results] != [
        item["sample_id"] for item in items
    ]:
        raise RuntimeError("M4 batch analysis did not return one result per sentence in order")
    return [result["result"] for result in results]


def _shifted(row: dict[str, Any], seconds: float, index_shifts: dict[str, int]) -> dict[str, Any]:
    row = dict(row)
    for key in ("start_time", "end_time", "time_seconds"):
        if isinstance(row.get(key), (int, float)):
            row[key] = round(row[key] + seconds, 6)
    for key, shift in index_shifts.items():
        if isinstance(row.get(key), int):
            row[key] += shift
    evidence = row.get("evidence")
    if isinstance(evidence, dict) and isinstance(evidence.get("interval_used"), list):
        row["evidence"] = {
            **evidence,
            "interval_used": [round(t + seconds, 6) for t in evidence["interval_used"]],
        }
    return row


def merge_sentences(
    m2_data: dict[str, Any],
    segments: list[dict[str, Any]],
    m3_results: list[dict[str, Any]],
    m4_results: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Join per-sentence M3/M4 outputs into one result on the whole recording's time axis.

    Times move by each sentence's offset, and phone and word indices by the ``index_offsets`` M2
    counted for it, so a phone has the same numbers here and in M2's ``phone_alignments``.
    Opt-in ``insertion_gap_scores`` move the same way: gap ``-1`` of sentence ``k > 0`` becomes
    ``phone_index`` offset - 1, the last number of sentence ``k - 1``, which its final gap can have
    too, so a gap is identified by ``(sentence_index, after_phone_index)``. The key is only
    written when at least one sentence has it.
    """
    if any("index_offsets" not in segment for segment in segments):
        raise RuntimeError(
            "The M2 service did not return index_offsets for each sentence; update it to the "
            "version of this demo."
        )
    versions = {result.get("calibration", {}).get("calibration_version") for result in m4_results}
    if len(versions) != 1:
        raise RuntimeError("Sentences were scored with different M4 calibration artifacts")
    phones: list[dict[str, Any]] = []
    insertions: list[dict[str, Any]] = []
    gap_scores: list[dict[str, Any]] = []
    words: list[dict[str, Any]] = []
    flags: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    decoded: list[str] = []
    counts: dict[str, int] = {}
    sentences = []
    for k, (segment, m3, m4) in enumerate(zip(segments, m3_results, m4_results, strict=True)):
        offset = float(segment["offset_seconds"])
        offsets = segment["index_offsets"]
        shifts = {
            **offsets,
            "after_phone_index": offsets["phone_index"],
            "before_phone_index": offsets["phone_index"],
            "after_canonical_phone_index": offsets["canonical_phone_index"],
        }
        phones += [
            {**_shifted(p, offset, shifts), "sentence_index": k} for p in m4["phone_results"]
        ]
        insertions += [
            {**_shifted(c, offset, shifts), "sentence_index": k}
            for c in m4.get("insertion_candidates", [])
        ]
        gap_scores += [
            {**_shifted(g, offset, shifts), "sentence_index": k}
            for g in m4.get("insertion_gap_scores", [])
        ]
        words += [{**_shifted(w, 0.0, shifts), "sentence_index": k} for w in m4["word_results"]]
        flags += [{**flag, "sentence_index": k} for flag in m4.get("quality_flags", [])]
        frames += [_shifted(f, offset, {}) for f in m3.get("frame_max_posteriors", [])]
        decoded += list(m3.get("decoded_phones", []))
        for key, value in m4.get("summary", {}).items():
            if isinstance(value, int) and not isinstance(value, bool):
                counts[key] = counts.get(key, 0) + value
        for key, value in m4.get("summary", {}).get("decision_counts", {}).items():
            counts[f"decision_counts.{key}"] = counts.get(f"decision_counts.{key}", 0) + value
        sentences.append(
            {
                "sentence_index": k,
                "text": segment.get("text"),
                "offset_seconds": offset,
                "sample_id": m4.get("sample_id"),
                "m2_source": m4.get("m2_source"),
                "m3_source": m4.get("m3_source"),
                "analysis_status": m4.get("analysis_status"),
            }
        )
    statuses = {m4.get("analysis_status") for m4 in m4_results}
    if "insufficient_alignment_quality" in statuses:
        status = "insufficient_alignment_quality"
    elif statuses == {"scored_calibrated"}:
        status = "scored_calibrated"
    else:
        status = "scored_uncalibrated"
    first_summary = m4_results[0].get("summary", {})
    summary: dict[str, Any] = {
        key: value for key, value in counts.items() if not key.startswith("decision_counts.")
    }
    summary["decision_counts"] = {
        key.split(".", 1)[1]: value
        for key, value in counts.items()
        if key.startswith("decision_counts.")
    }
    total = summary.get("n_phone_intervals", 0)
    summary["evaluated_fraction"] = summary.get("n_phones_evaluated", 0) / total if total else 0.0
    summary["sequence_evidence_available"] = all(
        m4.get("summary", {}).get("sequence_evidence_available") for m4 in m4_results
    )
    summary["note"] = first_summary.get("note")
    summary["n_sentences"] = len(segments)
    m4_result = {
        **m4_results[0],
        "sample_id": m2_data["sample_id"],
        "reference_text": " ".join(str(s.get("text", "")) for s in segments),
        "m2_source": None,
        "m3_source": None,
        "analysis_status": status,
        "phone_results": phones,
        "insertion_candidates": insertions,
        "word_results": words,
        "summary": summary,
        "quality_flags": flags,
        "sentences": sentences,
    }
    m4_result.pop("insertion_gap_scores", None)
    if any("insertion_gap_scores" in m4 for m4 in m4_results):
        m4_result["insertion_gap_scores"] = gap_scores
    m3_data = {
        **m3_results[0],
        "sample_id": m2_data["sample_id"],
        "frame_max_posteriors": frames,
        "decoded_phones": decoded,
    }
    return m3_data, m4_result


def _inside_bundle(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(
            "example bundle paths must stay inside the configured bundle directory"
        ) from exc
    if not path.is_file():
        raise ValueError(f"example bundle file is missing: {Path(relative).name}")
    return path


def load_configured_example() -> tuple[Any, ...]:
    if not EXAMPLE_BUNDLE:
        return (
            None,
            *_error_outputs(
                "No permission-cleared example is configured. Set ASA_DEMO_EXAMPLE_BUNDLE to an "
                "external bundle.json after confirming its audio and artifacts may be shown "
                "publicly."
            ),
        )
    try:
        bundle_path = Path(EXAMPLE_BUNDLE).expanduser().resolve()
        if not bundle_path.is_file():
            raise ValueError("Configured example bundle.json does not exist.")
        root = bundle_path.parent
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        if bundle.get("permission_status") != "cleared" or not bundle.get("permission_reference"):
            raise ValueError(
                "Example bundle must declare permission_status='cleared' and a "
                "permission_reference."
            )
        audio_path = _inside_bundle(root, bundle["audio_file"])
        info = sf.info(str(audio_path))
        if info.format != "WAV" or info.duration <= 0 or info.duration > MAX_AUDIO_SECONDS:
            raise ValueError(
                "Configured example WAV must be readable and fit the demo duration limit."
            )
        m2_path = _inside_bundle(root, bundle["m2_json"])
        m3_path = _inside_bundle(root, bundle["m3_json"])
        scores_path = _inside_bundle(root, bundle["m3_scores"])
        m4_path = _inside_bundle(root, bundle["m4_json"])
        m2_record = json.loads(m2_path.read_text(encoding="utf-8"))
        pair = read_m3_pair(m3_path, scores_path)
        m3_metadata, scores, centers = pair.metadata, pair.scores, pair.frame_centers
        m4_result = json.loads(m4_path.read_text(encoding="utf-8"))
        if (
            len(
                {
                    m2_record.get("sample_id"),
                    m3_metadata.get("sample_id"),
                    m4_result.get("sample_id"),
                }
            )
            != 1
        ):
            raise ValueError("Configured example artifact sample IDs do not match.")
        class_order = m3_metadata["class_order"]
        step = max(1, math.ceil(len(scores) / 600))
        frames = [
            {
                "time_seconds": round(float(centers[i]), 4),
                "phone": class_order[int(np.argmax(scores[i]))],
                "confidence": round(float(np.max(scores[i])), 6),
            }
            for i in range(0, len(scores), step)
        ]
        m3_data = {
            "metadata": m3_metadata,
            "decoded_phones": pair.decoded_phones,
            "frame_max_posteriors": frames,
        }
        if m4_result.get("kind") != "asa_m4_mdd_result":
            raise ValueError("Configured example lacks an M4 analysis result.")
        provenance = {
            "sample_id": m2_record["sample_id"],
            "audio_sha256": m3_metadata.get("audio_sha256"),
            # Whether the scores belong to their metadata; unrelated to the permission above.
            "m3_scores_integrity_verified": pair.integrity_verified,
            "permission_reference": bundle["permission_reference"],
            "synthetic": False,
        }
        return (
            str(audio_path),
            *_view_payload(
                audio_path=str(audio_path),
                m2_record=m2_record,
                m3_data=m3_data,
                m4_result=m4_result,
                provenance=provenance,
            ),
        )
    except Exception as exc:
        return (None, *_error_outputs(f"Configured example could not be loaded: {exc}"))


# The stylesheet lives beside this module so markup stays out of the Python source.
CSS = (Path(__file__).resolve().parent / "demo.css").read_text(encoding="utf-8")


with gr.Blocks(title="ASA Pronunciation Research Demo", delete_cache=(300, 300)) as demo:
    gr.HTML(
        '<header class="hero"><div class="hero-top"><div><div class="eyebrow">ASA · Research '
        "prototype</div>"
        '<h1>ASA — Pronunciation Analysis Demo</h1></div><div class="badge-row">'
        '<span class="system-badge">Pipeline · M2 → M3 → M4</span>'
        '<span class="system-badge">Sequential service calls</span></div></div>'
        "<p>Explore expected phone timing alongside acoustic evidence. This prototype does not "
        "provide a validated overall pronunciation score.</p></header>"
    )
    gr.Markdown(
        '<div class="notice"><strong>Research scope.</strong> M2 timing marks canonical targets, '
        "not what the speaker actually produced. "
        "M3 posteriors are experimental and uncalibrated. M4 decisions are uncertain unless an "
        "applicable calibration artifact is used. "
        "Uploaded audio is copied to a temporary workspace; the deletion of that copy is requested "
        "after each run and its outcome is shown under Technical details.</div>"
    )

    with gr.Tabs():
        with gr.Tab("Live inference", id="live"):
            with gr.Column(elem_classes=["input-card"]):
                audio_input = gr.Audio(
                    label="Recording · WAV upload or microphone",
                    type="filepath",
                    sources=["upload", "microphone"],
                    format="wav",
                )
                gr.Markdown(
                    f'<p class="helper">WAV only · up to {MAX_UPLOAD_MB} MiB · up to '
                    f"{MAX_AUDIO_SECONDS:g} seconds</p>"
                )
                transcript_input = gr.Textbox(
                    label="Transcript",
                    placeholder="Enter the words spoken in this recording",
                    lines=3,
                    max_lines=5,
                )
                gr.Markdown("**Try a sample sentence**")
                with gr.Row(elem_classes=["quick-examples"]):
                    example_one = gr.Button("I think this is a good idea.", size="sm")
                    example_two = gr.Button("The weather is nice today.", size="sm")
                    example_three = gr.Button("She sells fresh red roses.", size="sm")
                with gr.Row():
                    run_button = gr.Button("Analyze pronunciation", variant="primary")
                    clear_button = gr.Button("Clear", variant="secondary")
                live_status = gr.Markdown(
                    "Services are contacted sequentially; any unavailable service is shown in the "
                    "result."
                )
            overview_output = gr.HTML(label="Pronunciation overview", value=render_overview(None))
            phone_filter = gr.Radio(
                choices=["All phones", "Errors only", "Uncertain & candidates"],
                value="All phones",
                label="Phone detail filter",
                interactive=True,
            )
            phone_table_output = gr.HTML(label="Phone details", value=render_phone_table(None))
            with gr.Accordion("Technical details & raw JSON", open=False):
                insertion_table = gr.Dataframe(
                    headers=["Word", "Candidate phone", "Start (s)", "End (s)", "Reason"],
                    label="Insertion candidates · not calibrated",
                    interactive=False,
                    wrap=True,
                )
                alignment_output = gr.HTML(label="M2 canonical alignment timeline")
                confidence_output = gr.HTML(label="M3 frame posterior")
                sequence_output = gr.Textbox(
                    label="M3 decoded sequence · uncalibrated", interactive=False, lines=2
                )
                phone_table = gr.Dataframe(
                    headers=[
                        "Word",
                        "Expected phone",
                        "Acoustic hypothesis",
                        "Decision",
                        "Start (s)",
                        "End (s)",
                        "Reason codes",
                    ],
                    label="Raw M4 phone rows",
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    m4_json = gr.JSON(label="M4 analysis JSON")
                    json_export = gr.File(
                        label="Download M2 + M3 + M4 JSON bundle", interactive=False
                    )
                run_metadata = gr.JSON(
                    label="Run provenance, M3 model metadata, and calibration status"
                )
            run_event = run_button.click(
                fn=run_live,
                inputs=[audio_input, transcript_input],
                outputs=[
                    alignment_output,
                    confidence_output,
                    phone_table,
                    sequence_output,
                    m4_json,
                    json_export,
                    insertion_table,
                    run_metadata,
                ],
                validator=validate_live_inputs,
                concurrency_limit=1,
                show_progress="full",
            )
            run_event.then(
                fn=render_overview,
                inputs=[m4_json],
                outputs=[overview_output],
            ).then(
                fn=render_phone_table,
                inputs=[m4_json, phone_filter],
                outputs=[phone_table_output],
            )
            phone_filter.change(
                fn=render_phone_table,
                inputs=[m4_json, phone_filter],
                outputs=[phone_table_output],
            )
            example_one.click(lambda: "I think this is a good idea.", outputs=[transcript_input])
            example_two.click(lambda: "The weather is nice today.", outputs=[transcript_input])
            example_three.click(lambda: "She sells fresh red roses.", outputs=[transcript_input])
            clear_button.click(
                fn=lambda: (
                    None,
                    "",
                    "All phones",
                    [],
                    "",
                    None,
                    None,
                    [],
                    None,
                    '<p class="empty-note">No M2 output.</p>',
                    '<p class="empty-note">No M3 output.</p>',
                    render_overview(None),
                    render_phone_table(None),
                ),
                outputs=[
                    audio_input,
                    transcript_input,
                    phone_filter,
                    phone_table,
                    sequence_output,
                    m4_json,
                    json_export,
                    insertion_table,
                    run_metadata,
                    alignment_output,
                    confidence_output,
                    overview_output,
                    phone_table_output,
                ],
            )

        with gr.Tab("Configured example", id="example"):
            gr.Markdown(
                "A permission-cleared, precomputed bundle must be configured outside the "
                "repository. "
                "This mode never creates or substitutes model predictions."
            )
            example_button = gr.Button("Load configured example", variant="secondary")
            example_audio = gr.Audio(
                label="Permission-cleared example audio", interactive=False, type="filepath"
            )
            example_overview = gr.HTML(label="Pronunciation overview", value=render_overview(None))
            example_filter = gr.Radio(
                choices=["All phones", "Errors only", "Uncertain & candidates"],
                value="All phones",
                label="Phone detail filter",
                interactive=True,
            )
            example_phone_table = gr.HTML(label="Phone details", value=render_phone_table(None))
            with gr.Accordion("Technical details & raw JSON", open=False):
                example_insertion_table = gr.Dataframe(
                    headers=["Word", "Candidate phone", "Start (s)", "End (s)", "Reason"],
                    label="Insertion candidates · not calibrated",
                    interactive=False,
                    wrap=True,
                )
                example_sequence = gr.Textbox(
                    label="Precomputed M3 sequence", interactive=False, lines=2
                )
                example_alignment = gr.HTML(label="M2 canonical alignment")
                example_confidence = gr.HTML(label="M3 uncalibrated frame posterior")
                example_table = gr.Dataframe(
                    headers=[
                        "Word",
                        "Expected phone",
                        "Acoustic hypothesis",
                        "Decision",
                        "Start (s)",
                        "End (s)",
                        "Reason codes",
                    ],
                    label="Precomputed M4 phone-level analysis",
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    example_json = gr.JSON(label="Precomputed M4 JSON")
                    example_export = gr.File(label="Download JSON bundle", interactive=False)
                example_metadata = gr.JSON(
                    label="Run provenance, M3 model metadata, and calibration status"
                )
            example_event = example_button.click(
                fn=load_configured_example,
                inputs=[],
                outputs=[
                    example_audio,
                    example_alignment,
                    example_confidence,
                    example_table,
                    example_sequence,
                    example_json,
                    example_export,
                    example_insertion_table,
                    example_metadata,
                ],
                concurrency_limit=1,
            )
            example_event.then(
                fn=render_overview,
                inputs=[example_json],
                outputs=[example_overview],
            ).then(
                fn=render_phone_table,
                inputs=[example_json, example_filter],
                outputs=[example_phone_table],
            )
            example_filter.change(
                fn=render_phone_table,
                inputs=[example_json, example_filter],
                outputs=[example_phone_table],
            )


if __name__ == "__main__":
    demo.queue(max_size=8).launch(
        css=CSS,
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
        # Loopback unless set; the container image and Compose set 0.0.0.0 explicitly. An empty
        # value must not reach Gradio: an empty host listens on every interface.
        server_name=os.environ.get("GRADIO_SERVER_NAME", "").strip() or "127.0.0.1",
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        # Explicit, so GRADIO_SHARE cannot open a public tunnel to the unauthenticated demo.
        share=False,
        max_file_size=f"{MAX_UPLOAD_MB}mb",
    )

from __future__ import annotations

import html
import json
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
    from .ui_formatters import render_analysis, render_overview, render_phone_table
else:  # Running apps/demo/app.py directly in the local Compose demo.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ui_formatters import render_analysis, render_overview, render_phone_table

MAX_UPLOAD_MB = int(os.environ.get("ASA_MAX_UPLOAD_MB", "15"))
MAX_AUDIO_SECONDS = float(os.environ.get("ASA_MAX_AUDIO_SECONDS", "30"))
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
            "Use a readable PCM WAV with at least one audio channel and a sample rate of 8 kHz or higher.",
        )
    if info.duration <= 0 or info.duration > MAX_AUDIO_SECONDS:
        return False, f"Recording duration must be at most {MAX_AUDIO_SECONDS:g} seconds."
    return True, f"WAV ready · {info.duration:.1f} seconds · {info.samplerate:,} Hz"


def validate_transcript(text: str | None) -> tuple[bool, str]:
    if not text or not text.strip():
        return False, "Enter the transcript to align."
    if len(text) > 2000:
        return False, "Transcript is limited to 2,000 characters."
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


def _api_json(client: httpx.Client, url: str, **kwargs: Any) -> dict[str, Any]:
    try:
        response = client.post(url, **kwargs)
        if response.is_error:
            try:
                detail = response.json().get("detail", response.text)
            except Exception:
                detail = response.text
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
        '<text x="10" y="24" class="axis-label">1.0</text><text x="18" y="187" class="axis-label">0</text>'
        f'<polyline fill="none" stroke="#2563eb" stroke-width="2.4" stroke-linejoin="round" points="{polyline}"/>'
        f'<text x="48" y="208" class="axis-label">{start}s</text>'
        f'<text x="700" y="208" class="axis-label">{end}s</text>'
        '</svg><p class="chart-caption">Maximum frame posterior · uncalibrated · not a correctness probability</p></div>'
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
            f'<rect x="{x:.1f}" y="{lane_y}" width="{w:.1f}" height="{lane_h}" rx="4" fill="#dbeafe" stroke="#2563eb"/>'
            f'<text x="{x + 4:.1f}" y="{lane_y + 26}" class="phone-label">{label}</text>'
        )
    return (
        f'<div class="chart-wrap"><svg viewBox="0 0 {width} 86" width="{width}" height="86" style="width:{width}px;max-width:none" role="img" aria-label="'
        'M2 canonical phone targets placed on their approximate forced-alignment time intervals" '
        'xmlns="http://www.w3.org/2000/svg">'
        + "".join(rects)
        + f'<text x="12" y="80" class="axis-label">0s</text><text x="{width - 58}" y="80" class="axis-label">{duration:.2f}s</text>'
        + '</svg><p class="chart-caption">M2 canonical targets with approximate alignment times · not actual-phone evidence</p></div>'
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
        "notice": "M2 alignment is canonical-target timing; M3 posteriors are experimental and uncalibrated; M4 does not provide a validated aggregate score.",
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


def run_live(audio: str | None, transcript: str | None) -> tuple[Any, ...]:
    ok, audio_message = validate_wav_file(audio)
    if not ok:
        return _error_outputs(audio_message)
    ok, text_message = validate_transcript(transcript)
    if not ok:
        return _error_outputs(text_message)

    request_id = uuid.uuid4().hex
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
            m3_data = _api_json(
                client,
                f"{M3_API}/v1/predict",
                json={
                    "request_id": request_id,
                    "sample_id": m2_data["sample_id"],
                    "speaker_id": m2_data["speaker_id"],
                    "canonical_audio_path": m2_data["canonical_audio_path"],
                    "m2_corpus_manifest_path": m2_data["m2_corpus_manifest_path"],
                },
            )
            m4_data = _api_json(
                client,
                f"{M4_API}/v1/analyze",
                json={
                    "request_id": request_id,
                    "sample_id": m2_data["sample_id"],
                    "m2_json_path": m2_data["m2_json_path"],
                    "m3_json_path": m3_data["m3_json_path"],
                    "m3_scores_path": m3_data["m3_scores_path"],
                },
            )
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
            m4_result=m4_data["result"],
            provenance=provenance,
        )
    except Exception as exc:
        return _error_outputs(str(exc))
    finally:
        try:
            with httpx.Client(timeout=10) as client:
                client.delete(f"{M2_API}/v1/work/{request_id}")
        except httpx.HTTPError:
            pass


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
                "No permission-cleared example is configured. Set ASA_DEMO_EXAMPLE_BUNDLE to an external bundle.json after confirming its audio and artifacts may be shown publicly."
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
                "Example bundle must declare permission_status='cleared' and a permission_reference."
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
        m3_metadata = json.loads(m3_path.read_text(encoding="utf-8"))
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
        with np.load(scores_path, allow_pickle=False) as arrays:
            scores = np.asarray(arrays[m3_metadata["scores_key"]], dtype=np.float32)
            centers = np.asarray(arrays[m3_metadata["frame_timing_key"]], dtype=np.float64)
            decoded = arrays["decoded_phones"].astype(str).tolist()
        if (
            scores.ndim != 2
            or scores.shape != (m3_metadata.get("num_frames"), 40)
            or len(centers) != len(scores)
        ):
            raise ValueError("Configured M3 scores do not match their declared [T,40] contract.")
        class_order = m3_metadata.get("class_order")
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
            "decoded_phones": decoded,
            "frame_max_posteriors": frames,
        }
        if (
            m2_record.get("sample_id") != m3_metadata.get("sample_id")
            or m3_metadata.get("kind") != "asa_m3_phone_posteriors"
        ):
            raise ValueError("Configured example has unexpected M2/M3 schema identities.")
        if m4_result.get("kind") != "asa_m4_mdd_result":
            raise ValueError("Configured example lacks an M4 analysis result.")
        provenance = {
            "sample_id": m2_record["sample_id"],
            "audio_sha256": m3_metadata.get("audio_sha256"),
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


CSS = """
:root { --ink:#1e293b; --muted:#475569; --blue:#1d4ed8; --paper:#f4f7fb; --line:#dbe3ed; }
.gradio-container { max-width:1320px !important; margin:auto !important; background:var(--paper); color:var(--ink); }
body { background:var(--paper); color:var(--ink); font-size:16px; }
h1,h2,h3 { color:#172b4d !important; letter-spacing:-.025em; }
.hero { padding:28px 32px; border:1px solid var(--line); border-radius:18px; background:#fff; box-shadow:0 8px 28px #2538580d; }
.hero-top { display:flex; align-items:center; justify-content:space-between; gap:18px; flex-wrap:wrap; }
.hero h1 { font-size:clamp(1.8rem,4vw,2.5rem); line-height:1.15; margin:8px 0; }
.hero p { max-width:72ch; line-height:1.6; color:#334155; margin-bottom:0; }
.eyebrow { color:#1e40af; font-size:.8rem; font-weight:750; text-transform:uppercase; letter-spacing:.1em; }
.badge-row { display:flex; gap:8px; flex-wrap:wrap; }
.system-badge,.legend { display:inline-flex; align-items:center; gap:8px; padding:8px 11px; border:1px solid var(--line); border-radius:999px; background:#fff; color:#334155; font-size:.9rem; }
.notice { border:1px solid #cbd9eb; border-left:4px solid #2563eb; border-radius:12px; padding:14px 18px; background:#eff6ff; color:#243b5a; line-height:1.55; }
.input-card { border:1px solid var(--line); border-radius:16px; padding:18px; background:#fff; }
.helper { color:var(--muted); font-size:.92rem; }
.quick-examples { display:flex; gap:8px; flex-wrap:wrap; }
.quick-examples button { min-height:44px; }
.status-banner { display:flex; justify-content:space-between; align-items:flex-start; gap:16px; padding:17px 20px; border:1px solid #dbe3ed; border-left:5px solid #64748b; border-radius:14px; background:#fff; color:#1e293b; }
.status-banner p { margin:5px 0 0; line-height:1.5; color:#334155; }
.status-banner code { color:#334155; background:#f1f5f9; border-radius:6px; padding:5px 8px; overflow-wrap:anywhere; }
.status-banner.scored_calibrated { border-left-color:#15803d; background:#f0fdf4; }
.status-banner.scored_uncalibrated { border-left-color:#b45309; background:#fffbeb; }
.status-banner.insufficient_alignment_quality,.status-banner.unavailable { border-left-color:#b91c1c; background:#fef2f2; }
.kpi-grid { display:grid; grid-template-columns:repeat(5,minmax(120px,1fr)); gap:12px; margin:14px 0 24px; }
.kpi { padding:15px 16px; background:#fff; border:1px solid var(--line); border-radius:13px; }
.kpi span { display:block; color:#475569; font-size:.9rem; }
.kpi strong { display:block; font-size:1.65rem; color:#172b4d; margin-top:4px; }
.section-heading { margin:22px 0 10px; }
.section-heading h3 { margin-bottom:3px; }
.section-heading p { margin:0; color:var(--muted); }
.legend { border-radius:10px; margin:4px 0 14px; flex-wrap:wrap; }
.legend-dot { width:11px; height:11px; border-radius:50%; display:inline-block; margin-left:5px; }
.legend-dot.correct { background:#15803d; }.legend-dot.substitution { background:#b42318; }.legend-dot.deletion { background:#b45309; }.legend-dot.uncertain { background:#64748b; }
.word-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:10px; }
.word-card { border:1px solid var(--line); border-top:4px solid #64748b; border-radius:12px; background:#fff; padding:13px; min-width:0; }
.word-card.correct { border-top-color:#15803d; }.word-card.substitution { border-top-color:#b42318; }.word-card.deletion { border-top-color:#b45309; }.word-card.uncertain { border-top-color:#64748b; }
.word-heading { display:flex; justify-content:space-between; gap:8px; align-items:center; }
.word-heading strong { font-size:1.1rem; overflow-wrap:anywhere; }
.decision-label { color:#475569; font-size:.82rem; }
.phone-pills { display:flex; flex-wrap:wrap; gap:6px; margin-top:12px; }
.phone-pill { display:inline-flex; padding:5px 8px; border-radius:8px; font:600 .84rem ui-monospace,monospace; background:#f1f5f9; color:#334155; }
.phone-pill.correct,.decision-tag.correct { background:#dcfce7; color:#14532d; }.phone-pill.substitution,.decision-tag.substitution { background:#fee2e2; color:#7f1d1d; }.phone-pill.deletion,.decision-tag.deletion { background:#ffedd5; color:#7c2d12; }.phone-pill.uncertain,.decision-tag.uncertain,.decision-tag.not_evaluated { background:#f1f5f9; color:#334155; }
.word-insertion { display:block; margin-top:9px; color:#7c2d12; font-size:.86rem; }
.detail-heading { margin-top:26px; }
.table-scroll { overflow:auto; border:1px solid var(--line); border-radius:12px; background:#fff; }
.phone-table { width:100%; border-collapse:collapse; min-width:900px; }
.phone-table th,.phone-table td { text-align:left; vertical-align:top; padding:11px 12px; border-bottom:1px solid #e8edf3; }
.phone-table th { color:#334155; background:#f8fafc; font-size:.87rem; }
.decision-tag { display:inline-block; padding:4px 7px; border-radius:7px; background:#f1f5f9; white-space:nowrap; }
.reason-list { min-width:170px; display:grid; gap:5px; }.reason-item { color:#334155; font-size:.88rem; }
.reason-item code { display:block; color:#64748b; font-size:.75rem; overflow-wrap:anywhere; }
.chart-wrap { border:1px solid var(--line); background:#fff; padding:12px; border-radius:10px; overflow-x:auto; }
.chart-wrap svg { width:100%; height:auto; min-width:360px; }
.axis-label,.chart-caption,.empty-note { fill:#475569; color:#475569; font:14px system-ui,sans-serif; }
.chart-caption { margin:8px 4px 0; font-size:.9rem; }.phone-label { fill:#172b4d; font:12px system-ui,sans-serif; }
button:focus-visible,input:focus-visible,textarea:focus-visible,[tabindex]:focus-visible { outline:3px solid #1d4ed8 !important; outline-offset:2px !important; }
button { min-height:44px; }
@media (max-width:850px) { .kpi-grid { grid-template-columns:repeat(2,minmax(120px,1fr)); } .hero { padding:22px; } }
@media (max-width:520px) { .gradio-container { padding:8px !important; } .hero { padding:18px; } .status-banner { flex-direction:column; } .kpi-grid { grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px; } .kpi { padding:12px; } }
@media (prefers-reduced-motion:reduce) { *,*::before,*::after { scroll-behavior:auto !important; animation-duration:.01ms !important; transition-duration:.01ms !important; } }
"""


with gr.Blocks(title="ASA Pronunciation Research Demo", delete_cache=(300, 300)) as demo:
    gr.HTML(
        '<header class="hero"><div class="hero-top"><div><div class="eyebrow">ASA · Research prototype</div>'
        '<h1>ASA — Pronunciation Analysis Demo</h1></div><div class="badge-row">'
        '<span class="system-badge">Pipeline · M2 → M3 → M4</span>'
        '<span class="system-badge">Sequential service calls</span></div></div>'
        "<p>Explore expected phone timing alongside acoustic evidence. This prototype does not provide a validated overall pronunciation score.</p></header>"
    )
    gr.Markdown(
        '<div class="notice"><strong>Research scope.</strong> M2 timing marks canonical targets, not what the speaker actually produced. '
        "M3 posteriors are experimental and uncalibrated. M4 decisions are uncertain unless an applicable calibration artifact is used. "
        "Uploaded audio is processed in a temporary workspace and removed after each request.</div>"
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
                    f'<p class="helper">WAV only · up to {MAX_UPLOAD_MB} MiB · up to {MAX_AUDIO_SECONDS:g} seconds</p>'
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
                    "Services are contacted sequentially; any unavailable service is shown in the result."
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
                "A permission-cleared, precomputed bundle must be configured outside the repository. "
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
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        max_file_size=f"{MAX_UPLOAD_MB}mb",
    )

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
import wave
from io import BytesIO
from pathlib import Path

import pytest
from fastapi import HTTPException
from starlette.datastructures import UploadFile

from apps.services import common, m2_api, m4_api


def test_request_id_rejects_path_traversal() -> None:
    with pytest.raises(HTTPException) as error:
        common.checked_run_id("../../outside")
    assert error.value.status_code == 422


@pytest.mark.parametrize("value", ["../../app/x", "a/b", "..", ".hidden", "", "a" * 129])
def test_identifier_rejects_path_like_values(value: str) -> None:
    with pytest.raises(HTTPException) as error:
        common.checked_identifier(value, "sample_id")
    assert error.value.status_code == 422


def test_m4_rejects_traversing_sample_id_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ASA_M4_CALIBRATION_PATH", raising=False)
    request = _m4_request(tmp_path, monkeypatch)
    request.sample_id = "../../escaped"
    calls: list[list[str]] = []
    _mock_m4_cli(monkeypatch, calls)
    with pytest.raises(HTTPException) as error:
        m4_api.analyze(request)
    assert error.value.status_code == 422
    assert calls == []
    assert not (tmp_path / "work" / "escaped.m4.json").exists()


def test_work_path_rejects_files_outside_shared_volume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(common, "WORK_ROOT", work.resolve())
    with pytest.raises(HTTPException) as error:
        common.work_path(outside)
    assert error.value.status_code == 422


def _wav_upload(sample_rate: int = 16_000, seconds: float = 1.0) -> UploadFile:
    content = BytesIO()
    with wave.open(content, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\0\0" * int(sample_rate * seconds))
    return UploadFile(filename="recording.wav", file=BytesIO(content.getvalue()))


def test_m2_offloads_cli_and_cleans_failed_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    request_id = "a" * 32
    monkeypatch.setattr(m2_api, "WORK_ROOT", work)
    monkeypatch.setattr(m2_api, "MFA_MODEL", "test-acoustic-model")
    cli_started = threading.Event()
    release_cli = threading.Event()

    def fail_alignment(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[1] == "validate-corpus":
            return subprocess.CompletedProcess(args, 0, '{"ok": true}', "")
        if args[1] == "align-mfa":
            cli_started.set()
            release_cli.wait(timeout=2)
            raise HTTPException(status_code=503, detail="simulated MFA failure")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(m2_api, "run_cli", fail_alignment)

    async def check_event_loop_health() -> bool:
        task = asyncio.create_task(
            m2_api.align(
                request_id=request_id,
                transcript="sample transcript",
                speaker_id="speaker",
                audio=_wav_upload(),
            )
        )
        await asyncio.sleep(0.05)
        responsive = cli_started.is_set() and m2_api.health()["process"] == "ok" and not task.done()
        release_cli.set()
        with pytest.raises(HTTPException) as error:
            await task
        assert error.value.status_code == 503
        return responsive

    assert asyncio.run(check_event_loop_health())
    assert cli_started.is_set()
    assert not (work / request_id).exists()


def test_m2_rejects_wav_below_8khz_and_cleans_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    request_id = "b" * 32
    monkeypatch.setattr(m2_api, "WORK_ROOT", work)
    monkeypatch.setattr(m2_api, "MFA_MODEL", "test-acoustic-model")

    with pytest.raises(HTTPException) as error:
        asyncio.run(
            m2_api.align(
                request_id=request_id,
                transcript="sample transcript",
                speaker_id="speaker",
                audio=_wav_upload(4_000),
            )
        )

    assert error.value.status_code == 422
    assert "8 kHz" in str(error.value.detail)
    assert not (work / request_id).exists()


def test_m2_collision_returns_409_and_keeps_the_other_requests_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a request ID that collides with a live workspace must never delete it."""
    work = tmp_path / "work"
    request_id = "d" * 32
    owned_by_first_request = work / request_id / "input" / "upload.wav"
    owned_by_first_request.parent.mkdir(parents=True)
    owned_by_first_request.write_bytes(b"first request audio")
    monkeypatch.setattr(m2_api, "WORK_ROOT", work)
    monkeypatch.setattr(m2_api, "MFA_MODEL", "test-acoustic-model")
    monkeypatch.setattr(
        m2_api,
        "run_cli",
        lambda *args, **kwargs: pytest.fail("a colliding request must not run M2"),
    )

    with pytest.raises(HTTPException) as error:
        asyncio.run(
            m2_api.align(
                request_id=request_id,
                transcript="sample transcript",
                speaker_id="speaker",
                audio=_wav_upload(),
            )
        )

    assert error.value.status_code == 409
    assert owned_by_first_request.read_bytes() == b"first request audio"


def test_m2_cancelled_request_cleans_its_own_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A client disconnect cancels the task; CancelledError is not an Exception subclass."""
    work = tmp_path / "work"
    work.mkdir()
    request_id = "e" * 32
    monkeypatch.setattr(m2_api, "WORK_ROOT", work)
    monkeypatch.setattr(m2_api, "MFA_MODEL", "test-acoustic-model")
    cli_started = threading.Event()
    release_cli = threading.Event()

    def slow_cli(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        cli_started.set()
        release_cli.wait(timeout=2)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(m2_api, "run_cli", slow_cli)

    async def cancel_mid_alignment() -> None:
        task = asyncio.create_task(
            m2_api.align(
                request_id=request_id,
                transcript="sample transcript",
                speaker_id="speaker",
                audio=_wav_upload(),
            )
        )
        while not cli_started.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        release_cli.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_mid_alignment())
    assert not (work / request_id).exists()


def test_claim_workspace_keeps_directory_after_success(tmp_path: Path) -> None:
    run_dir = tmp_path / "f"
    with m2_api.claim_workspace(run_dir) as claimed:
        (claimed / "result.json").write_text("{}", encoding="utf-8")
    assert (run_dir / "result.json").is_file()


def _m4_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> m4_api.AnalyzeRequest:
    work = tmp_path / "work"
    artifacts = work / ("c" * 32)
    artifacts.mkdir(parents=True)
    for name in ("m2.json", "m3.json", "m3-scores.json"):
        (artifacts / name).write_text("{}", encoding="utf-8")
    phone_to_id = tmp_path / "phone_to_id.json"
    phone_to_id.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(common, "WORK_ROOT", work.resolve())
    monkeypatch.setattr(m4_api, "WORK_ROOT", work.resolve())
    monkeypatch.setattr(m4_api, "PHONE_TO_ID", phone_to_id)
    monkeypatch.setattr(m4_api.shutil, "which", lambda command: f"/usr/bin/{command}")
    return m4_api.AnalyzeRequest(
        request_id="c" * 32,
        sample_id="sample",
        m2_json_path=str(artifacts / "m2.json"),
        m3_json_path=str(artifacts / "m3.json"),
        m3_scores_path=str(artifacts / "m3-scores.json"),
    )


def _mock_m4_cli(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[list[str]],
    inspection: dict[str, object] | None = None,
    inspection_error: str | None = None,
) -> None:
    """Stand in for the ``asa-m4`` CLI: ``inspect-calibration`` and ``analyze``."""

    def fake_cli(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if args[1] == "inspect-calibration":
            if inspection_error is not None:
                raise HTTPException(status_code=422, detail=inspection_error)
            return subprocess.CompletedProcess(args, 0, json.dumps(inspection or {}), "")
        output = Path(args[args.index("--output") + 1])
        output.write_text(
            json.dumps({"sample_id": "sample", "kind": "asa_m4_mdd_result"}), encoding="utf-8"
        )
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(m4_api, "run_cli", fake_cli)
    m4_api._INSPECTION_CACHE.clear()


SCOPED_INSPECTION = {
    "calibration_version": "cal-synthetic",
    "method": "platt",
    "scoped": True,
    "scope": {"m3_checkpoint_sha256": "a" * 64, "outer_fold_speaker": "HQTV", "outer_seed": 42},
}


def test_m4_without_calibration_preserves_uncalibrated_cli_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ASA_M4_CALIBRATION_PATH", raising=False)
    request = _m4_request(tmp_path, monkeypatch)
    calls: list[list[str]] = []
    _mock_m4_cli(monkeypatch, calls)

    m4_api.analyze(request)

    assert len(calls) == 1
    assert "--calibration" not in calls[0]
    assert m4_api.health()["ready"] is True
    assert "calibration_configured" not in m4_api.health()
    assert m4_api.health()["calibration"] == {"status": "not_configured"}


def test_m4_valid_calibration_is_ready_and_reports_its_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _m4_request(tmp_path, monkeypatch)
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("ASA_M4_CALIBRATION_PATH", str(calibration))
    calls: list[list[str]] = []
    _mock_m4_cli(monkeypatch, calls, inspection=SCOPED_INSPECTION)

    status = m4_api.health()
    m4_api.analyze(request)

    assert status["ready"] is True
    assert status["calibration_configured"] is True
    assert status["calibration"]["status"] == "loaded"
    assert status["calibration"]["scope"]["outer_fold_speaker"] == "HQTV"
    analyze_call = next(call for call in calls if call[1] == "analyze")
    assert analyze_call[analyze_call.index("--calibration") + 1] == str(calibration)


def test_m4_invalid_calibration_makes_health_not_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a file that exists but is not a usable artifact must not report ready."""
    _m4_request(tmp_path, monkeypatch)
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("ASA_M4_CALIBRATION_PATH", str(calibration))
    calls: list[list[str]] = []
    _mock_m4_cli(
        monkeypatch,
        calls,
        inspection_error="ERROR [CalibrationError]: Not an M4 calibration artifact",
    )

    status = m4_api.health()

    assert status["ready"] is False
    assert status["calibration_configured"] is False
    assert status["calibration"]["status"] == "invalid"
    assert any("not a valid calibration artifact" in detail for detail in status["missing"])


def test_m4_calibration_inspection_is_cached_per_file_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _m4_request(tmp_path, monkeypatch)
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("ASA_M4_CALIBRATION_PATH", str(calibration))
    calls: list[list[str]] = []
    _mock_m4_cli(monkeypatch, calls, inspection=SCOPED_INSPECTION)

    m4_api.health()
    m4_api.health()
    calibration.write_text('{"changed": true}', encoding="utf-8")
    m4_api.health()

    assert [call[1] for call in calls] == ["inspect-calibration", "inspect-calibration"]


def test_m4_missing_calibration_makes_health_not_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _m4_request(tmp_path, monkeypatch)
    missing = tmp_path / "missing-calibration.json"
    monkeypatch.setenv("ASA_M4_CALIBRATION_PATH", str(missing))

    status = m4_api.health()

    assert status["ready"] is False
    assert status["calibration_configured"] is False
    assert any(
        "ASA_M4_CALIBRATION_PATH" in detail and str(missing) in detail
        for detail in status["missing"]
    )


def test_m2_maps_mfa_no_alignment_to_transcript_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    request_id = "c" * 32
    monkeypatch.setattr(m2_api, "WORK_ROOT", work)
    monkeypatch.setattr(m2_api, "MFA_MODEL", "test-acoustic-model")

    def no_alignment(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[1] == "validate-corpus":
            return subprocess.CompletedProcess(args, 0, '{"ok": true}', "")
        if args[1] == "align-mfa":
            raise HTTPException(
                status_code=422,
                detail="asa-m2 failed: Traceback ... montreal_forced_aligner.exceptions."
                "NoAlignmentsError: There were no successful alignments",
            )
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(m2_api, "run_cli", no_alignment)
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            m2_api.align(
                request_id=request_id,
                transcript="the quick brown fox",
                speaker_id="speaker",
                audio=_wav_upload(),
            )
        )

    assert error.value.status_code == 422
    detail = error.value.detail
    assert isinstance(detail, dict) and detail["code"] == "transcript_mismatch"
    assert "Traceback" not in detail["message"]
    assert not (work / request_id).exists()


def _align(work: Path, request_id: str, transcript: str, seconds: float) -> HTTPException:
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            m2_api.align(
                request_id=request_id,
                transcript=transcript,
                speaker_id="speaker",
                audio=_wav_upload(seconds=seconds),
            )
        )
    assert not (work / request_id).exists()
    return error.value


def test_m2_accepts_90_seconds_and_150_words_and_rejects_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(m2_api, "WORK_ROOT", work)
    monkeypatch.setattr(m2_api, "MFA_MODEL", "test-acoustic-model")

    def reached_cli(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise HTTPException(status_code=599, detail="passed the input checks")

    monkeypatch.setattr(m2_api, "run_cli", reached_cli)
    words_150 = " ".join(["word"] * 150)
    assert _align(work, "d" * 32, words_150, 90.0).status_code == 599
    too_long = _align(work, "e" * 32, "short transcript", 90.5)
    assert too_long.status_code == 422 and "90 seconds" in str(too_long.detail)
    too_many = _align(work, "f" * 32, words_150 + " extra", 5.0)
    assert too_many.status_code == 422 and "150 words" in str(too_many.detail)


def test_m2_aligns_with_the_wide_beam_service_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(m2_api, "WORK_ROOT", work)
    monkeypatch.setattr(m2_api, "MFA_MODEL", "test-acoustic-model")
    seen: list[list[str]] = []

    def record(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[1] == "validate-corpus":
            return subprocess.CompletedProcess(args, 0, '{"ok": true}', "")
        if args[1] == "align-mfa":
            seen.append(args)
            raise HTTPException(status_code=599, detail="stop after recording the call")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(m2_api, "run_cli", record)
    assert _align(work, "1" * 32, "short transcript", 2.0).status_code == 599
    configs = [Path(seen[0][i + 1]) for i, a in enumerate(seen[0]) if a == "--config"]
    assert [p.name for p in configs] == ["default.yaml", "m2_service.yaml"]
    assert all(p.is_file() for p in configs)
    # The services' CI has no YAML parser; asa-m2 itself validates the file when it loads it.
    lines = [line.strip() for line in configs[1].read_text(encoding="utf-8").splitlines()]
    assert "beam: 100" in lines and "retry_beam: 400" in lines

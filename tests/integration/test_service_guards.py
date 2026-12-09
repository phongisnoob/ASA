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


def test_work_path_rejects_files_outside_shared_volume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(common, "WORK_ROOT", work.resolve())
    with pytest.raises(HTTPException) as error:
        common.work_path(outside)
    assert error.value.status_code == 422


def _wav_upload(sample_rate: int = 16_000) -> UploadFile:
    content = BytesIO()
    with wave.open(content, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\0\0" * sample_rate)
    return UploadFile(filename="recording.wav", file=BytesIO(content.getvalue()))


def test_m2_offloads_cli_and_cleans_failed_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
        task = asyncio.create_task(m2_api.align(request_id, "sample transcript", "speaker", _wav_upload()))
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
        asyncio.run(m2_api.align(request_id, "sample transcript", "speaker", _wav_upload(4_000)))

    assert error.value.status_code == 422
    assert "8 kHz" in str(error.value.detail)
    assert not (work / request_id).exists()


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


def _mock_m4_cli(monkeypatch: pytest.MonkeyPatch, calls: list[list[str]]) -> None:
    def write_result(args: list[str], **kwargs: object) -> None:
        calls.append(args)
        output = Path(args[args.index("--output") + 1])
        output.write_text(json.dumps({"sample_id": "sample", "kind": "asa_m4_mdd_result"}), encoding="utf-8")

    monkeypatch.setattr(m4_api, "run_cli", write_result)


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


def test_m4_calibration_health_and_cli_path_when_artifact_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _m4_request(tmp_path, monkeypatch)
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("ASA_M4_CALIBRATION_PATH", str(calibration))
    calls: list[list[str]] = []
    _mock_m4_cli(monkeypatch, calls)

    status = m4_api.health()
    m4_api.analyze(request)

    assert status["ready"] is True
    assert status["calibration_configured"] is True
    assert "--calibration" in calls[0]
    assert calls[0][calls[0].index("--calibration") + 1] == str(calibration)


def test_m4_missing_calibration_makes_health_not_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _m4_request(tmp_path, monkeypatch)
    missing = tmp_path / "missing-calibration.json"
    monkeypatch.setenv("ASA_M4_CALIBRATION_PATH", str(missing))

    status = m4_api.health()

    assert status["ready"] is False
    assert status["calibration_configured"] is False
    assert any("ASA_M4_CALIBRATION_PATH" in detail and str(missing) in detail for detail in status["missing"])

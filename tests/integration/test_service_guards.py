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


@pytest.fixture(autouse=True)
def _no_mfa_worker(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """M2 tests fake the asa-m2 CLI; the MFA worker it would talk to is not started."""
    calls: list[bool] = []
    monkeypatch.setattr(m2_api, "ensure_mfa_worker", lambda: calls.append(True))
    return calls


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
    calls: list[tuple[str, object]] = []
    _mock_m4(monkeypatch, calls)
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
    monkeypatch.setattr(m4_api, "_m4_available", lambda: True)
    return m4_api.AnalyzeRequest(
        request_id="c" * 32,
        sample_id="sample",
        m2_json_path=str(artifacts / "m2.json"),
        m3_json_path=str(artifacts / "m3.json"),
        m3_scores_path=str(artifacts / "m3-scores.json"),
    )


def _mock_m4(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[tuple[str, object]],
    inspection: dict[str, object] | None = None,
    inspection_error: str | None = None,
) -> None:
    """Stand in for the in-process ``asa_m4`` calls: load a calibration, analyse a sample.

    The fake artifact is the path it was read from, so ``("analyze", path)`` records which
    calibration an analysis used (``None``: uncalibrated).
    """

    def fake_read(path: Path) -> tuple[dict[str, object], str]:
        calls.append(("inspect", str(path)))
        if inspection_error is not None:
            raise ValueError(inspection_error)
        return dict(inspection or {}), str(path)

    def fake_analyze(
        m2_json: Path, m3_json: Path, m3_scores: Path, output: Path, calibration: object
    ) -> dict[str, object]:
        calls.append(("analyze", calibration))
        sample_id = output.name.removesuffix(".m4.json")
        return {"sample_id": sample_id, "kind": "asa_m4_mdd_result", "calibration": calibration}

    monkeypatch.setattr(m4_api, "_read_calibration", fake_read)
    monkeypatch.setattr(m4_api, "_run_analysis", fake_analyze)
    m4_api._INSPECTION_CACHE.clear()
    m4_api._ARTIFACT_CACHE.clear()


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
    calls: list[tuple[str, object]] = []
    _mock_m4(monkeypatch, calls)

    m4_api.analyze(request)

    assert calls == [("analyze", None)]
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
    calls: list[tuple[str, object]] = []
    _mock_m4(monkeypatch, calls, inspection=SCOPED_INSPECTION)

    status = m4_api.health()
    m4_api.analyze(request)

    assert status["ready"] is True
    assert status["calibration_configured"] is True
    assert status["calibration"]["status"] == "loaded"
    assert status["calibration"]["scope"]["outer_fold_speaker"] == "HQTV"
    assert ("analyze", str(calibration)) in calls
    assert [kind for kind, _ in calls].count("inspect") == 1  # loaded once, then cached


def test_m4_invalid_calibration_makes_health_not_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a file that exists but is not a usable artifact must not report ready."""
    _m4_request(tmp_path, monkeypatch)
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("ASA_M4_CALIBRATION_PATH", str(calibration))
    calls: list[tuple[str, object]] = []
    _mock_m4(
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
    calls: list[tuple[str, object]] = []
    _mock_m4(monkeypatch, calls, inspection=SCOPED_INSPECTION)

    m4_api.health()
    m4_api.health()
    calibration.write_text('{"changed": true}', encoding="utf-8")
    m4_api.health()

    assert [kind for kind, _ in calls] == ["inspect", "inspect"]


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
    assert f"worker_url: http://127.0.0.1:{m2_api.MFA_WORKER_PORT}" in lines


def test_m2_starts_the_mfa_worker_before_aligning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _no_mfa_worker: list[bool]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(m2_api, "WORK_ROOT", work)
    monkeypatch.setattr(m2_api, "MFA_MODEL", "test-acoustic-model")

    def record(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[1] == "validate-corpus":
            return subprocess.CompletedProcess(args, 0, '{"ok": true}', "")
        if args[1] == "align-mfa":
            assert _no_mfa_worker == [True]
            raise HTTPException(status_code=599, detail="stop after the worker check")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(m2_api, "run_cli", record)
    assert _align(work, "2" * 32, "short transcript", 2.0).status_code == 599


def test_m2_maps_a_worker_failed_record_to_transcript_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    request_id = "3" * 32
    monkeypatch.setattr(m2_api, "WORK_ROOT", work)
    monkeypatch.setattr(m2_api, "MFA_MODEL", "test-acoustic-model")
    sample_id = f"demo_{request_id[:12]}"

    def failed_record(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[1] == "prepare-corpus":
            corpus = Path(args[args.index("--output") + 1])
            corpus.mkdir()
            manifest = {
                "samples": [
                    {
                        "sample_id": sample_id,
                        "speaker_id": "speaker",
                        "audio": {
                            "output_wav": "x.wav",
                            "output_sha256": "0",
                            "output_duration_s": 2.0,
                        },
                    }
                ]
            }
            (corpus / "corpus_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (corpus / "x.wav").write_bytes(b"")
        if args[1] == "validate-corpus":
            return subprocess.CompletedProcess(args, 0, '{"ok": true}', "")
        if args[1] == "align-mfa":
            out = Path(args[args.index("--output") + 1]) / "json"
            out.mkdir(parents=True)
            record = {
                "sample_id": sample_id,
                "alignment_metadata": {"status": "failed"},
                "quality_flags": [{"code": "no_textgrid_produced"}],
            }
            (out / f"{sample_id}.json").write_text(json.dumps(record), encoding="utf-8")
            raise HTTPException(status_code=422, detail="asa-m2 failed: error: one or more samples")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(m2_api, "run_cli", failed_record)
    detail = _align(work, request_id, "the quick brown fox", 2.0).detail
    assert isinstance(detail, dict) and detail["code"] == "transcript_mismatch"
    assert detail["quality_flags"] == [{"code": "no_textgrid_produced"}]


def _words_record(text: str, times: list[tuple[float, float]]) -> dict:
    """A minimal M2 record: one token and one word interval per whitespace word of ``text``."""
    tokens, words, start = [], [], 0
    for index, (word, (first, last)) in enumerate(zip(text.split(), times, strict=True)):
        start = text.index(word, start)
        tokens.append(
            {"word_index": index, "original_span": {"start": start, "end": start + len(word)}}
        )
        words.append(
            {"word_index": index, "label_role": "word", "start_time": first, "end_time": last}
        )
        start += len(word)
    return {"tokens": tokens, "word_alignments": words}


def test_sentence_segments_cut_in_the_middle_of_the_pause() -> None:
    text = "For the twentieth time. Will we? God bless 'em!"
    times = [(0.1, 0.3), (0.3, 0.4), (0.4, 0.9), (0.9, 1.2), (1.6, 1.8), (1.8, 2.0)]
    times += [(2.6, 2.8), (2.8, 3.1), (3.1, 3.3)]
    segments = m2_api.sentence_segments(text, _words_record(text, times), 3.5)
    assert segments == [
        {"text": "For the twentieth time.", "start": 0.0, "end": 1.4},
        {"text": "Will we?", "start": 1.4, "end": 2.3},
        {"text": "God bless 'em!", "start": 2.3, "end": 3.5},
    ]


def test_sentence_segments_keep_one_sentence_and_trailing_punctuation_whole() -> None:
    one = "the quick brown fox."
    record = _words_record(one, [(0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)])
    assert m2_api.sentence_segments(one, record, 1.0) == []
    # A stray "." after the last sentence has no word of its own and stays with it.
    two = "Hello there. Good bye. ."
    record = _words_record(
        "Hello there. Good bye.", [(0.1, 0.4), (0.5, 0.8), (1.2, 1.5), (1.6, 1.9)]
    )
    segments = m2_api.sentence_segments(two, record, 2.0)
    assert [s["text"] for s in segments] == ["Hello there.", "Good bye. ."]
    assert [s["end"] for s in segments] == [1.0, 2.0]


def test_m2_aligns_each_sentence_of_a_long_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    request_id = "4" * 32
    monkeypatch.setattr(m2_api, "WORK_ROOT", work)
    monkeypatch.setattr(m2_api, "MFA_MODEL", "test-acoustic-model")
    text = "Hello there. Good bye."
    times = {"Hello there.": [(0.1, 0.4), (0.5, 0.8)], "Good bye.": [(1.2, 1.5), (1.6, 1.9)]}
    times[text] = times["Hello there."] + times["Good bye."]
    aligned: list[list[str]] = []

    def fake_m2(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        import csv
        import shutil

        if args[1] == "prepare-corpus":
            manifest = Path(args[args.index("--manifest") + 1])
            corpus = Path(args[args.index("--output") + 1])
            corpus.mkdir()
            samples = []
            for row in csv.DictReader(manifest.open(encoding="utf-8")):
                shutil.copy(row["audio_path"], corpus / f"{row['sample_id']}.wav")
                with wave.open(row["audio_path"]) as wav:
                    duration = wav.getnframes() / wav.getframerate()
                samples.append(
                    {
                        "sample_id": row["sample_id"],
                        "speaker_id": row["speaker_id"],
                        "text": row["reference_text"],
                        "audio": {
                            "output_wav": f"{row['sample_id']}.wav",
                            "output_sha256": "0",
                            "output_duration_s": duration,
                        },
                    }
                )
            (corpus / "corpus_manifest.json").write_text(
                json.dumps({"samples": samples}), encoding="utf-8"
            )
        if args[1] == "validate-corpus":
            return subprocess.CompletedProcess(args, 0, '{"ok": true}', "")
        if args[1] == "align-mfa":
            corpus = Path(args[args.index("--corpus") + 1])
            out = Path(args[args.index("--output") + 1]) / "json"
            out.mkdir(parents=True)
            samples = json.loads((corpus / "corpus_manifest.json").read_text(encoding="utf-8"))
            aligned.append([s["text"] for s in samples["samples"]])
            for sample in samples["samples"]:
                record = {
                    "sample_id": sample["sample_id"],
                    "alignment_metadata": {"status": "success"},
                    **_words_record(sample["text"], times[sample["text"]]),
                }
                (out / f"{sample['sample_id']}.json").write_text(json.dumps(record), "utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(m2_api, "run_cli", fake_m2)
    result = asyncio.run(
        m2_api.align(
            request_id=request_id,
            transcript=text,
            speaker_id="speaker",
            audio=_wav_upload(seconds=2.0),
        )
    )
    assert aligned == [[text], ["Hello there.", "Good bye."]]
    segments = result["segments"]
    # Each sentence is one half of the 2 s recording, cut 0.12 s wider where audio allows;
    # offset_seconds is where its clip starts.
    assert [(s["text"], s["offset_seconds"]) for s in segments] == [
        ("Hello there.", 0.0),
        ("Good bye.", 0.88),
    ]
    assert [(s["sentence_start_seconds"], s["sentence_end_seconds"]) for s in segments] == [
        (0.0, 1.0),
        (1.0, 2.0),
    ]
    assert [s["pad_left_seconds"] for s in segments] == [0.0, 0.12]
    for segment in segments:
        with wave.open(segment["canonical_audio_path"]) as wav:
            assert wav.getnframes() == 17_920  # 1.12 s
    assert result["m2_record_source"] == "sentence_segments"
    assert len({s["m2_corpus_manifest_path"] for s in segments}) == 1
    assert result["segments_corpus_manifest_path"] == segments[0]["m2_corpus_manifest_path"]

"""Serving tier 1: persistent M3 model, M4 batch + L1 calibration, sentence splitting, MFA worker.

Runs with apps/services/requirements-dev.txt only: the asa_m3 / asa_m4 / MFA code the services
load in process is replaced by fakes at the services' seams.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
import types
import urllib.request
import wave
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi import HTTPException
from starlette.datastructures import UploadFile

from apps.services import common, m2_api, m3_api, m4_api

# ---- sentence splitting -------------------------------------------------------------------


def _words_record(text: str, times: list[tuple[float, float]]) -> dict:
    """One token and one word interval per whitespace word of ``text``."""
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


def _even_times(n: int, step: float = 0.4, pauses: dict[int, float] | None = None) -> list:
    """``n`` words of 0.3 s, 0.1 s apart, with longer gaps before the given word indices."""
    times, t = [], 0.1
    for k in range(n):
        t += (pauses or {}).get(k, 0.0)
        times.append((round(t, 4), round(t + step - 0.1, 4)))
        t += step
    return times


def test_abbreviations_initials_and_decimals_do_not_end_a_sentence() -> None:
    text = "Dr. Smith went to the U.S. at 3.5 p.m. He met J. K. Rowling, e.g. at home."
    times = _even_times(len(text.split()), pauses={9: 0.6})
    segments = m2_api.sentence_segments(text, _words_record(text, times), 8.0)
    assert [s["text"] for s in segments] == [
        "Dr. Smith went to the U.S. at 3.5 p.m.",
        "He met J. K. Rowling, e.g. at home.",
    ]


def test_maybe_final_abbreviation_ends_a_sentence_before_a_capital() -> None:
    text = "We moved to the U.S. Then we stayed."
    segments = m2_api.sentence_segments(text, _words_record(text, _even_times(8)), 4.0)
    assert [s["text"] for s in segments] == ["We moved to the U.S.", "Then we stayed."]


def test_multi_dot_abbreviations_do_not_end_a_sentence_before_lowercase() -> None:
    text = "A Ph.D. student was in the U.S.A. today and a B.Sc. holder from D.C. too."
    record = _words_record(text, _even_times(len(text.split())))
    assert [s for s in m2_api._sentence_spans(text) if s[0] < s[1]] == [(0, len(text))]
    assert m2_api.sentence_segments(text, record, 6.0) == []  # one sentence: no cuts


def test_multi_dot_abbreviation_ends_a_sentence_before_a_capital() -> None:
    text = "She finished her Ph.D. Then she moved to the U.S.A. We followed."
    times = _even_times(len(text.split()), pauses={4: 0.6, 10: 0.6})
    segments = m2_api.sentence_segments(text, _words_record(text, times), 8.0)
    assert [s["text"] for s in segments] == [
        "She finished her Ph.D.",
        "Then she moved to the U.S.A.",
        "We followed.",
    ]


def test_long_unpunctuated_transcript_is_split_at_pauses() -> None:
    words = [f"w{k}" for k in range(60)]
    text = " ".join(words)
    # Real pauses after words 17 and 41 (cut before 18 and 42); even split points are 20, 40.
    times = _even_times(60, pauses={18: 0.5, 42: 0.5})
    segments = m2_api.sentence_segments(text, _words_record(text, times), times[-1][1] + 0.2)
    assert [s["text"] for s in segments] == [
        " ".join(words[:18]),
        " ".join(words[18:42]),
        " ".join(words[42:]),
    ]
    assert all(len(s["text"].split()) <= 25 for s in segments)
    # each cut is the middle of the pause it uses
    assert segments[0]["end"] == round((times[17][1] + times[18][0]) / 2, 4)


def test_short_unpunctuated_transcript_stays_whole() -> None:
    text = " ".join(f"w{k}" for k in range(12))
    assert m2_api.sentence_segments(text, _words_record(text, _even_times(12)), 5.0) == []


def test_padded_clip_stays_inside_the_recording() -> None:
    first = m2_api.padded_clip({"start": 0.0, "end": 1.4}, 3.5)
    middle = m2_api.padded_clip({"start": 1.4, "end": 2.3}, 3.5)
    last = m2_api.padded_clip({"start": 2.3, "end": 3.5}, 3.5)
    assert (first["clip_start_seconds"], first["clip_end_seconds"]) == (0.0, 1.52)
    assert (middle["clip_start_seconds"], middle["clip_end_seconds"]) == (1.28, 2.42)
    assert (last["clip_start_seconds"], last["clip_end_seconds"]) == (2.18, 3.5)
    assert [c["pad_left_seconds"] for c in (first, middle, last)] == [0.0, 0.12, 0.12]


def _phone(index: int, word: int, start: float, end: float, label: str = "AH") -> dict:
    return {
        "phone_index": index,
        "interval_index": index,
        "word_index": word,
        "canonical_phone_index": index,
        "aligned_label": label,
        "canonical_target_phone": label,
        "label_role": "phone",
        "start_time": start,
        "end_time": end,
    }


def test_alignment_is_clamped_to_the_sentence_inside_its_padded_clip() -> None:
    record = {
        "word_alignments": [
            {"word_index": 0, "label_role": "word", "start_time": 0.05, "end_time": 0.9}
        ],
        "phone_alignments": [
            {"label_role": "silence", "start_time": 0.0, "end_time": 0.05},
            _phone(0, 0, 0.05, 0.5),
            _phone(1, 0, 0.5, 0.9),
            _phone(2, 0, 1.3, 1.4),  # wholly in the padding: kept, never dropped
        ],
    }
    clamped = m2_api._clamped(record, 0.12, 1.12)
    phones = clamped["phone_alignments"]
    assert phones[0] == record["phone_alignments"][0]  # silence untouched
    assert (phones[1]["start_time"], phones[1]["end_time"]) == (0.12, 0.5)
    assert phones[2] == record["phone_alignments"][2]
    assert (phones[3]["start_time"], phones[3]["end_time"]) == (1.3, 1.4)
    assert clamped["word_alignments"][0]["start_time"] == 0.12
    inside = {"word_alignments": [], "phone_alignments": [_phone(0, 0, 0.2, 0.4)]}
    assert m2_api._clamped(inside, 0.12, 1.12) is inside


# ---- MFA worker port and retry ------------------------------------------------------------


@pytest.fixture
def _no_worker(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(m2_api, "ensure_mfa_worker", lambda: calls.append("ensure"))
    monkeypatch.setattr(m2_api, "restart_mfa_worker", lambda: calls.append("restart"))
    return calls


def _wav_upload(seconds: float = 2.0) -> UploadFile:
    content = BytesIO()
    with wave.open(content, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(b"\0\0" * int(16_000 * seconds))
    return UploadFile(filename="recording.wav", file=BytesIO(content.getvalue()))


def _fake_m2(align_failures: list[str], seen: list[list[str]]) -> Any:
    """asa-m2 stand-in: a working prepare/validate; align-mfa fails with the queued messages."""

    def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[1] == "prepare-corpus":
            corpus = Path(args[args.index("--output") + 1])
            corpus.mkdir()
            manifest = {
                "samples": [
                    {
                        "sample_id": "demo_" + "5" * 12,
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
            seen.append(args)
            out = Path(args[args.index("--output") + 1])
            assert not out.exists(), "a retry starts from an empty output directory"
            out.mkdir(parents=True)
            if align_failures:
                raise HTTPException(status_code=422, detail=align_failures.pop(0))
            raise HTTPException(status_code=599, detail="aligned")
        return subprocess.CompletedProcess(args, 0, "", "")

    return run


UNREACHABLE = (
    "asa-m2 failed: error: MFA worker at http://127.0.0.1:8765/health is not reachable: "
    "[Errno 111] Connection refused"
)


def _run_align(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> HTTPException:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(m2_api, "WORK_ROOT", work)
    monkeypatch.setattr(m2_api, "MFA_MODEL", "test-acoustic-model")
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            m2_api.align(
                request_id="5" * 32,
                transcript="short transcript",
                speaker_id="speaker",
                audio=_wav_upload(),
            )
        )
    return error.value


def test_m2_restarts_a_dead_worker_and_retries_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _no_worker: list[str]
) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(m2_api, "run_cli", _fake_m2([UNREACHABLE], seen))
    assert _run_align(tmp_path, monkeypatch).detail == "aligned"
    assert len(seen) == 2
    assert _no_worker == ["ensure", "restart"]


def test_m2_retries_a_dead_worker_only_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _no_worker: list[str]
) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(m2_api, "run_cli", _fake_m2([UNREACHABLE, UNREACHABLE], seen))
    error = _run_align(tmp_path, monkeypatch)
    assert error.status_code == 422 and "is not reachable" in str(error.detail)
    assert len(seen) == 2 and _no_worker == ["ensure", "restart"]


def test_m2_does_not_retry_other_alignment_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _no_worker: list[str]
) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(m2_api, "run_cli", _fake_m2(["asa-m2 failed: bad dictionary"], seen))
    assert "bad dictionary" in str(_run_align(tmp_path, monkeypatch).detail)
    assert len(seen) == 1 and _no_worker == ["ensure"]


def test_m2_points_asa_m2_at_a_configured_worker_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _no_worker: list[str]
) -> None:
    seen: list[list[str]] = []
    fake = _fake_m2([], seen)
    texts: list[str] = []

    def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[1] == "align-mfa":  # read now: a failed request removes its workspace
            config = args[[i for i, a in enumerate(args) if a == "--config"][-1] + 1]
            texts.append(Path(config).read_text(encoding="utf-8"))
        return fake(args, **kwargs)

    monkeypatch.setattr(m2_api, "MFA_WORKER_PORT", 9876)
    monkeypatch.setattr(m2_api, "run_cli", run)
    _run_align(tmp_path, monkeypatch)
    configs = [Path(seen[0][i + 1]) for i, a in enumerate(seen[0]) if a == "--config"]
    assert [p.name for p in configs] == ["default.yaml", "m2_service.yaml", "mfa_worker.yaml"]
    assert "worker_url: http://127.0.0.1:9876" in texts[0]


def test_m2_starts_the_worker_on_the_configured_port(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[list[str]] = []

    class FakeProcess:
        def __init__(self, args: list[str]) -> None:
            started.append(args)

        def poll(self) -> None:
            return None

    monkeypatch.setattr(m2_api, "MFA_WORKER_PORT", 9876)
    monkeypatch.setattr(m2_api, "MFA_MODEL", "english_us_arpa")
    monkeypatch.setattr(m2_api, "_worker", None)
    monkeypatch.setattr(m2_api.shutil, "which", lambda name: f"/opt/mfa/bin/{name}")
    monkeypatch.setattr(m2_api.subprocess, "Popen", FakeProcess)
    answers = iter([False, True])
    monkeypatch.setattr(m2_api, "_worker_answers", lambda: next(answers))
    monkeypatch.setattr(m2_api.time, "sleep", lambda _: None)
    m2_api.ensure_mfa_worker()
    assert started[0][started[0].index("--port") + 1] == "9876"


# ---- MFA worker: /health answers while an alignment runs ----------------------------------

_MFA_MODULES = (
    "_kalpy.matrix",
    "_kalpy.util",
    "kalpy.aligner",
    "kalpy.data",
    "kalpy.decoder.training_graphs",
    "kalpy.feat.cmvn",
    "kalpy.feat.fmllr",
    "kalpy.fstext.lexicon",
    "kalpy.gmm.data",
    "kalpy.utterance",
    "montreal_forced_aligner._version",
    "montreal_forced_aligner.corpus.classes",
    "montreal_forced_aligner.data",
    "montreal_forced_aligner.dictionary.mixins",
    "montreal_forced_aligner.models",
    "montreal_forced_aligner.online.alignment",
    "montreal_forced_aligner.textgrid",
    "montreal_forced_aligner.tokenization.simple",
)


def _stub(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__["__getattr__"] = lambda attr: type(attr, (), {})
    return module


@pytest.fixture
def mfa_worker(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """apps/services/mfa_worker.py imported with MFA/kalpy replaced by empty stand-ins."""
    for name in _MFA_MODULES:
        monkeypatch.setitem(sys.modules, name, _stub(name))
    sys.modules["montreal_forced_aligner._version"].__dict__["version"] = "test"
    monkeypatch.delitem(sys.modules, "apps.services.mfa_worker", raising=False)
    import apps.services.mfa_worker as worker

    return worker


def test_mfa_worker_health_answers_while_an_alignment_runs(
    mfa_worker: types.ModuleType, tmp_path: Path
) -> None:
    started, release = threading.Event(), threading.Event()
    running: list[int] = []

    class SlowAligner:
        name = "english_us_arpa"

        def align_corpus(self, *args: object) -> dict:
            running.append(1)
            assert len(running) == 1, "alignments must not overlap"
            started.set()
            release.wait(timeout=10)
            running.pop()
            return {"textgrids": {}, "failed": {}}

    server = mfa_worker.make_server(SlowAligner(), 0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    body = json.dumps(
        {
            "corpus_dir": "c",
            "dictionary": "d",
            "output_dir": str(tmp_path),
            "beam": 10,
            "retry_beam": 40,
        }
    ).encode()
    replies: list[dict] = []

    def post() -> None:
        request = urllib.request.Request(f"http://127.0.0.1:{port}/align", data=body)
        with urllib.request.urlopen(request, timeout=20) as response:
            replies.append(json.loads(response.read()))

    try:
        posts = [threading.Thread(target=post) for _ in range(2)]
        for thread in posts:
            thread.start()
        assert started.wait(timeout=5)
        begin = time.monotonic()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            assert json.loads(response.read())["ready"] is True
        assert time.monotonic() - begin < 1.0
        release.set()
        for thread in posts:
            thread.join(timeout=20)
        assert len(replies) == 2 and all("duration_seconds" in r for r in replies)
    finally:
        release.set()
        server.shutdown()
        server.server_close()


# ---- M3: the model is loaded once per process ---------------------------------------------


class FakePredictor:
    """Writes the M3 JSON+NPZ pair the service reads back, like asa_m3's predictor."""

    def __init__(self) -> None:
        self.calls = 0
        self.lock = threading.Lock()
        self.active = 0

    def describe(self) -> dict:
        return {"device": "cpu", "dtype": "float32", "temperature": 1.0}

    def warm_up(self) -> None:
        raise AssertionError("warm-up is off in these tests")

    def predict_many(self, samples: list, speaker_id: Any, output_dir: Path, manifest: Path):
        with self.lock:
            self.active += 1
            assert self.active == 1
            self.calls += 1
            time.sleep(0.01)
            for _, sample_id in samples:
                scores = np.full((3, 40), 1 / 40, dtype=np.float32)
                np.savez(
                    output_dir / f"{sample_id}.m3.npz",
                    posteriors=scores,
                    decoded_phones=np.array(["AH"]),
                    frame_centers_seconds=np.array([0.01, 0.03, 0.05]),
                )
                metadata = {
                    "kind": "asa_m3_phone_posteriors",
                    "sample_id": sample_id,
                    "scores_file": f"{sample_id}.m3.npz",
                    "scores_key": "posteriors",
                    "frame_timing_key": "frame_centers_seconds",
                    "num_frames": 3,
                    "class_order": ["<blank>", "AH"] + [f"P{i}" for i in range(38)],
                }
                (output_dir / f"{sample_id}.m3.json").write_text(json.dumps(metadata), "utf-8")
            self.active -= 1


@pytest.fixture
def m3_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[list[int], Path]:
    work = tmp_path / "work"
    run = work / ("a" * 32)
    run.mkdir(parents=True)
    for name in ("s1.wav", "s2.wav", "corpus_manifest.json"):
        (run / name).write_bytes(b"x")
    monkeypatch.setattr(common, "WORK_ROOT", work.resolve())
    monkeypatch.setattr(m3_api, "readiness", lambda: [])
    monkeypatch.setattr(m3_api, "_predictor", None)
    monkeypatch.setattr(m3_api, "_load_error", None, raising=False)
    monkeypatch.setenv("ASA_M3_WARMUP", "0")
    loads: list[int] = []
    predictor = FakePredictor()

    def load() -> FakePredictor:
        loads.append(1)
        time.sleep(0.05)  # a slow load: concurrent first requests must wait, not load again
        return predictor

    monkeypatch.setattr(m3_api, "_load_predictor", load)
    return loads, run


def _m3_batch(run: Path, *samples: str) -> m3_api.PredictBatchRequest:
    return m3_api.PredictBatchRequest(
        request_id="a" * 32,
        m2_corpus_manifest_path=str(run / "corpus_manifest.json"),
        samples=[
            m3_api.BatchSample(sample_id=s, canonical_audio_path=str(run / f"{s}.wav"))
            for s in samples
        ],
    )


def test_m3_loads_the_model_once_for_many_requests(
    m3_service: tuple[list[int], Path],
) -> None:
    loads, run = m3_service
    first = m3_api.predict_batch(_m3_batch(run, "s1", "s2"))
    second = m3_api.predict_batch(_m3_batch(run, "s1"))
    assert loads == [1]
    assert [r["sample_id"] for r in first["results"]] == ["s1", "s2"]
    assert second["results"][0]["metadata"]["num_frames"] == 3
    health = m3_api.health()
    assert health["model_loaded"] is True and health["model"]["dtype"] == "float32"


def test_m3_concurrent_first_requests_share_one_load(
    m3_service: tuple[list[int], Path],
) -> None:
    loads, run = m3_service
    errors: list[BaseException] = []

    def call() -> None:
        try:
            m3_api.predict_batch(_m3_batch(run, "s1"))
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=call) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert errors == [] and loads == [1]


def test_m3_reports_a_model_that_cannot_load(
    m3_service: tuple[list[int], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, run = m3_service

    def broken() -> None:
        raise ValueError("Checkpoint class ordering differs")

    monkeypatch.setattr(m3_api, "_load_predictor", broken)
    with pytest.raises(HTTPException) as error:
        m3_api.predict_batch(_m3_batch(run, "s1"))
    assert error.value.status_code == 503 and "class ordering" in str(error.value.detail)
    assert m3_api.health()["model_loaded"] is False


def test_m3_is_ready_before_any_load_was_attempted(m3_service: tuple[list[int], Path]) -> None:
    health = m3_api.health()
    assert health["ready"] is True and health["model_loaded"] is False


@pytest.mark.parametrize(
    "error", [ValueError("class ordering"), RuntimeError("CUDA out of memory"), KeyError("audio")]
)
def test_m3_health_is_not_ready_after_a_failed_preload(
    m3_service: tuple[list[int], Path], monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def broken() -> None:
        raise error

    monkeypatch.setattr(m3_api, "_load_predictor", broken)
    m3_api._preload()
    health = m3_api.health()
    assert health["ready"] is False and health["model_loaded"] is False
    assert len(health["missing"]) == 1 and str(error) in health["missing"][0]


def test_m3_failed_warm_up_is_a_503_and_not_ready(
    m3_service: tuple[list[int], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, run = m3_service

    class NoWarmUp:
        def warm_up(self) -> None:
            raise RuntimeError("warm-up ran out of memory")

    monkeypatch.setenv("ASA_M3_WARMUP", "1")
    monkeypatch.setattr(m3_api, "_load_predictor", NoWarmUp)
    with pytest.raises(HTTPException) as error:
        m3_api.predict_batch(_m3_batch(run, "s1"))
    assert error.value.status_code == 503 and "warm-up" in str(error.value.detail)
    assert m3_api.health()["ready"] is False


def test_m3_request_retries_a_failed_load_and_restores_readiness(
    m3_service: tuple[list[int], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, run = m3_service
    working = m3_api._load_predictor

    def broken() -> None:
        raise OSError("disk read failed")

    monkeypatch.setattr(m3_api, "_load_predictor", broken)
    m3_api._preload()
    assert m3_api.health()["ready"] is False
    monkeypatch.setattr(m3_api, "_load_predictor", working)
    m3_api.predict_batch(_m3_batch(run, "s1"))
    health = m3_api.health()
    assert health["ready"] is True and health["missing"] == [] and health["model_loaded"] is True


# ---- M4: batch endpoint and calibration by speaker L1 -------------------------------------


@pytest.fixture
def m4_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list]:
    work = tmp_path / "work"
    run = work / ("c" * 32)
    run.mkdir(parents=True)
    for sample in ("s1", "s2", "s3"):
        for suffix in (".json", ".m3.json", ".m3.npz"):
            (run / f"{sample}{suffix}").write_text("{}", encoding="utf-8")
    for name in ("vn", "other", "default"):
        (tmp_path / f"cal_{name}.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(common, "WORK_ROOT", work.resolve())
    monkeypatch.setattr(m4_api, "_m4_available", lambda: True)
    phone_to_id = tmp_path / "phone_to_id.json"
    phone_to_id.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(m4_api, "PHONE_TO_ID", phone_to_id)
    monkeypatch.delenv("ASA_M4_CALIBRATION_PATH", raising=False)
    monkeypatch.delenv("ASA_M4_CALIBRATION_MAP", raising=False)
    calls: list[tuple[str, object]] = []

    def fake_read(path: Path) -> tuple[dict, str]:
        calls.append(("inspect", path.name))
        if path.name == "broken.json":
            raise ValueError("Not an M4 calibration artifact")
        return {"calibration_version": path.stem, "scoped": False, "scope": {}}, path.stem

    def fake_analyze(m2: Path, m3: Path, scores: Path, output: Path, calibration: Any) -> dict:
        calls.append(("analyze", calibration))
        return {
            "sample_id": m2.stem,
            "kind": "asa_m4_mdd_result",
            "calibration": {"calibration_version": calibration},
        }

    monkeypatch.setattr(m4_api, "_read_calibration", fake_read)
    monkeypatch.setattr(m4_api, "_run_analysis", fake_analyze)
    m4_api._INSPECTION_CACHE.clear()
    m4_api._ARTIFACT_CACHE.clear()
    return run, calls


def _item(run: Path, sample: str, speaker_l1: str | None = None) -> dict:
    return {
        "sample_id": sample,
        "m2_json_path": str(run / f"{sample}.json"),
        "m3_json_path": str(run / f"{sample}.m3.json"),
        "m3_scores_path": str(run / f"{sample}.m3.npz"),
        "speaker_l1": speaker_l1,
    }


def _use_map(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ASA_M4_CALIBRATION_PATH", str(tmp_path / "cal_default.json"))
    mapping = {
        "vn": str(tmp_path / "cal_vn.json"),
        "non_vn_other": str(tmp_path / "cal_other.json"),
    }
    monkeypatch.setenv("ASA_M4_CALIBRATION_MAP", json.dumps(mapping))


def test_m4_batch_matches_single_analyses_in_order(m4_service: tuple[Path, list]) -> None:
    run, calls = m4_service
    items = [_item(run, s) for s in ("s3", "s1", "s2")]
    batch = m4_api.analyze_batch(
        m4_api.AnalyzeBatchRequest(request_id="c" * 32, items=items)  # type: ignore[arg-type]
    )
    singles = [m4_api.analyze(m4_api.AnalyzeRequest(request_id="c" * 32, **i)) for i in items]
    assert batch["results"] == singles
    assert [r["sample_id"] for r in batch["results"]] == ["s3", "s1", "s2"]
    assert [r["m4_json_path"].rsplit("/", 1)[-1].rsplit("\\", 1)[-1] for r in singles] == [
        "s3.m4.json",
        "s1.m4.json",
        "s2.m4.json",
    ]


def test_m4_batch_checks_every_item_before_running_any(m4_service: tuple[Path, list]) -> None:
    run, calls = m4_service
    bad = {**_item(run, "s2"), "sample_id": "../escape"}
    with pytest.raises(HTTPException) as error:
        m4_api.analyze_batch(
            m4_api.AnalyzeBatchRequest(
                request_id="c" * 32,
                items=[_item(run, "s1"), bad],  # type: ignore[list-item]
            )
        )
    assert error.value.status_code == 422 and calls == []
    with pytest.raises(HTTPException) as error:
        m4_api.analyze_batch(m4_api.AnalyzeBatchRequest(request_id="c" * 32, items=[]))
    assert error.value.status_code == 422


@pytest.mark.parametrize(
    ("speaker_l1", "artifact"),
    [("vn", "cal_vn"), ("VN", "cal_vn"), ("es", "cal_other"), (None, "cal_default")],
)
def test_m4_picks_the_calibration_of_the_speaker_l1(
    m4_service: tuple[Path, list],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    speaker_l1: str | None,
    artifact: str,
) -> None:
    run, calls = m4_service
    _use_map(monkeypatch, tmp_path)
    result = m4_api.analyze(
        m4_api.AnalyzeRequest(request_id="c" * 32, **_item(run, "s1", speaker_l1))
    )
    assert result["result"]["calibration"]["calibration_version"] == artifact


def test_m4_batch_applies_the_request_l1_to_items_without_one(
    m4_service: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run, calls = m4_service
    _use_map(monkeypatch, tmp_path)
    batch = m4_api.analyze_batch(
        m4_api.AnalyzeBatchRequest(
            request_id="c" * 32,
            speaker_l1="vn",
            items=[_item(run, "s1"), _item(run, "s2", "fr")],  # type: ignore[list-item]
        )
    )
    versions = [r["result"]["calibration"]["calibration_version"] for r in batch["results"]]
    assert versions == ["cal_vn", "cal_other"]
    assert [c for c in calls if c[0] == "inspect"].count(("inspect", "cal_vn.json")) == 1


def test_m4_without_other_entry_falls_back_to_the_default_artifact(
    m4_service: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run, _ = m4_service
    monkeypatch.setenv("ASA_M4_CALIBRATION_PATH", str(tmp_path / "cal_default.json"))
    monkeypatch.setenv("ASA_M4_CALIBRATION_MAP", json.dumps({"vn": str(tmp_path / "cal_vn.json")}))
    result = m4_api.analyze(m4_api.AnalyzeRequest(request_id="c" * 32, **_item(run, "s1", "es")))
    assert result["result"]["calibration"]["calibration_version"] == "cal_default"


def test_m4_health_reports_every_calibration_artifact(
    m4_service: tuple[Path, list], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_map(monkeypatch, tmp_path)
    health = m4_api.health()
    assert health["ready"] is True
    artifacts = health["calibration_map"]["artifacts"]
    assert {k: v["status"] for k, v in artifacts.items()} == {
        "vn": "loaded",
        "non_vn_other": "loaded",
    }
    (tmp_path / "broken.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("ASA_M4_CALIBRATION_MAP", json.dumps({"vn": str(tmp_path / "broken.json")}))
    health = m4_api.health()
    assert health["ready"] is False
    assert any("ASA_M4_CALIBRATION_MAP[vn] is invalid" in m for m in health["missing"])
    monkeypatch.setenv("ASA_M4_CALIBRATION_MAP", "[1, 2]")
    health = m4_api.health()
    assert health["ready"] is False and health["calibration_map"]["status"] == "invalid"


def test_m4_health_without_a_map_is_unchanged(m4_service: tuple[Path, list]) -> None:
    assert "calibration_map" not in m4_api.health()


# ---- A3 guards ------------------------------------------------------------------------------


def test_v3_checkpoint_without_model_revision_names_the_revision_to_set(monkeypatch) -> None:
    monkeypatch.setattr(m3_api, "REVISION_FROM_ENV", "")
    monkeypatch.setattr(m3_api, "ENCODER_REVISION", m3_api.PINNED_REVISION)
    espeak = {"resolved_model_revision": m3_api.V3_ESPEAK_REVISION}
    message = m3_api._revision_mismatch(espeak)
    assert message is not None
    assert "ASA_M3_MODEL_REVISION=2c733782da5604684829819a5eb744c193fe9398" in message
    assert "eSpeak" in message and "not set" in message
    # the frozen XLS-R checkpoints (7c19bf8) keep the default revision without a message
    assert m3_api._revision_mismatch({"resolved_model_revision": m3_api.PINNED_REVISION}) is None
    # a wrong explicit revision is named too
    monkeypatch.setattr(m3_api, "REVISION_FROM_ENV", "deadbeef")
    monkeypatch.setattr(m3_api, "ENCODER_REVISION", "deadbeef")
    message = m3_api._revision_mismatch(espeak)
    assert message is not None and "ASA_M3_MODEL_REVISION=deadbeef does not match" in message
    monkeypatch.setattr(m3_api, "ENCODER_REVISION", m3_api.V3_ESPEAK_REVISION)
    assert m3_api._revision_mismatch(espeak) is None


def test_calibration_that_keeps_changing_is_a_503_not_a_recursion(tmp_path, monkeypatch) -> None:
    path = tmp_path / "calibration.json"
    path.write_text("{}", "utf-8")
    calls: list[int] = []

    def inspect(p: Path) -> dict:
        calls.append(1)
        return {"status": "loaded"}  # validated, but never the version on disk at lookup

    monkeypatch.setattr(m4_api, "_inspect_calibration", inspect)
    monkeypatch.setattr(m4_api, "_ARTIFACT_CACHE", {})
    with pytest.raises(HTTPException) as caught:
        m4_api._loaded_artifact(path)
    assert caught.value.status_code == 503
    assert "kept changing" in str(caught.value.detail)
    assert len(calls) == m4_api.ARTIFACT_LOAD_ATTEMPTS == 3


def test_service_espeak_revision_matches_the_m3_package() -> None:
    artifacts = pytest.importorskip("asa_m3.artifacts")
    assert m3_api.V3_ESPEAK_REVISION == artifacts.V3_ESPEAK_REVISION
    assert m3_api.PINNED_REVISION == artifacts.XLSR_REVISION

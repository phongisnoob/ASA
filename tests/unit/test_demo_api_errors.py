from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf

from apps.demo import app


def _client(status: int, body: object) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(status, json=body)))


def test_api_error_with_user_message_shows_only_that_message() -> None:
    body = {"detail": {"code": "transcript_mismatch", "message": "Audio does not match."}}
    with pytest.raises(RuntimeError) as error, _client(422, body) as client:
        app._api_json(client, "http://m2-api:8000/v1/align")
    assert str(error.value) == "Audio does not match."


def test_api_error_without_user_message_keeps_the_technical_detail() -> None:
    body = {"detail": "M3 is not ready"}
    with pytest.raises(RuntimeError) as error, _client(503, body) as client:
        app._api_json(client, "http://m3-api:8000/v1/predict")
    assert "predict returned HTTP 503" in str(error.value)
    assert "M3 is not ready" in str(error.value)


def test_demo_accepts_150_words_and_rejects_151() -> None:
    assert app.validate_transcript(" ".join(["word"] * 150))[0]
    ok, message = app.validate_transcript(" ".join(["word"] * 151))
    assert not ok and "150 words" in message


def test_demo_accepts_a_90_second_recording_and_rejects_longer(tmp_path: Path) -> None:
    ok_wav, long_wav = tmp_path / "ok.wav", tmp_path / "long.wav"
    sf.write(ok_wav, np.zeros(90 * 16_000, dtype=np.int16), 16_000)
    sf.write(long_wav, np.zeros(91 * 16_000, dtype=np.int16), 16_000)
    assert app.validate_wav_file(ok_wav)[0]
    ok, message = app.validate_wav_file(long_wav)
    assert not ok and "90 seconds" in message

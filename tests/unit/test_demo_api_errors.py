from __future__ import annotations

import json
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


def _items(n: int) -> list[dict[str, str]]:
    return [
        {"sample_id": f"s{k}", "m2_json_path": "a", "m3_json_path": "b", "m3_scores_path": "c"}
        for k in range(n)
    ]


def test_demo_analyses_all_sentences_in_one_batch_call() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        items = json.loads(request.content)["items"]
        results = [{"sample_id": i["sample_id"], "result": {"id": i["sample_id"]}} for i in items]
        return httpx.Response(200, json={"results": results})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = app._analyze_all(client, "r" * 32, _items(3))
    assert seen == ["/v1/analyze_batch"]
    assert results == [{"id": "s0"}, {"id": "s1"}, {"id": "s2"}]


def test_demo_falls_back_to_one_call_per_sentence_without_the_batch_route() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path.endswith("analyze_batch"):
            return httpx.Response(404, json={"detail": "Not Found"})
        sample = json.loads(request.content)["sample_id"]
        return httpx.Response(200, json={"result": {"id": sample}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = app._analyze_all(client, "r" * 32, _items(2))
    assert seen == ["/v1/analyze_batch", "/v1/analyze", "/v1/analyze"]
    assert results == [{"id": "s0"}, {"id": "s1"}]


def test_demo_batch_errors_are_not_mistaken_for_a_missing_route() -> None:
    body = {"detail": "required artifact is missing: s0.m3.json"}
    with pytest.raises(RuntimeError) as error, _client(404, body) as client:
        app._analyze_all(client, "r" * 32, _items(1))
    assert "analyze_batch returned HTTP 404" in str(error.value)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (httpx.Response(200, json={"cleaned": True, "status": "removed"}), "removed"),
        (httpx.Response(200, json={"cleaned": True, "status": "absent"}), "removed"),
        (httpx.Response(202, json={"cleaned": False, "status": "scheduled"}), "scheduled"),
        (httpx.Response(500, json={"cleaned": False, "status": "failed"}), "not confirmed"),
        (httpx.Response(200, json={"cleaned": True}), "not confirmed"),  # an M2 that always said so
        (httpx.Response(502, text="<html>"), "not confirmed"),
        (httpx.ConnectError("down"), "not confirmed"),
        (httpx.InvalidURL("bad ASA_M2_API_URL"), "not confirmed"),  # not an httpx.HTTPError
    ],
)
def test_demo_says_whether_the_recording_was_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog, reply, expected
) -> None:
    wav = tmp_path / "in.wav"
    sf.write(wav, np.zeros(16_000, dtype=np.int16), 16_000)
    deleted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "DELETE":
            return httpx.Response(503, json={"detail": "M2 is not ready"})
        deleted.append(request.url.path)
        if isinstance(reply, Exception):
            raise reply
        return reply

    real_client = httpx.Client
    monkeypatch.setattr(
        app.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler))
    )
    details = app.run_live(str(wav), "hello")[-1]
    assert "M2 is not ready" in details["message"]  # the first error stays the one shown
    assert expected in details["recording_deletion"]
    assert len(deleted) == 1
    assert ("not confirmed" in caplog.text) is (expected == "not confirmed")

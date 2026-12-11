from __future__ import annotations

import httpx
import pytest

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

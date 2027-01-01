"""Network defaults of ``python apps/demo/app.py``. Gradio's launch is replaced: no server runs."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import gradio as gr
import pytest

APP = Path(__file__).resolve().parents[2] / "apps/demo/app.py"


def _launch_options(monkeypatch: pytest.MonkeyPatch, **variables: str) -> dict[str, Any]:
    """Run app.py as a script and return what it passes to ``Blocks.launch``."""
    for name in ("GRADIO_SERVER_NAME", "GRADIO_SERVER_PORT", "GRADIO_SHARE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, **options: calls.append(options))
    runpy.run_path(str(APP), run_name="__main__")
    assert len(calls) == 1
    return calls[0]


def test_direct_run_listens_on_loopback_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    options = _launch_options(monkeypatch)
    assert (options["server_name"], options["server_port"]) == ("127.0.0.1", 7860)


@pytest.mark.parametrize("value", ["", "  "])
def test_blank_server_name_keeps_loopback(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    # An empty host would make the server listen on every interface.
    assert _launch_options(monkeypatch, GRADIO_SERVER_NAME=value)["server_name"] == "127.0.0.1"


def test_explicit_server_name_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    # The container image and Compose rely on this.
    options = _launch_options(monkeypatch, GRADIO_SERVER_NAME="0.0.0.0", GRADIO_SERVER_PORT="7861")
    assert (options["server_name"], options["server_port"]) == ("0.0.0.0", 7861)


def test_no_public_share_link_even_if_the_environment_asks(monkeypatch: pytest.MonkeyPatch) -> None:
    # Gradio reads GRADIO_SHARE only when share is None; a share link bypasses the bind address.
    assert _launch_options(monkeypatch, GRADIO_SHARE="True")["share"] is False

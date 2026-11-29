from __future__ import annotations

import importlib.util
import sys
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "apps/demo/app.py"
spec = importlib.util.spec_from_file_location("asa_demo_app", APP)
assert spec and spec.loader
demo_app = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = demo_app
spec.loader.exec_module(demo_app)


def test_wav_validation_accepts_small_synthetic_pcm(tmp_path: Path) -> None:
    audio = tmp_path / "tone.wav"
    sf.write(audio, np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
    ok, message = demo_app.validate_wav_file(audio)
    assert ok, message


def test_wav_validation_rejects_non_wav(tmp_path: Path) -> None:
    bad = tmp_path / "recording.mp3"
    bad.write_bytes(b"not audio")
    ok, message = demo_app.validate_wav_file(bad)
    assert not ok
    assert "WAV" in message


def test_missing_live_input_and_example_return_graceful_messages() -> None:
    live_result = demo_app.run_live(None, None)
    assert live_result[4]["status"] == "unavailable"
    assert "Choose a WAV" in live_result[4]["message"]
    example_result = demo_app.load_configured_example()
    assert example_result[5]["status"] == "unavailable"
    assert "No permission-cleared example" in example_result[5]["message"]

"""SYNTHETIC artifacts written by the real producers. Not speech, not evidence of any quality.

The audio is a sine tone, the alignment comes from M2's fake ``mfa`` and the posteriors are built by
hand. Only the software that reads and writes the files is real.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

from asa_m3.export import export_m4
from asa_m3.inventory import PhoneInventory

ROOT = Path(__file__).resolve().parents[2]
M2_RESOURCES = ROOT / "modules/m2/src/asa_m2/resources"
PHONE_TO_ID = M2_RESOURCES / "phone_to_id.json"
FRAME_SECONDS = 0.02

MODEL_PROVENANCE = {  # the fields asa_m3.inference records
    "checkpoint_sha256": "c" * 64,
    "checkpoint_fold": 1,
    "checkpoint_seed": 42,
    "held_out_speaker": "SPK",
    "hidden_state_layer": 18,
    "resolved_model_revision": "synthetic-revision",
}


def inventory() -> PhoneInventory:
    names = ("phone_to_id.json", "id_to_phone.json", "phoneme_inventory.json")
    return PhoneInventory.load(*(M2_RESOURCES / name for name in names))


def write_tone(path: Path, seconds: float = 1.0) -> Path:
    samples = 8000 * np.sin(2 * np.pi * 440 * np.arange(round(16000 * seconds)) / 16000)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(samples.astype("<i2").tobytes())
    return path


def export_posteriors(
    audio: Path,
    output: Path,
    phone_at: Callable[[float], str | None],
    *,
    sample_id: str = "SYN001",
    speaker_id: str | None = "SPK",
    model_revision: str | None = "synthetic-revision",
    audio_provenance: dict | None = None,
    model_provenance: dict | None = MODEL_PROVENANCE,
) -> tuple[Path, Path]:
    """Run M3's exporter on posteriors that favour ``phone_at(time)`` (None: the CTC blank)."""
    phones = inventory()
    with wave.open(str(audio), "rb") as stream:
        frames = round(stream.getnframes() / stream.getframerate() / FRAME_SECONDS)
    starts = np.arange(frames) * FRAME_SECONDS
    probabilities = np.full((frames, 40), 0.1 / 39)
    for row, start in zip(probabilities, starts, strict=True):
        phone = phone_at(start + FRAME_SECONDS / 2)
        row[phones.blank_id if phone is None else phones.phone_to_id[phone]] = 0.9
    return export_m4(
        sample_id, speaker_id, audio, 16000, probabilities, starts, starts + FRAME_SECONDS,
        phones, output, "SYNTHETIC-NOT-A-MODEL", model_revision, audio_provenance,
        model_provenance,
    )  # fmt: skip


def edit_json(path: Path, **changes) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, **changes}), encoding="utf-8")


def install_fake_mfa(directory: Path) -> Path:
    """Write M2's FAKE ``mfa`` (evenly spaced phones, no speech recognition) as an executable."""
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / "fake_mfa.py"
    shutil.copyfile(ROOT / "modules/m2/tests/fixtures/fake_mfa.py", script)
    if os.name == "nt":
        executable = directory / "mfa.cmd"
        executable.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    else:
        executable = directory / "mfa"
        executable.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8"
        )
        executable.chmod(0o755)
    return executable


def m2_command(args: list[str]) -> list[str]:
    """``asa-m2 ...`` run from this checkout instead of an installed console script."""
    return [sys.executable, "-m", "asa_m2.cli", *args]

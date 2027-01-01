"""Child-interpreter probes: audio format, checkpoint summary, decoded phones, device."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tools.module_roots import REPO_ROOT, pythonpath_with

from .core import (
    AudioProbe,
)


def _probe_audio_with_m2(path: Path, interpreter: str, runner: Callable[..., Any]) -> AudioProbe:
    code = (
        "import json,sys; "
        "from asa_m2.audio.loader import probe_audio; "
        "info=probe_audio(sys.argv[1]); "
        "print(json.dumps({'format':info.format,'sample_rate':info.sample_rate,'channels':info.channels,'duration_s':info.duration_s}))"
    )
    result = runner(
        [interpreter, "-c", code, str(path.resolve())],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
        env=pythonpath_with("m2"),
    )
    if result.returncode:
        raise RuntimeError(
            result.stderr.strip()
            or result.stdout.strip()
            or f"M2 audio probe exited {result.returncode}"
        )
    values = json.loads(result.stdout)
    return AudioProbe(
        str(values["format"]),
        int(values["sample_rate"]),
        int(values["channels"]),
        float(values["duration_s"]),
    )


_CHECKPOINT_READER = r"""
import json, sys
from asa_m3.checkpoint_io import load_checkpoint_safely
state = load_checkpoint_safely(sys.argv[1])
if not isinstance(state, dict):
    raise TypeError('checkpoint root must be a mapping')
config = state.get('config')
model = config.get('model') if isinstance(config, dict) else None
keys = ('num_classes', 'class_order', 'resolved_model_revision', 'hidden_state_layer',
        'experiment_label', 'fold_id', 'seed', 'held_out_speaker', 'model_id')
summary = {key: state.get(key) for key in keys}
summary['config'] = {'model': {key: model.get(key) for key in
    ('checkpoint', 'revision', 'hidden_state_layer')} if isinstance(model, dict) else None}
print(json.dumps(summary, default=str))
"""


_DECODED_PHONES_READER = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from apps.m3_scores import M3ArtifactError, read_m3_pair
scores = Path(sys.argv[1])
try:
    print(json.dumps(read_m3_pair(scores.with_suffix('.json'), scores).decoded_phones))
except M3ArtifactError as exc:
    sys.exit(f'M3 output was refused: {exc}')
"""


def _python_for_console_script(command_path: str | None) -> str:
    if command_path:
        executable = Path(command_path)
        candidates = (executable.parent / "python.exe", executable.parent / "python")
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    return sys.executable


def _read_checkpoint(path: Path, interpreter: str, runner: Callable[..., Any]) -> dict[str, Any]:
    result = runner(
        [interpreter, "-c", _CHECKPOINT_READER, str(path.resolve())],
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            result.stderr.strip()
            or result.stdout.strip()
            or f"checkpoint reader exited {result.returncode}"
        )
    state = json.loads(result.stdout)
    if not isinstance(state, dict):
        raise TypeError("checkpoint root must be a mapping")
    return state


def _read_decoded_phones(path: Path, interpreter: str, runner: Callable[..., Any]) -> list[str]:
    result = runner(
        [interpreter, "-c", _DECODED_PHONES_READER, str(path.resolve()), str(REPO_ROOT)],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            result.stderr.strip()
            or result.stdout.strip()
            or f"M3 decoded-phones reader exited {result.returncode}"
        )
    phones = json.loads(result.stdout)
    if not isinstance(phones, list) or any(not isinstance(phone, str) for phone in phones):
        raise TypeError("M3 decoded_phones must be a list of strings")
    return phones


def _probe_device(interpreter: str, runner: Callable[..., Any]) -> str:
    code = "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"
    result = runner(
        [interpreter, "-c", code],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            result.stderr.strip()
            or result.stdout.strip()
            or f"device probe exited {result.returncode}"
        )
    device = result.stdout.strip().lower()
    if device not in {"cpu", "cuda"}:
        raise RuntimeError(f"unexpected M3 device probe result: {device!r}")
    return device

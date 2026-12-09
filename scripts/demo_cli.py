#!/usr/bin/env python
"""Run the same M2 -> M3 -> M4 CLI path as the Gradio demo.

Inputs and model artifacts are supplied by the caller. The temporary corpus and
intermediate outputs live under ``.tmp/`` and are removed unless ``--keep`` is
passed. The full JSON report is written separately to ``--output``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:  # support `python scripts/demo_cli.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.module_roots import (  # noqa: E402
    REPO_ROOT,
    make_importable,
    module_root,
    pythonpath_with,
)

# ASA_M2_ROOT / ASA_M3_ROOT / ASA_M4_ROOT override these, as in docs/development.md.
M2_ROOT = module_root("m2")
M3_ROOT = module_root("m3")
M4_ROOT = module_root("m4")
M2_SRC = M2_ROOT / "src"
M2_PHONE_TO_ID = M2_SRC / "asa_m2" / "resources" / "phone_to_id.json"
PINNED_REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"
UNCALIBRATED_NOTE = "chưa hiệu chuẩn: đây là bằng chứng, không phải kết luận đúng/sai"
MAX_AUDIO_SECONDS = 30.0
MAX_SCRIPT_CHARS = 2000
SAMPLE_ID_PREFIX = "demo_"
MANIFEST_FILENAME = "input_manifest.csv"


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


@dataclass(frozen=True)
class AudioProbe:
    format: str
    sample_rate: int
    channels: int
    duration_s: float


@dataclass
class Preflight:
    checks: list[Check] = field(default_factory=list)
    checkpoint: dict[str, Any] | None = None
    calibration: dict[str, Any] | None = None
    script_text: str | None = None
    command_paths: dict[str, str | None] = field(default_factory=dict)
    xlsr_manifest: dict[str, Any] | None = None
    audio_info: dict[str, Any] | None = None
    m3_device: str | None = None
    mfa_acoustic_model: str | None = None

    @property
    def ok(self) -> bool:
        return not any(check.status in {"THIẾU", "LỖ"} for check in self.checks)

    @property
    def exit_code(self) -> int:
        return 0 if self.ok else 2


@dataclass(frozen=True)
class Dependencies:
    which: Callable[[str], str | None] = shutil.which
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run
    audio_probe: Callable[[Path], Any] | None = None
    checkpoint_reader: Callable[[Path, str], dict[str, Any]] | None = None
    device_probe: Callable[[str], str] | None = None
    decoded_reader: Callable[[Path, str], list[str]] | None = None


class StageFailure(RuntimeError):
    def __init__(
        self,
        stage: str,
        message: str,
        *,
        command: Sequence[str] = (),
        returncode: int | None = None,
    ):
        super().__init__(message)
        self.stage = stage
        self.command = list(command)
        self.returncode = returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run M2 prepare/validate/legacy MFA, M3 predict, and M4 analyze locally."
    )
    parser.add_argument(
        "--audio", type=Path, help="input mono 16 kHz WAV, at most 30 seconds"
    )
    script_group = parser.add_mutually_exclusive_group()
    script_group.add_argument(
        "--script", help="script text (1–2000 non-whitespace characters)"
    )
    script_group.add_argument(
        "--script-file", type=Path, help="UTF-8 file containing the script"
    )
    parser.add_argument("--checkpoint", type=Path, help="M3 CTC checkpoint (.pt)")
    parser.add_argument("--xlsr-dir", type=Path, help="local pinned XLS-R directory")
    parser.add_argument(
        "--mfa-acoustic-model", help="installed MFA acoustic model name or local path"
    )
    parser.add_argument(
        "--calibration", type=Path, help="optional M4 calibration artifact JSON"
    )
    parser.add_argument(
        "--expect-layer",
        type=int,
        help="require this checkpoint hidden_state_layer, e.g. 18",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("demo_cli_result.json"),
        help="full JSON report path",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing --output file"
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="retain temporary corpus and M2/M3/M4 artifacts",
    )
    return parser


def _probe_audio_with_m2(
    path: Path, interpreter: str, runner: Callable[..., Any]
) -> AudioProbe:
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
import json, sys, torch
state = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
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
import json, sys, numpy as np
with np.load(sys.argv[1], allow_pickle=False) as arrays:
    print(json.dumps(arrays['decoded_phones'].astype(str).tolist()))
"""


def _python_for_console_script(command_path: str | None) -> str:
    if command_path:
        executable = Path(command_path)
        candidates = (executable.parent / "python.exe", executable.parent / "python")
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    return sys.executable


def _read_checkpoint(
    path: Path, interpreter: str, runner: Callable[..., Any]
) -> dict[str, Any]:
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


def _read_decoded_phones(
    path: Path, interpreter: str, runner: Callable[..., Any]
) -> list[str]:
    result = runner(
        [interpreter, "-c", _DECODED_PHONES_READER, str(path.resolve())],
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
    if not isinstance(phones, list) or any(
        not isinstance(phone, str) for phone in phones
    ):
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


def _add(checks: list[Check], name: str, status: str, detail: str) -> None:
    checks.append(Check(name, status, detail))


def _script_text(args: argparse.Namespace, checks: list[Check]) -> str | None:
    if args.script is not None:
        value = args.script
    elif args.script_file is not None:
        path = Path(args.script_file).expanduser()
        if not path.is_file():
            _add(checks, "Kịch bản", "THIẾU", f"script file not found: {path}")
            return None
        try:
            value = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            _add(
                checks, "Kịch bản", "LỖ", f"cannot read UTF-8 script file {path}: {exc}"
            )
            return None
    else:
        _add(checks, "Kịch bản", "THIẾU", "pass --script TEXT or --script-file PATH")
        return None

    if not value.strip():
        _add(checks, "Kịch bản", "LỖ", "script must contain non-whitespace text")
        return None
    if len(value) > MAX_SCRIPT_CHARS:
        _add(
            checks,
            "Kịch bản",
            "LỖ",
            f"script has {len(value)} characters; maximum is {MAX_SCRIPT_CHARS}",
        )
        return None
    _add(checks, "Kịch bản", "OK", f"{len(value.strip())} non-whitespace characters")
    return value.strip()


def _check_audio(
    path_arg: Path | None, checks: list[Check], probe: Callable[[Path], Any]
) -> dict[str, Any] | None:
    if path_arg is None:
        _add(checks, "WAV", "THIẾU", "pass --audio file.wav")
        return None
    path = Path(path_arg).expanduser()
    if not path.is_file():
        _add(checks, "WAV", "THIẾU", f"audio file not found: {path}")
        return None
    try:
        info = probe(path)
    except Exception as exc:  # noqa: BLE001 -- preflight must convert any M2 probe failure to a table row.
        _add(checks, "WAV", "LỖ", f"M2 probe_audio failed: {type(exc).__name__}: {exc}")
        return None
    data = {
        "path": str(path.resolve()),
        "format": str(info.format),
        "sample_rate_hz": int(info.sample_rate),
        "channels": int(info.channels),
        "duration_seconds": float(info.duration_s),
    }
    problems: list[str] = []
    if data["format"].upper() != "WAV":
        problems.append(f"format is {data['format']}, expected WAV")
    if data["sample_rate_hz"] != 16000:
        problems.append(
            f"sample rate is {data['sample_rate_hz']} Hz, expected 16000 Hz"
        )
    if data["channels"] != 1:
        problems.append(f"audio has {data['channels']} channels, expected mono")
    if not 0 < data["duration_seconds"] <= MAX_AUDIO_SECONDS:
        problems.append(
            f"duration is {data['duration_seconds']:g}s, expected >0 and <= {MAX_AUDIO_SECONDS:g}s"
        )
    if problems:
        _add(checks, "WAV", "LỖ", "; ".join(problems))
        return data
    _add(
        checks,
        "WAV",
        "OK",
        f"mono WAV, 16000 Hz, {data['duration_seconds']:.3f}s (M2 probe_audio)",
    )
    return data


def _check_xlsr(path_arg: Path | None, checks: list[Check]) -> dict[str, Any] | None:
    if path_arg is None:
        _add(checks, "XLS-R", "THIẾU", "pass --xlsr-dir DIRECTORY")
        return None
    root = Path(path_arg).expanduser().resolve()
    if not root.is_dir():
        _add(checks, "XLS-R", "THIẾU", f"XLS-R directory not found: {root}")
        return None
    manifest_path = root / "model_manifest.json"
    if not manifest_path.is_file():
        _add(checks, "XLS-R", "THIẾU", f"model manifest not found: {manifest_path}")
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise TypeError("manifest root must be an object")
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError) as exc:
        _add(
            checks,
            "XLS-R",
            "LỖ",
            f"cannot read model_manifest.json: {type(exc).__name__}: {exc}",
        )
        return None
    repo_id = manifest.get("repo_id")
    revision = manifest.get("resolved_revision")
    weight_name = manifest.get("checkpoint_file", "pytorch_model.bin")
    weight_path = (root / str(weight_name)).resolve()
    problems: list[str] = []
    invalid_manifest = False
    if repo_id != "facebook/wav2vec2-xls-r-300m":
        problems.append(
            f"repo_id is {repo_id!r}, expected 'facebook/wav2vec2-xls-r-300m'"
        )
        invalid_manifest = True
    if revision != PINNED_REVISION:
        problems.append(
            f"resolved_revision is {revision!r}, expected {PINNED_REVISION}"
        )
        invalid_manifest = True
    try:
        weight_path.relative_to(root)
    except ValueError:
        problems.append(
            "checkpoint_file must resolve to a file inside the supplied XLS-R directory"
        )
        invalid_manifest = True
    if not weight_path.is_file():
        problems.append(f"encoder weight file not found: {weight_path}")
    if problems:
        _add(
            checks, "XLS-R", "LỖ" if invalid_manifest else "THIẾU", "; ".join(problems)
        )
        return manifest
    _add(checks, "XLS-R", "OK", f"revision={revision}; weights={weight_path.name}")
    return manifest


def _check_mfa_model(
    model: str | None,
    mfa_path: str | None,
    checks: list[Check],
    runner: Callable[..., Any],
) -> str | None:
    if model is None or not model.strip():
        _add(
            checks,
            "MFA acoustic model",
            "THIẾU",
            "pass --mfa-acoustic-model NAME_OR_PATH",
        )
        return None
    model = model.strip()
    if mfa_path is None:
        _add(
            checks,
            "MFA acoustic model",
            "THIẾU",
            "cannot check installed model because mfa is missing from PATH",
        )
        return None
    candidate = Path(model).expanduser()
    path_like = (
        candidate.is_absolute()
        or "/" in model
        or "\\" in model
        or candidate.suffix.lower() in {".zip", ".tar", ".gz"}
    )
    if candidate.exists():
        normalized = str(candidate.resolve())
        _add(
            checks, "MFA acoustic model", "OK", f"local model path exists: {normalized}"
        )
        return normalized
    if path_like:
        _add(
            checks,
            "MFA acoustic model",
            "THIẾU",
            f"local acoustic model path not found: {candidate}",
        )
        return None
    try:
        result = runner(
            [mfa_path, "model", "list", "acoustic"],
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _add(
            checks,
            "MFA acoustic model",
            "LỖ",
            f"cannot list locally installed acoustic models: {exc}",
        )
        return None
    if result.returncode:
        message = (
            result.stderr.strip()
            or result.stdout.strip()
            or f"exit code {result.returncode}"
        )
        _add(
            checks,
            "MFA acoustic model",
            "LỖ",
            f"mfa model list acoustic failed: {message}",
        )
        return None
    listed = result.stdout + "\n" + result.stderr
    if re.search(rf"(?<![\w-]){re.escape(model)}(?![\w-])", listed):
        _add(
            checks,
            "MFA acoustic model",
            "OK",
            f"{model} is listed by the local MFA model registry",
        )
        return model
    else:
        _add(
            checks,
            "MFA acoustic model",
            "THIẾU",
            f"{model!r} is not installed; pass an installed model path or install it with `mfa model download acoustic {model}`",
        )
        return None


def _checkpoint_details(
    state: dict[str, Any],
    expected_layer: int | None,
    xlsr_path: Path | None,
) -> tuple[dict[str, Any], list[str]]:
    problems: list[str] = []
    config = state.get("config")
    model_cfg = config.get("model") if isinstance(config, dict) else None
    if not isinstance(model_cfg, dict):
        return {}, ["checkpoint is missing config.model"]
    layer = model_cfg.get("hidden_state_layer")
    top_level_layer = state.get("hidden_state_layer")
    if top_level_layer != layer:
        problems.append(
            f"checkpoint layer metadata disagree: config={layer!r}, top-level={top_level_layer!r}"
        )
    if expected_layer is not None and layer is None:
        problems.append(
            f"checkpoint does not record hidden_state_layer; --expect-layer {expected_layer} requires a layer-{expected_layer} checkpoint"
        )
    elif expected_layer is not None and layer != expected_layer:
        problems.append(
            f"checkpoint hidden_state_layer is {layer!r}, but --expect-layer is {expected_layer}"
        )

    num_classes = state.get("num_classes")
    class_order = state.get("class_order")
    if num_classes != 40 or not isinstance(class_order, list) or len(class_order) != 40:
        problems.append(
            f"checkpoint must declare 40 classes; num_classes={num_classes!r}, class_order_length={len(class_order) if isinstance(class_order, list) else None}"
        )
    revision = state.get("resolved_model_revision") or model_cfg.get("revision")
    if revision != PINNED_REVISION:
        problems.append(
            f"checkpoint encoder revision is {revision!r}, expected {PINNED_REVISION}"
        )
    experiment_label = state.get("experiment_label")
    if layer is not None and experiment_label != "experimental":
        problems.append(
            f"layer-{layer} checkpoint must declare experiment_label='experimental'; got {experiment_label!r}"
        )

    configured_encoder = model_cfg.get("checkpoint")
    if xlsr_path is not None and configured_encoder:
        configured_path = Path(str(configured_encoder)).expanduser()
        if not configured_path.is_absolute():
            configured_path = M3_ROOT / configured_path
        if configured_path.resolve() != xlsr_path.expanduser().resolve():
            problems.append(
                f"checkpoint config points to XLS-R {configured_path.resolve()}, not --xlsr-dir {xlsr_path.expanduser().resolve()}; "
                "asa-m3 predict has no encoder-directory override"
            )
    elif xlsr_path is not None:
        problems.append(
            "checkpoint config is missing model.checkpoint, so the supplied --xlsr-dir cannot be verified as the encoder used by asa-m3 predict"
        )

    details = {
        "hidden_state_layer": layer,
        "experiment_label": experiment_label,
        "num_classes": num_classes,
        "encoder_revision": revision,
        "fold_id": state.get("fold_id"),
        "seed": state.get("seed"),
        "held_out_speaker": state.get("held_out_speaker"),
        "configured_encoder": str(configured_encoder)
        if configured_encoder is not None
        else None,
    }
    return details, problems


def _check_calibration(
    path_arg: Path | None, checks: list[Check]
) -> dict[str, Any] | None:
    if path_arg is None:
        _add(
            checks,
            "M4 calibration",
            "OK",
            "not supplied; analysis will remain uncalibrated",
        )
        return None
    path = Path(path_arg).expanduser()
    if not path.is_file():
        _add(checks, "M4 calibration", "THIẾU", f"calibration file not found: {path}")
        return None
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        _add(
            checks,
            "M4 calibration",
            "LỖ",
            f"cannot read calibration JSON: {type(exc).__name__}: {exc}",
        )
        return None
    if not isinstance(artifact, dict) or artifact.get("kind") != "asa_m4_calibration":
        _add(
            checks,
            "M4 calibration",
            "LỖ",
            "calibration artifact must have kind='asa_m4_calibration'",
        )
        return None
    development_data = artifact.get("development_data")
    speakers = (
        development_data.get("speaker_ids", [])
        if isinstance(development_data, dict)
        else []
    )
    info = {
        "id": artifact.get("calibration_version")
        or artifact.get("calibration_id")
        or "unknown",
        "development_speakers": speakers if isinstance(speakers, list) else [],
        "path": str(path.resolve()),
    }
    _add(
        checks,
        "M4 calibration",
        "OK",
        f"id={info['id']}; calibrated on speakers={', '.join(info['development_speakers']) or 'unknown'}",
    )
    return info


def _check_output(args: argparse.Namespace, checks: list[Check]) -> Path:
    output = Path(args.output).expanduser().resolve()
    if output.exists() and not args.overwrite:
        _add(
            checks,
            "JSON output",
            "LỖ",
            f"output already exists: {output}; pass --overwrite to replace it",
        )
    elif not args.keep and REPO_ROOT / ".tmp" in output.parents:
        _add(
            checks,
            "JSON output",
            "LỖ",
            "--output cannot be inside the temporary .tmp workspace unless --keep is set",
        )
    else:
        _add(checks, "JSON output", "OK", str(output))
    return output


def preflight(args: argparse.Namespace, deps: Dependencies | None = None) -> Preflight:
    deps = deps or Dependencies()
    report = Preflight()
    report.script_text = _script_text(args, report.checks)
    report.command_paths = {
        name: deps.which(name) for name in ("asa-m2", "asa-m3", "asa-m4", "mfa")
    }
    m2_interpreter = _python_for_console_script(report.command_paths.get("asa-m2"))
    audio_probe = deps.audio_probe or (
        lambda path: _probe_audio_with_m2(path, m2_interpreter, deps.runner)
    )
    report.audio_info = _check_audio(args.audio, report.checks, audio_probe)
    for name, path in report.command_paths.items():
        label = {
            "asa-m2": "asa-m2 CLI",
            "asa-m3": "asa-m3 CLI",
            "asa-m4": "asa-m4 CLI",
            "mfa": "MFA CLI",
        }[name]
        _add(
            report.checks,
            label,
            "OK" if path else "THIẾU",
            path or f"{name} is missing from PATH",
        )

    report.mfa_acoustic_model = _check_mfa_model(
        args.mfa_acoustic_model, report.command_paths["mfa"], report.checks, deps.runner
    )
    report.xlsr_manifest = _check_xlsr(args.xlsr_dir, report.checks)
    report.calibration = _check_calibration(args.calibration, report.checks)
    output = _check_output(args, report.checks)

    if args.checkpoint is None:
        _add(report.checks, "M3 checkpoint", "THIẾU", "pass --checkpoint file.pt")
    else:
        checkpoint_path = Path(args.checkpoint).expanduser()
        if not checkpoint_path.is_file():
            _add(
                report.checks,
                "M3 checkpoint",
                "THIẾU",
                f"checkpoint file not found: {checkpoint_path}",
            )
        else:
            interpreter = _python_for_console_script(report.command_paths.get("asa-m3"))
            try:
                reader = deps.checkpoint_reader or (
                    lambda path, py: _read_checkpoint(path, py, deps.runner)
                )
                state = reader(checkpoint_path, interpreter)
                details, problems = _checkpoint_details(
                    state, args.expect_layer, args.xlsr_dir
                )
                report.checkpoint = details
                detail = (
                    f"hidden_state_layer={details.get('hidden_state_layer')}; "
                    f"experiment_label={details.get('experiment_label')}; num_classes={details.get('num_classes')}; "
                    f"encoder_revision={details.get('encoder_revision')}; fold_id={details.get('fold_id')}; seed={details.get('seed')}"
                )
                if problems:
                    _add(
                        report.checks,
                        "M3 checkpoint",
                        "LỖ",
                        f"{detail}; " + "; ".join(problems),
                    )
                else:
                    _add(report.checks, "M3 checkpoint", "OK", detail)
                    try:
                        device_probe = deps.device_probe or (
                            lambda py: _probe_device(py, deps.runner)
                        )
                        report.m3_device = device_probe(interpreter)
                        device_label = (
                            "GPU (CUDA)" if report.m3_device == "cuda" else "CPU"
                        )
                        _add(report.checks, "M3 runtime device", "OK", device_label)
                    except Exception as exc:  # noqa: BLE001 -- report runtime probing errors as preflight failures.
                        _add(
                            report.checks,
                            "M3 runtime device",
                            "LỖ",
                            f"cannot determine device used by asa-m3: {type(exc).__name__}: {exc}",
                        )
            except Exception as exc:  # noqa: BLE001 -- unreadable checkpoint formats fail preflight uniformly.
                _add(
                    report.checks,
                    "M3 checkpoint",
                    "LỖ",
                    f"checkpoint could not be read: {type(exc).__name__}: {exc}",
                )

    if args.expect_layer is not None and args.expect_layer < 1:
        _add(
            report.checks,
            "Lớp kỳ vọng",
            "LỖ",
            "--expect-layer must be a 1-based positive layer index",
        )
    else:
        _add(
            report.checks,
            "Lớp kỳ vọng",
            "OK",
            f"{args.expect_layer if args.expect_layer is not None else 'not specified'}",
        )

    if report.ok:
        report.command_paths["output"] = str(output)
    return report


def render_preflight(report: Preflight) -> str:
    rows = ["| Kiểm tra | Trạng thái | Chi tiết |", "|---|---|---|"]
    for check in report.checks:
        detail = check.detail.replace("|", "\\|").replace("\n", " ")
        rows.append(f"| {check.name} | {check.status} | {detail} |")
    return "\n".join(rows)


def _calibration_speakers(calibration: dict[str, Any] | None) -> str:
    if not calibration:
        return ""
    speakers = calibration.get("development_speakers") or []
    return ",".join(str(value) for value in speakers) if speakers else "unknown"


def analysis_header(analysis_status: str, calibration: dict[str, Any] | None) -> str:
    if calibration:
        return (
            f"analysis_status={analysis_status} | calibration_id={calibration.get('id', 'unknown')} | "
            f"calibrated_on_speakers={_calibration_speakers(calibration)}"
        )
    return f"analysis_status={analysis_status} | {UNCALIBRATED_NOTE}"


def _fmt_number(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return str(value)


def render_evidence_table(
    result: dict[str, Any],
    *,
    m2_record: dict[str, Any] | None = None,
    synthetic_fixture: bool = False,
) -> str:
    provenance = result.get("provenance") or {}
    synthetic_fixture = synthetic_fixture or bool(
        result.get("synthetic")
        or provenance.get("synthetic")
        or str(result.get("speaker_id", "")).upper().startswith("SYNTHETIC")
    )
    columns = [
        "Từ",
        "Âm chuẩn",
        "Bắt đầu (s)",
        "Kết thúc (s)",
        "Âm máy nghe được",
        "logP(âm chuẩn)",
        "log margin",
        "Decision",
        "Candidate",
    ]
    if synthetic_fixture:
        columns.insert(0, "fixture")
    rows = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]

    phone_results = list(result.get("phone_results", []))
    canonical = list((m2_record or {}).get("canonical_phones") or [])
    if canonical:
        by_index: dict[int, dict[str, Any]] = {}
        for position, phone in enumerate(phone_results):
            index = phone.get("canonical_phone_index")
            if index is None and position < len(canonical):
                index = canonical[position].get(
                    "index", canonical[position].get("canonical_phone_index", position)
                )
            if index is not None:
                by_index.setdefault(int(index), phone)
        interval_by_index = {
            item.get("canonical_phone_index"): item
            for item in (m2_record.get("phone_alignments") or [])
            if item.get("canonical_phone_index") is not None
        }
        tokens = m2_record.get("tokens") or []
        rendered: list[dict[str, Any]] = []
        for position, target in enumerate(canonical):
            index = int(
                target.get("index", target.get("canonical_phone_index", position))
            )
            scored = by_index.get(index)
            interval = interval_by_index.get(index, {})
            word_index = target.get("word_index")
            word_value = target.get("word") or target.get("token")
            if (
                not word_value
                and isinstance(word_index, int)
                and word_index < len(tokens)
            ):
                token = tokens[word_index]
                word_value = (
                    token.get("normalized_token") or token.get("token")
                    if isinstance(token, dict)
                    else token
                )
            target_phone = target.get("base_phone") or target.get(
                "canonical_target_phone"
            )
            rendered.append(
                {
                    **interval,
                    **(scored or {}),
                    "canonical_phone_index": index,
                    "word": (scored or {}).get("word") or word_value,
                    "target_phone": (scored or {}).get("target_phone") or target_phone,
                    "start_time": (scored or {}).get(
                        "start_time", interval.get("start_time")
                    ),
                    "end_time": (scored or {}).get(
                        "end_time", interval.get("end_time")
                    ),
                    "decision": (scored or {}).get("decision") or "not_evaluated",
                }
            )
        known = {int(item.get("canonical_phone_index")) for item in rendered}
        rendered.extend(
            phone
            for phone in phone_results
            if phone.get("canonical_phone_index") is not None
            and int(phone["canonical_phone_index"]) not in known
        )
        phone_results = rendered

    def append_row(values: list[str]) -> None:
        if synthetic_fixture:
            values.insert(0, "SYNTHETIC_FIXTURE_TEST_ONLY")
        rows.append(
            "| " + " | ".join(value.replace("|", "\\|") for value in values) + " |"
        )

    for phone in phone_results:
        candidate = phone.get("error_candidate")
        if isinstance(candidate, dict):
            candidate_text = ":".join(
                str(value)
                for value in (
                    candidate.get("candidate_type"),
                    candidate.get("hypothesis_phone"),
                )
                if value
            )
        else:
            candidate_text = "—"
        values = [
            str(phone.get("word") or "—"),
            str(phone.get("target_phone") or "—"),
            _fmt_number(phone.get("start_time")),
            _fmt_number(phone.get("end_time")),
            str(phone.get("predicted_phone_hypothesis") or "—"),
            _fmt_number(phone.get("target_mean_log_posterior")),
            _fmt_number(phone.get("log_margin")),
            str(phone.get("decision") or "—"),
            candidate_text,
        ]
        append_row(values)

    for candidate in result.get("insertion_candidates", []):
        values = [
            str(candidate.get("word") or "—"),
            "∅ (chèn)",
            _fmt_number(candidate.get("start_time")),
            _fmt_number(candidate.get("end_time")),
            str(candidate.get("decoded_phone") or "—"),
            _fmt_number(candidate.get("decoded_confidence")),
            "—",
            str(candidate.get("decision") or "uncertain"),
            f"insertion:{candidate.get('decoded_phone', '—')}",
        ]
        append_row(values)
    return "\n".join(rows)


def canonical_phone_sequence(m2_record: dict[str, Any]) -> list[str]:
    phones = m2_record.get("canonical_phones") or []
    indexed: list[tuple[int, str]] = []
    for position, phone in enumerate(phones):
        label = phone.get("base_phone") or phone.get("canonical_target_phone")
        if label:
            index = phone.get("index", phone.get("canonical_phone_index", position))
            indexed.append((int(index), str(label)))
    indexed.sort(key=lambda item: item[0])
    return [label for _, label in indexed]


def l2arctic_per_check(audio_path: Path, decoded_phones: list[str]) -> dict[str, Any]:
    """Compute a one-utterance wiring PER only beside an L2-ARCTIC manual tier."""
    audio_path = audio_path.resolve()
    if audio_path.parent.name.casefold() != "wav":
        return {
            "status": "not_applicable",
            "reason": "input is not under a speaker/wav directory with a sibling annotation directory",
            "synthetic": False,
        }
    speaker_root = audio_path.parent.parent
    annotation_path = speaker_root / "annotation" / f"{audio_path.stem}.TextGrid"
    if not annotation_path.is_file():
        return {
            "status": "not_applicable",
            "reason": f"matching manual TextGrid not found: {annotation_path}",
            "synthetic": False,
        }

    synthetic = speaker_root.name.upper().startswith(
        "SYNTHETIC"
    ) or annotation_path.name.upper().startswith("SYNTHETIC")
    make_importable("m3")
    try:
        from asa_m3.annotations import parse_manual_phone_label
        from asa_m3.inventory import PhoneInventory
        from asa_m3.metrics import align_counts
        from asa_m3.textgrid import parse_textgrid

        inventory = PhoneInventory.load(
            M2_SRC / "asa_m2" / "resources" / "phone_to_id.json",
            M2_SRC / "asa_m2" / "resources" / "id_to_phone.json",
            M2_SRC / "asa_m2" / "resources" / "phoneme_inventory.json",
            M4_ROOT / "src" / "asa_m4" / "resources" / "default_phone_inventory.json",
        )
        tiers = parse_textgrid(annotation_path.read_text(encoding="utf-8-sig"))
        if "phones" not in tiers:
            return {
                "status": "skipped",
                "reason": "manual TextGrid has no phones tier",
                "synthetic": synthetic,
            }
        known_phones = set(inventory.phone_to_id)
        reference: list[str] = []
        for interval in tiers["phones"]:
            label_text = interval.text.strip()
            if not label_text or label_text.casefold() in {"sil", "sp"}:
                continue
            label = parse_manual_phone_label(label_text, known_phones)
            if label.phone is not None:
                reference.append(label.phone)
        hypothesis = [str(phone).upper().rstrip("012") for phone in decoded_phones]
        unknown = sorted(set(hypothesis) - known_phones)
        if unknown:
            return {
                "status": "skipped",
                "reason": f"decoded sequence has phones outside CMU-39: {unknown}",
                "synthetic": synthetic,
            }
        if not reference:
            return {
                "status": "skipped",
                "reason": "manual TextGrid yielded no verified perceived phones",
                "synthetic": synthetic,
            }
        substitutions, deletions, insertions = align_counts(
            [inventory.phone_to_id[phone] for phone in reference],
            [inventory.phone_to_id[phone] for phone in hypothesis],
        )
        return {
            "status": "computed",
            "purpose": "one-utterance wiring check only; not an evaluation",
            "speaker_id": speaker_root.name,
            "manual_textgrid": str(annotation_path),
            "reference_phones": len(reference),
            "substitutions": substitutions,
            "deletions": deletions,
            "insertions": insertions,
            "per_percent": 100.0
            * (substitutions + deletions + insertions)
            / len(reference),
            "synthetic": synthetic,
        }
    except (OSError, UnicodeError, ValueError, KeyError) as exc:
        return {
            "status": "skipped",
            "reason": f"manual-reference PER could not be computed: {type(exc).__name__}: {exc}",
            "synthetic": synthetic,
        }


def _run_stage(
    name: str,
    command: list[str],
    cwd: Path,
    timeout: int,
    env: dict[str, str],
    runner: Callable[..., Any],
    timings: dict[str, Any],
) -> subprocess.CompletedProcess[str]:
    started = time.perf_counter()
    try:
        completed = runner(
            command,
            cwd=str(cwd),
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - started
        timings[name] = {
            "seconds": elapsed,
            "command": command,
            "returncode": None,
            "error": str(exc),
        }
        raise StageFailure(name, str(exc), command=command) from exc
    except OSError as exc:
        elapsed = time.perf_counter() - started
        timings[name] = {
            "seconds": elapsed,
            "command": command,
            "returncode": None,
            "error": str(exc),
        }
        raise StageFailure(name, str(exc), command=command) from exc
    elapsed = time.perf_counter() - started
    timings[name] = {
        "seconds": elapsed,
        "command": command,
        "returncode": completed.returncode,
    }
    if completed.returncode:
        message = (
            completed.stderr.strip()
            or completed.stdout.strip()
            or f"exit code {completed.returncode}"
        )
        raise StageFailure(
            name, message, command=command, returncode=completed.returncode
        )
    return completed


def _write_json(path: Path, data: dict[str, Any], *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"output already exists: {path}; pass --overwrite to replace it"
        )
    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if path.exists() and overwrite:
            os.replace(temp_path, path)
        else:
            try:
                os.link(temp_path, path)
            except (AttributeError, OSError):
                if path.exists():
                    raise FileExistsError(
                        f"output already exists: {path}; pass --overwrite to replace it"
                    )
                os.replace(temp_path, path)
            else:
                temp_path.unlink()
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _run_pipeline(
    args: argparse.Namespace, report: Preflight, deps: Dependencies
) -> tuple[dict[str, Any], str]:
    assert report.script_text is not None
    assert report.audio_info is not None
    assert report.checkpoint is not None
    audio = Path(report.audio_info["path"])
    output_path = Path(report.command_paths["output"])
    output_root = REPO_ROOT / ".tmp"
    output_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="demo-cli-", dir=output_root))
    timings: dict[str, Any] = {}
    total_started = time.perf_counter()
    sample_id = f"{SAMPLE_ID_PREFIX}{uuid.uuid4().hex[:12]}"
    speaker_id = "DEMO_ANONYMOUS"
    try:
        input_dir = work_dir / "input"
        input_dir.mkdir(parents=True)
        manifest_path = work_dir / MANIFEST_FILENAME
        with manifest_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=("sample_id", "audio_path", "reference_text", "speaker_id"),
            )
            writer.writeheader()
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "audio_path": str(audio),
                    "reference_text": report.script_text,
                    "speaker_id": speaker_id,
                }
            )
    except OSError as exc:
        if not args.keep:
            shutil.rmtree(work_dir, ignore_errors=True)
        raise StageFailure("temporary workspace", str(exc)) from exc

    corpus_dir = work_dir / "m2_corpus"
    aligned_dir = work_dir / "m2_alignment"
    m2_command = report.command_paths["asa-m2"]
    m3_command = report.command_paths["asa-m3"]
    m4_command = report.command_paths["asa-m4"]
    mfa_model = str(report.mfa_acoustic_model)
    env = os.environ.copy()
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )
    m2_command = m2_command or "asa-m2"
    m3_command = m3_command or "asa-m3"
    m4_command = m4_command or "asa-m4"

    try:
        _run_stage(
            "prepare-corpus",
            [
                m2_command,
                "prepare-corpus",
                "--manifest",
                str(manifest_path),
                "--output",
                str(corpus_dir),
                "--text-field",
                "reference_text",
                "--target-sample-rate",
                "16000",
            ],
            M2_ROOT,
            3600,
            env,
            deps.runner,
            timings,
        )
        validation = _run_stage(
            "validate-corpus",
            [m2_command, "validate-corpus", "--corpus", str(corpus_dir), "--json"],
            M2_ROOT,
            3600,
            env,
            deps.runner,
            timings,
        )
        try:
            validation_data = json.loads(validation.stdout)
        except json.JSONDecodeError as exc:
            raise StageFailure(
                "validate-corpus",
                f"asa-m2 validate-corpus returned invalid JSON: {exc}",
                command=timings["validate-corpus"]["command"],
            ) from exc
        if not validation_data.get("ok"):
            raise StageFailure(
                "validate-corpus",
                f"M2 validate-corpus reported issues: {json.dumps(validation_data.get('issues', []), ensure_ascii=False)}",
                command=timings["validate-corpus"]["command"],
            )

        _run_stage(
            "align-mfa",
            [
                m2_command,
                "align-mfa",
                "--corpus",
                str(corpus_dir),
                "--output",
                str(aligned_dir),
                "--mode",
                "legacy",
                "--acoustic-model",
                mfa_model,
            ],
            M2_ROOT,
            3600,
            env,
            deps.runner,
            timings,
        )
        corpus_manifest_path = corpus_dir / "corpus_manifest.json"
        corpus_manifest = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
        sample_rows = [
            row
            for row in corpus_manifest.get("samples", [])
            if row.get("sample_id") == sample_id
        ]
        if len(sample_rows) != 1:
            raise StageFailure(
                "M2 artifacts",
                "M2 corpus manifest did not contain exactly one uploaded sample",
            )
        canonical_audio = (corpus_dir / sample_rows[0]["audio"]["output_wav"]).resolve()
        m2_json_path = aligned_dir / "json" / f"{sample_id}.json"
        if not canonical_audio.is_file() or not m2_json_path.is_file():
            raise StageFailure(
                "M2 artifacts",
                "M2 did not produce the expected canonical WAV and alignment JSON",
            )
        m2_record = json.loads(m2_json_path.read_text(encoding="utf-8"))
        if (
            m2_record.get("sample_id") != sample_id
            or m2_record.get("alignment_metadata", {}).get("status") != "success"
        ):
            raise StageFailure(
                "M2 alignment",
                f"M2 alignment unsuccessful; quality_flags={m2_record.get('quality_flags', [])}",
            )

        m3_dir = work_dir / "m3"
        m3_dir.mkdir(parents=True, exist_ok=True)
        m3_json_path = m3_dir / f"{sample_id}.m3.json"
        m3_scores_path = m3_dir / f"{sample_id}.m3.npz"
        _run_stage(
            "asa-m3 predict",
            [
                m3_command,
                "predict",
                "--audio",
                str(canonical_audio),
                "--m2-corpus-manifest",
                str(corpus_manifest_path),
                "--sample-id",
                sample_id,
                "--speaker-id",
                speaker_id,
                "--checkpoint",
                str(Path(args.checkpoint).expanduser().resolve()),
                "--output",
                str(m3_dir),
            ],
            M3_ROOT,
            1800,
            env,
            deps.runner,
            timings,
        )
        if not m3_json_path.is_file() or not m3_scores_path.is_file():
            raise StageFailure(
                "asa-m3 predict",
                "M3 predict did not write its JSON+NPZ contract pair",
                command=timings["asa-m3 predict"]["command"],
            )
        m3_metadata = json.loads(m3_json_path.read_text(encoding="utf-8"))
        decoded_reader = deps.decoded_reader or (
            lambda path, py: _read_decoded_phones(path, py, deps.runner)
        )
        decoded_phones = decoded_reader(
            m3_scores_path,
            _python_for_console_script(report.command_paths.get("asa-m3")),
        )
        per_started = time.perf_counter()
        per_check = l2arctic_per_check(audio, decoded_phones)
        timings["PER wiring check"] = {"seconds": time.perf_counter() - per_started}

        m4_dir = work_dir / "m4"
        m4_dir.mkdir(parents=True, exist_ok=True)
        m4_json_path = m4_dir / f"{sample_id}.m4.json"
        m4_args = [
            m4_command,
            "analyze",
            "--phone-to-id",
            str(M2_PHONE_TO_ID),
            "--m2-json",
            str(m2_json_path),
            "--m3-json",
            str(m3_json_path),
            "--m3-scores",
            str(m3_scores_path),
            "--output",
            str(m4_json_path),
            "--quiet",
        ]
        if args.calibration is not None:
            m4_args.extend(
                ["--calibration", str(Path(args.calibration).expanduser().resolve())]
            )
        _run_stage("asa-m4 analyze", m4_args, M4_ROOT, 300, env, deps.runner, timings)
        if not m4_json_path.is_file():
            raise StageFailure(
                "asa-m4 analyze",
                "M4 analyze did not write its result JSON",
                command=timings["asa-m4 analyze"]["command"],
            )
        m4_result = json.loads(m4_json_path.read_text(encoding="utf-8"))
        if (
            m4_result.get("sample_id") != sample_id
            or m4_result.get("kind") != "asa_m4_mdd_result"
        ):
            raise StageFailure(
                "asa-m4 analyze",
                "M4 output identity or schema kind did not match the requested sample",
                command=timings["asa-m4 analyze"]["command"],
            )
    except StageFailure as exc:
        timings["total"] = {"seconds": time.perf_counter() - total_started}
        exc.timings = dict(timings)  # type: ignore[attr-defined]
        exc.workspace = str(work_dir)  # type: ignore[attr-defined]
        if not args.keep:
            shutil.rmtree(work_dir, ignore_errors=True)
        raise
    except Exception as exc:
        timings["total"] = {"seconds": time.perf_counter() - total_started}
        if not args.keep:
            shutil.rmtree(work_dir, ignore_errors=True)
        failure = StageFailure("pipeline artifacts", f"{type(exc).__name__}: {exc}")
        failure.timings = dict(timings)  # type: ignore[attr-defined]
        failure.workspace = str(work_dir)  # type: ignore[attr-defined]
        raise failure from exc

    device = report.m3_device
    if device is None:
        timings["total"] = {"seconds": time.perf_counter() - total_started}
        if not args.keep:
            shutil.rmtree(work_dir, ignore_errors=True)
        failure = StageFailure(
            "M3 runtime device", "M3 runtime device was not recorded during preflight"
        )
        failure.timings = dict(timings)  # type: ignore[attr-defined]
        failure.workspace = str(work_dir)  # type: ignore[attr-defined]
        raise failure
    timings["total"] = {"seconds": time.perf_counter() - total_started}
    payload = {
        "analysis_status": m4_result.get("analysis_status"),
        "synthetic": bool(
            (m2_record.get("provenance") or {}).get("synthetic")
            or m3_metadata.get("synthetic")
            or m4_result.get("synthetic")
            or (m4_result.get("provenance") or {}).get("synthetic")
        ),
        "calibration_artifact": report.calibration,
        "device": device,
        "checkpoint": report.checkpoint,
        "script": report.script_text,
        "input_audio": report.audio_info,
        "sample_id": sample_id,
        "canonical_phone_sequence": canonical_phone_sequence(m2_record),
        "free_decoded_phone_sequence": decoded_phones,
        "per_check": per_check,
        "timings_seconds": {key: value["seconds"] for key, value in timings.items()},
        "commands": timings,
        "m2_record": m2_record,
        "m3_metadata": m3_metadata,
        "m4_result": m4_result,
        "retained_workspace": str(work_dir) if args.keep else None,
    }
    try:
        _write_json(output_path, payload, overwrite=args.overwrite)
    except OSError as exc:
        if not args.keep:
            shutil.rmtree(work_dir, ignore_errors=True)
        failure = StageFailure("JSON output", str(exc))
        failure.timings = dict(timings)  # type: ignore[attr-defined]
        failure.workspace = str(work_dir)  # type: ignore[attr-defined]
        raise failure from exc
    if not args.keep:
        shutil.rmtree(work_dir, ignore_errors=True)
    return payload, str(output_path)


def _print_timing(timings: dict[str, Any]) -> None:
    print("Thời gian thực:")
    for name, details in timings.items():
        seconds = details if isinstance(details, (int, float)) else details["seconds"]
        print(f"  {name}: {seconds:.3f}s")


def run_demo(args: argparse.Namespace, deps: Dependencies | None = None) -> int:
    deps = deps or Dependencies()
    report = preflight(args, deps)
    if not report.ok:
        print(analysis_header("not_run", report.calibration))
        print("Preflight: FAIL; các lỗi cần sửa:")
        print(render_preflight(report))
        return report.exit_code
    try:
        payload, output_path = _run_pipeline(args, report, deps)
    except StageFailure as exc:
        print(analysis_header("failed", report.calibration))
        print("Preflight: PASS")
        print(render_preflight(report))
        print(f"LỖI nguyên văn tại bước {exc.stage}: {exc}")
        if exc.command:
            print("Lệnh:", subprocess.list2cmdline(exc.command))
        if exc.returncode is not None:
            print(f"Mã thoát: {exc.returncode}")
        _print_timing(getattr(exc, "timings", {}))
        if args.keep and getattr(exc, "workspace", None):
            print("Thư mục tạm được giữ:", exc.workspace)
        return 1
    except Exception as exc:  # noqa: BLE001 -- surface orchestration failures without a traceback.
        print(analysis_header("failed", report.calibration))
        print("Preflight: PASS")
        print(render_preflight(report))
        print(f"LỖI nguyên văn: {type(exc).__name__}: {exc}")
        return 1

    m4_result = payload["m4_result"]
    print(
        analysis_header(
            str(payload.get("analysis_status") or "unknown"), report.calibration
        )
    )
    print("Preflight: PASS")
    print(render_preflight(report))
    checkpoint = payload["checkpoint"]
    print(
        "Checkpoint thực dùng: "
        f"hidden_state_layer={checkpoint.get('hidden_state_layer')}; "
        f"experiment_label={checkpoint.get('experiment_label')}; "
        f"num_classes={checkpoint.get('num_classes')}; "
        f"encoder_revision={checkpoint.get('encoder_revision')}; "
        f"fold_id={checkpoint.get('fold_id')}; seed={checkpoint.get('seed')}"
    )
    print("Thiết bị M3:", "GPU (CUDA)" if payload["device"] == "cuda" else "CPU")
    _print_timing(payload["timings_seconds"])
    canonical = " ".join(payload["canonical_phone_sequence"])
    decoded = " ".join(payload["free_decoded_phone_sequence"])
    print("Chuỗi giải mã tự do:", decoded)
    print("Chuỗi âm chuẩn:     ", canonical)
    per_check = payload["per_check"]
    if per_check["status"] == "computed":
        marker = " [SYNTHETIC_FIXTURE_TEST_ONLY]" if per_check["synthetic"] else ""
        print(
            "PER nối dây một câu (không phải đánh giá)"
            f"{marker}: {per_check['per_percent']:.3f}% "
            f"(S={per_check['substitutions']}, D={per_check['deletions']}, "
            f"I={per_check['insertions']}, N={per_check['reference_phones']})"
        )
    elif per_check["status"] == "skipped":
        print("PER nối dây: chưa tính:", per_check["reason"])
    print("Bằng chứng theo âm:")
    print(render_evidence_table(m4_result, m2_record=payload["m2_record"]))
    print(f"JSON đầy đủ: {output_path}")
    if args.keep:
        print("Thư mục tạm được giữ:", payload["retained_workspace"])
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    return run_demo(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

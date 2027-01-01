"""Check every input and dependency before anything runs."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scripts.checks import CheckStatus
from tools.module_roots import REPO_ROOT

from .core import (
    M2_PHONE_TO_ID,
    M3_ROOT,
    M4_ROOT,
    MAX_AUDIO_SECONDS,
    MAX_SCRIPT_CHARS,
    PINNED_REVISION,
    Check,
    Dependencies,
    Preflight,
)
from .probes import (
    _probe_audio_with_m2,
    _probe_device,
    _python_for_console_script,
    _read_checkpoint,
)


def _record_check(checks: list[Check], name: str, status: CheckStatus, detail: str) -> None:
    checks.append(Check(name, status, detail))


def _script_text(args: argparse.Namespace, checks: list[Check]) -> str | None:
    if args.script is not None:
        value = args.script
    elif args.script_file is not None:
        path = Path(args.script_file).expanduser()
        if not path.is_file():
            _record_check(checks, "Kịch bản", CheckStatus.MISSING, f"script file not found: {path}")
            return None
        try:
            value = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            _record_check(
                checks,
                "Kịch bản",
                CheckStatus.ERROR,
                f"cannot read UTF-8 script file {path}: {exc}",
            )
            return None
    else:
        _record_check(
            checks, "Kịch bản", CheckStatus.MISSING, "pass --script TEXT or --script-file PATH"
        )
        return None

    if not value.strip():
        _record_check(
            checks, "Kịch bản", CheckStatus.ERROR, "script must contain non-whitespace text"
        )
        return None
    if len(value) > MAX_SCRIPT_CHARS:
        _record_check(
            checks,
            "Kịch bản",
            CheckStatus.ERROR,
            f"script has {len(value)} characters; maximum is {MAX_SCRIPT_CHARS}",
        )
        return None
    _record_check(
        checks, "Kịch bản", CheckStatus.OK, f"{len(value.strip())} non-whitespace characters"
    )
    return value.strip()


def _check_audio(
    path_arg: Path | None, checks: list[Check], probe: Callable[[Path], Any]
) -> dict[str, Any] | None:
    if path_arg is None:
        _record_check(checks, "WAV", CheckStatus.MISSING, "pass --audio file.wav")
        return None
    path = Path(path_arg).expanduser()
    if not path.is_file():
        _record_check(checks, "WAV", CheckStatus.MISSING, f"audio file not found: {path}")
        return None
    try:
        info = probe(path)
    except Exception as exc:  # noqa: BLE001 -- preflight must convert any M2 probe failure to a table row.
        _record_check(
            checks, "WAV", CheckStatus.ERROR, f"M2 probe_audio failed: {type(exc).__name__}: {exc}"
        )
        return None
    audio_format, sample_rate = str(info.format), int(info.sample_rate)
    channels, duration = int(info.channels), float(info.duration_s)
    data: dict[str, Any] = {
        "path": str(path.resolve()),
        "format": audio_format,
        "sample_rate_hz": sample_rate,
        "channels": channels,
        "duration_seconds": duration,
    }
    problems: list[str] = []
    if audio_format.upper() != "WAV":
        problems.append(f"format is {audio_format}, expected WAV")
    if sample_rate != 16000:
        problems.append(f"sample rate is {sample_rate} Hz, expected 16000 Hz")
    if channels != 1:
        problems.append(f"audio has {channels} channels, expected mono")
    if not 0 < duration <= MAX_AUDIO_SECONDS:
        problems.append(
            f"duration is {data['duration_seconds']:g}s, expected >0 and <= {MAX_AUDIO_SECONDS:g}s"
        )
    if problems:
        _record_check(checks, "WAV", CheckStatus.ERROR, "; ".join(problems))
        return data
    _record_check(
        checks,
        "WAV",
        CheckStatus.OK,
        f"mono WAV, 16000 Hz, {data['duration_seconds']:.3f}s (M2 probe_audio)",
    )
    return data


def _check_xlsr(path_arg: Path | None, checks: list[Check]) -> dict[str, Any] | None:
    if path_arg is None:
        _record_check(checks, "XLS-R", CheckStatus.MISSING, "pass --xlsr-dir DIRECTORY")
        return None
    root = Path(path_arg).expanduser().resolve()
    if not root.is_dir():
        _record_check(checks, "XLS-R", CheckStatus.MISSING, f"XLS-R directory not found: {root}")
        return None
    manifest_path = root / "model_manifest.json"
    if not manifest_path.is_file():
        _record_check(
            checks, "XLS-R", CheckStatus.MISSING, f"model manifest not found: {manifest_path}"
        )
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise TypeError("manifest root must be an object")
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError) as exc:
        _record_check(
            checks,
            "XLS-R",
            CheckStatus.ERROR,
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
        problems.append(f"repo_id is {repo_id!r}, expected 'facebook/wav2vec2-xls-r-300m'")
        invalid_manifest = True
    if revision != PINNED_REVISION:
        problems.append(f"resolved_revision is {revision!r}, expected {PINNED_REVISION}")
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
        _record_check(
            checks,
            "XLS-R",
            CheckStatus.ERROR if invalid_manifest else CheckStatus.MISSING,
            "; ".join(problems),
        )
        return manifest
    _record_check(
        checks, "XLS-R", CheckStatus.OK, f"revision={revision}; weights={weight_path.name}"
    )
    return manifest


def _check_mfa_model(
    model: str | None,
    mfa_path: str | None,
    checks: list[Check],
    runner: Callable[..., Any],
) -> str | None:
    if model is None or not model.strip():
        _record_check(
            checks,
            "MFA acoustic model",
            CheckStatus.MISSING,
            "pass --mfa-acoustic-model NAME_OR_PATH",
        )
        return None
    model = model.strip()
    if mfa_path is None:
        _record_check(
            checks,
            "MFA acoustic model",
            CheckStatus.MISSING,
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
        _record_check(
            checks, "MFA acoustic model", CheckStatus.OK, f"local model path exists: {normalized}"
        )
        return normalized
    if path_like:
        _record_check(
            checks,
            "MFA acoustic model",
            CheckStatus.MISSING,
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
        _record_check(
            checks,
            "MFA acoustic model",
            CheckStatus.ERROR,
            f"cannot list locally installed acoustic models: {exc}",
        )
        return None
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
        _record_check(
            checks,
            "MFA acoustic model",
            CheckStatus.ERROR,
            f"mfa model list acoustic failed: {message}",
        )
        return None
    listed = result.stdout + "\n" + result.stderr
    if re.search(rf"(?<![\w-]){re.escape(model)}(?![\w-])", listed):
        _record_check(
            checks,
            "MFA acoustic model",
            CheckStatus.OK,
            f"{model} is listed by the local MFA model registry",
        )
        return model
    else:
        _record_check(
            checks,
            "MFA acoustic model",
            CheckStatus.MISSING,
            f"{model!r} is not installed; pass an installed model path or install it with `mfa "
            f"model download acoustic {model}`",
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
            f"checkpoint does not record hidden_state_layer; --expect-layer {expected_layer} "
            f"requires a layer-{expected_layer} checkpoint"
        )
    elif expected_layer is not None and layer != expected_layer:
        problems.append(
            f"checkpoint hidden_state_layer is {layer!r}, but --expect-layer is {expected_layer}"
        )

    num_classes = state.get("num_classes")
    class_order = state.get("class_order")
    if num_classes != 40 or not isinstance(class_order, list) or len(class_order) != 40:
        problems.append(
            f"checkpoint must declare 40 classes; num_classes={num_classes!r}, "
            f"class_order_length={len(class_order) if isinstance(class_order, list) else None}"
        )
    revision = state.get("resolved_model_revision") or model_cfg.get("revision")
    if revision != PINNED_REVISION:
        problems.append(f"checkpoint encoder revision is {revision!r}, expected {PINNED_REVISION}")
    experiment_label = state.get("experiment_label")
    if layer is not None and experiment_label != "experimental":
        problems.append(
            f"layer-{layer} checkpoint must declare experiment_label='experimental'; got "
            f"{experiment_label!r}"
        )

    configured_encoder = model_cfg.get("checkpoint")
    if xlsr_path is not None and configured_encoder:
        configured_path = Path(str(configured_encoder)).expanduser()
        if not configured_path.is_absolute():
            configured_path = M3_ROOT / configured_path
        if configured_path.resolve() != xlsr_path.expanduser().resolve():
            problems.append(
                f"checkpoint config points to XLS-R {configured_path.resolve()}, not --xlsr-dir "
                f"{xlsr_path.expanduser().resolve()}; "
                "asa-m3 predict has no encoder-directory override"
            )
    elif xlsr_path is not None:
        problems.append(
            "checkpoint config is missing model.checkpoint, so the supplied --xlsr-dir cannot be "
            "verified as the encoder used by asa-m3 predict"
        )

    details = {
        "hidden_state_layer": layer,
        "experiment_label": experiment_label,
        "num_classes": num_classes,
        "encoder_revision": revision,
        "fold_id": state.get("fold_id"),
        "seed": state.get("seed"),
        "held_out_speaker": state.get("held_out_speaker"),
        "configured_encoder": str(configured_encoder) if configured_encoder is not None else None,
    }
    return details, problems


def _validated_calibration(
    path: Path, m4_command: str | None, runner: Callable[..., Any]
) -> dict[str, Any]:
    """Identity of the artifact once ``asa-m4`` has loaded it as ``analyze`` will, else raise.

    The installed command runs in M4's own environment, so M4's rules are not repeated here.
    """
    if m4_command is None:
        raise ValueError("cannot be validated: asa-m4 is missing from PATH")
    command = [
        m4_command,
        "inspect-calibration",
        "--phone-to-id",
        str(M2_PHONE_TO_ID),
        "--calibration",
        str(path),
    ]
    try:
        result = runner(
            command,
            cwd=M4_ROOT,
            # Windows pipes default to a code page that cannot hold every speaker name.
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"asa-m4 could not be run: {type(exc).__name__}") from exc
    if result.returncode != 0:
        lines = (result.stderr or "").strip().splitlines()
        reason = lines[-1] if lines else f"exit code {result.returncode}"
        raise ValueError(f"asa-m4 inspect-calibration failed: {reason}")
    try:
        report = json.loads(result.stdout)
        return {
            "id": report["calibration_version"] or "unknown",
            "development_speakers": report["scope"]["development_speakers"],
            "path": str(path),
        }
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("asa-m4 inspect-calibration gave unexpected output") from exc


def _check_calibration(
    path_arg: Path | None,
    checks: list[Check],
    m4_command: str | None,
    runner: Callable[..., Any],
) -> dict[str, Any] | None:
    if path_arg is None:
        _record_check(
            checks,
            "M4 calibration",
            CheckStatus.OK,
            "not supplied; analysis will remain uncalibrated",
        )
        return None
    path = Path(path_arg).expanduser()
    if not path.is_file():
        _record_check(
            checks, "M4 calibration", CheckStatus.MISSING, f"calibration file not found: {path}"
        )
        return None
    try:
        info = _validated_calibration(path.resolve(), m4_command, runner)
    except ValueError as exc:
        _record_check(checks, "M4 calibration", CheckStatus.ERROR, str(exc))
        return None
    _record_check(
        checks,
        "M4 calibration",
        CheckStatus.OK,
        f"id={info['id']}; calibrated on speakers={', '.join(info['development_speakers'])}",
    )
    return info


def _check_output(args: argparse.Namespace, checks: list[Check]) -> Path:
    output = Path(args.output).expanduser().resolve()
    if output.exists() and not args.overwrite:
        _record_check(
            checks,
            "JSON output",
            CheckStatus.ERROR,
            f"output already exists: {output}; pass --overwrite to replace it",
        )
    elif not args.keep and REPO_ROOT / ".tmp" in output.parents:
        _record_check(
            checks,
            "JSON output",
            CheckStatus.ERROR,
            "--output cannot be inside the temporary .tmp workspace unless --keep is set",
        )
    else:
        _record_check(checks, "JSON output", CheckStatus.OK, str(output))
    return output


def _check_checkpoint_and_device(
    args: argparse.Namespace, report: Preflight, deps: Dependencies
) -> None:
    """Read the M3 checkpoint summary; when it is usable, probe the device asa-m3 will use."""
    if args.checkpoint is None:
        _record_check(
            report.checks, "M3 checkpoint", CheckStatus.MISSING, "pass --checkpoint file.pt"
        )
    else:
        checkpoint_path = Path(args.checkpoint).expanduser()
        if not checkpoint_path.is_file():
            _record_check(
                report.checks,
                "M3 checkpoint",
                CheckStatus.MISSING,
                f"checkpoint file not found: {checkpoint_path}",
            )
        else:
            interpreter = _python_for_console_script(report.command_paths.get("asa-m3"))
            try:
                reader = deps.checkpoint_reader or (
                    lambda path, py: _read_checkpoint(path, py, deps.runner)
                )
                state = reader(checkpoint_path, interpreter)
                details, problems = _checkpoint_details(state, args.expect_layer, args.xlsr_dir)
                report.checkpoint = details
                detail = (
                    f"hidden_state_layer={details.get('hidden_state_layer')}; "
                    f"experiment_label={details.get('experiment_label')}; "
                    f"num_classes={details.get('num_classes')}; "
                    f"encoder_revision={details.get('encoder_revision')}; "
                    f"fold_id={details.get('fold_id')}; seed={details.get('seed')}"
                )
                if problems:
                    _record_check(
                        report.checks,
                        "M3 checkpoint",
                        CheckStatus.ERROR,
                        f"{detail}; " + "; ".join(problems),
                    )
                else:
                    _record_check(report.checks, "M3 checkpoint", CheckStatus.OK, detail)
                    try:
                        device_probe = deps.device_probe or (
                            lambda py: _probe_device(py, deps.runner)
                        )
                        report.m3_device = device_probe(interpreter)
                        device_label = "GPU (CUDA)" if report.m3_device == "cuda" else "CPU"
                        _record_check(
                            report.checks, "M3 runtime device", CheckStatus.OK, device_label
                        )
                    except Exception as exc:  # noqa: BLE001 -- report runtime probing errors as preflight failures.
                        _record_check(
                            report.checks,
                            "M3 runtime device",
                            CheckStatus.ERROR,
                            f"cannot determine device used by asa-m3: {type(exc).__name__}: {exc}",
                        )
            except Exception as exc:  # noqa: BLE001 -- unreadable checkpoint formats fail preflight uniformly.
                _record_check(
                    report.checks,
                    "M3 checkpoint",
                    CheckStatus.ERROR,
                    f"checkpoint could not be read: {type(exc).__name__}: {exc}",
                )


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
        _record_check(
            report.checks,
            label,
            CheckStatus.OK if path else CheckStatus.MISSING,
            path or f"{name} is missing from PATH",
        )

    report.mfa_acoustic_model = _check_mfa_model(
        args.mfa_acoustic_model, report.command_paths["mfa"], report.checks, deps.runner
    )
    report.xlsr_manifest = _check_xlsr(args.xlsr_dir, report.checks)
    report.calibration = _check_calibration(
        args.calibration, report.checks, report.command_paths["asa-m4"], deps.runner
    )
    output = _check_output(args, report.checks)

    _check_checkpoint_and_device(args, report, deps)

    if args.expect_layer is not None and args.expect_layer < 1:
        _record_check(
            report.checks,
            "Lớp kỳ vọng",
            CheckStatus.ERROR,
            "--expect-layer must be a 1-based positive layer index",
        )
    else:
        _record_check(
            report.checks,
            "Lớp kỳ vọng",
            CheckStatus.OK,
            f"{args.expect_layer if args.expect_layer is not None else 'not specified'}",
        )

    if report.ok:
        report.command_paths["output"] = str(output)
    return report

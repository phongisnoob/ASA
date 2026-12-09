"""Run M2 -> M3 -> M4 as subprocess stages in a temporary workspace."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scripts.jsonio import dump_json
from tools.module_roots import REPO_ROOT

from .core import (
    M2_PHONE_TO_ID,
    M2_ROOT,
    M3_ROOT,
    M4_ROOT,
    MANIFEST_FILENAME,
    SAMPLE_ID_PREFIX,
    Dependencies,
    PipelineInputs,
    Preflight,
    StageFailure,
)
from .per_check import l2arctic_per_check
from .probes import (
    _python_for_console_script,
    _read_decoded_phones,
)
from .render import canonical_phone_sequence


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
    except (subprocess.TimeoutExpired, OSError) as exc:
        timings[name] = {
            "seconds": time.perf_counter() - started,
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
        raise StageFailure(name, message, command=command, returncode=completed.returncode)
    return completed


def _write_json(path: Path, data: dict[str, Any], *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {path}; pass --overwrite to replace it")
    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp_path.write_text(dump_json(data), encoding="utf-8")
        if path.exists() and overwrite:
            os.replace(temp_path, path)
        else:
            try:
                os.link(temp_path, path)
            except (AttributeError, OSError):
                if path.exists():
                    raise FileExistsError(
                        f"output already exists: {path}; pass --overwrite to replace it"
                    ) from None
                os.replace(temp_path, path)
            else:
                temp_path.unlink()
    finally:
        if temp_path.exists():
            temp_path.unlink()


@dataclass
class _Workspace:
    """One run's temporary directory, subprocess environment and stage timings."""

    root: Path
    sample_id: str
    speaker_id: str
    manifest_path: Path
    env: dict[str, str]
    runner: Callable[..., Any]
    timings: dict[str, Any] = field(default_factory=dict)
    started: float = field(default_factory=time.perf_counter)

    def run(
        self, name: str, command: list[str], cwd: Path, timeout: int
    ) -> subprocess.CompletedProcess[str]:
        return _run_stage(name, command, cwd, timeout, self.env, self.runner, self.timings)

    def command_of(self, stage: str) -> list[str]:
        return list(self.timings[stage]["command"])

    def stop_clock(self) -> None:
        self.timings["total"] = {"seconds": time.perf_counter() - self.started}


@dataclass(frozen=True)
class _M2Outputs:
    corpus_manifest_path: Path
    canonical_audio: Path
    json_path: Path
    record: dict[str, Any]


@dataclass(frozen=True)
class _M3Outputs:
    json_path: Path
    scores_path: Path
    metadata: dict[str, Any]
    decoded_phones: list[str]


def _offline_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
    )
    return env


def _create_workspace(inputs: PipelineInputs, deps: Dependencies, *, keep: bool) -> _Workspace:
    output_root = REPO_ROOT / ".tmp"
    output_root.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="demo-cli-", dir=output_root))
    workspace = _Workspace(
        root=root,
        sample_id=f"{SAMPLE_ID_PREFIX}{uuid.uuid4().hex[:12]}",
        speaker_id="DEMO_ANONYMOUS",
        manifest_path=root / MANIFEST_FILENAME,
        env=_offline_env(),
        runner=deps.runner,
    )
    try:
        (root / "input").mkdir(parents=True)
        with workspace.manifest_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=("sample_id", "audio_path", "reference_text", "speaker_id")
            )
            writer.writeheader()
            writer.writerow(
                {
                    "sample_id": workspace.sample_id,
                    "audio_path": str(inputs.audio_path),
                    "reference_text": inputs.script_text,
                    "speaker_id": workspace.speaker_id,
                }
            )
    except OSError as exc:
        if not keep:
            shutil.rmtree(root, ignore_errors=True)
        raise StageFailure("temporary workspace", str(exc)) from exc
    return workspace


@contextmanager
def _attach_failure_context(workspace: _Workspace, *, keep: bool) -> Iterator[None]:
    """Give every failure the timings and workspace, and remove the workspace unless kept."""
    try:
        yield
    except Exception as exc:
        workspace.stop_clock()
        if not keep:
            shutil.rmtree(workspace.root, ignore_errors=True)
        failure = (
            exc
            if isinstance(exc, StageFailure)
            else StageFailure("pipeline artifacts", f"{type(exc).__name__}: {exc}")
        )
        failure.timings = dict(workspace.timings)
        failure.workspace = str(workspace.root)
        if failure is exc:
            raise
        raise failure from exc


def _run_m2(workspace: _Workspace, inputs: PipelineInputs) -> _M2Outputs:
    """prepare-corpus, validate-corpus and legacy MFA alignment, then check M2's outputs."""
    corpus_dir = workspace.root / "m2_corpus"
    aligned_dir = workspace.root / "m2_alignment"
    m2 = inputs.m2_command
    workspace.run(
        "prepare-corpus",
        [
            m2,
            "prepare-corpus",
            "--manifest",
            str(workspace.manifest_path),
            "--output",
            str(corpus_dir),
            "--text-field",
            "reference_text",
            "--target-sample-rate",
            "16000",
        ],
        M2_ROOT,
        3600,
    )
    validation = workspace.run(
        "validate-corpus",
        [m2, "validate-corpus", "--corpus", str(corpus_dir), "--json"],
        M2_ROOT,
        3600,
    )
    try:
        validation_data = json.loads(validation.stdout)
    except json.JSONDecodeError as exc:
        raise StageFailure(
            "validate-corpus",
            f"asa-m2 validate-corpus returned invalid JSON: {exc}",
            command=workspace.command_of("validate-corpus"),
        ) from exc
    if not validation_data.get("ok"):
        issues = json.dumps(validation_data.get("issues", []), ensure_ascii=False)
        raise StageFailure(
            "validate-corpus",
            f"M2 validate-corpus reported issues: {issues}",
            command=workspace.command_of("validate-corpus"),
        )
    workspace.run(
        "align-mfa",
        [
            m2,
            "align-mfa",
            "--corpus",
            str(corpus_dir),
            "--output",
            str(aligned_dir),
            "--mode",
            "legacy",
            "--acoustic-model",
            inputs.mfa_acoustic_model,
        ],
        M2_ROOT,
        3600,
    )

    corpus_manifest_path = corpus_dir / "corpus_manifest.json"
    corpus_manifest = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
    rows = [
        row
        for row in corpus_manifest.get("samples", [])
        if row.get("sample_id") == workspace.sample_id
    ]
    if len(rows) != 1:
        raise StageFailure(
            "M2 artifacts", "M2 corpus manifest did not contain exactly one uploaded sample"
        )
    canonical_audio = (corpus_dir / rows[0]["audio"]["output_wav"]).resolve()
    json_path = aligned_dir / "json" / f"{workspace.sample_id}.json"
    if not canonical_audio.is_file() or not json_path.is_file():
        raise StageFailure(
            "M2 artifacts", "M2 did not produce the expected canonical WAV and alignment JSON"
        )
    record = json.loads(json_path.read_text(encoding="utf-8"))
    if (
        record.get("sample_id") != workspace.sample_id
        or record.get("alignment_metadata", {}).get("status") != "success"
    ):
        raise StageFailure(
            "M2 alignment",
            f"M2 alignment unsuccessful; quality_flags={record.get('quality_flags', [])}",
        )
    return _M2Outputs(corpus_manifest_path, canonical_audio, json_path, record)


def _run_m3(
    workspace: _Workspace,
    inputs: PipelineInputs,
    m2: _M2Outputs,
    checkpoint_path: Path,
    deps: Dependencies,
) -> _M3Outputs:
    m3_dir = workspace.root / "m3"
    m3_dir.mkdir(parents=True, exist_ok=True)
    json_path = m3_dir / f"{workspace.sample_id}.m3.json"
    scores_path = m3_dir / f"{workspace.sample_id}.m3.npz"
    workspace.run(
        "asa-m3 predict",
        [
            inputs.m3_command,
            "predict",
            "--audio",
            str(m2.canonical_audio),
            "--m2-corpus-manifest",
            str(m2.corpus_manifest_path),
            "--sample-id",
            workspace.sample_id,
            "--speaker-id",
            workspace.speaker_id,
            "--checkpoint",
            str(checkpoint_path),
            "--output",
            str(m3_dir),
        ],
        M3_ROOT,
        1800,
    )
    if not json_path.is_file() or not scores_path.is_file():
        raise StageFailure(
            "asa-m3 predict",
            "M3 predict did not write its JSON+NPZ contract pair",
            command=workspace.command_of("asa-m3 predict"),
        )
    decoded_reader = deps.decoded_reader or (
        lambda path, py: _read_decoded_phones(path, py, deps.runner)
    )
    decoded = decoded_reader(scores_path, _python_for_console_script(inputs.m3_command))
    return _M3Outputs(
        json_path, scores_path, json.loads(json_path.read_text(encoding="utf-8")), decoded
    )


def _run_m4(
    workspace: _Workspace,
    inputs: PipelineInputs,
    m2: _M2Outputs,
    m3: _M3Outputs,
    calibration_path: Path | None,
) -> dict[str, Any]:
    m4_dir = workspace.root / "m4"
    m4_dir.mkdir(parents=True, exist_ok=True)
    json_path = m4_dir / f"{workspace.sample_id}.m4.json"
    command = [
        inputs.m4_command,
        "analyze",
        "--phone-to-id",
        str(M2_PHONE_TO_ID),
        "--m2-json",
        str(m2.json_path),
        "--m3-json",
        str(m3.json_path),
        "--m3-scores",
        str(m3.scores_path),
        "--output",
        str(json_path),
        "--quiet",
    ]
    if calibration_path is not None:
        command.extend(["--calibration", str(calibration_path)])
    workspace.run("asa-m4 analyze", command, M4_ROOT, 300)
    if not json_path.is_file():
        raise StageFailure(
            "asa-m4 analyze",
            "M4 analyze did not write its result JSON",
            command=workspace.command_of("asa-m4 analyze"),
        )
    result = json.loads(json_path.read_text(encoding="utf-8"))
    if result.get("sample_id") != workspace.sample_id or result.get("kind") != "asa_m4_mdd_result":
        raise StageFailure(
            "asa-m4 analyze",
            "M4 output identity or schema kind did not match the requested sample",
            command=workspace.command_of("asa-m4 analyze"),
        )
    return result


def _is_synthetic(m2: _M2Outputs, m3: _M3Outputs, m4_result: dict[str, Any]) -> bool:
    return bool(
        (m2.record.get("provenance") or {}).get("synthetic")
        or m3.metadata.get("synthetic")
        or m4_result.get("synthetic")
        or (m4_result.get("provenance") or {}).get("synthetic")
    )


def _run_pipeline(
    args: argparse.Namespace, report: Preflight, deps: Dependencies
) -> tuple[dict[str, Any], str]:
    """Run M2 -> M3 -> M4 for one passed preflight and write the JSON report."""
    keep = bool(args.keep)
    inputs = report.ready_inputs()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    calibration_path = (
        None if args.calibration is None else Path(args.calibration).expanduser().resolve()
    )
    workspace = _create_workspace(inputs, deps, keep=keep)
    with _attach_failure_context(workspace, keep=keep):
        m2 = _run_m2(workspace, inputs)
        m3 = _run_m3(workspace, inputs, m2, checkpoint_path, deps)
        per_started = time.perf_counter()
        per_check = l2arctic_per_check(inputs.audio_path, m3.decoded_phones)
        workspace.timings["PER wiring check"] = {"seconds": time.perf_counter() - per_started}
        m4_result = _run_m4(workspace, inputs, m2, m3, calibration_path)
        workspace.stop_clock()
        payload = {
            "analysis_status": m4_result.get("analysis_status"),
            "synthetic": _is_synthetic(m2, m3, m4_result),
            "calibration_artifact": inputs.calibration,
            "device": inputs.m3_device,
            "checkpoint": inputs.checkpoint,
            "script": inputs.script_text,
            "input_audio": inputs.audio_info,
            "sample_id": workspace.sample_id,
            "canonical_phone_sequence": canonical_phone_sequence(m2.record),
            "free_decoded_phone_sequence": m3.decoded_phones,
            "per_check": per_check,
            "timings_seconds": {key: value["seconds"] for key, value in workspace.timings.items()},
            "commands": workspace.timings,
            "m2_record": m2.record,
            "m3_metadata": m3.metadata,
            "m4_result": m4_result,
            "retained_workspace": str(workspace.root) if keep else None,
        }
        try:
            _write_json(inputs.output_path, payload, overwrite=args.overwrite)
        except OSError as exc:
            raise StageFailure("JSON output", str(exc)) from exc
    if not keep:
        shutil.rmtree(workspace.root, ignore_errors=True)
    return payload, str(inputs.output_path)

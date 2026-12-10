"""Settings, shared types and errors for the demo pipeline CLI."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scripts.checks import CheckStatus
from tools.module_roots import module_root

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
    status: CheckStatus
    detail: str


@dataclass(frozen=True)
class AudioProbe:
    format: str
    sample_rate: int
    channels: int
    duration_s: float


@dataclass(frozen=True)
class PipelineInputs:
    """What a passed preflight guarantees; the pipeline reads only this, never ``Preflight``."""

    script_text: str
    audio_path: Path
    audio_info: dict[str, Any]
    checkpoint: dict[str, Any]
    calibration: dict[str, Any] | None
    m3_device: str
    mfa_acoustic_model: str
    m2_command: str
    m3_command: str
    m4_command: str
    output_path: Path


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
        return not any(check.status.blocks_run for check in self.checks)

    @property
    def exit_code(self) -> int:
        return 0 if self.ok else 2

    def ready_inputs(self) -> PipelineInputs:
        """Return the pipeline inputs, or raise if a value a passed preflight records is absent."""
        missing = [
            name
            for name, value in (
                ("script", self.script_text),
                ("audio", self.audio_info),
                ("M3 checkpoint", self.checkpoint),
                ("M3 runtime device", self.m3_device),
                ("MFA acoustic model", self.mfa_acoustic_model),
                ("JSON output", self.command_paths.get("output")),
            )
            if value is None
        ]
        if not self.ok or missing:
            raise StageFailure(
                "preflight",
                "preflight did not record: " + ", ".join(missing or ["a passing result"]),
            )
        assert self.script_text is not None and self.audio_info is not None
        assert self.checkpoint is not None and self.m3_device is not None
        assert self.mfa_acoustic_model is not None
        return PipelineInputs(
            script_text=self.script_text,
            audio_path=Path(self.audio_info["path"]),
            audio_info=self.audio_info,
            checkpoint=self.checkpoint,
            calibration=self.calibration,
            m3_device=self.m3_device,
            mfa_acoustic_model=self.mfa_acoustic_model,
            m2_command=self.command_paths.get("asa-m2") or "asa-m2",
            m3_command=self.command_paths.get("asa-m3") or "asa-m3",
            m4_command=self.command_paths.get("asa-m4") or "asa-m4",
            output_path=Path(str(self.command_paths["output"])),
        )


@dataclass(frozen=True)
class Dependencies:
    which: Callable[[str], str | None] = shutil.which
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run
    audio_probe: Callable[[Path], Any] | None = None
    checkpoint_reader: Callable[[Path, str], dict[str, Any]] | None = None
    device_probe: Callable[[str], str] | None = None
    decoded_reader: Callable[[Path, str], list[str]] | None = None


class StageFailure(RuntimeError):
    """A pipeline step failed; carries what the terminal report needs to explain it."""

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
        self.timings: dict[str, Any] = {}
        self.workspace: str | None = None

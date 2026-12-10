from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from fastapi import HTTPException

RUN_ID_RE = re.compile(r"^[a-f0-9]{32}$")
# Same rule as asa_m2.utils.paths.validate_identifier: safe as a single file-name component.
IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
WORK_ROOT = Path(os.environ.get("ASA_WORK_ROOT", "/work")).resolve()


def checked_run_id(value: str) -> str:
    if not RUN_ID_RE.fullmatch(value):
        raise HTTPException(
            status_code=422, detail="request_id must be a 32-character lowercase hex token"
        )
    return value


def checked_identifier(value: str, kind: str) -> str:
    if not IDENTIFIER_RE.fullmatch(value) or ".." in value:
        raise HTTPException(
            status_code=422,
            detail=f"{kind} may only use A-Z a-z 0-9 _ . - and must start with a letter or digit",
        )
    return value


def work_path(value: str | Path) -> Path:
    candidate = Path(value).resolve()
    try:
        candidate.relative_to(WORK_ROOT)
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail="artifact path is outside the shared work directory"
        ) from exc
    if not candidate.is_file():
        raise HTTPException(
            status_code=404, detail=f"required artifact is missing: {candidate.name}"
        )
    return candidate


def run_cli(
    args: list[str], *, timeout: int = 3600, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            args,
            cwd=cwd,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
            env=os.environ.copy(),
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail=f"required module command is unavailable: {args[0]}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(
            status_code=504, detail=f"module command exceeded its {timeout}s timeout"
        ) from exc
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
        raise HTTPException(status_code=422, detail=f"{args[0]} failed: {detail[-4000:]}")
    return result

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from fastapi import HTTPException

RUN_ID_RE = re.compile(r"^[a-f0-9]{32}$")
# Same rule as asa_m2.utils.paths.validate_identifier: safe as a single file-name component.
IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
WORK_ROOT = Path(os.environ.get("ASA_WORK_ROOT", "/work")).resolve()
# The modification time of this file in a workspace says when a service last used the workspace.
LEASE_NAME = ".lease"
LEASE_SECONDS = 60.0
log = logging.getLogger("asa.services")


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


def remove_tree(path: Path, root: Path) -> bool:
    """Delete ``path`` as far as possible; True only if nothing is left. Never raises OSError.

    Failures are logged with the path inside ``root``. A symbolic link is not followed.
    """

    def report(_function: object, item: str, error: BaseException) -> None:
        if not isinstance(error, FileNotFoundError):
            name = Path(item).relative_to(root).as_posix()
            log.warning("could not delete %s: %s", name, type(error).__name__)

    shutil.rmtree(path, onexc=report)
    return not os.path.lexists(path)


@contextmanager
def keep_lease(run_dir: Path) -> Iterator[None]:
    """Renew the lease of ``run_dir`` every ``LEASE_SECONDS``, so M2 does not sweep it.

    Raises FileNotFoundError, and creates nothing, when there is no such workspace.
    """
    lease = run_dir / LEASE_NAME
    lease.touch()
    ended = threading.Event()

    def renew() -> None:
        while not ended.wait(LEASE_SECONDS):
            try:
                os.utime(lease)  # never creates it: a deleted workspace must stay deleted
            except OSError as exc:
                log.warning("lease of %s not renewed: %s", run_dir.name, type(exc).__name__)

    thread = threading.Thread(target=renew, daemon=True)
    thread.start()
    try:
        yield
    finally:
        ended.set()
        thread.join()


@contextmanager
def use_workspace(request_id: str) -> Iterator[Path]:
    """The workspace M2 created for this request, leased while M3 or M4 reads and writes in it.

    404 if it does not exist. The modules' writers create missing directories, so if it is deleted
    meanwhile, what they wrote is removed again and the request fails with 410.
    """
    run_dir = WORK_ROOT / checked_run_id(request_id)
    lease = run_dir / LEASE_NAME
    try:
        lease.touch()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="request workspace does not exist") from None
    try:
        with keep_lease(run_dir):
            yield run_dir
    finally:
        try:
            os.utime(lease)
        except FileNotFoundError as missing:
            # With the request's own error, if it has one: the client only gets the 410.
            error = missing.__context__
            log.warning("workspace %s was deleted while in use", request_id, exc_info=error)
            remove_tree(run_dir, WORK_ROOT)
            raise HTTPException(
                status_code=410, detail="request workspace was deleted while it was in use"
            ) from None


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

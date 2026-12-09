#!/usr/bin/env python3
"""Preflight the isolated MFA environment without downloading by default."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

if __package__ in {None, ""}:  # support `python scripts/check_mfa_env.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.checks import CheckStatus  # noqa: E402

EXPECTED_VERSION = "3.4.3"
DEFAULT_ACOUSTIC_MODEL = "english_us_arpa"
GENERATED_DICTIONARY = "generated"
_VERSION_RE = re.compile(
    r"(?<![\d.])(\d+\.\d+\.\d+(?:[._+-]?[A-Za-z0-9]+(?:[._+-][A-Za-z0-9]+)*)?)(?![\w.])"
)


@dataclass
class Check:
    status: CheckStatus
    name: str
    detail: str


def _tail(result: subprocess.CompletedProcess[str]) -> str:
    lines = (result.stderr or result.stdout or "").strip().splitlines()
    return lines[-1] if lines else "no CLI output"


def _is_path_reference(value: str) -> bool:
    return Path(value).suffix.lower() == ".zip" or "/" in value or "\\" in value


def _is_missing_model(result: subprocess.CompletedProcess[str]) -> bool:
    output = f"{result.stdout or ''}\n{result.stderr or ''}".lower()
    markers = ("not installed", "not found", "could not find", "does not exist")
    return any(token in output for token in markers)


def _check_root_dir() -> Check:
    value = os.environ.get("MFA_ROOT_DIR", "").strip()
    if not value:
        return Check(
            CheckStatus.MISSING,
            "MFA_ROOT_DIR",
            "chưa đặt; đặt MFA_ROOT_DIR tới thư mục lưu model MFA và cho phép ghi",
        )

    root = Path(value).expanduser()
    probe: Path | None = None
    try:
        root.mkdir(parents=True, exist_ok=True)
        if not root.is_dir():
            raise NotADirectoryError(str(root))
        with tempfile.NamedTemporaryFile(
            prefix=".asa-mfa-write-check-", dir=root, delete=False
        ) as handle:
            probe = Path(handle.name)
            handle.write(b"write check")
        probe.unlink()
        return Check(CheckStatus.OK, "MFA_ROOT_DIR", f"ghi được: {root}")
    except OSError as exc:
        if probe is not None:
            try:
                probe.unlink(missing_ok=True)
            except OSError:
                pass
        return Check(
            CheckStatus.ERROR,
            "MFA_ROOT_DIR",
            f"không tạo/ghi được {root}: {exc}; chọn thư mục có quyền ghi",
        )


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )


def _probe_model(
    model_type: str,
    model: str,
    executable: str | None,
    version_ok: bool,
) -> tuple[Check, bool]:
    label = "Acoustic model" if model_type == "acoustic" else "Dictionary"
    path = Path(model).expanduser()
    if path.is_file():
        return Check(CheckStatus.OK, label, f"file có sẵn: {path}"), False
    if _is_path_reference(model):
        return Check(
            CheckStatus.MISSING,
            label,
            f"không thấy file {path}; đặt đường dẫn hợp lệ hoặc dùng tên model đã lưu",
        ), False
    if executable is None:
        return Check(
            CheckStatus.MISSING, label, "cần cài môi trường MFA trước khi kiểm tra model"
        ), False
    if not version_ok:
        return Check(
            CheckStatus.ERROR,
            label,
            f"bỏ qua kiểm tra model vì cần MFA {EXPECTED_VERSION} chính xác",
        ), False

    try:
        result = _run([executable, "model", "inspect", model_type, model])
    except (OSError, subprocess.SubprocessError) as exc:
        return (
            Check(
                CheckStatus.ERROR,
                label,
                f"không kiểm tra được bằng `mfa model inspect`: {exc}; kiểm tra cài đặt MFA và "
                "chạy lại",
            ),
            False,
        )
    if result.returncode == 0:
        return Check(CheckStatus.OK, label, f"đã cài: {model}"), False
    if not _is_missing_model(result):
        return (
            Check(
                CheckStatus.ERROR,
                label,
                f"`mfa model inspect` lỗi: {_tail(result)}; kiểm tra MFA_ROOT_DIR và cài đặt MFA",
            ),
            False,
        )
    return (
        Check(
            CheckStatus.MISSING,
            label,
            f"{model!r} chưa có; tải bằng `mfa model download {model_type} {model}` hoặc đặt file "
            "model hợp lệ",
        ),
        True,
    )


def _network_available() -> bool:
    request = urllib.request.Request(
        "https://github.com/MontrealCorpusTools/mfa-models",
        method="HEAD",
    )
    try:
        with urllib.request.urlopen(request, timeout=5):
            return True
    except (OSError, TimeoutError):
        return False


def _download_missing(
    checks: list[Check],
    pending: list[tuple[int, str, str]],
    executable: str | None,
    *,
    allowed: bool,
    root_ok: bool,
    version_ok: bool,
) -> None:
    if not allowed or not pending or executable is None or not root_ok or not version_ok:
        return
    if not _network_available():
        checks.append(
            Check(
                CheckStatus.ERROR,
                "MFA model registry",
                "không kết nối được GitHub; chưa thử tải model; kết nối mạng rồi chạy lại "
                "--download",
            )
        )
        return

    checks.append(Check(CheckStatus.OK, "MFA model registry", "có kết nối mạng tới GitHub"))
    for index, model_type, model in pending:
        command = [executable, "model", "download", model_type, model]
        try:
            result = _run(command)
        except (OSError, subprocess.SubprocessError) as exc:
            checks[index] = Check(
                CheckStatus.ERROR,
                checks[index].name,
                f"lệnh tải thất bại: {exc}; kiểm tra mạng và MFA_ROOT_DIR rồi chạy lại",
            )
            continue
        if result.returncode != 0:
            checks[index] = Check(
                CheckStatus.ERROR,
                checks[index].name,
                f"lệnh tải thất bại: {_tail(result)}; kiểm tra mạng và MFA_ROOT_DIR rồi chạy lại",
            )
            continue
        try:
            inspected = _run([executable, "model", "inspect", model_type, model])
        except (OSError, subprocess.SubprocessError) as exc:
            checks[index] = Check(
                CheckStatus.ERROR,
                checks[index].name,
                f"tải xong nhưng inspect lỗi: {exc}; kiểm tra MFA_ROOT_DIR và chạy inspect lại",
            )
            continue
        if inspected.returncode == 0:
            checks[index] = Check(
                CheckStatus.OK, checks[index].name, f"đã tải và xác nhận: {model}"
            )
        else:
            checks[index] = Check(
                CheckStatus.ERROR,
                checks[index].name,
                f"tải xong nhưng chưa inspect được: {_tail(inspected)}; kiểm tra MFA_ROOT_DIR và "
                "chạy inspect lại",
            )


def _print_report(checks: Sequence[Check], acoustic_model: str) -> int:
    print(f"{'TRẠNG THÁI':<12} | {'KIỂM TRA':<24} | KẾT QUẢ / CÁCH SỬA")
    print("-" * 100)
    for check in checks:
        print(f"{check.status:<12} | {check.name:<24} | {check.detail}")
    print(f"\nASA_MFA_ACOUSTIC_MODEL={acoustic_model}")
    return 0 if not any(check.status.blocks_run for check in checks) else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--acoustic-model",
        default=None,
        help=(
            "MFA legacy acoustic model name or path (default: ASA_MFA_ACOUSTIC_MODEL, "
            f"then {DEFAULT_ACOUSTIC_MODEL})"
        ),
    )
    parser.add_argument(
        "--dictionary",
        default=GENERATED_DICTIONARY,
        help=(
            "dictionary name/path; default 'generated' matches M2 prepare-corpus and needs no MFA "
            "dictionary download"
        ),
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="download missing named MFA models only after confirming network access",
    )
    args = parser.parse_args(argv)

    acoustic_model = (
        (args.acoustic_model or "").strip()
        or os.environ.get("ASA_MFA_ACOUSTIC_MODEL", "").strip()
        or DEFAULT_ACOUSTIC_MODEL
    )
    dictionary = args.dictionary.strip()
    checks: list[Check] = []
    executable = shutil.which("mfa")
    checks.append(
        Check(CheckStatus.OK, "MFA CLI", f"tìm thấy: {executable}")
        if executable
        else Check(
            CheckStatus.MISSING, "MFA CLI", "không tìm thấy `mfa`; tạo/activate environment-mfa.yml"
        )
    )
    root_check = _check_root_dir()
    checks.append(root_check)

    version_ok = False
    if executable is None:
        checks.append(
            Check(
                CheckStatus.MISSING,
                "MFA version",
                "không chạy được `mfa version`; cài/activate asa-mfa",
            )
        )
    else:
        try:
            result = _run([executable, "version"])
            version_match = _VERSION_RE.search((result.stdout or "") + "\n" + (result.stderr or ""))
            version = version_match.group(1) if version_match else "không đọc được"
            version_ok = result.returncode == 0 and version == EXPECTED_VERSION
            if version_ok:
                checks.append(Check(CheckStatus.OK, "MFA version", version))
            else:
                reason = (
                    f"{_tail(result)}; tạo lại môi trường từ environment-mfa.yml"
                    if result.returncode != 0
                    else (
                        f"đang có {version}, cần đúng {EXPECTED_VERSION}; tạo lại môi trường từ "
                        "environment-mfa.yml"
                    )
                )
                checks.append(Check(CheckStatus.ERROR, "MFA version", reason))
        except (OSError, subprocess.SubprocessError) as exc:
            checks.append(
                Check(
                    CheckStatus.ERROR,
                    "MFA version",
                    f"không chạy được `mfa version`: {exc}; cài lại môi trường từ "
                    "environment-mfa.yml",
                )
            )

    acoustic_check, acoustic_missing = _probe_model(
        "acoustic", acoustic_model, executable, version_ok
    )
    checks.append(acoustic_check)
    pending: list[tuple[int, str, str]] = []
    if acoustic_missing:
        pending.append((len(checks) - 1, "acoustic", acoustic_model))

    if dictionary == GENERATED_DICTIONARY:
        checks.append(
            Check(
                CheckStatus.OK,
                "Dictionary",
                "M2 tạo từ điển theo corpus trong prepare-corpus; không cần tải dictionary MFA",
            )
        )
    else:
        dictionary_check, dictionary_missing = _probe_model(
            "dictionary", dictionary, executable, version_ok
        )
        checks.append(dictionary_check)
        if dictionary_missing:
            pending.append((len(checks) - 1, "dictionary", dictionary))

    _download_missing(
        checks,
        pending,
        executable,
        allowed=args.download,
        root_ok=root_check.status == CheckStatus.OK,
        version_ok=version_ok,
    )
    return _print_report(checks, acoustic_model)


if __name__ == "__main__":
    raise SystemExit(main())

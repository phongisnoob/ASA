from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_SYNTHETIC = {
    "modules/m2/examples/audio/ex_001.wav",
    "modules/m2/examples/audio/ex_002.wav",
    "modules/m2/examples/audio/ex_003.wav",
    "modules/m4/examples/m3_output_contract/S001.m3.npz",
}
FORBIDDEN_EXTENSIONS = {".zip", ".pt", ".pth", ".ckpt", ".safetensors", ".flac", ".mp3", ".ogg"}
SECRET_PATTERNS = [
    re.compile(r"\bhf_[A-Za-z0-9]{25,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
]
PERSONAL_PATH_PATTERNS = [
    re.compile(r"(?i)[A-Z]:\\Users\\[^\\\s]+"),
    re.compile(r"(?i)[A-Z]:\\Project(?:\\|\b)"),
    re.compile(r"/home/[^/\s]+"),
    re.compile(r"/Users/[^/\s]+"),
]


def iter_files(root: Path):
    """Yield paths Git could publish: tracked plus unignored, untracked files.

    Ignored local assets (for example `.env`, checkpoints, caches and audio) do not
    enter the publication candidate set. If an ignored asset is force-added, Git
    lists it as tracked and the audit examines it.
    """
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        check=True,
        capture_output=True,
    )
    for raw in result.stdout.split(b"\0"):
        if not raw:
            continue
        relative = Path(raw.decode("utf-8", errors="surrogateescape"))
        path = root / relative
        if path.is_file():
            yield path


def audit(root: Path) -> dict:
    findings: list[dict] = []
    included: list[dict] = []
    for path in iter_files(root):
        rel = path.relative_to(root).as_posix()
        # The report contains findings from the previous run; exclude it from
        # its own input so a clean run can clear stale findings.
        if rel == "docs/reports/GITHUB_AUDIT.json":
            continue
        size = path.stat().st_size
        included.append({"path": rel, "bytes": size})
        if path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example"):
            findings.append({"kind": "environment_file", "path": rel})
        if path.suffix.lower() in FORBIDDEN_EXTENSIONS:
            findings.append({"kind": "forbidden_asset", "path": rel})
        if path.suffix.lower() in {".wav", ".npz"} and rel not in ALLOWED_SYNTHETIC:
            findings.append({"kind": "unreviewed_audio_or_array", "path": rel})
        if size > 20 * 1024 * 1024:
            findings.append({"kind": "large_file", "path": rel, "bytes": size})
        # Do not scan this auditor's own regex definitions as if they were
        # leaked machine paths.
        if path.suffix.lower() in {".pyc", ".pyo"} or path.resolve() == Path(__file__).resolve():
            continue
        if size <= 2 * 1024 * 1024:
            try:
                content = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for pattern in SECRET_PATTERNS:
                if pattern.search(content):
                    findings.append(
                        {"kind": "possible_secret", "path": rel, "pattern": pattern.pattern}
                    )
            for pattern in PERSONAL_PATH_PATTERNS:
                if pattern.search(content):
                    findings.append(
                        {"kind": "absolute_personal_path", "path": rel, "pattern": pattern.pattern}
                    )
    return {
        "status": "pass" if not findings else "fail",
        "root": ".",
        "files_scanned": len(included),
        "total_bytes": sum(row["bytes"] for row in included),
        "findings": findings,
        "files": sorted(included, key=lambda row: row["path"]),
        "allowed_synthetic_fixtures": sorted(ALLOWED_SYNTHETIC),
        "note": (
            "Audits tracked and unignored untracked Git candidates; standard-ignored local assets "
            "are excluded unless force-added to the index."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit the ASA monorepo for files that must stay outside Git."
    )
    parser.add_argument("--output", type=Path, default=ROOT / "docs/reports/GITHUB_AUDIT.json")
    args = parser.parse_args()
    result = audit(ROOT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: result[k] for k in ("status", "files_scanned", "total_bytes", "findings")},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

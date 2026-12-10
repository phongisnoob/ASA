"""SHA-256 helpers shared across M4."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def normalise_sha256(value: object) -> str:
    """Return the lower-case 64-hex form of ``value`` or raise ``ValueError``.

    Strict on purpose: a malformed hash must never be compared as if it identified audio.
    """
    if not isinstance(value, str):
        raise ValueError(f"SHA-256 must be a string, got {type(value).__name__}")
    v = value.strip().lower()
    if not _SHA256_RE.match(v):
        raise ValueError(f"not a 64-character hexadecimal SHA-256: {value!r}")
    return v


def sha256_file(path: str | Path) -> str:
    """Hex SHA-256 of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

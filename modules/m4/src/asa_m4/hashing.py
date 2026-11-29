"""SHA-256 helpers shared by the M2 and M3 adapters."""

from __future__ import annotations

import re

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

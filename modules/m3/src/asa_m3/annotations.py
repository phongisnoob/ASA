"""Parser for L2-ARCTIC's manually reviewed phone-tier conventions."""

from __future__ import annotations

import re
from dataclasses import dataclass

PHONE_RE = re.compile(r"^[A-Z]+[012]?$", re.IGNORECASE)


@dataclass(frozen=True)
class Label:
    original: str
    phone: str | None
    status: str
    provenance: str = "l2arctic_manual_annotation"


def parse_manual_phone_label(label: str, known_phones: set[str]) -> Label:
    """Return only verified realized phones; reject uncertain/unsupported labels explicitly."""
    original = label
    fields = [part.strip() for part in label.strip().split(",")]
    fields = [f for f in fields if f]
    if not fields:
        raise ValueError("Empty phone-tier label is not a phone target")
    if len(fields) == 1:
        candidate = fields[0].upper()
        if not PHONE_RE.fullmatch(candidate) or candidate.rstrip("012") not in known_phones:
            raise ValueError(f"Unsupported actual-phone label: {original!r}")
        return Label(original, candidate.rstrip("012"), "reviewed_correct")
    if len(fields) != 3:
        raise ValueError(f"Malformed L2-ARCTIC manual phone tag: {original!r}")
    canonical, perceived, error_type = fields
    error_type = error_type.lower()
    if error_type == "d":
        if perceived.lower() != "sil" or canonical.rstrip("012").upper() not in known_phones:
            raise ValueError(f"Deletion tag must have perceived 'sil': {original!r}")
        return Label(original, None, "verified_deletion")
    if error_type not in {"s", "a"}:
        raise ValueError(f"Unsupported annotation tag: {original!r}")
    if error_type == "s" and canonical.rstrip("012").upper() not in known_phones:
        raise ValueError(f"Substitution target label is outside the canonical inventory: {original!r}")
    if error_type == "a" and canonical.lower() != "sil":
        raise ValueError(f"Insertion tag must start with 'sil': {original!r}")
    if perceived.lower() == "err" or "*" in perceived:
        raise ValueError(f"Uncertain or noncanonical perceived phone: {original!r}")
    actual = perceived.upper()
    if actual.lower() == "sil" or not PHONE_RE.fullmatch(actual) or actual.rstrip("012") not in known_phones:
        raise ValueError(f"Unsupported perceived phone: {original!r}")
    return Label(original, actual.rstrip("012"), "verified_" + ("substitution" if error_type == "s" else "insertion"))

"""Cross-checks between the M2 record and the M3 evidence (same recording?)."""

from __future__ import annotations

from ..config import M4Config
from ..exceptions import InputMismatchError, M2SchemaError
from ..schemas.m2_input import M2Record
from ..schemas.m3_input import M3Evidence


def validate_pair(m2: M2Record, m3: M3Evidence, cfg: M4Config) -> list[str]:
    """Raise on mixed-up recordings/speakers; return non-fatal warnings."""
    warnings: list[str] = []

    if m2.schema_version not in cfg.schema.m2_schema_versions:
        raise M2SchemaError(
            f"Unsupported M2 schema_version {m2.schema_version!r}; "
            f"supported: {list(cfg.schema.m2_schema_versions)}"
        )
    if m2.sample_id != m3.meta.sample_id:
        raise InputMismatchError(
            f"sample_id mismatch: M2={m2.sample_id!r} vs M3={m3.meta.sample_id!r}. "
            "Refusing to mix recordings."
        )

    s2, s3 = m2.speaker_id, m3.meta.speaker_id
    if s2 is not None and s3 is not None:
        if s2 != s3:
            raise InputMismatchError(f"speaker_id mismatch: M2={s2!r} vs M3={s3!r}.")
    elif not cfg.input_checks.allow_missing_speaker_id:
        raise InputMismatchError("speaker_id missing in M2 or M3 and policy forbids it.")
    else:
        warnings.append("speaker_id_not_comparable")

    h2, h3 = m2.audio_sha256, m3.meta.audio_sha256
    if h2 is not None and h3 is not None:
        if h2 != h3:
            raise InputMismatchError("audio_sha256 differs between M2 and M3 (different audio).")
    elif cfg.input_checks.require_audio_hash_match:
        raise InputMismatchError("audio hash not available on both sides but policy requires it.")
    else:
        warnings.append("audio_hash_not_comparable")
    return warnings


def audio_hash_status(m2: M2Record, m3: M3Evidence) -> str:
    """``matched`` | ``not_comparable`` (a mismatch never gets here: validate_pair raises)."""
    h2, h3 = m2.audio_sha256, m3.meta.audio_sha256
    return "matched" if (h2 is not None and h3 is not None and h2 == h3) else "not_comparable"

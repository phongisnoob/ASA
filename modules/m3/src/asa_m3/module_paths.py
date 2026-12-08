"""Resolve sibling ASA modules for monorepo and standalone checkouts."""

from __future__ import annotations

import os
from pathlib import Path

M3_ROOT = Path(__file__).resolve().parents[2]
ASA_ROOT = M3_ROOT.parent.parent


def resolve_m3_local_path(value: str | Path) -> Path:
    """Resolve relative local-model paths from the ASA repository root."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ASA_ROOT / path
    return path.resolve()


def configured_xlsr_dir(explicit: str | Path | None = None) -> Path:
    """Resolve the inference-only local encoder path without changing checkpoint config."""
    if explicit is not None:
        return resolve_m3_local_path(explicit)
    configured = os.environ.get("ASA_M3_XLSR_DIR") or os.environ.get("ASA_XLSR_MODEL_DIR")
    if configured:
        return resolve_m3_local_path(configured)
    return resolve_m3_local_path("local-models/m3/models/xls-r-300m")


def _module_root(env_name: str, module_name: str, legacy: Path) -> Path:
    configured = os.environ.get(env_name)
    if configured:
        return Path(configured).expanduser().resolve()

    monorepo_candidate = M3_ROOT.parent / module_name
    if monorepo_candidate.is_dir():
        return monorepo_candidate.resolve()

    # Keep the original standalone project layout usable without baking it into
    # the monorepo's default paths.
    return (M3_ROOT.parent / legacy).resolve()


M2_ROOT = _module_root("ASA_M2_ROOT", "m2", Path("ASA_M2_Phonetic_Frontend"))
M4_ROOT = _module_root("ASA_M4_ROOT", "m4", Path("asa-m4.1") / "m4")

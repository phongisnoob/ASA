"""Resolve sibling ASA modules for monorepo and standalone checkouts."""

from __future__ import annotations

import os
from pathlib import Path

M3_ROOT = Path(__file__).resolve().parents[2]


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

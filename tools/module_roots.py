"""Locate the M2/M3/M4 module trees for repository scripts and tools.

One resolution rule for everything outside the module packages, matching
``asa_m3.module_paths``: an ``ASA_M2_ROOT`` / ``ASA_M3_ROOT`` / ``ASA_M4_ROOT``
environment variable wins; otherwise the monorepo's ``modules/<name>`` is used.

The module packages themselves stay independent; this file is not imported by them.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Literal

ModuleName = Literal["m2", "m3", "m4"]

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT_ENV_VARS: dict[ModuleName, str] = {
    "m2": "ASA_M2_ROOT",
    "m3": "ASA_M3_ROOT",
    "m4": "ASA_M4_ROOT",
}
PACKAGES: dict[ModuleName, str] = {"m2": "asa_m2", "m3": "asa_m3", "m4": "asa_m4"}


def module_root(name: ModuleName) -> Path:
    """Return the module's root directory, honouring its ``ASA_<NAME>_ROOT`` override."""
    configured = os.environ.get(ROOT_ENV_VARS[name], "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return REPO_ROOT / "modules" / name


def module_src(name: ModuleName) -> Path:
    return module_root(name) / "src"


def make_importable(name: ModuleName) -> None:
    """Let this process import ``asa_<name>`` without installing it.

    An explicit ``ASA_<NAME>_ROOT`` always wins. Otherwise an installed package is used
    as is, and the monorepo source tree is added only when the package is not installed.
    """
    explicit = bool(os.environ.get(ROOT_ENV_VARS[name], "").strip())
    if not explicit and importlib.util.find_spec(PACKAGES[name]) is not None:
        return
    source = str(module_src(name))
    if source not in sys.path:
        sys.path.insert(0, source)


def pythonpath_with(name: ModuleName, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return an environment for a child interpreter that can import ``asa_<name>``."""
    env = dict(os.environ if base_env is None else base_env)
    existing = env.get("PYTHONPATH")
    source = str(module_src(name))
    env["PYTHONPATH"] = source if not existing else os.pathsep.join([source, existing])
    return env

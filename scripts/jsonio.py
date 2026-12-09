"""One JSON serialisation for script outputs: UTF-8, non-ASCII kept, 2-space indent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def write_json(path: Path, payload: Any) -> None:
    path.write_text(dump_json(payload), encoding="utf-8")

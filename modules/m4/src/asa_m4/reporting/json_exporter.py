"""Deterministic JSON export (stable key order, no NaN/Inf, UTF-8)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, float) and obj != obj:  # NaN -> null (never silently written as NaN)
        return None
    return obj


def dumps(result: dict[str, Any], indent: int = 2) -> str:
    return (
        json.dumps(to_jsonable(result), indent=indent, ensure_ascii=False, allow_nan=False) + "\n"
    )


def write_json(result: dict[str, Any], path: str | Path, indent: int = 2) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(dumps(result, indent), encoding="utf-8", newline="\n")
    return p

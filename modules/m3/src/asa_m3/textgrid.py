"""Small reader for the long TextGrid format used in L2-ARCTIC."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    start: float
    end: float
    text: str


def parse_textgrid(text: str) -> dict[str, list[Interval]]:
    tiers: dict[str, list[Interval]] = {}
    lines = text.lstrip("\ufeff").splitlines()
    tier_name = None
    current: dict[str, str] | None = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("name = "):
            match = re.match(r'name\s*=\s*"(.*)"\s*$', stripped)
            tier_name = match.group(1) if match else None
            if tier_name is not None: tiers.setdefault(tier_name, [])
        elif stripped.startswith("intervals ["):
            current = {}
        elif current is not None and "=" in stripped:
            key, value = (part.strip() for part in stripped.split("=", 1))
            if key in {"xmin", "xmax", "text"}:
                if key == "text":
                    match = re.match(r'"(.*)"\s*$', value)
                    current[key] = match.group(1) if match else value.strip('"')
                else: current[key] = value
                if set(current) == {"xmin", "xmax", "text"}:
                    if tier_name is None: raise ValueError("Interval without a named tier")
                    tiers[tier_name].append(Interval(float(current["xmin"]), float(current["xmax"]), current["text"]))
                    current = None
    return tiers

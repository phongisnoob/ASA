"""How many word-final consonants do ten ARCTIC sentences offer, and how precise is kappa on them?

    python final_consonants.py L2_ARCTIC_FOLDER OUTPUT.json

Reads the public L2-ARCTIC phone labels of its Vietnamese speakers. Never reads HANU.
Writes totals only.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from annotation_design import SEED, Z, kappa_unit_variance

VIETNAMESE = ("HQTV", "PNV", "THV", "TLV")
VOWELS = set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
GROUPS = {
    "final_consonants": None,
    "final_stops": set("PTKBDG"),
    "final_voiceless_stops": set("PTK"),
}
Interval = tuple[float, float, str]


def tiers(text: str) -> dict[str, list[Interval]]:
    """Interval tiers of a long-format TextGrid, by lower-case name."""
    found = {}
    for block in re.split(r"item \[\d+\]:", text)[1:]:
        name = re.search(r'name = "(.*?)"', block)
        cells = re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "(.*?)"', block)
        if name:
            found[name[1].lower()] = [(float(a), float(b), t.strip()) for a, b, t in cells]
    return found


def final_phones(words: list[Interval], phones: list[Interval]) -> list[tuple[str, str]]:
    """(canonical phone, error tag or '') of the last target phone of every word."""
    out = []
    for start, end, word in words:
        if word.lower() in ("", "sil", "sp"):
            continue
        last = None
        for a, b, label in phones:
            if start <= (a + b) / 2 <= end:
                parts = [re.sub(r"\d", "", p.strip().upper()) for p in label.split(",")]
                tag = parts[2] if len(parts) > 2 else ""
                if parts[0] not in ("", "SIL", "SP", "SPN") and tag != "A":
                    last = (parts[0], tag)
        if last:
            out.append(last)
    return out


def count(finals: list[tuple[str, str]]) -> Counter[str]:
    c: Counter[str] = Counter()
    for phone, tag in finals:
        for group, members in GROUPS.items():
            if phone not in VOWELS and (members is None or phone in members):
                c[group] += 1
                c[group + "_errors"] += tag != ""
                c[group + "_deleted"] += tag == "D"
    return c


def summarise(prompts: list[Counter[str]], total: Counter[str], speakers: int = 20) -> dict:
    """Targets in ten random prompts, and the kappa half-width they give (kappa .45, DEFF 1.5)."""
    rng = np.random.default_rng(SEED)
    out = {}
    for group in GROUPS:
        per = np.array([p[group] for p in prompts])
        draws = np.array([rng.choice(per, 10, replace=False).sum() for _ in range(5000)])
        rate = total[group + "_errors"] / total[group]
        unit = kappa_unit_variance(0.45, rate)
        out[group] = {
            "targets_per_10_sentences": float(per.mean() * 10),
            "range_5_95": np.percentile(draws, [5, 95]).tolist(),
            "error_share": rate,
            "deleted_share": total[group + "_deleted"] / total[group],
            "kappa_half_width_20_speakers": float(
                Z * np.sqrt(1.5 * unit / (per.mean() * 10 * speakers))
            ),
        }
    return out


def main(corpus: Path, output: Path) -> None:
    prompts: dict[str, Counter[str]] = {}
    total: Counter[str] = Counter()
    used, files = set(), 0
    for speaker in VIETNAMESE:
        for path in sorted((corpus / speaker).rglob("annotation/*.TextGrid")):
            grid = tiers(path.read_text("utf-8", errors="replace"))
            found = count(final_phones(grid["words"], grid["phones"]))
            prompts.setdefault(path.stem, found)
            total += found
            used.add(speaker)
            files += 1
    result = {"speakers": len(used), "utterances": files, "prompts": len(prompts)}
    groups = summarise([prompts[k] for k in sorted(prompts)], total)
    output.write_text(
        json.dumps({**result, "groups": groups}, indent=1) + "\n", "utf-8", newline="\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

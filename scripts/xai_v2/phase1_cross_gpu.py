"""Compare the maps of the stopped RTX 3050 run with the same maps of the real run (L4).

python -m scripts.xai_v2.phase1_cross_gpu <old maps.jsonl>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from scripts.xai_v2.phase1_run import RESULTS, WORK, write_json
from scripts.xai_v2.phase1_stats import spearman


def load(path: Path) -> dict:
    lines = (json.loads(line) for line in path.open(encoding="utf-8"))
    return {
        (r["fp"], r["key"]): r["value"]
        for r in lines
        if "attr" in r["value"] and not r["key"].endswith("input_x_gradient")
    }  # no steps there


def main() -> None:
    old, new = load(Path(sys.argv[1])), load(WORK / "maps.jsonl")
    rows: list[dict] = []
    for k in old.keys() & new.keys():
        a, b = (np.asarray(m[k]["attr"]) for m in (old, new))
        cos = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
        rows.append({"map": k[1], "one_minus_cosine": 1 - cos,
                     "spearman_abs": spearman(np.abs(a), np.abs(b)),
                     "steps_rtx3050": old[k]["steps"], "steps_l4": new[k]["steps"]})  # fmt: skip
    rows.sort(key=lambda r: -r["one_minus_cosine"])
    d = np.array([r["one_minus_cosine"] for r in rows])
    same = np.array([r["steps_rtx3050"] == r["steps_l4"] for r in rows])
    write_json(RESULTS / "cross_gpu.json", {
        "n": len(rows), "n_over_0.001": int((d > 1e-3).sum()),
        "speakers": sorted({r["map"].split("/")[1].rsplit("_", 1)[0] for r in rows}),
        "variants": sorted({r["map"].split("/")[4] for r in rows}),
        "median_one_minus_cosine": float(np.median(d)),
        "n_other_number_of_steps": int((~same).sum()),
        "max_one_minus_cosine_same_steps": float(d[same].max()),
        "min_spearman_abs": min(r["spearman_abs"] for r in rows), "worst": rows[:8]})  # fmt: skip


if __name__ == "__main__":
    main()

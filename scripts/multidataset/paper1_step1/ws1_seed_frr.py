"""FRR OP2 (forced) từng seed trên 900 câu, từ phones.csv của 3 hệ.

python ws1_seed_frr.py <repo ASA> <out.json>
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

T2 = Path(sys.argv[1]) / ".tmp/tier2"
FOLDERS = {
    "7c19bf8_fold4_VNonly": "ws1/std900_7c19bf8_fold4",
    "linear_l18_6spk_split": "ws1/std900_linear_l18",
    "zero_vn_6spk_split": "ws1_f32/scored",
}
res: dict[str, dict[str, float]] = {}
for name, folder in FOLDERS.items():
    n: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    with (T2 / folder / "phones.csv").open(encoding="utf-8", newline="") as s:
        for r in csv.DictReader(s):
            if r["op"] == "OP2" and r["label"] == "correct":
                n[r["seed"]][0] += 1
                n[r["seed"]][1] += r["decision"] in ("substitution", "deletion")
    res[name] = {seed: fr / total for seed, (total, fr) in sorted(n.items())}
Path(sys.argv[2]).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
print(json.dumps(res))

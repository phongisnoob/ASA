"""Audit rò rỉ người nói của run Zero-VN 6-spk: người nói trong split train thật của run
(stage1_6spk_split.csv) không được trùng test hoặc calibration M4. Thoát mã 1 nếu vi phạm.

    python ws1_audit_zero_vn_split.py <stage1_6spk_split.csv> <l2arctic_6spk_standard.json>
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

split = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
seen: dict[str, set[str]] = defaultdict(set)
with Path(sys.argv[1]).open(encoding="utf-8") as s:
    for r in csv.DictReader(s):
        if r.get("dataset", "l2arctic") == "l2arctic":
            seen[r["split"]].add(r["speaker_id"])
bad = 0
for part, speakers in sorted(seen.items()):
    test, cal = (sorted(speakers & set(split[k])) for k in ("test", "m4_calibration"))
    bad += len(test) + len(cal)
    print(
        f"{part}: l2arctic speakers={sorted(speakers)} overlap_test={test} overlap_m4_calibration={cal}"  # noqa: E501
    )
overlap = sorted(set(split["test"]) & set(split["m4_calibration"]))
bad += len(overlap)
print(f"test & m4_calibration={overlap}")
print(f"TOTAL violations: {bad}")
sys.exit(1 if bad else 0)

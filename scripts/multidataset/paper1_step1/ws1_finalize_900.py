"""Kiểm tra lượt chấm Zero-VN 6-spk 900 câu float32 rồi chép kết quả vào ws1_l2arctic_6spk/.

    python ws1_finalize_900.py <repo ASA>

Dừng (AssertionError, không ghi gì) nếu số câu / dòng bị che / gap khác chính sách 900 câu, hoặc
nếu hai hệ cũ (7c19bf8 fold 4, Linear L18) khác số đã công bố trong l2arctic_6spk_std900.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

ASA = Path(sys.argv[1])
F32 = ASA / ".tmp/tier2/ws1_f32"
RES = Path(__file__).resolve().parents[3] / "docs/reports/paper1_tier2/ws1_l2arctic_6spk"
ZVN = "zero_vn_6spk_split"
PICKED = {42: 11, 52: 13, 62: 12}


def rows(name: str) -> list[dict]:
    with (F32 / "scored" / name).open(encoding="utf-8", newline="") as s:
        return list(csv.DictReader(s))


def close(a, b, path="") -> None:
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            close(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            close(x, y, f"{path}/{i}")
    elif isinstance(a, float) or isinstance(b, float):
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) or (
            math.isnan(a) and math.isnan(b)
        ), (path, a, b)
    else:
        assert a == b, (path, a, b)


new = json.loads((F32 / "report/l2arctic_6spk.json").read_text(encoding="utf-8"))
old = json.loads((RES / "l2arctic_6spk_std900.json").read_text(encoding="utf-8"))
for system in ("7c19bf8_fold4_VNonly", "linear_l18_6spk_split"):
    close(old[system], new[system], system)

meta = json.loads((F32 / "scored/meta.json").read_text(encoding="utf-8"))
assert meta["scored"] == 900 and meta["standard_900_added"] == 238
dropped = meta["masking"]["rows_dropped"]
# phones: 278 dòng × 2 OP × 3 seed; gaps: 27 × 3 seed; per_counts: 233 câu × 3 seed
assert dropped == {"phones": 278 * 6, "per_counts": 233 * 3, "gaps": 27 * 3}, dropped
per = Counter(r["seed"] for r in rows("per_counts.csv"))
assert per == {str(s): 667 for s in PICKED}, per
gaps = rows("gaps.csv")
assert Counter(r["seed"] for r in gaps) == {str(s): 30694 for s in PICKED}
assert Counter(r["seed"] for r in gaps if r["y"] == "1") == {str(s): 197 for s in PICKED}
phones = Counter((r["seed"], r["op"]) for r in rows("phones.csv"))
ref = old["linear_l18_6spk_split"]["all"]["OP1"]["n_phones_per_seed"]
assert len(phones) == 6 and set(phones.values()) == {ref}, (phones, ref)
assert new[ZVN]["all"]["n_utterances"] == 900

heads = []
for seed, epoch in PICKED.items():
    run = F32 / f"runs/espeak6spk_seed_{seed}"
    export = json.loads((run / f"export/epoch_{epoch:02d}/float32_export.json").read_text("utf-8"))
    for name, info in export["sets"].items():
        npz = run / f"export/epoch_{epoch:02d}/{name}.npz"
        assert hashlib.sha256(npz.read_bytes()).hexdigest() == info["npz_sha256"], npz
    heads.append({"seed": seed, "epoch": epoch, "temperature": 1.5, "export": export})
meta["heads"] = heads
(RES / "zero_vn_6spk_900_meta.json").write_text(json.dumps(meta, indent=1) + "\n", "utf-8")
shutil.copyfile(F32 / "report/l2arctic_6spk.json", RES / "l2arctic_6spk_std900.json")
target = RES / "l2arctic_6spk_std900.md"
head = target.read_text(encoding="utf-8").split("Forced = uncertain counted")[0]
head = head.split("Zero-VN 6-spk is not in this table")[0].split("Zero-VN 6-spk: log-probs")[0]
tables = (F32 / "report/l2arctic_6spk.md").read_text(encoding="utf-8")
target.write_text(
    head
    + """Zero-VN 6-spk: log-probs of all 900 test
utterances and of the M4-calibration speakers come from one float32 export
(scripts/multidataset/paper1_step1/ws1_export_zero_vn_float32.py), not from the fp16 export behind the 662 table.

Forced = uncertain counted"""  # noqa: E501
    + tables.split("Forced = uncertain counted")[1],
    encoding="utf-8",
)
print(
    "OK: 900 câu, 278 dòng MDD và 27 gap bị che, 667 câu PER, 30694 gap / 197 dương;"
    " hai hệ cũ không đổi"
)

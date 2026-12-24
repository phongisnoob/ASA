"""Zero-VN 6-spk trên đúng 662 câu cũ: export fp16 (Colab) so với export float32.

    python ws1_compare_precision.py <repo ASA> <out.json>

Hai phía cùng checkpoint, nhiệt độ, cách fit calibration; chỉ khác độ chính xác của log-prob
(cả ở câu test lẫn câu calibration). Chỉ có ước lượng điểm, trung bình 3 seed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ASA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(ASA / "scripts/multidataset")]
import tier2_report as tr  # noqa: E402

T2 = ASA / ".tmp/tier2"
WORK = T2 / "ws1_f32/scored_662"
NAMES = ("phones.csv", "per_counts.csv", "gaps.csv")
old = T2 / "ws1/zero_vn_6spk"
ids = {r["sample_id"] for r in tr.read_csv(old / "phones.csv")}
assert len(ids) == 662
for name in NAMES:
    tr.write_csv(
        WORK / name, [r for r in tr.read_csv(T2 / "ws1_f32/scored" / name) if r["sample_id"] in ids]
    )
res = {}
for label, folder in (("fp16", old), ("float32", WORK)):
    cell = tr.evaluate_folder(folder, lambda s: s.split("_")[0], n_boot=1)["all"]
    res[label] = {
        op: {k: v["point"] for k, v in cell[op].items() if isinstance(v, dict)}
        for op in ("OP1", "OP2", "gaps")
    }
    res[label]["n_utterances"] = cell["n_utterances"]
exports = [
    json.loads(p.read_text(encoding="utf-8"))
    for p in sorted((T2 / "ws1_f32/runs").glob("*/export/*/float32_export.json"))
]
res["log_prob_check"] = {e["checkpoint"]: e["check_vs_colab_fp16"] for e in exports}
OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
print(json.dumps(res, indent=1))

"""ROC-AUC từng seed của các cấu hình trên 4 tập có nhãn, từ zip Colab đã giải nén trong colab_raw/.

    python auc_by_seed.py

Ghi results/07-hanu-full-ft/auc_by_seed.json. Bootstrap không đo dao động do seed; file này cho biết
hiệu C − B và C − L có cùng dấu ở cả 3 seed hay không.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from fullft_common import EVAL_SETS
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parents[2] / "results/07-hanu-full-ft"


def auc(y: np.ndarray, score: np.ndarray) -> float:
    n = int(y.sum())
    return float((rankdata(score)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def main() -> None:
    with (OUT / "colab_raw/phones.csv").open(encoding="utf-8") as f:
        label = {(r["sample_id"], int(r["phone_index"])): r["label"] != "correct"
                 for r in csv.DictReader(f) if r["label"]}  # fmt: skip
    t = pq.read_table(OUT / "colab_raw/scores.parquet").to_pydict()
    groups: dict = defaultdict(lambda: ([], []))
    for set_, c, seed, sid, i, logit in zip(
            *(t[k] for k in ("set", "config", "seed", "sample_id", "phone_index", "logit")), strict=True):  # fmt: skip
        if set_ in EVAL_SETS and (sid, i) in label:
            groups[set_, c, seed][0].append(label[sid, i])
            groups[set_, c, seed][1].append(logit)
    value = {k: auc(np.array(y), np.array(s)) for k, (y, s) in groups.items()}
    seeds = sorted({k[2] for k in value})
    out: dict = {"seeds": seeds}
    for set_ in EVAL_SETS:
        by = {c: [value[set_, c, s] for s in seeds] for c in sorted({k[1] for k in value})}
        diff = {f"C-{c}": [a - b for a, b in zip(by["C"], by[c], strict=True)] for c in by if c != "C"}
        out[set_] = {k: [round(x, 5) for x in v] for k, v in {**by, **diff}.items()}
    (OUT / "auc_by_seed.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()

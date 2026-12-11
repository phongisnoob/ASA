"""v3 Phase 3 Dual-Path profile on eval_600_full, joined from two score_eval600-format configs.

    python scripts/multidataset/build_dual_path.py --detection baseline_7c19bf8__vn_loso \\
        --finetuned zero_vn__vn_loso --name dual_zero_vn__vn_loso

Per gold phone, seed and operating point:
* detection (log_margin, flag / abstain / not evaluated, hence ROC-AUC, F1, coverage) comes from
  the --detection config (the frozen 7c19bf8 head with its own calibration);
* for a phone that detection flags (substitution or deletion), the diagnosis (error type and, for
  substitutions, the phone) comes from the fine-tuned config when it also flags the phone, or when
  it holds a competing phone hypothesis (an uncertain row whose hypothesis differs from the
  target, read as a substitution); otherwise the detection config's own diagnosis is kept;
* PER counts and insertion candidates come from the fine-tuned config.
Seeds are paired by number (the fold checkpoints of both paths share the held-out speaker).
Writes <rescore>/<name>/ in score_eval600.py's format, with the rule counts in meta.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m4/src")]
import score_eval600 as s600  # noqa: E402

FLAGS = ("substitution", "deletion")


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--detection", required=True)
    p.add_argument("--finetuned", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--rescore", type=Path, default=REPO / ".tmp/v3/rescore")
    args = p.parse_args()
    det, ft = args.rescore / args.detection, args.rescore / args.finetuned

    def key(r: dict) -> tuple:
        return r["seed"], r["op"], r["sample_id"], r["phone_index"]

    ft_rows = {key(r): r for r in rows(ft / "phones.csv")}
    phones: list[dict] = []
    rule: Counter[str] = Counter()
    for r in rows(det / "phones.csv"):
        out = dict(r)
        if r["decision"] in FLAGS:
            f = ft_rows[key(r)]
            if f["decision"] in FLAGS:
                out["decision"], out["predicted_phone"] = f["decision"], f["predicted_phone"]
                rule["finetuned_flags"] += 1
            elif f["predicted_phone"] and f["predicted_phone"] != f["target_phone"]:
                out["decision"], out["predicted_phone"] = "substitution", f["predicted_phone"]
                rule["finetuned_hypothesis"] += 1
            else:
                rule["detection_diagnosis_kept"] += 1
        phones.append(out)
    meta = {
        "variant": args.name,
        "detection": args.detection,
        "finetuned": args.finetuned,
        "diagnosis_rule_counts": dict(rule),
        "sources": {
            n: json.loads((d / "meta.json").read_text(encoding="utf-8"))
            for n, d in (("detection", det), ("finetuned", ft))
        },
    }
    target = args.rescore / args.name
    target.mkdir(parents=True, exist_ok=True)
    s600.write_outputs(
        target, phones, rows(ft / "insertions.csv"), rows(ft / "per_counts.csv"), meta
    )
    print(json.dumps({"rows": meta["rows"], "rule": meta["diagnosis_rule_counts"]}))


if __name__ == "__main__":
    main()

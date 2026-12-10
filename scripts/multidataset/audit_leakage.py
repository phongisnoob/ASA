"""Speaker-leakage audit over every M3 run that was trained (WS5).

Reads verified_split.csv from each checkpoint folder under --m3-root (the exact rows the run
trained and validated on) and checks that none of its train/validation speakers is an M4
calibration-dev or test speaker in the unified manifest, nor, for LOSO folds, the held-out
Vietnamese speaker. Also checks the manifest itself: no speaker has two roles, and no
speechocean762 row reaches M3 training. Stage-2 splits are the Vietnamese L2-ARCTIC fold files
(no dataset column); their Stage-1 start point is audited as its own run. Prints one line per
run; exits 1 on any overlap.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FOLD_SPEAKER = {"1": "HQTV", "2": "PNV", "3": "THV", "4": "TLV"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--m3-root", type=Path, required=True)
    p.add_argument(
        "--manifest", type=Path, default=REPO / "data/manifests/multi_dataset/unified_manifest.csv"
    )
    args = p.parse_args()
    roles: dict[str, set[str]] = defaultdict(set)
    with args.manifest.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            roles[f"{r.get('dataset', 'l2arctic')}:{r['speaker_id']}"].add(r["split_role"])
    multi = sorted(s for s, v in roles.items() if len(v) > 1)
    dev = {s for s, v in roles.items() if "m4_calibration_dev" in v}
    test = {s for s, v in roles.items() if any(x.startswith("test_") for x in v)}
    bad = len(multi) + len(dev & test)
    print(f"speakers in more than one role: {len(multi)}; dev/test overlap: {len(dev & test)}")
    for split in sorted(args.m3_root.glob("**/verified_split.csv")):
        run = split.parent.relative_to(args.m3_root).as_posix()
        with split.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        seen = {
            f"{r.get('dataset', 'l2arctic')}:{r['speaker_id']}"
            for r in rows
            if r["split"] in ("train", "validation")
        }
        held = next((FOLD_SPEAKER[x[5:]] for x in run.split("/") if x.startswith("fold_")), None)
        leak_held = sorted(s for s in seen if held and s.endswith(f":{held}"))
        so762 = sum(r.get("dataset") == "speechocean762" for r in rows)
        n_bad = len(seen & dev) + len(seen & test) + len(leak_held) + so762
        bad += n_bad
        print(
            f"{run}: train+val speakers={len(seen)} overlap_dev={len(seen & dev)} "
            f"overlap_test={len(seen & test)} held_out_in_train={len(leak_held)} so762_rows={so762}"
        )
    print(f"TOTAL violations: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

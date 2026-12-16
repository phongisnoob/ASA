"""Speaker-leakage audit over every M3 run that was trained (WS5).

Reads verified_split.csv from each checkpoint folder under --m3-root (the exact rows the run
trained and validated on) and checks that none of its train/validation speakers is an M4
calibration-dev or test speaker in the unified manifest, nor, for LOSO folds, the held-out
Vietnamese speaker. Also checks the manifest itself: no speaker has two roles, and no
speechocean762 row reaches M3 training. Stage-2 splits are the Vietnamese L2-ARCTIC fold files
(no dataset column); their Stage-1 start point is audited as its own run. Prints one line per
run; exits 1 on any overlap.

--split-json SPLIT.json (e.g. data/splits/l2arctic_6spk_standard.json) audits a speaker-role split
file instead: every profile's roles (test, m3_train, m3_validation, m4_calibration) must be
pairwise disjoint, and, with --m3-root, no run's train/validation speaker may be a test or
M4-calibration speaker of the default profile. --m3-root is optional with --split-json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FOLD_SPEAKER = {"1": "HQTV", "2": "PNV", "3": "THV", "4": "TLV"}


def split_violations(split: dict) -> list[str]:
    """Pairwise role overlaps of every profile of a speaker-role split file."""
    out = []
    profiles = {"top": {k: split[k] for k in ("m3_train", "m3_validation", "m4_calibration")}}
    profiles.update(split.get("profiles", {}))
    for name, roles in profiles.items():
        roles = {**roles, "test": list(split["test"])}
        for (ra, a), (rb, b) in combinations(sorted(roles.items()), 2):
            both = sorted(set(a) & set(b))
            if both:
                out.append(f"{name}: {ra} & {rb} share {both}")
    return out


def audit_split(path: Path, m3_root: Path | None) -> int:
    split = json.loads(path.read_text(encoding="utf-8"))
    bad = split_violations(split)
    for line in bad:
        print("VIOLATION", line)
    held = set(split["test"]) | set(split["m4_calibration"])
    print(f"{path.name}: test={len(split['test'])} m3_train={len(split['m3_train'])} "
          f"m3_validation={len(split['m3_validation'])} "
          f"m4_calibration={len(split['m4_calibration'])} role_overlaps={len(bad)}")
    root = m3_root or Path(".")
    for csv_path in sorted(root.glob("**/verified_split.csv")) if m3_root else []:
        with csv_path.open(encoding="utf-8", newline="") as stream:
            seen = {r["speaker_id"] for r in csv.DictReader(stream)
                    if r["split"] in ("train", "validation")
                    and r.get("dataset", "l2arctic") == "l2arctic"}
        leak = sorted(seen & held)
        bad += leak
        print(f"{csv_path.parent.relative_to(root).as_posix()}: held-out speakers in "
              f"train/validation={leak}")
    print(f"TOTAL violations: {len(bad)}")
    return len(bad)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--m3-root", type=Path)
    p.add_argument("--split-json", type=Path)
    p.add_argument(
        "--manifest", type=Path, default=REPO / "data/manifests/multi_dataset/unified_manifest.csv"
    )
    args = p.parse_args()
    if args.split_json:
        sys.exit(1 if audit_split(args.split_json, args.m3_root) else 0)
    if args.m3_root is None:
        p.error("--m3-root is required without --split-json")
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

"""WS3/WS5: PER on the 4 held-out Buckeye speakers (split role test_buckeye_native).

Decodes every Stage-1 checkpoint named on the command line (one per seed, NAME=ROOT with
ROOT/seed_<seed>/best.pt) from the cached layer-18 features and scores greedy CTC output against
the hand-corrected Buckeye phones. Writes <out> as JSON: per seed and mean +/- SD.

Usage: python scripts/multidataset/eval_buckeye_native.py --m2-json ... --features ... (as
run_m4_benchmarks.py) --out FILE stage1=.tmp/multidataset/m3/stage1 stage1_native=...
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "modules/m4/src")]
import run_m4_benchmarks as bench  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in (
        "--m2-json",
        "--features",
        "--vn-cache",
        "--vn-canonical",
        "--vn-m4-inputs",
        "--out",
    ):
        p.add_argument(name, type=Path, required=True)
    p.add_argument("runs", nargs="+", help="NAME=ROOT")
    args = p.parse_args()
    args.cal_profile, args.cal_cutoff, args.baseline_artifacts = "epadb_only", 2.0, None
    args.gmu_cache, args.external_sets = None, ""
    args.m3_root = args.baseline_runs = Path(".")
    data = bench.Data(args)
    data.cache["buckeye"] = args.features / "buckeye"
    sids = sorted(s for s, r in data.rows.items() if r["split_role"] == "test_buckeye_native")
    refs = {s: json.loads(data.rows[s]["actual_phones"]) for s in sids}
    result = {
        "n_utterances": len(sids),
        "speakers": sorted({data.rows[s]["speaker_id"] for s in sids}),
    }
    scratch = args.out.parent / "buckeye_test_m3"
    for spec in args.runs:
        name, root = spec.split("=", 1)
        per = {}
        for seed in bench.SEEDS:
            _, decoded, _ = bench.posteriors(
                Path(root) / f"seed_{seed}" / "best.pt", sids, data, scratch / name / str(seed)
            )
            per[seed] = bench.phone_error_rate(decoded, refs)
        result[name] = {
            "per_by_seed": per,
            "mean_per": st.mean(per.values()),
            "sd_per": st.pstdev(per.values()),
        }
        print(name, result[name], flush=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

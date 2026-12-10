"""Build the unified multi-dataset manifest, the exclusion log and the speaker-disjoint split files.

Local outputs (git-ignored): <manifests>/unified_manifest.csv, exclusions.csv and 16 kHz WAVs
under <audio>. Committed outputs: data/splits/multi_dataset/{split_assignment.json,
dataset_counts.json} and a copy of the frozen Vietnamese LOSO folds at
data/splits/vietnamese_loso_folds.json (sample IDs only, no audio).
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "modules/m3/src"))

from asa_m3.artifacts import sha256_file  # noqa: E402
from asa_m3.datasets.adapters import (  # noqa: E402
    AdapterResult,
    adapt_buckeye,
    adapt_epadb,
    adapt_gmu,
    adapt_l2arctic,
    adapt_speechocean,
    adapt_timit,
)
from asa_m3.datasets.manifest import validate_manifest, write_manifest  # noqa: E402
from asa_m3.datasets.splits import (  # noqa: E402
    assign_roles,
    check_invariants,
    split_summary,
    write_split_summary,
)

FROZEN_LOSO_FOLDS_SHA256 = "713a386e99939f54940034d7a8c586dcafcc843463c244f9a581e8327c8eeaab"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--external", type=Path, default=REPO / "data/external")
    p.add_argument("--audio", type=Path, default=REPO / "data/external/wav16k")
    p.add_argument("--manifests", type=Path, default=REPO / "data/manifests/multi_dataset")
    p.add_argument("--splits", type=Path, default=REPO / "data/splits")
    p.add_argument("--timit", type=Path, help="LDC93S1 root; TIMIT is skipped when absent")
    p.add_argument(
        "--buckeye",
        type=Path,
        help="Folder of Buckeye s01.zip..s40.zip (read only); skipped when absent",
    )
    p.add_argument("--buckeye-tq", choices=("quarantine", "map_t"), default="quarantine")
    p.add_argument(
        "--buckeye-audio",
        type=Path,
        default=REPO / ".tmp/multidataset/buckeye/wav",
        help="Buckeye segments are written here; the research license forbids redistributing them",
    )
    p.add_argument(
        "--l2arctic",
        nargs=2,
        action="append",
        metavar=("CANONICAL_MANIFEST", "M2_INPUT_MANIFEST"),
        required=True,
    )
    p.add_argument(
        "--vn-folds",
        type=Path,
        required=True,
        help="Frozen vietnamese_loso_folds.json used by 7c19bf8",
    )
    args = p.parse_args()

    if sha256_file(args.vn_folds) != FROZEN_LOSO_FOLDS_SHA256:
        raise SystemExit("--vn-folds is not the frozen LOSO fold file used by the 7c19bf8 baseline")
    results: dict[str, AdapterResult] = {}
    for canonical, m2_input in args.l2arctic:
        part = adapt_l2arctic(Path(canonical), Path(m2_input))
        merged = results.setdefault("l2arctic", AdapterResult())
        merged.rows += part.rows
        merged.exclusions += part.exclusions
    ext = args.external
    results["epadb"] = adapt_epadb(
        ext / "epadb/original",
        {"train": ext / "epadb/train.parquet", "test": ext / "epadb/test.parquet"},
        args.audio / "epadb",
    )
    results["speechocean762"] = adapt_speechocean(ext / "speechocean762/speechocean762")
    results["gmu"] = adapt_gmu(ext / "gmu_vietnamese", args.audio / "gmu")
    if args.timit is not None and args.timit.is_dir():
        results["timit"] = adapt_timit(args.timit, args.audio / "timit")
    else:
        print("TIMIT: not staged; skipped (stage LDC93S1 and pass --timit)", flush=True)
    if args.buckeye is not None:
        results["buckeye"] = adapt_buckeye(
            args.buckeye, args.buckeye_audio, tq_policy=args.buckeye_tq
        )

    rows = assign_roles([row for r in results.values() for row in r.rows])
    validate_manifest(rows)
    vn_folds = json.loads(args.vn_folds.read_text(encoding="utf-8"))
    check_invariants(rows, vn_folds)

    manifest_path = args.manifests / "unified_manifest.csv"
    write_manifest(rows, manifest_path)
    exclusions = [e for r in results.values() for e in r.exclusions]
    with (args.manifests / "exclusions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["dataset", "utterance_id", "reason"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(exclusions)

    manifest_sha = sha256_file(manifest_path)
    write_split_summary(
        split_summary(rows, manifest_sha), args.splits / "multi_dataset/split_assignment.json"
    )
    counts = {}
    for name, result in results.items():
        reasons = Counter(e["reason"].split(":")[0] for e in result.exclusions)
        symbols: Counter[str] = Counter()
        for e in result.exclusions:
            if e["reason"].startswith("quarantined:"):
                symbols.update(eval_counts(e["reason"]))
        counts[name] = {
            "kept_utterances": len(result.rows),
            "kept_speakers": len({r["speaker_id"] for r in result.rows}),
            "excluded_utterances": len(result.exclusions),
            "excluded_by_reason": dict(sorted(reasons.items())),
            "quarantined_symbol_utterance_counts": dict(symbols.most_common()),
            "verified_actual_phone_utterances": sum(
                r["actual_phones_verified"] == "true" for r in result.rows
            ),
        }
    write_split_summary(
        {"manifest_sha256": manifest_sha, "datasets": counts},
        args.splits / "multi_dataset/dataset_counts.json",
    )
    target = args.splits / "vietnamese_loso_folds.json"
    if not target.exists():
        shutil.copyfile(args.vn_folds, target)
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "sha256": manifest_sha,
                "rows": len(rows),
                "datasets": counts,
            },
            indent=2,
        )
    )


def eval_counts(reason: str) -> dict[str, int]:
    """Symbols named in a ``quarantined:{...}`` reason, counted once per utterance."""
    return {symbol: 1 for symbol in ast.literal_eval(reason.split(":", 1)[1])}


if __name__ == "__main__":
    main()

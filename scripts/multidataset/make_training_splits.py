"""Write the M3 training split CSVs: Stage-1, the joint-ablation LOSO folds and joint-full.

Stage-1 holds out whole speakers for validation (chosen by a salted hash, per dataset). The joint
ablation puts every Stage-1 row in train next to an unchanged Vietnamese LOSO fold, whose own
utterance-level validation and held-out speaker are kept as they are. Joint-full (the model scored
on the external benchmarks) adds all 466 Vietnamese utterances to Stage-1 train and keeps Stage-1's
speaker-disjoint validation, so no Vietnamese speaker is used for model selection.

The CSVs carry absolute paths, so they stay local; the validation-speaker list is written to
data/splits/multi_dataset/ for the record.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STAGE1_VALIDATION_SALT = "asa-m3-stage1-val-v1"
STAGE1_VALIDATION_SPEAKERS = {"l2arctic": 2, "epadb": 3, "buckeye": 4}
PROVENANCE = {
    "l2arctic": "l2arctic_manual_annotation",
    "epadb": "epadb_annotator1_textgrid",
    "buckeye": "buckeye_hand_corrected_phones",
}
COLUMNS = [
    "sample_id",
    "dataset",
    "speaker_id",
    "l1",
    "split",
    "audio_path",
    "audio_sha256",
    "phone_ids",
    "phone_labels",
    "verified_actual_phones",
    "label_provenance",
    "feature_cache_dir",
]


def validation_speakers(rows: list[dict[str, str]]) -> dict[str, list[str]]:
    chosen = {}
    for dataset, count in STAGE1_VALIDATION_SPEAKERS.items():
        speakers = sorted({r["speaker_id"] for r in rows if r["dataset"] == dataset})
        speakers.sort(
            key=lambda s: hashlib.sha256(
                f"{STAGE1_VALIDATION_SALT}:{dataset}:{s}".encode()
            ).hexdigest()
        )
        chosen[dataset] = sorted(speakers[:count])
    return chosen


def stage1_rows(
    unified: Path, phone_to_id: dict[str, int], caches: dict[str, Path]
) -> tuple[list[dict], dict]:
    with unified.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split_role"] == "m3_stage1_train"]
    if {r["dataset"] for r in rows} - set(PROVENANCE):
        raise ValueError("Stage-1 contains a dataset without a manual-label provenance")
    if missing := {r["dataset"] for r in rows} - set(caches):
        raise ValueError(f"No feature cache given for {sorted(missing)}")
    if any(r["actual_phones_verified"] != "true" for r in rows):
        raise ValueError("Stage-1 rows must have verified actual phones")
    held = validation_speakers(rows)
    out = []
    for r in rows:
        phones = json.loads(r["actual_phones"])
        out.append(
            {
                "sample_id": r["utterance_id"],
                "dataset": r["dataset"],
                "speaker_id": r["speaker_id"],
                "l1": r["l1"],
                "split": "validation" if r["speaker_id"] in held[r["dataset"]] else "train",
                "audio_path": r["audio_path"],
                "audio_sha256": r["audio_sha256"],
                "phone_ids": json.dumps([phone_to_id[p] for p in phones]),
                "phone_labels": json.dumps(phones),
                "verified_actual_phones": "true",
                "label_provenance": PROVENANCE[r["dataset"]],
                "feature_cache_dir": str(caches[r["dataset"]]),
            }
        )
    return out, held


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--unified", type=Path, default=REPO / "data/manifests/multi_dataset/unified_manifest.csv"
    )
    p.add_argument(
        "--l2arctic-cache",
        type=Path,
        required=True,
        help="Layer-18 cache of the 20 non-Vietnamese speakers",
    )
    p.add_argument("--epadb-cache", type=Path, required=True)
    p.add_argument("--buckeye-cache", type=Path, help="Layer-18 cache of the Buckeye utterances")
    p.add_argument(
        "--vn-cache",
        type=Path,
        required=True,
        help="Layer-18 cache used by the Vietnamese LOSO baseline",
    )
    p.add_argument(
        "--vn-fold-root",
        type=Path,
        required=True,
        help="Directory holding folds/fold_N/split.csv of the baseline",
    )
    p.add_argument("--out", type=Path, default=REPO / "data/manifests/multi_dataset/training")
    args = p.parse_args()

    phone_to_id = json.loads(
        (REPO / "modules/m2/configs/phone_to_id.json").read_text(encoding="utf-8")
    )
    phone_to_id = phone_to_id.get("phone_to_id", phone_to_id)
    caches = {"l2arctic": args.l2arctic_cache, "epadb": args.epadb_cache}
    if args.buckeye_cache is not None:
        caches["buckeye"] = args.buckeye_cache
    stage1, held = stage1_rows(args.unified, phone_to_id, caches)
    write(args.out / "stage1_split.csv", stage1)
    summary = {
        "salt": STAGE1_VALIDATION_SALT,
        "validation_speakers": held,
        "counts": {s: sum(r["split"] == s for r in stage1) for s in ("train", "validation")},
    }

    for fold_csv in sorted(args.vn_fold_root.glob("folds/fold_*/split.csv")):
        with fold_csv.open(encoding="utf-8-sig", newline="") as stream:
            vn = list(csv.DictReader(stream))
        vn = [{**r, "dataset": "l2arctic", "feature_cache_dir": str(args.vn_cache)} for r in vn]
        joint_dir = args.out / "joint" / "folds" / fold_csv.parent.name
        write(joint_dir / "split.csv", [{**r, "split": "train"} for r in stage1] + vn)
        (joint_dir / "fold_manifest.json").write_bytes(
            (fold_csv.parent / "fold_manifest.json").read_bytes()
        )
        summary[f"joint_{fold_csv.parent.name}"] = {
            s: sum(r["split"] == s for r in vn) for s in ("train", "validation", "test")
        }

    with (args.vn_fold_root / "folds/fold_1/split.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        vn_all = [
            {**r, "dataset": "l2arctic", "split": "train", "feature_cache_dir": str(args.vn_cache)}
            for r in csv.DictReader(stream)
        ]
    write(args.out / "joint_full_split.csv", stage1 + vn_all)
    summary["joint_full"] = {"vietnamese_train": len(vn_all)}

    record = REPO / "data/splits/multi_dataset/m3_stage1_validation_speakers.json"
    record.write_text(
        json.dumps({"salt": STAGE1_VALIDATION_SALT, "validation_speakers": held}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

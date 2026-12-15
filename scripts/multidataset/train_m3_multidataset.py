"""Train and evaluate the multi-dataset M3 variants on cached layer-18 features.

  stage1  multi-dataset head (L2-ARCTIC non-Vietnamese + EpaDB), one run per seed
  stage2  Vietnamese LOSO folds, head warm-started from the Stage-1 run of the same seed
  joint   ablation: fresh head on Stage-1 rows + each Vietnamese LOSO fold's training rows
  joint_full  fresh head on Stage-1 rows + all Vietnamese rows (for the external benchmarks)
  l2arctic_all  fresh head on every verified L2-ARCTIC utterance of the 24 speakers, suitcase
          narratives included (make_l2arctic_all_split.py); validation LXC and YDCK
  eval    held-out Vietnamese PER of --target: stage1 (zero-shot), stage2, joint, or the 7c19bf8
          LOSO runs given by --baseline-runs

Model and training settings come from modules/m3/configs/m3_vietnamese.yaml unchanged; only local
paths and, for stage2, training.init_head_from are set here. Nothing is tuned on held-out speakers.

v2 options (defaults reproduce v1; --name picks the run folder under --out, default the stage):
  stage1  --stage1-split CSV --native-share S: Buckeye rows make up share S of each epoch's samples,
          the L2 rows (L2-ARCTIC non-Vietnamese + EpaDB) the rest (per-dataset sampling weights)
  stage2  --stage1-name NAME --lr LR --l2sp-lambda L: warm start from <out>/NAME, anchored by L2-SP
  joint   --vn-weight W: Vietnamese training rows are sampled W times per epoch
Variants are chosen by validation PER (utterance-level, training speakers only), never by the
held-out speaker.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "modules/m3/src"))
from asa_m3.audio_dataset import sha256_file  # noqa: E402
from asa_m3.cached_training import train_cached  # noqa: E402
from asa_m3.ctc import greedy_decode  # noqa: E402
from asa_m3.inventory import PhoneInventory  # noqa: E402
from asa_m3.metrics import align_counts, align_sequence, phone_level_metrics  # noqa: E402

SEEDS = (42, 52, 62)
TRAINING = REPO / "data/manifests/multi_dataset/training"


def inventory() -> PhoneInventory:
    m2, m4 = REPO / "modules/m2/configs", REPO / "modules/m4/src/asa_m4/resources"
    return PhoneInventory.load(
        m2 / "phone_to_id.json",
        m2 / "id_to_phone.json",
        m2 / "phoneme_inventory.json",
        m4 / "default_phone_inventory.json",
    )


def base_config(xlsr: Path) -> dict:
    config = yaml.safe_load(
        (REPO / "modules/m3/configs/m3_vietnamese.yaml").read_text(encoding="utf-8")
    )
    config["model"]["checkpoint"] = str(xlsr)
    assert (
        config["model"]["hidden_state_layer"] == 18
        and config["model"]["normalize_hidden_states"] is True
    )
    return config


def native_share_weights(split: Path, share: float | None) -> dict[str, float] | None:
    """Per-dataset sampling weights giving Buckeye ``share`` of each epoch (mean weight 1)."""
    if share is None:
        return None
    with split.open(encoding="utf-8", newline="") as stream:
        counts: dict[str, int] = {}
        for r in csv.DictReader(stream):
            if r["split"] == "train":
                counts[r["dataset"]] = counts.get(r["dataset"], 0) + 1
    native = counts.get("buckeye", 0)
    if not native or not 0 < share < 1:
        raise ValueError("--native-share needs Buckeye training rows and 0 < share < 1")
    total = sum(counts.values())
    return {
        f"dataset:{d}": (share if d == "buckeye" else 1 - share)
        * total
        / (native if d == "buckeye" else total - native)
        for d in counts
    }


def run(config: dict, split: Path, run_dir: Path, inv, cache: Path, **kwargs) -> None:
    if (run_dir / "checkpoint_metadata.json").is_file():
        return
    train_cached(config, split, run_dir, inv, cache, **kwargs)
    md = json.loads((run_dir / "checkpoint_metadata.json").read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "run": str(run_dir),
                "best_epoch": md["best_epoch"],
                "validation_per": md["best_validation_per"],
                "status": md["status"],
            }
        ),
        flush=True,
    )


def fold_splits(folds_dir: Path) -> list[tuple[int, Path, dict]]:
    out = []
    for fold in range(1, 5):
        split = folds_dir / f"fold_{fold}" / "split.csv"
        out.append(
            (
                fold,
                split,
                json.loads((split.parent / "fold_manifest.json").read_text(encoding="utf-8")),
            )
        )
    return out


def evaluate(fold_root: Path, folds_dir: Path, vn_cache: Path, inv, checkpoint_for) -> dict:
    cache_report = json.loads((vn_cache / "extraction_report.json").read_text(encoding="utf-8"))
    runs, all_alignments = [], []
    for fold, split, meta in fold_splits(folds_dir):
        with split.open(encoding="utf-8-sig", newline="") as stream:
            test = [r for r in csv.DictReader(stream) if r["split"] == "test"]
        speaker = meta["test_speaker"]
        assert {r["speaker_id"] for r in test} == {speaker} and sorted(
            r["sample_id"] for r in test
        ) == sorted(meta["test_sample_ids"])
        for seed in SEEDS:
            checkpoint = checkpoint_for(fold, seed)
            metadata = json.loads(
                (checkpoint.parent / "checkpoint_metadata.json").read_text(encoding="utf-8")
            )
            assert (
                metadata["complete"]
                and metadata["seed"] == seed
                and sha256_file(checkpoint) == metadata["ctc_head_sha256"]
            )
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            assert (
                state["encoder_checkpoint_fingerprint"] == cache_report["checkpoint_fingerprint"]
                and state["hidden_state_layer"] == 18
            )
            trained_on = set(state["train_sample_ids"]) | set(state["validation_sample_ids"])
            assert not trained_on & {r["sample_id"] for r in test}, (
                "held-out utterance seen in training"
            )
            assert speaker not in {s.split("_")[0] for s in trained_on}, (
                "held-out speaker seen in training"
            )
            weight, bias = state["head"]["weight"].float(), state["head"]["bias"].float()
            counts, alignments = [0, 0, 0, 0], []
            for row in test:
                assert (
                    row["verified_actual_phones"] == "true"
                    and row["label_provenance"] == "l2arctic_manual_annotation"
                )
                feat_meta = json.loads(
                    (vn_cache / f"{row['sample_id']}.json").read_text(encoding="utf-8")
                )
                feature_path = vn_cache / f"{row['sample_id']}.npz"
                assert feat_meta["audio_sha256"] == row["audio_sha256"] and feat_meta[
                    "cache_file_sha256"
                ] == sha256_file(feature_path)
                with np.load(feature_path, allow_pickle=False) as values:
                    x = torch.from_numpy(np.ascontiguousarray(values["features"], dtype=np.float32))
                if state["config"]["model"].get("normalize_hidden_states"):
                    x = F.layer_norm(x, x.shape[-1:])
                probabilities = torch.softmax(F.linear(x, weight, bias), dim=-1).numpy()
                hypothesis, _ = greedy_decode(probabilities, inv.blank_id)
                reference = [int(i) for i in json.loads(row["phone_ids"])]
                s, d, i = align_counts(reference, hypothesis)
                counts = [counts[0] + s, counts[1] + d, counts[2] + i, counts[3] + len(reference)]
                alignments.extend(align_sequence(reference, hypothesis))
            runs.append(
                {
                    "fold": fold,
                    "held_out_speaker": speaker,
                    "seed": seed,
                    "checkpoint_sha256": metadata["ctc_head_sha256"],
                    "best_epoch": metadata["best_epoch"],
                    "substitutions": counts[0],
                    "deletions": counts[1],
                    "insertions": counts[2],
                    "reference_phones": counts[3],
                    "per_percent": 100 * sum(counts[:3]) / counts[3],
                }
            )
            all_alignments.extend(alignments)
    per_speaker = []
    for speaker in sorted({r["held_out_speaker"] for r in runs}):
        values = [r["per_percent"] for r in runs if r["held_out_speaker"] == speaker]
        per_speaker.append(
            {
                "held_out_speaker": speaker,
                "mean_per_percent": statistics.mean(values),
                "sd_across_seeds": statistics.pstdev(values),
            }
        )
    speaker_means = [s["mean_per_percent"] for s in per_speaker]
    counts = [
        sum(r[k] for r in runs)
        for k in ("substitutions", "deletions", "insertions", "reference_phones")
    ]
    result = {
        "fold_root": str(fold_root),
        "completed_runs": len(runs),
        "run_results": runs,
        "per_speaker": per_speaker,
        "mean_speaker_per": statistics.mean(speaker_means),
        "sd_speaker_per": statistics.pstdev(speaker_means),
        "mean_fold_seed_per": statistics.mean(r["per_percent"] for r in runs),
        "sd_fold_seed_per": statistics.pstdev(r["per_percent"] for r in runs),
        "corpus_micro_per": 100 * sum(counts[:3]) / counts[3],
        "micro_counts": counts,
        "phone_metrics": phone_level_metrics(all_alignments, inv.id_to_phone),
    }
    return result


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "stage", choices=("stage1", "stage2", "joint", "joint_full", "l2arctic_all", "eval")
    )
    p.add_argument(
        "--xlsr",
        type=Path,
        required=True,
        help="Pinned XLS-R snapshot (for the encoder fingerprint)",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Experiment root; stage1/, stage2/ and joint/ are created inside",
    )
    p.add_argument(
        "--vn-cache",
        type=Path,
        required=True,
        help="Layer-18 cache of the Vietnamese LOSO baseline",
    )
    p.add_argument(
        "--vn-fold-root",
        type=Path,
        required=True,
        help="Baseline fold root with folds/ and verified_manifest_receipt.json",
    )
    p.add_argument(
        "--target",
        choices=("stage1", "stage2", "joint", "baseline_7c19bf8"),
        default="stage2",
        help="What eval scores; --name picks a v2 run folder of that layout",
    )
    p.add_argument(
        "--baseline-runs",
        type=Path,
        help="7c19bf8 LOSO run root with fold_N/seed_S/best.pt (for --target baseline_7c19bf8)",
    )
    p.add_argument(
        "--name", help="Run folder under --out (default: the stage, or --target for eval)"
    )
    p.add_argument("--stage1-split", type=Path, default=TRAINING / "stage1_split.csv")
    p.add_argument("--native-share", type=float, help="Share of Buckeye rows in each stage1 epoch")
    p.add_argument("--stage1-name", default="stage1", help="Stage-1 run folder stage2 starts from")
    p.add_argument("--lr", type=float, help="Stage-2 learning rate (default: the config's)")
    p.add_argument("--l2sp-lambda", type=float, default=0.0, help="Stage-2 L2-SP strength")
    p.add_argument(
        "--vn-weight", type=float, default=1.0, help="Joint: Vietnamese row sampling weight"
    )
    args = p.parse_args()
    inv, config = inventory(), base_config(args.xlsr)
    vn_folds = args.vn_fold_root / "folds"

    name = args.name or args.stage
    if args.stage == "stage1":
        weights = native_share_weights(args.stage1_split, args.native_share)
        for seed in SEEDS:
            cfg = copy.deepcopy(config)
            cfg["training"]["seed"] = seed
            if weights:
                cfg["training"]["sample_weights"] = weights
            run(
                cfg,
                args.stage1_split,
                args.out / name / f"seed_{seed}",
                inv,
                args.vn_cache,
                split_policy="multidataset_speaker_disjoint",
            )
    elif args.stage == "stage2":
        receipt = args.vn_fold_root / "verified_manifest_receipt.json"
        for seed in SEEDS:
            cfg = copy.deepcopy(config)
            cfg["training"]["seed"] = seed
            cfg["training"]["init_head_from"] = str(
                args.out / args.stage1_name / "seed_{seed}" / "best.pt"
            )
            if args.lr is not None:
                cfg["training"]["learning_rate"] = args.lr
            if args.l2sp_lambda:
                cfg["training"]["l2sp_lambda"] = args.l2sp_lambda
            for fold, split, meta in fold_splits(vn_folds):
                run(
                    cfg,
                    split,
                    args.out / name / f"fold_{fold}" / f"seed_{seed}",
                    inv,
                    args.vn_cache,
                    split_policy="loso_with_utterance_level_validation",
                    held_out_speaker=meta["test_speaker"],
                    verified_receipt_path=receipt,
                    fold_id=fold,
                )
    elif args.stage in ("joint_full", "l2arctic_all"):
        split = (TRAINING / "joint_full_split.csv" if args.stage == "joint_full"
                 else TRAINING.parent / "training_v3" / "l2arctic_all_split.csv")
        for seed in SEEDS:
            cfg = copy.deepcopy(config)
            cfg["training"]["seed"] = seed
            run(
                cfg,
                split,
                args.out / args.stage / f"seed_{seed}",
                inv,
                args.vn_cache,
                split_policy="multidataset_speaker_disjoint",
            )
    elif args.stage == "joint":
        for seed in SEEDS:
            cfg = copy.deepcopy(config)
            cfg["training"]["seed"] = seed
            if args.vn_weight != 1.0:
                cfg["training"]["sample_weights"] = {"l1:Vietnamese": args.vn_weight}
            for fold, split, meta in fold_splits(TRAINING / "joint" / "folds"):
                run(
                    cfg,
                    split,
                    args.out / name / f"fold_{fold}" / f"seed_{seed}",
                    inv,
                    args.vn_cache,
                    split_policy="joint_multidataset_loso",
                    held_out_speaker=meta["test_speaker"],
                    fold_id=fold,
                )
    else:
        root = args.out / (args.name or args.target)
        if args.target == "baseline_7c19bf8":
            if args.baseline_runs is None:
                p.error("--target baseline_7c19bf8 needs --baseline-runs")
            root = args.baseline_runs
        if args.target == "stage1":  # zero-shot: one run per seed
            result = evaluate(
                root,
                vn_folds,
                args.vn_cache,
                inv,
                lambda fold, seed: root / f"seed_{seed}" / "best.pt",
            )
        else:
            result = evaluate(
                root,
                vn_folds,
                args.vn_cache,
                inv,
                lambda fold, seed: root / f"fold_{fold}" / f"seed_{seed}" / "best.pt",
            )
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"eval_{args.name or args.target}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "completed_runs",
                        "per_speaker",
                        "mean_speaker_per",
                        "sd_speaker_per",
                        "mean_fold_seed_per",
                        "corpus_micro_per",
                    )
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()

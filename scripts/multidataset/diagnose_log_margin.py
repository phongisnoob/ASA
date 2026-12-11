"""WS3 diagnosis: why the Joint M3 head ranks Vietnamese phone errors worse than 7c19bf8.

For every LOSO fold and seed of each variant, scores the held-out speaker with the uncalibrated
M4 pipeline and pairs each gold phone row (insertions excluded) with its phone result. Then, per
variant and pooled over folds and seeds:

* per phone: rows, errors, mean log_margin on correct and on error rows, their separation
  delta_mu = mu_correct - mu_error, and the phone's ROC-AUC (error vs. -log_margin);
* per gold class (correct / substitution / deletion): mean log_margin, posterior entropy and the
  L2 norm of the head's logits over the phone's frames;
* the ten phones (with at least --min-errors errors) whose ROC-AUC drops most from 7c19bf8 to
  each other variant.

This only reads Benchmark A to explain a known regression; nothing here selects a model,
weight or threshold.

Usage (same data arguments as run_m4_benchmarks.py):
  python scripts/multidataset/diagnose_log_margin.py --m2-json ... --features ... --vn-cache ...
      --vn-canonical ... --vn-m4-inputs ... --baseline-runs ... --m3-root ... --out DIR

v3 (eval_600_full, Phase 3): --v3-rescore DIR --v3-configs A,B,... reads the OP1 rows of each
config's phones.csv (score_eval600.py / score_finetuned_m4.py) instead of rescoring; the first
config is the reference. Entropy is the phone's mean frame entropy; logit norms are not available
from exported log-probabilities (see each run's history.jsonl). The audited phones (--audit,
default R, V, UW, ER, DH) are listed for every config.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "modules/m4/src")]
import run_m4_benchmarks as bench  # noqa: E402

from asa_m4.evaluation.metrics import roc_auc  # noqa: E402

VARIANTS = ("baseline_7c19bf8", "stage2", "joint")
AUDIT = ("R", "V", "UW", "ER", "DH")


def v3_rows(phones_csv: Path) -> list[dict]:
    import csv

    with phones_csv.open(encoding="utf-8") as stream:
        return [
            {
                "speaker": r["speaker_id"],
                "seed": int(r["seed"]),
                "phone": r["target_phone"],
                "label": r["label"],
                "log_margin": float(r["log_margin"]),
                "entropy": float(r["posterior_entropy"]) if r.get("posterior_entropy") else None,
                "logit_norm": None,
            }
            for r in csv.DictReader(stream)
            if r["op"] == "OP1" and r["log_margin"] != ""
        ]


def logit_norms(ckpt: Path, sid: str, data: bench.Data) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame L2 norm of the CTC head's logits, with frame centres in seconds."""
    state = bench.load_checkpoint_safely(ckpt)
    w, b = state["head"]["weight"].float(), state["head"]["bias"].float()
    with np.load(data.args.vn_cache / f"{sid}.npz", allow_pickle=False) as v:
        x = torch.from_numpy(np.ascontiguousarray(v["features"], dtype=np.float32))
        centres = (np.asarray(v["frame_start_seconds"]) + np.asarray(v["frame_end_seconds"])) / 2
    with torch.inference_mode():
        norms = F.linear(F.layer_norm(x, x.shape[-1:]), w, b).norm(dim=-1).numpy()
    return norms, centres


def collect(data: bench.Data, variant: str, scratch: Path) -> list[dict]:
    roots = {
        "joint": data.args.m3_root / "joint",
        "stage2": data.args.m3_root / "stage2",
        "baseline_7c19bf8": data.args.baseline_runs,
    }
    out = []
    for fold, speaker in bench.FOLD_SPEAKER.items():
        gold = [r for r in data.vn_gold.rows if r.speaker_id == speaker and r.label != "insertion"]
        sids = sorted({r.sample_id for r in gold})
        by_key = {(r.sample_id, r.phone_index): r for r in gold}
        for seed in bench.SEEDS:
            ckpt = roots[variant] / f"fold_{fold}" / f"seed_{seed}" / "best.pt"
            records, _, _ = bench.posteriors(
                ckpt, sids, data, scratch / variant / speaker / str(seed), vn=True
            )
            for sid in sids:
                pred = bench.analyze_loaded(
                    data.vn_m2[sid], records[sid], bench.CFG, bench.INVENTORY
                )
                norms, centres = logit_norms(ckpt, sid, data)
                for pr in pred["phone_results"]:
                    g = by_key.get((sid, pr["phone_index"]))
                    if g is None or pr.get("log_margin") is None:
                        continue
                    frames = (centres >= pr["start_time"]) & (centres <= pr["end_time"])
                    out.append(
                        {
                            "speaker": speaker,
                            "seed": seed,
                            "phone": pr["target_phone"] or g.target_phone,
                            "label": g.label,
                            "log_margin": float(pr["log_margin"]),
                            "entropy": pr.get("posterior_entropy"),
                            "logit_norm": float(norms[frames].mean()) if frames.any() else None,
                        }
                    )
            print(f"{variant} {speaker} seed {seed}: {len(out)} rows", flush=True)
    return out


def mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return st.mean(values) if values else None


def per_phone(rows: list[dict]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["phone"]].append(r)
    table = {}
    for phone, rs in sorted(groups.items()):
        ok = [r["log_margin"] for r in rs if r["label"] == "correct"]
        bad = [r["log_margin"] for r in rs if r["label"] != "correct"]
        y = [int(r["label"] != "correct") for r in rs]
        table[phone] = {
            "n": len(rs),
            "n_error": len(bad),
            "mu_correct": mean(ok),
            "mu_error": mean(bad),
            "delta_mu": st.mean(ok) - st.mean(bad) if ok and bad else None,
            "roc_auc": roc_auc(y, [-r["log_margin"] for r in rs]) if ok and bad else None,
        }
    return table


def per_class(rows: list[dict]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["label"]].append(r)
    return {
        label: {
            "n": len(rs),
            **{k: mean([r[k] for r in rs]) for k in ("log_margin", "entropy", "logit_norm")},
        }
        for label, rs in sorted(groups.items())
    }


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
        "--baseline-runs",
        "--m3-root",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-errors", type=int, default=20)
    p.add_argument("--v3-rescore", type=Path, help="Folder of eval_600 phones.csv configs")
    p.add_argument("--v3-configs", help="Comma list of configs; the first is the reference")
    p.add_argument("--audit", default=",".join(AUDIT))
    args = p.parse_args()
    if args.v3_rescore:
        names = args.v3_configs.split(",")
        rows_of = {c: v3_rows(args.v3_rescore / c / "phones.csv") for c in names}
    else:
        # Data builds every dataset's gold; the calibration profile is irrelevant here.
        args.cal_profile, args.cal_cutoff, args.baseline_artifacts = "mixed", 2.0, None
        data = bench.Data(args)
        names = list(VARIANTS)
        rows_of = {v: collect(data, v, args.out / "m3_test") for v in names}

    result: dict = {"per_phone": {}, "per_class": {}, "top_auc_loss": {}}
    for variant, rows in rows_of.items():
        result["per_phone"][variant] = per_phone(rows)
        result["per_class"][variant] = per_class(rows)
        overall = [int(r["label"] != "correct") for r in rows]
        result.setdefault("overall_roc_auc", {})[variant] = roc_auc(
            overall, [-r["log_margin"] for r in rows]
        )
    result["audit"] = {
        v: {ph: result["per_phone"][v].get(ph) for ph in args.audit.split(",")} for v in names
    }
    base = result["per_phone"][names[0]]
    ref = names[0].removeprefix("baseline_")  # v1/v2 keys stay roc_auc_7c19bf8 / delta_mu_7c19bf8
    for variant in names[1:]:
        losses = []
        for phone, b in base.items():
            v = result["per_phone"][variant].get(phone)
            if (
                b["roc_auc"] is None
                or not v
                or v["roc_auc"] is None
                or b["n_error"] < args.min_errors
            ):
                continue
            losses.append(
                {
                    "phone": phone,
                    "n": b["n"],
                    "n_error": b["n_error"],
                    f"roc_auc_{ref}": b["roc_auc"],
                    f"roc_auc_{variant}": v["roc_auc"],
                    "auc_loss": b["roc_auc"] - v["roc_auc"],
                    f"delta_mu_{ref}": b["delta_mu"],
                    f"delta_mu_{variant}": v["delta_mu"],
                }
            )
        result["top_auc_loss"][variant] = sorted(losses, key=lambda x: -x["auc_loss"])[:10]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "log_margin_diagnosis.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: result[k] for k in ("overall_roc_auc", "per_class", "top_auc_loss")}, indent=1
        )
    )


if __name__ == "__main__":
    main()

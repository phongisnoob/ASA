"""v3 Phase 5: fine-tuned encoders on the external benchmarks (B GMU, C speechocean762, D EpaDB,
Buckeye native test), from exported log-probabilities.

    python scripts/multidataset/score_external_v3.py --out .tmp/v3/external \\
        --report docs/reports/m3_m4_v3_encoder_finetune_2026-12-11/phase5

Paper 1 run (retrained Dual-Path checkpoints, commit f739827, exports from Drive):

    ASA_V3_RUNS=.tmp/v3_retrain_dl/runs python scripts/multidataset/score_external_v3.py \
        --selection .tmp/v3_retrain/m4ft/selection.json \
        --pins docs/reports/v3_dual_path_retrain_2026-12-15/selected_checkpoints.json \
        --out .tmp/v3_retrain/external --report docs/reports/paper1_tier2/external

Units
  zero_vn      the three Zero-VN-Train checkpoints chosen by selection.json (fitted T): every
               benchmark whose export exists next to the run (epadb_test, gmu, so762_test,
               buckeye_test .npz, written by export_finetuned_local.py); D only otherwise.
               Reported as mean +- SD over the 3 seeds (external_summary.json).
  vn_adapted   the twelve Phase 3 VN-Adapted checkpoints (fold x seed, fitted T): D only
  trunk        SharedTrunkSplitTop runs (score_finetuned_m4.py select --units trunk): D only;
               needs --pins (keys trunk_s<seed>)
  zero_vn_proxy_e15   (only with --allow-proxy; never in a Paper 1 table)
               Zero-VN-Train seed 42 epoch 15, the only checkpoint still on disk after the Colab VM
               was reclaimed (its selected epoch was 12); exported on CPU by
               export_finetuned_local.py: B, C, D and Buckeye. T is fitted on EpaDB dev with the
               Phase 3 rule (grid value with the best dev ROC-AUC, ties closest to 1).
Each unit gets OP1/OP2 `auto` artifacts fitted on EpaDB dev (`epadb_only`, M3-unseen speakers) by
fit_disjoint_calibration, which refuses dev speakers the checkpoint trained on or that are tested.
Rows are run_m4_benchmarks.score rows; C also by age group, with log-margin PCC/Spearman against
the expert phone scores; PER (greedy CTC) for B, D and Buckeye.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m4/src")]
import run_m4_benchmarks as bench  # noqa: E402
import score_finetuned_m4 as ft  # noqa: E402

from asa_m3.ctc import greedy_decode  # noqa: E402
from asa_m4.acoustic.posterior_processor import apply_temperature  # noqa: E402
from asa_m4.evaluation.disjoint_calibration import fit_disjoint_calibration  # noqa: E402
from asa_m4.evaluation.loso_runner import (  # noqa: E402
    V3_VN_ADAPTED_CHECKPOINT_SHA256,
    V3_ZERO_VN_CHECKPOINT_SHA256,
    V3_ZERO_VN_PROXY_CHECKPOINT_SHA256,
)

PROXY = {"run": "espeak_seed_42", "epoch": 15, "seed": 42}
TESTS = {
    "B_gmu": ("gmu", "test_gmu_vietnamese"),
    "C_so762@2.0": ("so762_test", "test_speechocean762@2.0"),
    "C_so762@1.5": ("so762_test", "test_speechocean762@1.5"),
    "D_epadb": ("epadb_test", "test_epadb"),
}


BUCKEYE = "buckeye_test"


def available_tests(run: str, epoch: int) -> list[str]:
    """Benchmarks whose exported log-probabilities exist for this checkpoint."""
    folder = ft.RUNS / run / "export" / f"epoch_{epoch:02d}"
    have = {p.stem for p in folder.glob("*.npz")}
    return [name for name, (set_name, _) in TESTS.items() if set_name in have] + (
        [BUCKEYE] if BUCKEYE in have else []
    )


def units(
    selection: list[dict], src: ft.Sources, work: Path, allow_proxy: bool = False
) -> list[dict]:
    out = [
        {
            "label": u["regime"],
            "run": u["picked"]["run"],
            "epoch": u["picked"]["epoch"],
            "seed": u["seed"],
            "temperature": u["temperature"],
            "train": ft.training_speakers(u),
            "tests": available_tests(u["picked"]["run"], u["picked"]["epoch"])
            if u["regime"] == "zero_vn"
            else ["D_epadb"],
            "fold": u["fold"],
        }
        for u in selection
    ]
    if not allow_proxy:
        return out
    grid = [
        ft.dev_scores(src, PROXY["run"], PROXY["epoch"], t, work / "proxy_T") for t in ft.T_GRID
    ]
    fit = max(grid, key=lambda g: (round(g["roc_auc"], 6), -abs(np.log(g["temperature"]))))
    print("proxy T", fit["temperature"], "dev AUC", round(fit["roc_auc"], 4), flush=True)
    out.append(
        {
            "label": "zero_vn_proxy_e15",
            **PROXY,
            "temperature": fit["temperature"],
            "temperature_grid": grid,
            "train": ft.training_speakers({"fold": None}),
            "tests": [*TESTS, BUCKEYE],
            "fold": None,
        }
    )
    return out


def per(src: ft.Sources, decoded: dict) -> float:
    counts = np.zeros(4)
    for sid, hyp in decoded.items():
        ref_phones = json.loads(src.data.rows[sid]["actual_phones"])
        ref = [bench.M3_INVENTORY.phone_to_id.get(p, -1) for p in ref_phones]
        counts += (*bench.align_counts(ref, hyp), len(ref))
    return float(100 * counts[:3].sum() / counts[3])


def run_unit(
    src: ft.Sources, u: dict, work: Path, artifacts_dir: Path, pins: dict | None = None
) -> tuple[list, dict]:
    data, rows = src.data, []
    golds = {name: data.gold[key] for name, (_, key) in TESTS.items() if name in u["tests"]}
    test_speakers = {r.speaker_id for g in golds.values() for r in g}
    t = u["temperature"]
    default_pin = {  # trunk (ablate_single_encoder.py) runs have no default: pass --pins
        "zero_vn": lambda: V3_ZERO_VN_CHECKPOINT_SHA256[u["seed"]],
        "vn_adapted": lambda: V3_VN_ADAPTED_CHECKPOINT_SHA256[
            (bench.FOLD_SPEAKER[u["fold"] or 0], u["seed"])
        ],
        "zero_vn_proxy_e15": lambda: V3_ZERO_VN_PROXY_CHECKPOINT_SHA256,
    }.get(u["label"])
    if pins is not None and u["label"] != "zero_vn_proxy_e15":
        key = f"{u['label']}_s{u['seed']}" + (f"_f{u['fold']}" if u["fold"] else "")
        pinned = pins[key]["sha256"]
    elif default_pin is not None:
        pinned = default_pin()
    else:
        raise SystemExit(f"{u['label']}: no default SHA-256 pin, pass --pins")
    assert ft.checkpoint_sha(u["run"], u["epoch"]) == pinned, (u["label"], u["run"], u["epoch"])
    dev_rec, _ = ft.m3_records(src, u["run"], u["epoch"], "epadb_dev", data.dev_ids, t, work, {})
    dev_raw = {
        sid: bench.analyze_loaded(src.m2(sid), dev_rec[sid], bench.CFG, bench.INVENTORY)
        for sid in data.dev_ids
    }
    failures: dict[str, str] = {}
    tag = u["label"] if u["fold"] is None else f"{u['label']}_f{u['fold']}"
    artifacts = fit_disjoint_calibration(
        data.dev_rows,
        dev_raw,
        m3_training_speakers=u["train"],
        test_speakers=test_speakers,
        inventory_info=bench.INVENTORY.describe(),
        seed=u["seed"],
        artifact_dir=artifacts_dir / tag / f"seed_{u['seed']}",
        dev_info={
            "m3_checkpoint_sha256": ft.checkpoint_sha(u["run"], u["epoch"]),
            "m3_run": u["run"],
            "m3_epoch": u["epoch"],
            "m3_temperature": t,
            "m3_encoder_revision": ft.encoder_revision(u["run"]),
            "calibration_profile": "epadb_only",
        },
        failures=failures,
    )
    assert not failures, (tag, failures)
    info = {
        "label": u["label"],
        "fold": u["fold"],
        "seed": u["seed"],
        "run": u["run"],
        "epoch": u["epoch"],
        "temperature": t,
        "checkpoint_sha256": ft.checkpoint_sha(u["run"], u["epoch"]),
    }
    by_set: dict[str, set[str]] = {}
    for name, gold in golds.items():
        by_set.setdefault(TESTS[name][0], set()).update(r.sample_id for r in gold)
    for set_name, ids in by_set.items():
        sids = sorted(ids)
        rec, dec = ft.m3_records(src, u["run"], u["epoch"], set_name, sids, t, work, {})
        raw = {
            sid: bench.analyze_loaded(src.m2(sid), rec[sid], bench.CFG, bench.INVENTORY)
            for sid in sids
        }
        names = [n for n in golds if TESTS[n][0] == set_name]
        if set_name == "so762_test":
            age = {s: json.loads(data.rows[s]["meta_json"]).get("age_group") for s in sids}
            for group in ("adult", "child", None):
                keep = {s for s, g in age.items() if group in (None, g)}
                info[f"C_correlation_{group or 'all'}"] = bench.margin_correlation(raw, data, keep)
        else:
            info[f"{names[0]}_m3_per"] = per(src, dec)
        for op, artifact in artifacts.items():
            preds = {
                sid: bench.analyze_loaded(
                    src.m2(sid), rec[sid], bench.CFG, bench.INVENTORY, artifact
                )
                for sid in sids
            }
            for name in names:
                gold = golds[name]
                row = bench.score(name, preds, gold, artifact, op, tag, u["seed"])
                rows.append({**row, "group": "all"})
                if name.startswith("C_"):
                    for group in ("adult", "child"):
                        sub = [r for r in gold if age.get(r.sample_id) == group]
                        row = bench.score(name, preds, sub, artifact, op, tag, u["seed"])
                        rows.append({**row, "group": group})
    if BUCKEYE in u["tests"]:
        sids = sorted(s for s, r in data.rows.items() if r["split_role"] == "test_buckeye_native")
        path = ft.RUNS / u["run"] / "export" / f"epoch_{u['epoch']:02d}" / "buckeye_test.npz"
        with np.load(path) as z:
            dec = {
                s: greedy_decode(
                    np.exp(apply_temperature(z[s].astype(np.float64), t)),
                    bench.M3_INVENTORY.blank_id,
                )[0]
                for s in sids
            }
        info["buckeye_test_m3_per"] = per(src, dec)
        info["buckeye_test_n"] = len(sids)
    print(json.dumps(info), flush=True)
    return rows, info


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--selection", type=Path, default=REPO / ".tmp/v3/m4ft/selection.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument(
        "--pins",
        type=Path,
        help="selected_checkpoints.json of a retrain: SHA-256 pins of the selected checkpoints "
        "(default: the Phase 3 pins in asa_m4.evaluation.loso_runner)",
    )
    p.add_argument(
        "--allow-proxy",
        action="store_true",
        help="also score the CPU proxy zero_vn_proxy_e15 (diagnostic only, not for Paper 1)",
    )
    args = p.parse_args()
    pins = json.loads(args.pins.read_text(encoding="utf-8")) if args.pins else None
    args.report.mkdir(parents=True, exist_ok=True)
    src = ft.Sources()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    rows, extra = [], []
    for u in units(selection, src, args.out / "work", args.allow_proxy):
        r, info = run_unit(src, u, args.out / "work", args.out / "artifacts", pins)
        rows += r
        extra.append({**info, "temperature_grid": u.get("temperature_grid")})
    with (args.report / "external_metrics.csv").open("w", encoding="utf-8", newline="") as s:
        w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    labels = tuple(dict.fromkeys(u["regime"] for u in selection)) + (
        ("zero_vn_proxy_e15",) if args.allow_proxy else ()
    )
    summary = {
        label: bench.summarise([r for r in rows if r["held_out_speaker"].startswith(label)
                                and (label != "zero_vn" or "proxy" not in r["held_out_speaker"])])
        for label in labels
    }  # fmt: skip
    for label in labels:
        for key in ("B_gmu_m3_per", "D_epadb_m3_per", "buckeye_test_m3_per"):
            vals = [x[key] for x in extra if x["label"] == label and key in x]
            if vals:
                summary[label][f"{key}_mean_sd"] = [float(np.mean(vals)), float(np.std(vals)),
                                                    len(vals)]  # fmt: skip
    (args.report / "external_summary.json").write_text(
        json.dumps({"summary": summary, "units": extra}, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

"""v3 Phase 3: M4 on the fine-tuned encoder runs, from their exported log-probabilities.

    python scripts/multidataset/score_finetuned_m4.py select --out .tmp/v3/m4ft
    python scripts/multidataset/score_finetuned_m4.py score --out .tmp/v3/m4ft \\
        --rescore .tmp/v3/rescore

Units: Zero-VN-Train = one run per seed (`espeak_seed_<s>`, the same model for all four held-out
speakers); VN-Adapted = one unit per fold and seed, whose candidates are both lambdas' runs
(`vn_espeak_s<s>_f<k>_l<lambda>`).

select  Every exported epoch of a unit is scored on EpaDB dev (`m4_calibration_dev`, M3-unseen):
        M4 log_margin ROC-AUC / PR-AUC and greedy PER. Candidates within +0.5 PER points (absolute)
        of the unit's best dev PER are kept; the highest dev ROC-AUC wins (PR-AUC, then lower PER
        break ties). The temperature T is then fitted on EpaDB dev for that checkpoint: the grid
        value with the highest dev ROC-AUC (ties: closest to 1). Writes <out>/selection.json.
score   For each unit's checkpoint, at its fitted T and at T = 1 (ablation): OP1/OP2 `auto`
        calibration fitted on EpaDB dev (`epadb_only`) and, for Zero-VN-Train only, on the other
        three VN speakers' eval_600 rows (`vn_loso`; VN-Adapted trained on them, which
        fit_disjoint_calibration refuses); the held-out speaker is then scored and written in
        score_eval600.py's format to <rescore>/<regime>[_T1]__<calibration>/.

No VN speaker is used for any choice here except, in `vn_loso`, the three non-held-out speakers.

--units trunk  The Paper 1 single-encoder ablation (`trunk_seed_<s>`, ablate_single_encoder.py
        train-trunk): trained on the same Stage-1 split as Zero-VN-Train (no VN speaker), so it
        is selected and scored exactly as Zero-VN-Train, `vn_loso` included.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m4/src")]
import run_m4_benchmarks as bench  # noqa: E402
import score_eval600 as s600  # noqa: E402
from build_eval600 import events  # noqa: E402
from slide_parity import final_consonants  # noqa: E402

from asa_m3.ctc import greedy_decode  # noqa: E402
from asa_m3.export import export_m4  # noqa: E402
from asa_m4.acoustic.posterior_processor import apply_temperature  # noqa: E402
from asa_m4.adapters.m2_adapter import load_m2  # noqa: E402
from asa_m4.adapters.m3_adapter import load_m3  # noqa: E402
from asa_m4.evaluation.disjoint_calibration import fit_disjoint_calibration  # noqa: E402
from asa_m4.evaluation.evaluator import evaluate  # noqa: E402

# ASA_V3_RUNS points at another copy of the runs, e.g. a retrain downloaded from Drive.
RUNS = Path(os.environ.get("ASA_V3_RUNS") or REPO / ".tmp/v3_finetune/runs")
PKG = REPO / ".tmp/v3_finetune/pkg"
ESPEAK_REVISION = "2c733782da5604684829819a5eb744c193fe9398"
XLSR_REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"  # facebook/wav2vec2-xls-r-300m


def encoder_revision(run: str) -> str:
    """The pretrained encoder a run started from: XLS-R for trunk runs, espeak otherwise."""
    return XLSR_REVISION if run.startswith("trunk_") else ESPEAK_REVISION


LAMBDAS = ("0.1", "1.0")
PER_SLACK = 0.5
VN_FREE = ("zero_vn", "trunk")  # regimes that never trained on a VN speaker
T_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
FRAME_STEP, FRAME_WIN = 0.02, 0.025


def units(kind: str = "v3") -> list[dict]:
    if kind == "trunk":
        return [
            {"regime": "trunk", "seed": s, "fold": None, "runs": [f"trunk_seed_{s}"]}
            for s in bench.SEEDS
        ]
    out = [
        {"regime": "zero_vn", "seed": s, "fold": None, "runs": [f"espeak_seed_{s}"]}
        for s in bench.SEEDS
    ]
    out += [
        {
            "regime": "vn_adapted",
            "seed": s,
            "fold": f,
            "runs": [f"vn_espeak_s{s}_f{f}_l{lam}" for lam in LAMBDAS],
        }
        for s in bench.SEEDS
        for f in bench.FOLD_SPEAKER
    ]
    return out


def training_speakers(unit: dict) -> set[str]:
    """dataset:speaker keys of every train/validation row the unit's checkpoints learned from."""
    splits = [PKG / "stage1_split.csv"] + (
        [PKG / f"vn_fold_{unit['fold']}.csv"] if unit["fold"] else []
    )
    keys = set()
    for path in splits:
        with path.open(encoding="utf-8") as stream:
            for r in csv.DictReader(stream):
                if r["split"] in ("train", "validation"):
                    keys.add(f"{r.get('dataset', 'l2arctic')}:{r['speaker_id']}")
    return keys


class Sources:
    """M2 records, audio and references of EpaDB dev and eval_600."""

    def __init__(self) -> None:
        v = REPO / ".tmp/v3/vn600"
        self.data = bench.Data(
            SimpleNamespace(
                m2_json=REPO / ".tmp/multidataset/m2/json_merged",
                features=REPO / ".tmp/multidataset/features",
                vn_cache=None,
                vn_canonical=v / "vn600_manifest.csv",
                vn_m4_inputs=REPO / ".tmp/m4_loso_layernorm_inputs",
                baseline_runs=None,
                m3_root=None,
                cal_profile="epadb_only",
                cal_cutoff=2.0,
                baseline_artifacts=None,
                gmu_cache=None,
                external_sets="",
            )
        )
        self.manifest = {r["sample_id"]: r for r in s600.gold_rows(v / "vn600_manifest.csv")}
        self.vn_m2 = {sid: load_m2(v / "m2_json600" / f"{sid}.json") for sid in self.manifest}
        self.gold = s600.gold_rows(v / "gold_with_insertions.csv")
        self.finals = {sid: final_consonants(m) for sid, m in self.vn_m2.items()}
        self.refs: dict[str, list[str]] = {}
        for sid, r in self.manifest.items():
            assert self.vn_m2[sid].audio_sha256 == r["audio_sha256"], sid
            ev = events(Path(r["annotation_path"]).read_text(encoding="utf-8-sig"))
            self.refs[sid] = [e["ppl"] for e in ev if e["ppl"] and e["ppl"] != "ERR"]
        for sid in self.data.dev_ids:
            self.refs[sid] = json.loads(self.data.rows[sid]["actual_phones"])

    def audio(self, sid: str) -> tuple[str, Path, str]:
        r = self.manifest.get(sid) or self.data.rows[sid]
        return r["speaker_id"], Path(r["audio_path"]), r["audio_sha256"]

    def m2(self, sid: str):
        return self.vn_m2.get(sid) or self.data.m2[sid]


def checkpoint_sha(run: str, epoch: int) -> str:
    table = json.loads((RUNS / run / "checkpoints_sha256.json").read_text(encoding="utf-8"))
    return table[f"epoch_{epoch:02d}.pt"]


def exported_epochs(run: str) -> list[int]:
    return sorted(int(p.name.split("_")[1]) for p in (RUNS / run / "export").glob("epoch_*"))


def m3_records(
    src: Sources, run: str, epoch: int, set_name: str, sids: list[str], temperature: float,
    work: Path, scope: dict,
) -> tuple[dict, dict]:  # fmt: skip
    """M4 M3-records (via the M3 export contract) and greedy decodes at temperature T."""
    sha = checkpoint_sha(run, epoch)
    records, decoded = {}, {}
    with np.load(RUNS / run / "export" / f"epoch_{epoch:02d}" / f"{set_name}.npz") as z:
        for sid in sids:
            probs = np.exp(apply_temperature(z[sid].astype(np.float64), temperature))
            # Sentence-stitched sets (export_finetuned_local.py, GMU) carry each frame's start.
            key = f"{sid}__start"
            starts = z[key] if key in z.files else FRAME_STEP * np.arange(len(probs))
            speaker, audio, audio_sha = src.audio(sid)
            paths = export_m4(
                sid, speaker, audio, 16000, probs, starts, starts + FRAME_WIN,
                bench.M3_INVENTORY, work, "asa-m3-wav2vec2-ctc-finetuned", encoder_revision(run),
                {
                    "canonical_audio_sha256": audio_sha,
                    "canonical_audio_path": str(audio),
                    "m2_sample_id": sid,
                    "frame_centers_seconds": (starts + FRAME_WIN / 2).tolist(),
                },
                {
                    "checkpoint_sha256": sha,
                    "run": run,
                    "epoch": epoch,
                    "temperature": temperature,
                    "resolved_model_revision": encoder_revision(run),
                    **scope,
                },
            )  # fmt: skip
            records[sid] = load_m3(paths[0], paths[1], bench.CFG, bench.INVENTORY)
            decoded[sid] = greedy_decode(probs, bench.M3_INVENTORY.blank_id)[0]
    return records, decoded


def per_of(src: Sources, decoded: dict) -> float:
    s = d = i = n = 0
    for sid, hyp in decoded.items():
        ref = [bench.M3_INVENTORY.phone_to_id.get(p, -1) for p in src.refs[sid]]
        a, b, c = bench.align_counts(ref, hyp)
        s, d, i, n = s + a, d + b, i + c, n + len(ref)
    return 100 * (s + d + i) / n


def dev_scores(src: Sources, run: str, epoch: int, temperature: float, work: Path) -> dict:
    ids = src.data.dev_ids
    records, decoded = m3_records(src, run, epoch, "epadb_dev", ids, temperature, work, {})
    preds = {
        sid: bench.analyze_loaded(src.m2(sid), records[sid], bench.CFG, bench.INVENTORY)
        for sid in ids
    }
    report = evaluate(preds, bench.table(src.data.dev_rows, "epadb_dev"), bench.SETTINGS)
    auc = report["threshold_free"]["log_margin"]
    return {
        "run": run,
        "epoch": epoch,
        "temperature": temperature,
        "roc_auc": auc["roc_auc"],
        "pr_auc": auc["pr_auc"],
        "per": per_of(src, decoded),
    }


def pick_checkpoint(src: Sources, runs: list[str], work: Path) -> tuple:
    """The pre-registered rule on EpaDB dev: (candidates, pick, temperature grid, fitted T row)."""
    cands = [
        dev_scores(src, run, epoch, 1.0, work) for run in runs for epoch in exported_epochs(run)
    ]
    best_per = min(c["per"] for c in cands)
    kept = [c for c in cands if c["per"] <= best_per + PER_SLACK]
    pick = max(kept, key=lambda c: (c["roc_auc"], c["pr_auc"], -c["per"]))
    grid = [dev_scores(src, pick["run"], pick["epoch"], t, work) for t in T_GRID]
    fit = max(grid, key=lambda g: (round(g["roc_auc"], 6), -abs(np.log(g["temperature"]))))
    return cands, pick, grid, fit


def select(src: Sources, out: Path, kind: str = "v3") -> None:
    work = out / "work"
    result = []
    for unit in units(kind):
        cands, pick, grid, fit = pick_checkpoint(src, unit["runs"], work)
        result.append(
            {
                **unit,
                "candidates": cands,
                "picked": pick,
                "temperature_grid": grid,
                "temperature": fit["temperature"],
            }  # fmt: skip
        )
        print(
            f"{unit['regime']} s{unit['seed']} f{unit['fold']}: {pick['run']} e{pick['epoch']} "
            f"dev AUC {pick['roc_auc']:.4f} PER {pick['per']:.2f} -> T {fit['temperature']} "
            f"AUC {fit['roc_auc']:.4f}",
            flush=True,
        )
    (out / "selection.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


def score(src: Sources, out: Path, rescore: Path) -> None:
    selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    work = out / "work"
    results: dict[str, dict] = {}
    for unit in selection:
        pick, regime, seed = unit["picked"], unit["regime"], unit["seed"]
        run, epoch = pick["run"], pick["epoch"]
        speakers = (
            [bench.FOLD_SPEAKER[unit["fold"]]]
            if unit["fold"]
            else list(bench.FOLD_SPEAKER.values())
        )
        train = training_speakers(unit)
        for temperature, suffix in ((unit["temperature"], ""), (1.0, "_T1")):
            dev_rec, _ = m3_records(
                src, run, epoch, "epadb_dev", src.data.dev_ids, temperature, work, {}
            )
            dev_raw = {
                sid: bench.analyze_loaded(src.m2(sid), dev_rec[sid], bench.CFG, bench.INVENTORY)
                for sid in src.data.dev_ids
            }
            vn_ids = sorted(src.manifest)
            vn_rec, vn_dec = m3_records(src, run, epoch, "eval600", vn_ids, temperature, work, {})
            vn_raw = {
                sid: bench.analyze_loaded(src.m2(sid), vn_rec[sid], bench.CFG, bench.INVENTORY)
                for sid in vn_ids
            }
            for speaker in speakers:
                scope = bench._m3_scope({"outer_fold_speaker": speaker, "outer_seed": seed})
                test = [r for r in src.gold if r["speaker_id"] == speaker]
                sids = sorted({r["sample_id"] for r in test})
                rec, _ = m3_records(src, run, epoch, "eval600", sids, temperature, work, scope)
                gold_ins = {
                    (r["sample_id"], int(r["insertion_after_phone_index"]), r["realized_phone"])
                    for r in test
                    if r["label"] == "insertion"
                }
                cals = {"epadb_only": (src.data.dev_rows, dev_raw)}
                if regime in VN_FREE:
                    others = [s600.as_gold(r) for r in src.gold if r["speaker_id"] != speaker]
                    cals["vn_loso"] = (others, vn_raw)
                for cal, (rows, raw) in cals.items():
                    name = f"{regime}{suffix}__{cal}"
                    res = results.setdefault(
                        name, {"phones": [], "insertions": [], "counts": [], "runs": []}
                    )
                    adir = out / "artifacts" / name / speaker / f"seed_{seed}"
                    failures: dict[str, str] = {}
                    artifacts = fit_disjoint_calibration(
                        rows,
                        raw,
                        m3_training_speakers=train,
                        test_speakers={speaker, f"l2arctic:{speaker}"},
                        inventory_info=bench.INVENTORY.describe(),
                        seed=seed,
                        artifact_dir=adir,
                        dev_info={
                            "m3_checkpoint_sha256": checkpoint_sha(run, epoch),
                            "m3_run": run,
                            "m3_epoch": epoch,
                            "m3_temperature": temperature,
                            "m3_encoder_revision": encoder_revision(run),
                            "calibration_profile": cal,
                            "outer_fold_speaker": speaker,
                            "outer_seed": seed,
                        },
                        failures=failures,
                    )
                    assert not failures, (name, speaker, seed, failures)
                    for op in ("OP1", "OP2"):
                        preds = {
                            sid: bench.analyze_loaded(
                                src.m2(sid), rec[sid], bench.CFG, bench.INVENTORY, artifacts[op]
                            )
                            for sid in sids
                        }
                        bench.score(
                            "A600", preds, [s600.as_gold(r) for r in test], artifacts[op], op,
                            speaker, seed,
                        )  # fmt: skip
                        ph, ins = s600.result_rows(
                            test, preds, sids, speaker, seed, op, src.finals, gold_ins
                        )
                        res["phones"] += ph
                        res["insertions"] += ins
                    for sid in sids:
                        ref = [bench.M3_INVENTORY.phone_to_id.get(p, -1) for p in src.refs[sid]]
                        s, d, i = bench.align_counts(ref, vn_dec[sid])
                        res["counts"].append(
                            {
                                "speaker_id": speaker,
                                "seed": seed,
                                "sample_id": sid,
                                "S": s,
                                "D": d,
                                "I": i,
                                "N": len(ref),
                            }  # fmt: skip
                        )
                    res["runs"].append(
                        {
                            "speaker": speaker,
                            "seed": seed,
                            "run": run,
                            "epoch": epoch,
                            "temperature": temperature,
                            "checkpoint_sha256": checkpoint_sha(run, epoch),
                            "artifacts": {
                                op: {
                                    "path": str(adir / f"{op}_auto.json"),
                                    "sha256": bench.sha256_file(adir / f"{op}_auto.json"),
                                }
                                for op in ("OP1", "OP2")
                            },
                        }
                    )
                print(f"{regime}{suffix} {speaker} seed {seed} done", flush=True)
    for name, res in results.items():
        target = rescore / name
        target.mkdir(parents=True, exist_ok=True)
        meta = {"variant": name, "calibration": name.split("__")[1], "runs": res["runs"]}
        s600.write_outputs(target, res["phones"], res["insertions"], res["counts"], meta)
        print(name, json.dumps(meta["rows"]))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("stage", choices=("select", "score"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rescore", type=Path, default=REPO / ".tmp/v3/rescore")
    p.add_argument("--units", choices=("v3", "trunk"), default="v3")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    src = Sources()
    if args.stage == "select":
        select(src, args.out, args.units)
    else:
        score(src, args.out, args.rescore)


if __name__ == "__main__":
    main()

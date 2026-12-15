"""Re-calibrate M4 for speakers whose L1 is not Vietnamese: per L1 and by base error rate.

Uses the 12 LayerNorm LOSO checkpoints (10/12) and the 20 non-Vietnamese L2-ARCTIC speakers
prepared for the external check of 10/12 (`.tmp/external_l2arctic`). For every checkpoint,
operating point and external *test* speaker t (L1 = L), four artifacts are compared. All four
were fixed before any result was seen; none uses t's labels:

  vn            the checkpoint's own Vietnamese artifact, unchanged (the 10/12 baseline).
  vn_base_rate  refit on the same Vietnamese dev examples, resampled so their error rate equals
                the base error rate of L, measured on the *other* three speakers of L. Only one
                number from L is used (label-shift assumption: per-class score distributions
                carry over).
  l1_refit      refit on the other three speakers of L.
  non_vn_other  refit on the 16 speakers of the four other non-Vietnamese L1s.

Every refit uses the LOSO protocol settings (`auto`, speaker-grouped CV, band tuned on dev OOF)
with the OP1/OP2 objective. Each speaker's utterances are analysed with the artifact that held
that speaker out; metrics pool all 20 speakers (and each L1) per checkpoint, then mean ± SD over
the 12 checkpoints.

Usage: python scripts/multidataset/calibrate_by_l1.py OUT_DIR
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "modules/m4/src")]
from asa_m4.adapters.m2_adapter import load_m2  # noqa: E402
from asa_m4.adapters.m3_adapter import load_m3  # noqa: E402
from asa_m4.calibration.calibrator import CalibrationExamples, fit_calibration  # noqa: E402
from asa_m4.config import EvaluationSettings, load_config  # noqa: E402
from asa_m4.evaluation.evaluator import evaluate  # noqa: E402
from asa_m4.evaluation.gold import GoldTable, load_gold  # noqa: E402
from asa_m4.evaluation.loso_runner import (  # noqa: E402
    CHECKPOINT_SHA256,
    OPERATING_POINTS,
    _calibration_examples,
    _calibration_settings,
    _load_loso_inputs,
    _LosoSettings,
    _prepare_fold,
    _run_key,
)
from asa_m4.exceptions import CalibrationError  # noqa: E402
from asa_m4.pipeline import analyze_loaded, resolve_inventory  # noqa: E402
from asa_m4.schemas.calibration import CalibrationArtifact  # noqa: E402

EXT = ROOT / ".tmp/external_l2arctic"
VN_INPUTS = ROOT / ".tmp/m4_loso_layernorm_inputs"
VN_ARTIFACTS = ROOT / ".tmp/m4_loso_layernorm_results/artifacts"
METHODS = ("vn", "vn_base_rate", "l1_refit", "non_vn_other")
KEYS = ("roc_auc", "pr_auc", "forced_f1", "selective_f1", "coverage", "far", "frr", "ece")


def _resample_to_rate(ex: CalibrationExamples, rate: float, seed: int) -> CalibrationExamples:
    """Drop examples of one class (seeded) so the error fraction equals ``rate``."""
    err = np.flatnonzero(ex.is_error == 1)
    ok = np.flatnonzero(ex.is_error == 0)
    rng = np.random.default_rng(seed)
    if len(err) / ex.n > rate:  # too many errors: keep rate/(1-rate) * n_ok of them
        err = rng.choice(err, round(rate / (1 - rate) * len(ok)), replace=False)
    else:
        ok = rng.choice(ok, round((1 - rate) / rate * len(err)), replace=False)
    keep = np.zeros(ex.n, dtype=bool)
    keep[np.concatenate([err, ok])] = True
    return ex.subset(keep)


def _fit_or_none(ex: CalibrationExamples, cal, inventory, dev_info: dict):
    """A refit, or None when no method can be fitted (e.g. OP2 cannot meet FRR <= 5% on dev)."""
    try:
        return fit_calibration(ex, cal, inventory_info=inventory.describe(), dev_info=dev_info)
    except CalibrationError:
        return None


def _subset_speakers(ex: CalibrationExamples, speakers: set[str]) -> CalibrationExamples:
    return ex.subset(np.array([s in speakers for s in ex.speaker_ids]))


def _row(report: dict) -> dict:
    """The fields of ``loso_runner._flatten_result`` that this comparison reports."""
    det = report["detection_overall"]
    forced = report["forced_decision"]
    quality = report["calibration_quality"] or {}
    ranking = report["threshold_free"]["log_margin"]
    return {
        "roc_auc": ranking.get("roc_auc"),
        "pr_auc": ranking.get("pr_auc"),
        "forced_f1": forced.get("f1"),
        "selective_f1": det["selective_f1"],
        "coverage": det["coverage"],
        "far": forced.get("far"),
        "frr": forced.get("frr"),
        "ece": (quality.get("ece") or {}).get("ece"),
    }


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(str(ROOT / "modules/m4/configs/real_m2.yaml"))
    inventory = resolve_inventory(cfg, str(ROOT / "modules/m2/configs/phone_to_id.json"))

    # External speakers: gold (built by the 10/12 external check), M2 records, L1 of each speaker.
    canon = {
        r["sample_id"]: r
        for r in csv.DictReader((EXT / "canonical_audio_manifest.csv").open(encoding="utf-8-sig"))
    }
    gold = load_gold(EXT / "m4/gold.csv", split_column="split", use_split=None)
    ids = sorted({r.sample_id for r in gold.rows})
    m2 = {sid: load_m2(EXT / "m2_alignment/json" / f"{sid}.json") for sid in ids}
    l1_of = {canon[sid]["speaker_id"]: canon[sid]["l1"] for sid in ids}
    speakers_of = {
        l1: sorted(s for s, x in l1_of.items() if x == l1) for l1 in sorted(set(l1_of.values()))
    }
    eval_settings = EvaluationSettings(min_group_size=1, ece_bins=10)
    tables = {"all": gold}
    for l1, spk in speakers_of.items():
        tables[l1] = GoldTable(
            [r for r in gold.rows if r.speaker_id in spk],
            gold.sha256,
            gold.source,
            split_filter=f"l1:{l1}",
            notes=list(gold.notes),
        )

    # Vietnamese LOSO inputs: dev examples of each checkpoint, exactly as the 10/12 run built them.
    vn_inputs = _load_loso_inputs(VN_INPUTS / "manifest.json", VN_INPUTS / "gold.csv", smoke=False)
    base_cal = _calibration_settings(vn_inputs.manifest, smoke=False)
    vn_settings = _LosoSettings(
        cfg=cfg,
        inventory=inventory,
        calibration=base_cal,
        evaluation=eval_settings,
        output=out / "_unused",
        demo_artifact=None,
    )

    rows, fit_notes = [], []
    hashes: dict[str, str] = {}
    seen: set = set()
    for run_spec in vn_inputs.manifest["runs"]:
        t0 = time.time()
        run = _run_key(run_spec, seen)
        seen.add(run)
        held_out, seed = run
        fold, _, _ = _prepare_fold(run_spec, run, vn_inputs, vn_settings, hashes)
        assert fold.checkpoint_sha256 == CHECKPOINT_SHA256[(held_out, seed)]
        m3_dir = EXT / "m4/m3" / held_out / f"seed_{seed}"
        m3 = {
            sid: load_m3(m3_dir / f"{sid}.m3.json", m3_dir / f"{sid}.m3.npz", cfg, inventory)
            for sid in ids
        }
        for sid in ids:
            meta = json.loads((m3_dir / f"{sid}.m3.json").read_text(encoding="utf-8"))
            assert meta["model_provenance"]["checkpoint_sha256"] == fold.checkpoint_sha256, sid
        raw = {sid: analyze_loaded(m2[sid], m3[sid], cfg, inventory) for sid in ids}
        ext_examples, _ = _calibration_examples(gold.phone_rows, raw, base_cal.feature)
        vn_rate = float(fold.examples.is_error.mean())
        for op, (objective, _) in OPERATING_POINTS.items():
            cal = replace(base_cal, objective=objective, seed=seed)
            vn_artifact = CalibrationArtifact.load(
                VN_ARTIFACTS / held_out / f"seed_{seed}" / f"{op}_auto.json"
            )
            assert vn_artifact.development_data["m3_checkpoint_sha256"] == fold.checkpoint_sha256
            dev_info = {"m3_checkpoint_sha256": fold.checkpoint_sha256, "outer_seed": seed}
            other_l1 = {}
            for l1 in speakers_of:
                pool = _subset_speakers(ext_examples, {s for s in l1_of if l1_of[s] != l1})
                other_l1[l1] = _fit_or_none(
                    pool, cal, inventory, {**dev_info, "source": f"non_vn_other:{l1}"}
                )
            preds: dict[str, dict] = {m: {} for m in METHODS}
            for test in sorted(l1_of):
                l1 = l1_of[test]
                same = set(speakers_of[l1]) - {test}
                l1_dev = _subset_speakers(ext_examples, same)
                rate = float(l1_dev.is_error.mean())
                fitted = {
                    "vn": vn_artifact,
                    "vn_base_rate": _fit_or_none(
                        _resample_to_rate(fold.examples, rate, seed),
                        cal,
                        inventory,
                        {**dev_info, "source": f"vn_resampled_to:{rate:.4f}"},
                    ),
                    "l1_refit": _fit_or_none(
                        l1_dev, cal, inventory, {**dev_info, "source": f"l1_refit:{l1}"}
                    ),
                    "non_vn_other": other_l1[l1],
                }
                # A refit that cannot be fitted falls back to the Vietnamese artifact; counted.
                artifacts = {k: v or vn_artifact for k, v in fitted.items()}
                for name, artifact in artifacts.items():
                    assert test not in artifact.development_data.get("speaker_ids", []), (
                        name,
                        test,
                    )
                    fit_notes.append(
                        {
                            "held_out": held_out,
                            "seed": seed,
                            "op": op,
                            "test_speaker": test,
                            "l1": l1,
                            "method": name,
                            "resolved": artifact.method,
                            "fallback_to_vn": fitted[name] is None,
                            "dev_error_rate": artifact.development_data.get("n_error", 0)
                            / max(1, artifact.development_data.get("n_phone_instances", 1))
                            if fitted[name] is not None and name != "vn"
                            else vn_rate,
                            "l1_dev_error_rate": rate,
                        }
                    )
                    for sid in ids:
                        if canon[sid]["speaker_id"] == test:
                            preds[name][sid] = analyze_loaded(
                                m2[sid], m3[sid], cfg, inventory, artifact
                            )
            for name in METHODS:
                for group, table in tables.items():
                    keep = {r.sample_id for r in table.rows}
                    report = evaluate(
                        {s: p for s, p in preds[name].items() if s in keep}, table, eval_settings
                    )
                    rows.append(
                        {
                            "held_out": held_out,
                            "seed": seed,
                            "op": op,
                            "method": name,
                            "group": group,
                            **_row(report),
                        }
                    )
        print(f"done {held_out}/seed_{seed} in {time.time() - t0:.0f} s", flush=True)

    with (out / "per_run_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with (out / "fits.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fit_notes[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(fit_notes)
    summary: dict[str, dict] = {}
    for op in OPERATING_POINTS:
        for name in METHODS:
            for group in tables:
                sel = [r for r in rows if (r["op"], r["method"], r["group"]) == (op, name, group)]
                summary[f"{op}|{name}|{group}"] = {
                    k: [st.mean(v), st.pstdev(v)]
                    if (v := [float(r[k]) for r in sel if r[k] is not None])
                    else None
                    for k in KEYS
                }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for op in OPERATING_POINTS:
        print(f"\n{op}")
        for group in tables:
            for name in METHODS:
                s = summary[f"{op}|{name}|{group}"]
                print(
                    f"  {group:9s} {name:13s} "
                    + " ".join(f"{k}={s[k][0]:.3f}" if s[k] else f"{k}=—" for k in KEYS)
                )


if __name__ == "__main__":
    main(Path(sys.argv[1]))

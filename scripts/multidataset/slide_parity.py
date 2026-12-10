"""WS5: slide-parity metrics for Benchmark A (Vietnamese LOSO), 4-fold mean and TLV alone.

Re-scores the saved LOSO runs of run_m4_benchmarks.py (calibration artifacts under
<results>/A_<variant>/<speaker>/seed_<seed>/artifacts) with the same M3 posteriors, then reports,
per variant and operating point:

* forced_f1: detection F1 with every phone decided (uncertain counts as correct);
* final_consonant_f1: forced F1 over consonants that end their word (CMU-39, M2 word index);
* substitution_diagnosis_accuracy: among gold substitutions M4 flags as substitution, the share
  whose predicted phone equals the perceived phone (1 - DER);
* insertion_precision / recall / f1: emitted insertion candidates matched to gold by
  (utterance, preceding phone, phone);
* insertion_auc: ROC-AUC of decoded_confidence over emitted candidates (matched = 1). M4 v1 never
  scores the positions where it emits no candidate, so this ranks candidates only.

Usage: data arguments as run_m4_benchmarks.py, plus --run VARIANT=RESULTS_DIR (repeatable) and
--out FILE.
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

from asa_m4.evaluation.evaluator import evaluate  # noqa: E402
from asa_m4.evaluation.metrics import roc_auc  # noqa: E402
from asa_m4.schemas.calibration import CalibrationArtifact  # noqa: E402

VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
KEYS = (
    "forced_f1",
    "final_consonant_f1",
    "n_final_consonants",
    "substitution_diagnosis_accuracy",
    "insertion_precision",
    "insertion_recall",
    "insertion_f1",
    "insertion_auc",
)


def final_consonants(m2) -> set[int]:
    last: dict[int, int] = {}
    for iv in m2.phone_intervals:
        if iv.word_index is not None and iv.phone_index is not None:
            last[iv.word_index] = max(last.get(iv.word_index, -1), iv.phone_index)
    phone = {iv.phone_index: iv.canonical_target_phone for iv in m2.phone_intervals}
    return {i for i in last.values() if phone.get(i) and phone[i] not in VOWELS}


def f1(p: float | None, r: float | None) -> float | None:
    return None if p is None or r is None or p + r == 0 else 2 * p * r / (p + r)


def run_metrics(preds: dict, gold: list, data: bench.Data) -> dict:
    full = evaluate(preds, bench.table(gold, "A"), bench.SETTINGS)
    finals = {sid: final_consonants(data.vn_m2[sid]) for sid in preds}
    fc = [g for g in gold if g.label != "insertion" and g.phone_index in finals[g.sample_id]]
    fc_report = evaluate(preds, bench.table(fc, "A_final"), bench.SETTINGS)
    diag = full["diagnosis"]
    ins = full["insertion_candidates"]
    gold_ins = {
        (g.sample_id, g.insertion_after_phone_index, g.realized_phone)
        for g in gold
        if g.label == "insertion"
    }
    y, s = [], []
    for sid, res in preds.items():
        for c in res.get("insertion_candidates", []):
            if c.get("decoded_confidence") is not None:
                y.append(int((sid, c["after_phone_index"], c["decoded_phone"]) in gold_ins))
                s.append(float(c["decoded_confidence"]))
    cd, de = diag["correctly_diagnosed"], diag["diagnosis_errors"]
    return {
        "forced_f1": full["forced_decision"]["f1"],
        "final_consonant_f1": fc_report["forced_decision"]["f1"],
        "n_final_consonants": len(fc),
        "substitution_diagnosis_accuracy": cd / (cd + de) if cd + de else None,
        "insertion_precision": ins["precision"],
        "insertion_recall": ins["recall"],
        "insertion_f1": f1(ins["precision"], ins["recall"]),
        "insertion_auc": roc_auc(y, s) if 0 < sum(y) < len(y) else None,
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
        "--out",
    ):
        p.add_argument(name, type=Path, required=True)
    p.add_argument("--run", action="append", required=True, help="VARIANT=RESULTS_DIR")
    args = p.parse_args()
    args.cal_profile, args.cal_cutoff, args.baseline_artifacts = "epadb_only", 2.0, None
    args.gmu_cache, args.external_sets = None, ""
    data = bench.Data(args)
    roots = {
        "baseline_7c19bf8": args.baseline_runs,
        "stage2": args.m3_root / "stage2",
        "joint": args.m3_root / "joint",
    }
    rows = []
    for spec in args.run:
        variant, results = spec.split("=", 1)
        for fold, speaker in bench.FOLD_SPEAKER.items():
            gold = [r for r in data.vn_gold.rows if r.speaker_id == speaker]
            sids = sorted({r.sample_id for r in gold})
            for seed in bench.SEEDS:
                ckpt = (
                    roots.get(variant, args.m3_root / variant)
                    / f"fold_{fold}"
                    / f"seed_{seed}"
                    / "best.pt"
                )
                run = Path(results) / f"A_{variant}" / speaker / f"seed_{seed}"
                records, _, _ = bench.posteriors(
                    ckpt,
                    sids,
                    data,
                    run / "m3_test",
                    vn=True,
                    scope=bench._m3_scope({"outer_fold_speaker": speaker, "outer_seed": seed}),
                )
                for op in ("OP1", "OP2"):
                    artifact = CalibrationArtifact.load(run / "artifacts" / f"{op}_auto.json")
                    preds = {
                        sid: bench.analyze_loaded(
                            data.vn_m2[sid], records[sid], bench.CFG, bench.INVENTORY, artifact
                        )
                        for sid in sids
                    }
                    rows.append(
                        {
                            "variant": variant,
                            "speaker": speaker,
                            "seed": seed,
                            "op": op,
                            **run_metrics(preds, gold, data),
                        }
                    )
            print(f"{variant} {speaker} done", flush=True)
    summary = {}
    for variant in dict.fromkeys(r["variant"] for r in rows):
        for op in ("OP1", "OP2"):
            for group in ("mean", "TLV"):
                rs = [
                    r
                    for r in rows
                    if r["variant"] == variant
                    and r["op"] == op
                    and (group == "mean" or r["speaker"] == group)
                ]
                summary[f"{variant}|{group}|{op}"] = {
                    k: st.mean(v) if (v := [r[k] for r in rs if r[k] is not None]) else None
                    for k in KEYS
                }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "runs": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

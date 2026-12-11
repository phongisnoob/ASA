"""v3 Phase 1: score one M3 variant + calibration on eval_600_full, LOSO, and dump per-row records.

For every fold (held-out VN speaker) and seed, the fold's checkpoint scores all 150 utterances of
the held-out speaker; M4 runs with the given calibration artifacts (fitted without that speaker).
Records are written once on all 600 utterances; eval_466_clean is a subset (vn600_manifest.csv
column in_eval_466_clean), so report_tables.py computes both from the same predictions.

Outputs in --out:
  phones.csv      one row per scored gold phone and run (seed, op): log_margin, decision,
                  hypothesis, mean frame entropy of the phone's posteriors
  insertions.csv  one row per M4 insertion candidate and run, with its exact-match gold flag
  per_counts.csv  per utterance and seed: S, D, I, N of greedy CTC output vs the annotated phones
  meta.json       checkpoint SHA-256s, calibration artifact paths and SHA-256s, row counts

Calibration sources (--calibration):
  vn_loso     the 7c19bf8 M4 LOSO artifacts (fitted on the other three VN speakers' 466 set)
  results:DIR artifacts written by run_m4_benchmarks.py under DIR/A_<variant>/<spk>/seed_<s>/
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m4/src")]
import run_m4_benchmarks as bench  # noqa: E402
from build_eval600 import events  # noqa: E402
from slide_parity import final_consonants  # noqa: E402

from asa_m4.adapters.m2_adapter import load_m2  # noqa: E402
from asa_m4.evaluation.gold import GoldRow  # noqa: E402
from asa_m4.schemas.calibration import CalibrationArtifact  # noqa: E402

VN_LOSO_ARTIFACTS = REPO / ".tmp/m4_loso_layernorm_results/artifacts"
PHONE_FIELDS = (
    "speaker_id", "seed", "op", "sample_id", "phone_index", "target_phone", "label",
    "realized_phone", "tag", "da_eligible", "final_consonant", "log_margin", "decision",
    "predicted_phone", "posterior_entropy",
)  # fmt: skip


def gold_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def as_gold(r: dict) -> GoldRow:
    return GoldRow(
        r["sample_id"],
        r["speaker_id"],
        r["label"],
        int(r["phone_index"]) if r["phone_index"] else None,
        r["target_phone"] or None,
        r["realized_phone"] or None,
        int(r["insertion_after_phone_index"]) if r["insertion_after_phone_index"] else None,
        r["l1"],
        None,
    )


def result_rows(
    test: list[dict], preds: dict, sids: list[str], speaker: str, seed: int, op: str,
    finals: dict, gold_ins: set,
) -> tuple[list[dict], list[dict]]:  # fmt: skip
    """phones.csv rows (gold phones of `test`) and insertions.csv rows (M4 candidates)."""
    phones: list[dict] = []
    insertions: list[dict] = []
    index = {(sid, pr["phone_index"]): pr for sid in sids for pr in preds[sid]["phone_results"]}
    for r in test:
        if r["label"] == "insertion":
            continue
        pr = index.get((r["sample_id"], int(r["phone_index"])))
        phones.append(
            {
                **{
                    k: r[k]
                    for k in (
                        "speaker_id",
                        "sample_id",
                        "phone_index",
                        "target_phone",
                        "label",
                        "realized_phone",
                        "tag",
                        "da_eligible",
                    )
                },
                "seed": seed,
                "op": op,
                "final_consonant": int(int(r["phone_index"]) in finals[r["sample_id"]]),
                "log_margin": ""
                if pr is None or pr.get("log_margin") is None
                else pr["log_margin"],
                "decision": "missing_prediction" if pr is None else pr["decision"],
                "predicted_phone": "" if pr is None else pr.get("predicted_phone_hypothesis") or "",
                "posterior_entropy": ""
                if pr is None or pr.get("posterior_entropy") is None
                else pr["posterior_entropy"],
            }  # fmt: skip
        )
    for sid in sids:
        for c in preds[sid].get("insertion_candidates", []):
            key = (sid, c["after_phone_index"], c["decoded_phone"])
            insertions.append(
                {
                    "speaker_id": speaker,
                    "seed": seed,
                    "op": op,
                    "sample_id": sid,
                    "after_phone_index": c["after_phone_index"],
                    "decoded_phone": c["decoded_phone"],
                    "decoded_confidence": c.get("decoded_confidence"),
                    "gold_exact": int(key in gold_ins),
                }  # fmt: skip
            )
    return phones, insertions


def write_outputs(
    out: Path, phones: list[dict], insertions: list[dict], counts: list[dict], meta: dict
) -> None:
    for name, rows, fields in (
        ("phones.csv", phones, PHONE_FIELDS),
        ("insertions.csv", insertions, list(insertions[0]) if insertions else ["sample_id"]),
        ("per_counts.csv", counts, list(counts[0])),
    ):
        with (out / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    meta["rows"] = {"phones": len(phones), "insertions": len(insertions), "per_counts": len(counts)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def artifact_path(calibration: str, variant: str, speaker: str, seed: int, op: str) -> Path:
    if calibration == "vn_loso":
        return VN_LOSO_ARTIFACTS / speaker / f"seed_{seed}" / f"{op}_auto.json"
    root = Path(calibration.removeprefix("results:"))
    return root / f"A_{variant}" / speaker / f"seed_{seed}" / "artifacts" / f"{op}_auto.json"


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--variant", required=True, help="baseline_7c19bf8 or a v2 run folder name")
    p.add_argument("--calibration", required=True, help="vn_loso or results:<DIR>")
    p.add_argument("--vn600", type=Path, default=REPO / ".tmp/v3/vn600")
    p.add_argument(
        "--baseline-runs", type=Path, default=REPO / ".tmp/m3_loso_layernorm_20261210/runs"
    )
    p.add_argument("--m3-root", type=Path, default=REPO / ".tmp/multidataset/m3")
    p.add_argument(
        "--vn-cache",
        type=Path,
        default=REPO / ".tmp/paper1_per_diagnosis_20261207/features_by_layer/layer_18",
        help="Layer-18 cache of the 466 clean utterances (the 7c19bf8 cache)",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    v = args.vn600
    data = bench.Data(
        SimpleNamespace(
            m2_json=REPO / ".tmp/multidataset/m2/json_merged",
            features=REPO / ".tmp/multidataset/features",
            vn_cache=args.vn_cache,
            vn_canonical=v / "vn600_manifest.csv",
            vn_m4_inputs=REPO / ".tmp/m4_loso_layernorm_inputs",
            baseline_runs=args.baseline_runs,
            m3_root=args.m3_root,
            cal_profile="epadb_only",
            cal_cutoff=2.0,
            baseline_artifacts=None,
            gmu_cache=None,
            external_sets="",
        )
    )
    manifest = {r["sample_id"]: r for r in gold_rows(v / "vn600_manifest.csv")}
    m2 = {sid: load_m2(v / "m2_json600" / f"{sid}.json") for sid in manifest}
    for sid, r in manifest.items():
        assert m2[sid].audio_sha256 == r["audio_sha256"], sid
    gold = gold_rows(v / "gold_with_insertions.csv")
    refs = {}
    for sid, r in manifest.items():
        ev = events(Path(r["annotation_path"]).read_text(encoding="utf-8-sig"))
        refs[sid] = [e["ppl"] for e in ev if e["ppl"] and e["ppl"] != "ERR"]
    finals = {sid: final_consonants(m2[sid]) for sid in manifest}
    caches = {"1": args.vn_cache, "0": v / "features_l18_134"}
    root = args.baseline_runs if args.variant == "baseline_7c19bf8" else args.m3_root / args.variant
    args.out.mkdir(parents=True, exist_ok=True)
    phones, insertions, counts = [], [], []
    meta: dict = {"variant": args.variant, "calibration": args.calibration, "runs": []}
    for fold, speaker in bench.FOLD_SPEAKER.items():
        test = [r for r in gold if r["speaker_id"] == speaker]
        sids = sorted({r["sample_id"] for r in test})
        gold_ins = {
            (r["sample_id"], int(r["insertion_after_phone_index"]), r["realized_phone"])
            for r in test
            if r["label"] == "insertion"
        }
        for seed in bench.SEEDS:
            ckpt = root / f"fold_{fold}" / f"seed_{seed}" / "best.pt"
            scope = bench._m3_scope({"outer_fold_speaker": speaker, "outer_seed": seed})
            records, decoded = {}, {}
            for flag, cache in caches.items():
                data.args.vn_cache = cache
                part = [s for s in sids if manifest[s]["in_eval_466_clean"] == flag]
                rec, dec, sha = bench.posteriors(
                    ckpt, part, data, args.out / "m3" / speaker / f"seed_{seed}", True, scope
                )
                records.update(rec)
                decoded.update(dec)
            for sid in sids:
                ref = [bench.M3_INVENTORY.phone_to_id.get(ph, -1) for ph in refs[sid]]
                s, d, i = bench.align_counts(ref, decoded[sid])
                counts.append(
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
            run = {"speaker": speaker, "seed": seed, "checkpoint_sha256": sha, "artifacts": {}}
            for op in ("OP1", "OP2"):
                path = artifact_path(args.calibration, args.variant, speaker, seed, op)
                artifact = CalibrationArtifact.load(path)
                run["artifacts"][op] = {"path": str(path), "sha256": bench.sha256_file(path)}
                preds = {
                    sid: bench.analyze_loaded(
                        m2[sid], records[sid], bench.CFG, bench.INVENTORY, artifact
                    )
                    for sid in sids
                }
                # The evaluator's own speaker-disjointness check, and a continuity row.
                bench.score("A600", preds, [as_gold(r) for r in test], artifact, op, speaker, seed)
                ph, ins = result_rows(test, preds, sids, speaker, seed, op, finals, gold_ins)
                phones += ph
                insertions += ins
            meta["runs"].append(run)
            print(f"{args.variant} {speaker} seed {seed} done", flush=True)
    write_outputs(args.out, phones, insertions, counts, meta)
    print(json.dumps(meta["rows"]))


if __name__ == "__main__":
    main()

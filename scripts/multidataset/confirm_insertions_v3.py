"""Confirm the Phase 4 insertion scorer on unseen data, with the configuration fixed in advance.

    python scripts/multidataset/confirm_insertions_v3.py --out .tmp/v3/insertion_confirm \\
        --report docs/reports/.../insertion_confirmation

Pre-registered in the Phase 4 report (11/12), before this run:
  * Zero-VN-Train: `combiner`, fitted and calibrated on Vietnamese gaps (`vn_loso`). With EpaDB test
    as the test set no Vietnamese speaker is held out, so the fit uses all four VN speakers.
  * VN-Adapted: `combiner`, fitted and calibrated on EpaDB dev (`epadb_dev`).
  * Criteria, gap level as in Phase 4: ROC-AUC >= 0.85 and forced F1 >= 0.35.
Test set: EpaDB test (10 speakers). Phase 4 used only eval_600 and EpaDB dev; no M3 checkpoint
trained on EpaDB test speakers, and nothing here is chosen on EpaDB test. Same checkpoints
(selection.json), features, L2 penalty search, calibrator and metrics as score_insertions_v3.py.

Reference (not a candidate): `aligned_decode_only`, the bare aligned-decode insertion flag that the
combiner also uses, scored without any fitting.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m4/src")]
import run_m4_benchmarks as bench  # noqa: E402
import score_finetuned_m4 as ft  # noqa: E402
import score_insertions_v3 as p4  # noqa: E402

PREREGISTERED = {"zero_vn": "vn_loso", "vn_adapted": "epadb_dev"}
CRITERIA = {"roc_auc": 0.85, "forced_f1": 0.35}


def perceived_insertions(src: ft.Sources, ids: list[str]) -> dict[tuple[str, int], set[str]]:
    """EpaDB perceived-phone insertions, anchored after the last target (as p4.epadb_insertions)."""
    gold: dict[tuple[str, int], set[str]] = defaultdict(set)
    for sid in ids:
        last = -1
        phones = json.loads(src.data.rows[sid]["actual_phones"])
        for op in bench.align_sequences(
            bench.targets_of(src.m2(sid)), bench.decoded_of(phones), bench.SEQ_CFG
        ):
            if op.target is not None:
                last = op.target.phone_index
            if op.op == "insertion" and op.decoded is not None:
                gold[(sid, last)].add(op.decoded.phone)
    return gold


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--selection", type=Path, default=REPO / ".tmp/v3/m4ft/selection.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.report.mkdir(parents=True, exist_ok=True)
    src = ft.Sources()
    test_ids = sorted({r.sample_id for r in src.data.gold["test_epadb"]})
    dev_ids = src.data.dev_ids
    spk = src.data.speaker_key
    assert not {spk[s] for s in test_ids} & {spk[s] for s in dev_ids}, "EpaDB dev/test overlap"
    test_gold = perceived_insertions(src, test_ids)
    dev_gold = perceived_insertions(src, dev_ids)
    vn_gold: dict[tuple[str, int], set[str]] = defaultdict(set)
    for r in src.gold:
        if r["label"] == "insertion":
            vn_gold[(r["sample_id"], int(r["insertion_after_phone_index"]))].add(
                r["realized_phone"]
            )
    vn_spk = {sid: r["speaker_id"] for sid, r in src.manifest.items()}

    records = []
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    for unit in selection:
        regime, seed = unit["regime"], unit["seed"]
        run, epoch = unit["picked"]["run"], unit["picked"]["epoch"]
        calibration = PREREGISTERED[regime]
        if calibration == "vn_loso":
            train = p4.gap_table(
                src, run, epoch, "eval600", sorted(src.manifest), vn_gold, vn_spk.get
            )
        else:
            train = p4.gap_table(src, run, epoch, "epadb_dev", dev_ids, dev_gold, spk.get)
        test = p4.gap_table(src, run, epoch, "epadb_test", test_ids, test_gold, spk.get)
        assert not {r["speaker"] for r in train} & {r["speaker"] for r in test}
        info = {"run": run, "epoch": epoch, "seed": seed, "regime": regime, "fold": unit["fold"]}
        score, art, _ = p4.fit(train, "combiner", seed, {**info, "calibration": calibration})
        s = score(test)
        forced, decided = p4.decide(art, s)
        tag = f"{regime}_f{unit['fold']}" if unit["fold"] else regime
        adir = args.out / "artifacts" / tag
        adir.mkdir(parents=True, exist_ok=True)
        art.save(adir / f"seed_{seed}.json")
        for name, values, flags, dec, method in (
            (f"{regime}__combiner__{calibration}", s, forced, decided, art.method),
            (
                f"{regime}__aligned_decode_only",
                [r["x"][-1] for r in test],
                [bool(r["x"][-1]) for r in test],
                [True] * len(test),
                "reference",
            ),
        ):
            for r, v, f, d in zip(test, values, flags, dec, strict=True):
                records.append(
                    {
                        "config": name,
                        # Each VN-Adapted fold is its own model: fold and seed index the runs.
                        "seed": seed if not unit["fold"] else 1000 * unit["fold"] + seed,
                        "speaker": r["speaker"],
                        "sample_id": r["sample_id"],
                        "gap": r["gap"],
                        "y": r["y"],
                        "realized": "|".join(r["realized"]),
                        "predicted": r["predicted"] or "",
                        "score": float(v),
                        "flag": int(f),
                        "decided": int(d),
                        "method": method,
                    }
                )
        print(f"{tag} seed {seed}: {len(test)} gaps, method {art.method}", flush=True)

    manifest = [{"sample_id": s, "speaker_id": spk[s]} for s in test_ids]
    result = p4.metrics(records, manifest)
    verdict = {
        cfg: {k: m[k]["point"] >= v for k, v in CRITERIA.items()}
        for cfg, m in result.items()
        if "__combiner__" in cfg
    }
    out = {
        "test_set": "epadb_test",
        "n_utterances": len(test_ids),
        "n_speakers": len({spk[s] for s in test_ids}),
        "n_gold_insertions": sum(len(v) for v in test_gold.values()),
        "preregistered": PREREGISTERED,
        "criteria": CRITERIA,
        "metrics": result,
        "meets_criteria": verdict,
    }
    (args.report / "insertion_confirmation.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )
    for cfg, m in result.items():
        print(cfg, {k: round(v["point"], 4) for k, v in m.items() if isinstance(v, dict)})
    print(json.dumps(verdict))


if __name__ == "__main__":
    main()

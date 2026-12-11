"""v3 Phase 4: dedicated inter-phone insertion scoring and calibration on eval_600_full.

    python scripts/multidataset/score_insertions_v3.py --selection .tmp/v3/m4ft/selection.json \\
        --out .tmp/v3/insertion --report docs/reports/.../phase4

For every Phase 3 unit (Zero-VN-Train seed, VN-Adapted fold x seed) the selected checkpoint's
exported log-posteriors (T = 1) give gap features (asa_m4.detection.insertion_scorer) for
EpaDB dev and for the unit's held-out VN speakers. Two scorers:
  combiner   L2 logistic regression on the gap features plus `aligned_insertion` (the greedy
             decode, aligned to the targets as M4 does, has an extra phone in the gap; that phone
             is then the predicted one), penalty by speaker-grouped CV
  combiner_gap  the same without the aligned-decode flag (ablation)
  log_odds   the single peak log-odds feature
each fitted, with a dedicated `auto` calibrator (threshold / Platt / isotonic, speaker-grouped CV,
uncertain band tuned for >= 80% coverage), on
  epadb_dev  EpaDB dev speakers (M3-unseen); insertion gold from the perceived-phone alignment
  vn_loso    the other three VN speakers' eval_600 gaps (Zero-VN-Train only: VN-Adapted
             checkpoints trained on them)
and applied to the held-out speaker. Gold: a gap is positive if gold_with_insertions.csv has an
insertion anchored after its phone; exact = the predicted inserted phone is a gold one there.
The M4 v1 candidates (insertions.csv of a Phase 3 config) are scored at gap level for reference:
gap score = best decoded confidence of a candidate in the gap, flagged = any candidate.
Metrics: mean over seeds of LOSO-pooled values, 95% CIs from an utterance bootstrap stratified by
speaker (B = 1000, the report_tables.py v3 protocol).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m4/src")]
import run_m4_benchmarks as bench  # noqa: E402
import score_finetuned_m4 as ft  # noqa: E402
from report_tables import _weighted_auc  # noqa: E402

from asa_m3.ctc import greedy_decode  # noqa: E402
from asa_m4.acoustic.posterior_processor import apply_temperature  # noqa: E402
from asa_m4.calibration.calibrator import CalibrationExamples, fit_calibration  # noqa: E402
from asa_m4.config import INSERTION_CALIBRATION_FEATURE, CalibrationSettings  # noqa: E402
from asa_m4.detection.insertion_scorer import (  # noqa: E402
    FEATURES,
    AlignedPhone,
    LogisticCombiner,
    gap_features,
    gaps_of,
    grouped_l2,
)
from asa_m4.schemas.calibration import apply_model  # noqa: E402

# combiner: gap features + the aligned-decode insertion flag; combiner_gap: gap features only
SCORERS = ("combiner", "combiner_gap", "log_odds")
COMBINER_FEATURES = (*FEATURES, "aligned_insertion")
SETTINGS = CalibrationSettings(
    method="auto",
    feature=INSERTION_CALIBRATION_FEATURE,
    objective="f1",
    cv_folds=3,
    min_total_instances=100,
    min_class_instances=20,
    min_phone_instances=30,
    min_phone_class_instances=5,
    min_isotonic_instances=500,
    tune_uncertain_band=True,
    min_selective_coverage=4 / 5,
    max_frr=5 / 100,
)
GAP = "<gap>"


def epadb_insertions(src: ft.Sources) -> dict[tuple[str, int], set[str]]:
    """Perceived-phone insertions of EpaDB dev, anchored like the VN gold (last target before)."""
    gold: dict[tuple[str, int], set[str]] = defaultdict(set)
    for sid in src.data.dev_ids:
        m2 = src.m2(sid)
        phones = json.loads(src.data.rows[sid]["actual_phones"])
        last = -1
        for op in bench.align_sequences(
            bench.targets_of(m2), bench.decoded_of(phones), bench.SEQ_CFG
        ):
            if op.target is not None:
                last = op.target.phone_index
            if op.op == "insertion" and op.decoded is not None:
                gold[(sid, last)].add(op.decoded.phone)
    return gold


def aligned(m2) -> list[AlignedPhone]:
    p2i = bench.M3_INVENTORY.phone_to_id
    return [
        AlignedPhone(
            iv.phone_index,
            p2i.get(iv.canonical_target_phone or ""),
            iv.start_time,
            iv.end_time,
            iv.word_index,
        )  # fmt: skip
        for iv in m2.phone_intervals
        if iv.phone_index is not None and iv.start_time is not None and iv.end_time is not None
    ]


def aligned_insertions(m2, probs: np.ndarray) -> dict[int, str]:
    """Gaps where the greedy CTC decode, aligned to the targets as M4 does, has an extra phone."""
    ids = greedy_decode(probs, bench.M3_INVENTORY.blank_id)[0]
    phones = [bench.M3_INVENTORY.id_to_phone[i] for i in ids]
    out: dict[int, str] = {}
    last = -1
    for op in bench.align_sequences(bench.targets_of(m2), bench.decoded_of(phones), bench.SEQ_CFG):
        if op.target is not None:
            last = op.target.phone_index
        if op.op == "insertion" and op.decoded is not None:
            out.setdefault(last, op.decoded.phone)
    return out


def gap_table(src, run, epoch, set_name, sids, gold, speaker_of) -> list[dict]:
    rows = []
    path = ft.RUNS / run / "export" / f"epoch_{epoch:02d}" / f"{set_name}.npz"
    i2p = bench.M3_INVENTORY.id_to_phone
    with np.load(path) as z:
        for sid in sids:
            probs = np.exp(apply_temperature(z[sid].astype(np.float64), 1.0))
            centres = ft.FRAME_STEP * np.arange(len(probs)) + ft.FRAME_WIN / 2
            duration = ft.FRAME_STEP * (len(probs) - 1) + ft.FRAME_WIN
            seq = aligned_insertions(src.m2(sid), probs)
            for gap in gaps_of(aligned(src.m2(sid)), duration):
                x, cls = gap_features(probs, centres, gap, bench.M3_INVENTORY.blank_id)
                x = np.append(x, float(gap.after_phone_index in seq))
                if gap.after_phone_index in seq:
                    cls = bench.M3_INVENTORY.phone_to_id[seq[gap.after_phone_index]]
                real = gold.get((sid, gap.after_phone_index), set())
                rows.append(
                    {
                        "sample_id": sid,
                        "speaker": speaker_of(sid),
                        "gap": gap.after_phone_index,
                        "x": x,
                        "y": int(bool(real)),
                        "realized": sorted(real),
                        "predicted": None if cls is None else i2p.get(cls),
                    }
                )
    return rows


def fit(train: list[dict], scorer: str, seed: int, info: dict):
    X = np.array([r["x"] for r in train])
    y = np.array([r["y"] for r in train], float)
    groups = [r["speaker"] for r in train]
    if scorer in ("combiner", "combiner_gap"):
        cols = len(COMBINER_FEATURES) if scorer == "combiner" else len(FEATURES)
        l2, cv = grouped_l2(X[:, :cols], y, groups, seed=seed)
        model = LogisticCombiner(l2).fit(X[:, :cols], y)

        def score(rows: list[dict]) -> np.ndarray:
            return model.logit(np.array([r["x"][:cols] for r in rows]))

        meta = {
            "l2": l2,
            "cv_auc": cv,
            "weights": model.weights.tolist(),
            "features": COMBINER_FEATURES[:cols],
        }
    else:
        k = FEATURES.index("log_odds")

        def score(rows: list[dict]) -> np.ndarray:
            return np.array([r["x"][k] for r in rows])

        meta = {}
    s = score(train)
    ex = CalibrationExamples(groups, [GAP] * len(train), -s, y.astype(int))
    art = fit_calibration(
        ex, replace(SETTINGS, seed=seed), inventory_info={"unit": "inter-phone gap"},
        dev_info={**info, "scorer": scorer, **meta},
    )  # fmt: skip
    return score, art, meta


def decide(art, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model, _ = art.model_for(GAP)
    forced = np.array([apply_model(model, -v, 0.0).verdict == "error" for v in s])
    verdict = [apply_model(model, -v, art.uncertain_band_width).verdict for v in s]
    decided = np.array([v != "uncertain" for v in verdict])
    return forced, decided


def run_units(src: ft.Sources, selection: list[dict], out: Path) -> list[dict]:
    vn_gold: dict[tuple[str, int], set[str]] = defaultdict(set)
    for r in src.gold:
        if r["label"] == "insertion":
            vn_gold[(r["sample_id"], int(r["insertion_after_phone_index"]))].add(
                r["realized_phone"]
            )
    ep_gold = epadb_insertions(src)
    vn_spk = {sid: r["speaker_id"] for sid, r in src.manifest.items()}
    ep_spk = {sid: src.data.speaker_key[sid] for sid in src.data.dev_ids}
    records = []
    for unit in selection:
        run, epoch, seed = unit["picked"]["run"], unit["picked"]["epoch"], unit["seed"]
        held = (
            [bench.FOLD_SPEAKER[unit["fold"]]]
            if unit["fold"]
            else list(bench.FOLD_SPEAKER.values())
        )
        vn_ids = sorted(s for s in src.manifest if unit["regime"] == "zero_vn" or vn_spk[s] in held)
        ep = gap_table(src, run, epoch, "epadb_dev", src.data.dev_ids, ep_gold, ep_spk.get)
        vn = gap_table(src, run, epoch, "eval600", vn_ids, vn_gold, vn_spk.get)
        info = {"run": run, "epoch": epoch, "seed": seed, "regime": unit["regime"]}
        for speaker in held:
            test = [r for r in vn if r["speaker"] == speaker]
            sources = {"epadb_dev": ep}
            if unit["regime"] == "zero_vn":
                sources["vn_loso"] = [r for r in vn if r["speaker"] != speaker]
            for cal, train in sources.items():
                assert speaker not in {r["speaker"] for r in train}
                for scorer in SCORERS:
                    score, art, meta = fit(train, scorer, seed, {**info, "calibration": cal})
                    s = score(test)
                    forced, decided = decide(art, s)
                    name = f"{unit['regime']}__{scorer}__{cal}"
                    adir = out / "artifacts" / name / speaker
                    adir.mkdir(parents=True, exist_ok=True)
                    art.save(adir / f"seed_{seed}.json")
                    for r, v, f, d in zip(test, s, forced, decided, strict=True):
                        records.append(
                            {
                                "config": name,
                                "seed": seed,
                                "speaker": speaker,
                                "sample_id": r["sample_id"],
                                "gap": r["gap"],
                                "y": r["y"],
                                "realized": "|".join(r["realized"]),
                                "predicted": r["predicted"] or "",
                                "score": float(v),
                                "flag": int(f),
                                "decided": int(d),
                                "method": art.method,
                            }  # fmt: skip
                        )
            print(f"{unit['regime']} seed {seed} {speaker} done", flush=True)
    return records


def v1_records(rescore: Path, config: str, gaps: list[dict]) -> list[dict]:
    """M4 v1 candidates of a Phase 3 config at gap level, on the same gaps."""
    best: dict[tuple, tuple[float, str]] = {}
    with (rescore / config / "insertions.csv").open(encoding="utf-8") as stream:
        for c in csv.DictReader(stream):
            if c["op"] != "OP1":
                continue
            after = int(c["after_phone_index"]) if c["after_phone_index"] else -1  # initial
            k = (int(c["seed"]), c["sample_id"], after)
            conf = (
                float(c["decoded_confidence"])
                if c["decoded_confidence"] not in ("", "None")
                else 0.0
            )
            if k not in best or conf > best[k][0]:
                best[k] = (conf, c["decoded_phone"])
    out = []
    for g in gaps:
        k = (g["seed"], g["sample_id"], g["gap"])
        conf, phone = best.get(k, (-1.0, ""))
        extra = {"score": conf, "predicted": phone, "flag": int(k in best), "decided": 1}
        out.append({**g, **extra, "config": f"m4v1__{config}", "method": "m4_v1_candidates"})
    return out


def metrics(records: list[dict], manifest: list[dict], n_boot: int = 1000, seed: int = 20261211):
    uid = {r["sample_id"]: i for i, r in enumerate(manifest)}
    by_spk: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(manifest):
        by_spk[r["speaker_id"]].append(i)
    rng = np.random.default_rng(seed)
    draws = np.zeros((n_boot, len(manifest)))
    for idx in by_spk.values():
        pick = rng.choice(idx, size=(n_boot, len(idx)), replace=True)
        for b in range(n_boot):
            np.add.at(draws[b], pick[b], 1)
    wts = np.vstack([np.ones(len(manifest)), draws])
    by_cfg: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_cfg[r["config"]][int(r["seed"])].append(r)
    result: dict[str, dict] = {}
    for cfg, seeds in sorted(by_cfg.items()):
        acc: dict[str, list[np.ndarray]] = defaultdict(list)
        for rows in seeds.values():
            u = np.array([uid[r["sample_id"]] for r in rows])
            y = np.array([r["y"] for r in rows], float)
            s = np.array([r["score"] for r in rows], float)
            f = np.array([r["flag"] for r in rows], float)
            d = np.array([r["decided"] for r in rows], float)
            ex = np.array(
                [r["flag"] and r["predicted"] in r["realized"].split("|") for r in rows], float
            )
            n_real = np.array([len(r["realized"].split("|")) if r["realized"] else 0 for r in rows])
            k = np.zeros((len(manifest), 8))
            np.add.at(
                k,
                u,
                np.column_stack(
                    [
                        y * f,
                        (1 - y) * f,
                        y * (1 - f),
                        d * y * f,
                        d * (1 - y) * f,
                        d * y * (1 - f),
                        d,
                        ex,
                    ]
                ),  # fmt: skip
            )
            k2 = np.zeros(len(manifest))
            np.add.at(k2, u, n_real)
            t, t2, n = wts @ k, wts @ k2, wts @ np.bincount(u, minlength=len(manifest))
            with np.errstate(divide="ignore", invalid="ignore"):
                acc["precision"].append(t[:, 0] / (t[:, 0] + t[:, 1]))
                acc["recall"].append(t[:, 0] / (t[:, 0] + t[:, 2]))
                acc["forced_f1"].append(2 * t[:, 0] / (2 * t[:, 0] + t[:, 1] + t[:, 2]))
                acc["selective_f1"].append(2 * t[:, 3] / (2 * t[:, 3] + t[:, 4] + t[:, 5]))
                acc["coverage"].append(t[:, 6] / n)
                tp_e = t[:, 7]
                acc["exact_f1"].append(2 * tp_e / (t[:, 0] + t[:, 1] + t2))
            aucs = np.array([_weighted_auc(y, s, w[u]) for w in wts])
            acc["roc_auc"].append(aucs[:, 0])
            acc["pr_auc"].append(aucs[:, 1])
        result[cfg] = {
            m: {
                "point": float(np.nanmean([v[0] for v in vals])),
                "ci95": [
                    float(np.nanpercentile(np.nanmean(np.vstack(vals), 0)[1:], q))
                    for q in (2.5, 97.5)
                ],  # fmt: skip
            }
            for m, vals in acc.items()
        }
        result[cfg]["n_gaps_per_seed"] = len(next(iter(seeds.values())))
        result[cfg]["n_positive_per_seed"] = int(sum(r["y"] for r in next(iter(seeds.values()))))
    return result


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--selection", type=Path, default=REPO / ".tmp/v3/m4ft/selection.json")
    p.add_argument("--rescore", type=Path, default=REPO / ".tmp/v3/rescore")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument(
        "--v1-configs",
        default="baseline_7c19bf8__vn_loso,zero_vn__vn_loso,vn_adapted__epadb_only",
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.report.mkdir(parents=True, exist_ok=True)
    src = ft.Sources()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    records = run_units(src, selection, args.out)
    gaps = [r for r in records if r["config"] == "zero_vn__combiner__epadb_dev"]
    for config in args.v1_configs.split(","):
        records += v1_records(args.rescore, config, gaps)
    with (args.out / "gaps.csv").open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    manifest = sorted(src.manifest.values(), key=lambda r: r["sample_id"])
    result = metrics(records, manifest)
    methods: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in records:
        methods[r["config"]][r["method"]] += 1
    out = {"metrics": result, "calibration_methods_rows": methods}
    (args.report / "insertion_metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for cfg, m in result.items():
        print(cfg, {k: round(v["point"], 4) for k, v in m.items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()

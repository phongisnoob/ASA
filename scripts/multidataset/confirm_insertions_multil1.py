"""Gap-level insertion scoring across L1s: L2-ARCTIC non-VN speakers and EpaDB test (WS5).

    python scripts/multidataset/confirm_insertions_multil1.py gaps OUT
    python scripts/multidataset/confirm_insertions_multil1.py evaluate OUT REPORT_DIR
    python scripts/multidataset/confirm_insertions_multil1.py --synthetic-smoke-test OUT

EpaDB test has only ~38 positive gaps per seed, so a confirmation there has a wide CI. The 20
non-Vietnamese L2-ARCTIC speakers (5 L1 x 4) add several hundred positive gaps. Their posteriors
must come from a model that never saw them: the 7c19bf8 LOSO checkpoints that held TLV out
(fold 4, seeds 42/52/62; trained on HQTV, PNV, THV only). Zero-VN, VN-Adapted, joint and
l2arctic_all all trained on these 20 speakers and are refused (tier2_produce.training_speakers).

gaps      Every inter-phone gap of: the 20 non-VN L2-ARCTIC speakers (verified annotation,
          .tmp/external_l2arctic), EpaDB dev and EpaDB test (fold-4 heads), and the 4 VN speakers,
          each from the LOSO fold that held it out (the pooled VN-LOSO source of Phase 4):
          gap features + aligned-decode flag (asa_m4.detection.insertion_scorer), gold = perceived
          insertion anchored after the last target phone.
evaluate  The pre-registered Phase 4 scorer (`combiner` + `auto` calibrator,
          score_insertions_v3.fit) under four calibration strategies, each test L1 held out:
            vn_loso              fitted on the 4 VN speakers' held-out gaps only:
                                 zero-shot L1 transfer (the setting that gave F1 0.116 on EpaDB)
            non_vn_other         fitted on the other non-VN L1s' speakers (leave-one-L1-out);
                                 for EpaDB test: all 20 non-VN L2-ARCTIC speakers
            l1_refit             fitted on the other speakers of the same L1 (leave-one-speaker-
                                 out inside the L1); for EpaDB test: EpaDB dev (Spanish)
            prevalence_adjusted  the vn_loso combiner with its logit shifted by the prior-odds
                                 ratio logit(pi_target) - logit(pi_VN), pi_target taken from the
                                 non-test L1s (or EpaDB dev); no test label is used
          plus the unfitted aligned-decode reference. Per L1 and pooled: positive / total gaps,
          gap ROC-AUC, PR-AUC, forced F1, exact F1, selective F1 and coverage (calibrator's
          uncertain band), mean over seeds, 95% CI by speaker-clustered bootstrap (B = 1000).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m3/src"),
                str(REPO / "modules/m4/src")]  # fmt: skip
import tier2_metrics as tm  # noqa: E402
import tier2_report as tr  # noqa: E402

EXT = REPO / ".tmp/external_l2arctic"
JOINT = REPO / "data/manifests/multi_dataset/training/joint_full_split.csv"
EPADB_FEATS = REPO / ".tmp/multidataset/features/epadb_gmu"
EPADB_M2 = REPO / ".tmp/multidataset/m2/json_merged"
MANIFEST = REPO / "data/manifests/multi_dataset/unified_manifest.csv"
STRATEGIES = ("vn_loso", "non_vn_other", "l1_refit", "prevalence_adjusted")


def utterances() -> list:
    import tier2_produce as tp

    from asa_m4.adapters.m2_adapter import load_m2

    out = []
    with JOINT.open(encoding="utf-8") as s:
        rows = [r for r in csv.DictReader(s) if r["dataset"] == "l2arctic"]
    m2_dirs = (EXT / "m2_alignment/json", REPO / ".tmp/v3/vn600/m2_json600")
    for r in rows:
        path = next((d / f"{r['sample_id']}.json" for d in m2_dirs
                     if (d / f"{r['sample_id']}.json").is_file()), None)  # fmt: skip
        if path is None:
            continue
        m2 = load_m2(path)
        if m2.audio_sha256 != r["audio_sha256"]:
            continue
        out.append(tp.Utterance(r["sample_id"], r["speaker_id"], r["l1"], m2,
                                json.loads(r["phone_labels"]), r["audio_path"],
                                r["audio_sha256"],
                                REPO / r["feature_cache_dir"] / f"{r['sample_id']}.npz",
                                ))  # fmt: skip
    for r in tr.read_csv(MANIFEST):
        if r["dataset"] != "epadb" or r["split_role"] not in ("m4_calibration_dev", "test_epadb"):
            continue
        sid = r["utterance_id"]
        if not (EPADB_M2 / f"{sid}.json").is_file():
            continue
        tag = "EpaDB-dev" if r["split_role"] == "m4_calibration_dev" else "EpaDB-test"
        out.append(tp.Utterance(sid, f"epadb:{r['speaker_id']}", tag,
                                load_m2(EPADB_M2 / f"{sid}.json"), json.loads(r["actual_phones"]),
                                r["audio_path"], r["audio_sha256"],
                                EPADB_FEATS / f"{sid}.npz"))  # fmt: skip
    return out


VN_FOLDS = {1: "HQTV", 2: "PNV", 3: "THV", 4: "TLV"}


def make_gaps(out: Path) -> None:
    """Non-VN and EpaDB gaps from the fold-4 heads; each VN speaker's gaps from the fold that
    held it out (the pooled-LOSO source of Phase 4's VN calibration)."""
    import eval_l2arctic_6spk as six
    import tier2_produce as tp

    utts = utterances()
    rows = []
    for fold, spk in VN_FOLDS.items():
        heads = six.load_heads(
            [f"{sd}={six.LOSO_RUNS / f'fold_{fold}' / f'seed_{sd}' / 'best.pt'}"
             for sd in (42, 52, 62)],
            [f"{sd}={six.LOSO_ARTIFACTS / spk / f'seed_{sd}'}" for sd in (42, 52, 62)],
            None, test_speakers={spk})  # fmt: skip
        targets = [u for u in utts if (u.speaker == spk if fold < 4 else u.l1 != "Vietnamese"
                                       or u.speaker == spk)]  # fmt: skip
        for h in heads:
            assert not {u.speaker for u in targets} & set(h["training_speakers"]), "leak"
            for u in targets:
                assert u.features is not None
                probs, starts, ends = tp.linear_head_probs(h["state"], u.features)
                rows += tp.gap_rows(u, probs, starts, ends, h["seed"])
        print(f"fold {fold}: {len(targets)} utterances x {len(heads)} seeds", flush=True)
    tr.write_csv(out / "gaps_all.csv", rows)


# ---- evaluation --------------------------------------------------------------------------------


def _rows(raw: list[dict]) -> list[dict]:
    return [{**r, "x": np.array(json.loads(r["x"])), "y": int(r["y"]), "speaker": r["speaker_id"]}
            for r in raw]  # fmt: skip


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def fit_score(train: list[dict], test: list[dict], seed: int, info: dict,
              shift: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:  # fmt: skip
    import score_insertions_v3 as p4

    score, art, _ = p4.fit(train, "combiner", seed, info)
    s = score(test) + shift
    forced, decided = p4.decide(art, s)
    return s, forced, decided, art.method


def evaluate(out: Path, report: Path, n_boot: int) -> dict:
    rows = _rows(tr.read_csv(out / "gaps_all.csv"))
    l1_of = {r["speaker"]: r["l1"] for r in rows}
    test_l1s = sorted({v for v in l1_of.values() if v not in ("Vietnamese", "EpaDB-dev")})
    records: list[dict] = []
    failures = []
    for seed in sorted({int(r["seed"]) for r in rows}):
        by_seed = [r for r in rows if int(r["seed"]) == seed]
        by_l1: dict[str, list[dict]] = defaultdict(list)
        for r in by_seed:
            by_l1[r["l1"]].append(r)
        vn = by_l1["Vietnamese"]
        non_vn = [r for l1 in test_l1s if l1 != "EpaDB-test" for r in by_l1[l1]]
        for l1 in test_l1s:
            test = by_l1[l1]
            other = by_l1["EpaDB-dev"] if l1 == "EpaDB-test" else [
                r for r in non_vn if r["l1"] != l1]  # fmt: skip
            prior_src = float(np.mean([r["y"] for r in vn]))
            tgt = non_vn if l1 == "EpaDB-test" else other
            prior_tgt = float(np.mean([r["y"] for r in tgt]))
            plans: list[tuple[str, list[dict], list[dict], float]] = [
                ("vn_loso", vn, test, 0.0),
                ("non_vn_other", non_vn if l1 == "EpaDB-test" else other, test, 0.0),
                ("prevalence_adjusted", vn, test, _logit(prior_tgt) - _logit(prior_src)),
            ]
            if l1 == "EpaDB-test":
                plans.append(("l1_refit", by_l1["EpaDB-dev"], test, 0.0))
            else:  # leave one speaker out inside the L1
                for spk in sorted({r["speaker"] for r in test}):
                    plans.append(("l1_refit", [r for r in test if r["speaker"] != spk],
                                  [r for r in test if r["speaker"] == spk], 0.0))  # fmt: skip
            for name, train, tst, shift in plans:
                assert not {r["speaker"] for r in train} & {r["speaker"] for r in tst}
                info = {"strategy": name, "test_l1": l1, "seed": seed}
                try:
                    s, forced, decided, method = fit_score(train, tst, seed, info, shift)
                except Exception as exc:  # e.g. too few positives to calibrate: a finding
                    failures.append({**info, "error": f"{type(exc).__name__}: {exc}"})
                    continue
                for r, v, f, d in zip(tst, s, forced, decided, strict=True):
                    records.append({"config": name, "l1": l1, "seed": seed,
                                    "speaker_id": r["speaker"], "sample_id": r["sample_id"],
                                    "y": r["y"], "realized": r["realized"],
                                    "predicted": r["predicted"], "score": float(v),
                                    "flag": int(f), "decided": int(d),
                                    "method": method})  # fmt: skip
            for r in test:
                records.append({"config": "aligned_decode_only", "l1": l1, "seed": seed,
                                "speaker_id": r["speaker"], "sample_id": r["sample_id"],
                                "y": r["y"], "realized": r["realized"],
                                "predicted": r["predicted"], "score": float(r["x"][-1]),
                                "flag": int(r["x"][-1]), "decided": 1,
                                "method": "reference"})  # fmt: skip
    tr.write_csv(report / "records.csv", records)
    result = summarise(records, n_boot)
    result["calibration_failures"] = failures
    result["priors"] = {l1: float(np.mean([r["y"] for r in rows if r["l1"] == l1]))
                        for l1 in sorted(set(l1_of.values()))}  # fmt: skip
    tr.dump(report / "insertion_multil1.json", result)
    (report / "insertion_multil1.md").write_text(markdown(result), encoding="utf-8")
    return result


def summarise(records: list[dict], n_boot: int = 1000) -> dict:
    out: dict = {"metrics": {}}
    groups: dict[str, set[str]] = {
        "pooled_l2arctic": {r["l1"] for r in records} - {"EpaDB-test"}}
    for l1 in sorted({r["l1"] for r in records}):
        groups[l1] = {l1}
    for gname, keep in groups.items():
        for cfg in sorted({r["config"] for r in records}):
            rows = [r for r in records if r["config"] == cfg and r["l1"] in keep]
            if not rows:
                continue
            sids = sorted({r["sample_id"] for r in rows})
            unit = {s: i for i, s in enumerate(sids)}
            spk = {r["sample_id"]: r["speaker_id"] for r in rows}
            w = tm.bootstrap_weights([spk[s] for s in sids], n_boot, 20261215, "cluster")
            per_seed = []
            for sd in sorted({r["seed"] for r in rows}):
                rs = [r for r in rows if r["seed"] == sd]
                if 0 < sum(int(r["y"]) for r in rs) < len(rs):
                    per_seed.append(tm.gap_metrics(rs, w, unit))
            if not per_seed:
                continue
            first = [r for r in rows if r["seed"] == rows[0]["seed"]]
            cell = tm.seed_pooled(per_seed)
            cell.update(n_gaps=len(first), n_positive=int(sum(int(r["y"]) for r in first)),
                        n_speakers=len({r["speaker_id"] for r in first}))
            out["metrics"].setdefault(gname, {})[cfg] = cell
    return out


BACKBONE_NOTE = ("Backbone: posteriors of 7c19bf8 fold 4 (frozen XLS-R 300M, layer-18 linear head, "
                 "trained on HQTV, PNV, THV only), the only checkpoint that never saw the 20 "
                 "non-VN L2-ARCTIC speakers; fine-tuned backbones (Zero-VN, VN-Adapted) are "
                 "refused here, so these numbers are not comparable with tables that use them.")


def markdown(res: dict) -> str:
    lines = [BACKBONE_NOTE, ""]
    for g, cfgs in res["metrics"].items():
        lines += [f"### {g}", "", "| Strategy | Speakers | Gaps (+) | ROC-AUC | PR-AUC | "
                  "Forced F1 | Exact F1 | Sel. F1 | Coverage |", "|" + "---|" * 9]  # fmt: skip
        for cfg, c in cfgs.items():
            lines.append(f"| {cfg} | {c['n_speakers']} | {c['n_gaps']} ({c['n_positive']}) | "
                         + " | ".join(tr.fmt(c, k) for k in tr.GAP_KEYS) + " |")  # fmt: skip
        lines.append("")
    lines += ["Cells: mean over seeds [95% CI, speaker-clustered bootstrap] ±SD over seeds.",
              f"Calibration failures: {len(res.get('calibration_failures', []))}."]
    return "\n".join(lines) + "\n"


def smoke(out: Path) -> None:
    rng = np.random.default_rng(1)
    recs = []
    for l1 in ("Arabic", "Hindi"):
        for spk in range(4):
            for u in range(10):
                for _ in range(20):
                    y = int(rng.random() < 0.1)
                    s = rng.normal(2.0 * y, 1.0)
                    for cfg in ("non_vn_other", "aligned_decode_only"):
                        recs.append({"config": cfg, "l1": l1, "seed": 42,
                                     "speaker_id": f"{l1}{spk}", "sample_id": f"{l1}{spk}_{u}",
                                     "y": y, "realized": "AH" if y else "", "predicted": "AH",
                                     "score": s, "flag": int(s > 1), "decided": 1})  # fmt: skip
    res = summarise(recs, 200)
    c = res["metrics"]["pooled_l2arctic"]["non_vn_other"]
    assert c["n_speakers"] == 8 and 0.8 < c["roc_auc"]["point"] < 0.98, c["roc_auc"]
    lo, hi = c["roc_auc"]["ci95"]
    assert lo < c["roc_auc"]["point"] < hi
    (out).mkdir(parents=True, exist_ok=True)
    (out / "insertion_multil1.md").write_text(markdown(res), encoding="utf-8")
    print("synthetic smoke test passed: AUC", round(c["roc_auc"]["point"], 3), [lo, hi])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synthetic-smoke-test", type=Path, metavar="OUT")
    sub = p.add_subparsers(dest="cmd")
    g = sub.add_parser("gaps")
    g.add_argument("out", type=Path)
    e = sub.add_parser("evaluate")
    e.add_argument("out", type=Path)
    e.add_argument("report", type=Path)
    e.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args()
    if a.synthetic_smoke_test:
        smoke(a.synthetic_smoke_test)
    elif a.cmd == "gaps":
        make_gaps(a.out)
    elif a.cmd == "evaluate":
        print(markdown(evaluate(a.out, a.report, a.n_boot)))
    else:
        p.error("choose a subcommand or --synthetic-smoke-test")


if __name__ == "__main__":
    main()

"""WS4: đủ 12/12 ô cho DirectMDHead (OOF + calibration M4) bằng luật lùi tất định cho OP2.

Luật cho mỗi ô fold x seed (chỉ dùng logit OOF của người nói TRAIN, không dùng người nói test):
  a. "m4": artifact OP2 của M4 fit được -> giữ nguyên (dòng đã lưu, có dải uncertain).
  b. "oof_clopper_pearson": ngưỡng logit thấp nhất mà cận trên Clopper-Pearson một phía 95% của
     FRR OOF gộp <= 5%.
  c. "oof_plain": không có ngưỡng nào thỏa (b) -> ngưỡng OOF thuần (phân vị 95% của âm đúng).
Ô lùi (b, c): không có dải uncertain (coverage 1.0), không có p_error, fallback_used = true.
Clopper-Pearson giả định các âm độc lập; nó không bảo đảm FRR <= 5% trên người nói mới.

Chạy bằng Python của môi trường ASA; ASA_ROOT = repo ASA có dữ liệu và cache (.tmp/tier2):
  python ws4_directmd_fallback.py cells  ASA_ROOT WORK [HQTV:seed42 ...]   # tái tạo OOF, chẩn đoán, ngưỡng; KHÔNG chấm test
  python ws4_directmd_fallback.py report ASA_ROOT WORK    # ghép dòng, bootstrap B = 1000, ghi ws4_ablation/
"""  # noqa: E501

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

RESULTS = Path(__file__).resolve().parents[3] / "docs/reports/paper1_tier2/ws4_ablation"
FAILURES = RESULTS / "directmd_oof_calibration_failures.json"
MAX_FRR, CONFIDENCE = 0.05, 0.95
SYSTEM = "DirectMD_OOF_M4cal_fallback"


def cp_upper(k: int, n: int, confidence: float = CONFIDENCE) -> float:
    """One-sided Clopper-Pearson upper bound of a proportion k/n."""
    return 1.0 if k >= n else float(beta.ppf(confidence, k + 1, n - k))


def cp_threshold(logits: np.ndarray, y: np.ndarray, max_frr: float = MAX_FRR) -> float | None:
    """Lowest threshold t (error if logit >= t) with cp_upper(FRR on correct phones) <= max_frr."""
    ok = np.sort(np.asarray(logits, np.float32)[~np.asarray(y).astype(bool)])[::-1]
    allowed = -1
    while allowed + 1 < len(ok) and cp_upper(allowed + 1, len(ok)) <= max_frr:
        allowed += 1
    # just above the first correct phone that must stay accepted
    return None if allowed < 0 else float(np.nextafter(ok[allowed], np.float32(np.inf)))


def op2_rule(m4_converged: bool, logits: np.ndarray, y: np.ndarray) -> dict:
    if m4_converged:
        return {"branch": "m4", "fallback_used": False}
    ok = ~np.asarray(y).astype(bool)
    lg = np.asarray(logits, np.float32)
    t, branch = cp_threshold(lg, y), "oof_clopper_pearson"
    if t is None:
        t, branch = float(np.quantile(lg[ok], 1 - MAX_FRR)), "oof_plain"
    k, n = int((lg[ok] >= np.float32(t)).sum()), int(ok.sum())
    return {
        "branch": branch,
        "fallback_used": True,
        "threshold_logit": t,
        "oof_false_rejections": k,
        "oof_correct_phones": n,
        "oof_frr": k / n,
        "oof_frr_cp_upper95": cp_upper(k, n),
        "oof_recall": float((lg[~ok] >= np.float32(t)).mean()),
    }


def setup(asa: Path):
    sys.path[:0] = [
        str(asa / "scripts/multidataset"),
        str(asa / "modules/m3/src"),
        str(asa / "modules/m4/src"),
    ]
    import ablate_single_encoder as ab

    return ab


def failed_cells() -> list[tuple[str, int]]:
    out = []
    for key in json.loads(FAILURES.read_text(encoding="utf-8")):
        tag, spk, seed, op = key.split(":")
        assert (tag, op) == ("vn", "OP2"), key
        out.append((spk, int(seed.removeprefix("seed"))))
    return out


def cv_diagnosis(lg: np.ndarray, train: list[dict], seed: int) -> dict:
    """M4's grouped CV for OP2, broken down by held-out training speaker."""
    from dataclasses import replace

    from asa_m4.calibration import calibrator as c
    from asa_m4.evaluation.loso_runner import _calibration_settings

    s = replace(_calibration_settings({}, smoke=False), objective="recall_at_frr", seed=seed)
    ex = c.CalibrationExamples(
        [u["speaker"] for u in train for _ in u["rows"]],
        [p for u in train for p in u["phone_name"]],
        -lg.astype(np.float64),
        np.concatenate([u["y"] for u in train]).astype(int),
    )
    spk, ok = np.array(ex.speaker_ids), ex.is_error == 0
    report = c._cv_compare(ex, list(c.SIMPLICITY_ORDER), s)
    out = {}
    for method in c.SIMPLICITY_ORDER:
        per = {}
        for held in c._grouped_folds(ex.speaker_ids, min(s.cv_folds, len(set(spk))), seed):
            m = np.isin(spk, list(held))
            pred = c._predict(c._fit_method(method, ex.subset(~m), s), ex.subset(m))[0]
            per["+".join(sorted(held))] = {
                "fr": int(pred[ok[m]].sum()),
                "n_correct": int(ok[m].sum()),
                "frr": float(pred[ok[m]].mean()),
            }
        out[method] = {
            "cv_frr": report[method]["frr"],
            "cv_recall": report[method]["recall"],
            "held_out": per,
        }
        pooled = sum(p["fr"] for p in per.values()) / sum(p["n_correct"] for p in per.values())
        assert abs(pooled - report[method]["frr"]) < 1e-12
    return out


def cells(asa: Path, work: Path, only: list[str]) -> None:
    import torch

    ab = setup(asa)
    vn = ab.md_examples(ab.load_vn())
    cache = asa / ".tmp/tier2/ws4_oof/direct_md_oof__vn_loso/phones.csv"
    cached = {}
    for r in ab.tr.read_csv(cache):
        if (r["speaker_id"], int(r["seed"])) in failed_cells():
            cached[r["speaker_id"], int(r["seed"]), r["op"], r["sample_id"], r["phone_index"]] = (
                float(r["log_margin"]),
                r["decision"],
            )
    for spk, seed in failed_cells():
        key = f"{spk}:seed{seed}"
        if only and key not in only:
            continue
        train = [u for u in vn if u["speaker"] != spk]
        test = [u for u in vn if u["speaker"] == spk]
        used = sorted({u["speaker"] for u in train})
        assert spk not in used and len(used) == 3
        # The head must be the published one bit for bit before its OOF siblings are trusted.
        # Training depends on the torch thread count (published runs: default threads).
        head = ab.train_md(train, seed)
        diff = max(
            abs(-float(v) - cached[spk, seed, "OP2", u["sample_id"], str(pi)][0])
            for u, lgs in zip(test, ab.md_logits(head, test), strict=True)
            for (pi, _), v in zip(u["rows"], lgs, strict=True)
        )
        print(
            key,
            "torch",
            torch.__version__,
            "threads",
            torch.get_num_threads(),
            "max |logit - cached|",
            diff,
            flush=True,
        )
        if diff:
            raise SystemExit("the cached head is not reproduced: wrong environment or thread count")
        lg = np.concatenate(ab.oof_logits(train, ab.speaker_folds(train, len(ab.VN)), seed, 8))
        y = np.concatenate([u["y"] for u in train])
        thr = ab.logit_thresholds([lg], train)
        fails: dict[str, str] = {}
        arts = ab.m4_calibration([lg], train, seed, fails)
        rows = ab.md_rows(head, thr, test, seed)
        ref = [cached[spk, seed, r["op"], r["sample_id"], str(r["phone_index"])] for r in rows]
        assert len(ref) == sum(k[:2] == (spk, seed) for k in cached)
        cell = {
            "training_speakers": used,
            "reproduction_vs_cached_direct_md_oof": {
                "n_rows": len(rows),
                "max_abs_logit_diff": max(
                    abs(r["log_margin"] - a) for r, (a, _) in zip(rows, ref, strict=True)
                ),
                "decision_mismatches": sum(
                    r["decision"] != b for r, (_, b) in zip(rows, ref, strict=True)
                ),
            },
            "environment": {"torch": torch.__version__, "threads": torch.get_num_threads()},
            "m4_failures_reproduced": fails,
            "m4_op2_cv": cv_diagnosis(lg, train, seed),
            "plain_oof_threshold": thr["OP2"],
            "oof_error_phones": int(y.sum()),
            **op2_rule("OP2" in arts, lg, y),
        }
        print(key, json.dumps(cell, indent=1), flush=True)
        ab.tr.dump(work / f"cell_{spk}_{seed}.json", cell)


def evaluate_cell(tm, rows: list[dict]) -> dict:
    """One fold x seed x OP cell (one speaker), same bootstrap settings as tier2_report."""
    ids = sorted({r["sample_id"] for r in rows})
    w = tm.bootstrap_weights([r.split("_")[0] for r in ids], 1000, 20261215, "stratified")
    m = tm.phone_metrics(rows, w, {s: i for i, s in enumerate(ids)})
    keep = (
        "roc_auc",
        "pr_auc",
        "forced_f1",
        "forced_recall",
        "forced_frr",
        "selective_f1",
        "coverage",
        "ece",
    )
    return {
        "n_utterances": len(ids),
        "n_phones": len(rows),
        **{k: tm.summarise_draws(m[k]) for k in keep if k in m},
    }


def report(asa: Path, work: Path) -> None:
    ab = setup(asa)
    tier2 = asa / ".tmp/tier2"
    fallback = {
        f"{spk}:seed{sd}": json.loads((work / f"cell_{spk}_{sd}.json").read_text(encoding="utf-8"))
        for spk, sd in failed_cells()
    }
    vn_speaker = lambda s: s.split("_")[0]  # noqa: E731
    ep_speaker = lambda s: s.split("_")[1]  # noqa: E731

    rows = ab.tr.read_csv(tier2 / "ws4_oof/direct_md_oof_m4cal__vn_loso/phones.csv")
    have = {(r["speaker_id"], int(r["seed"])) for r in rows if r["op"] == "OP2"}
    grid = [(s, sd) for s in ab.VN for sd in ab.SEEDS]
    assert set(grid) - have == set(failed_cells())
    for r in ab.tr.read_csv(tier2 / "ws4_oof/direct_md_oof__vn_loso/phones.csv"):
        cell = fallback.get(f"{r['speaker_id']}:seed{r['seed']}")
        if r["op"] == "OP2" and cell:
            hit = np.float32(-float(r["log_margin"])) >= np.float32(cell["threshold_logit"])
            rows.append({**r, "decision": "substitution" if hit else "correct", "p_error": ""})
    folder = work / "direct_md_oof_m4cal_fallback__vn_loso"
    ab.tr.write_csv(folder / "phones.csv", rows)
    res = ab.tr.evaluate_folder(folder, vn_speaker, {}, 1000, mode="stratified")
    old = json.loads((RESULTS / "directmd_oof_eval600.json").read_text(encoding="utf-8"))
    assert res["all"]["OP1"] == old["DirectMD_OOF_M4cal"]["all"]["OP1"], "OP1 must not change"

    per_cell, with_p = {}, []
    for spk, sd in grid:
        key = f"{spk}:seed{sd}"
        sub = [
            r for r in rows if r["op"] == "OP2" and r["speaker_id"] == spk and int(r["seed"]) == sd
        ]
        per_cell[key] = {
            **fallback.get(key, {"branch": "m4", "fallback_used": False}),
            "OP2": evaluate_cell(ab.tm, sub),
        }
        if any(r["p_error"] for r in sub):
            with_p.append(key)
    n = sum(c["fallback_used"] for c in per_cell.values())
    # Same seeds, 1 torch thread: head not bit-identical to the published one, so diagnosis only.
    sensitivity = {}
    for spk, sd in failed_cells():
        f = work / "rejected_1thread" / f"cell_{spk}_{sd}.json"
        if f.is_file():
            c = json.loads(f.read_text(encoding="utf-8"))
            sensitivity[f"{spk}:seed{sd}"] = {
                "head_vs_cached": c["reproduction_vs_cached_direct_md_oof"],
                "m4_op2_converged": not c["m4_failures_reproduced"],
                "cv_frr": {m: v["cv_frr"] for m, v in c["m4_op2_cv"].items()},
            }
    ab.tr.dump(
        RESULTS / "directmd_oof_fallback_eval600.json",
        {
            SYSTEM: res,
            "fallback_rate": f"{n}/{len(grid)}",
            "ece_cells_OP2": with_p,
            "rule": __doc__,
            "bootstrap": {"B": 1000, "mode": "stratified", "seed": 20261215},
            "cells": per_cell,
            "sensitivity_1_thread_not_used": sensitivity,
        },
    )

    # EpaDB: every calibration converged, so the stored rows are the result
    ep_fail = json.loads(
        (tier2 / "ws4_oof_epadb/direct_md_oof_calibration_failures.json").read_text()
    )
    ep = tier2 / "ws4_oof_epadb/direct_md_oof_m4cal__epadb_test"
    ep_rows = ab.tr.read_csv(ep / "phones.csv")
    assert not ep_fail and {(int(r["seed"]), r["op"]) for r in ep_rows} == {
        (s, o) for s in ab.SEEDS for o in ("OP1", "OP2")
    }
    ep_res = ab.tr.evaluate_folder(ep, ep_speaker, {}, 1000, mode="stratified")
    ep_old = json.loads((RESULTS / "directmd_oof_epadb_test.json").read_text(encoding="utf-8"))
    assert ep_res["all"] == ep_old["DirectMD_OOF_M4cal"]["all"], (
        "EpaDB must equal the stored report"
    )
    ab.tr.dump(
        RESULTS / "directmd_oof_fallback_epadb_test.json",
        {
            SYSTEM: ep_res,
            "fallback_rate": f"0/{len(ab.SEEDS)}",
            "ece_cells_OP2": [
                f"seed{s}"
                for s in ab.SEEDS
                if any(r["p_error"] for r in ep_rows if r["op"] == "OP2" and int(r["seed"]) == s)
            ],
            "bootstrap": {"B": 1000, "mode": "stratified", "seed": 20261215},
        },
    )
    md = (
        f"# {SYSTEM}\n\n## eval_600, {n}/{len(grid)} ô OP2 lùi\n\n"
        + ab.tr.markdown({SYSTEM: res})
        + "\n## Từng ô OP2\n\n| Ô | Nhánh | ROC-AUC | Forced F1 | Forced FRR | Coverage |\n|---|---|---|---|---|---|\n"  # noqa: E501
        + "".join(
            f"| {k} | {c['branch']} | "
            + " | ".join(
                "{point:.3f} [{ci95[0]:.3f}; {ci95[1]:.3f}]".format(**c["OP2"][m])
                for m in ("roc_auc", "forced_f1", "forced_frr", "coverage")
            )
            + " |\n"
            for k, c in per_cell.items()
        )
        + "\n## EpaDB test, 0/3 seed lùi\n\n"
        + ab.tr.markdown({SYSTEM: ep_res})
    )
    (RESULTS / "directmd_oof_fallback.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    asa_root, work_dir = (Path(x).resolve() for x in sys.argv[2:4])
    if sys.argv[1] == "cells":
        cells(asa_root, work_dir, sys.argv[4:])
    else:
        report(asa_root, work_dir)

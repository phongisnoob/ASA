"""WS4: does any M4 phone feature beyond log_margin detect errors better, out of sample on dev?

For each of the 12 7c19bf8 LOSO checkpoints, the M3-unseen calibration dev set (profile
epadb_only: the 10 EpaDB dev speakers) is scored by the uncalibrated M4 pipeline. Each candidate
feature set feeds a logistic regression evaluated by 5-fold speaker-grouped cross-validation on
dev only; Benchmark A is not read. Per candidate and checkpoint:

* PR-AUC and ROC-AUC of the out-of-fold error probability;
* OP2: on the training folds, the threshold with the highest recall at FRR <= 0.05, applied to
  the held-out fold; pooled FRR, recall and AURC (decisions ranked by distance to the threshold,
  risk = wrong decision, as in the M4 evaluator).

Gate (from the v2 plan): a candidate replaces log_margin only if mean PR-AUC rises, mean AURC
falls and mean OP2 FRR stays <= 0.05.

Usage: same data arguments as run_m4_benchmarks.py, plus --out DIR.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "modules/m4/src")]
import run_m4_benchmarks as bench  # noqa: E402

from asa_m4.evaluation.metrics import average_precision, roc_auc  # noqa: E402

FOLDS = 5
MAX_FRR = 0.05


def _log_frames(r: dict) -> float:
    return math.log1p(r["frames_used"])


CANDIDATES: dict[str, tuple] = {
    "log_margin": (lambda r: r["log_margin"],),
    "peak_log_margin": (lambda r: r["peak_log_margin"],),
    "log_margin+entropy": (lambda r: r["log_margin"], lambda r: r["posterior_entropy"]),
    # Duration-normalised margin: lets the weight of the mean margin depend on the phone's length.
    "log_margin+duration_interaction": (
        lambda r: r["log_margin"],
        _log_frames,
        lambda r: r["log_margin"] * _log_frames(r),
    ),
    "all": (
        lambda r: r["log_margin"],
        lambda r: r["peak_log_margin"],
        lambda r: r["posterior_entropy"],
        _log_frames,
    ),
}


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1e-3, steps: int = 50) -> np.ndarray:
    """Newton-Raphson logistic regression with an intercept; x is already standardised."""
    a = np.hstack([np.ones((len(x), 1)), x])
    w = np.zeros(a.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-a @ w))
        grad = a.T @ (p - y) + l2 * np.r_[0, w[1:]]
        hess = (a * (p * (1 - p))[:, None]).T @ a + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(np.hstack([np.ones((len(x), 1)), x]) @ w)))


def op2_threshold(p: np.ndarray, y: np.ndarray) -> float:
    """Lowest error-probability threshold whose FRR on these rows is <= MAX_FRR."""
    correct = np.sort(p[y == 0])[::-1]
    k = int(math.floor(MAX_FRR * len(correct)))
    return float(correct[k]) + 1e-12 if k < len(correct) else 0.0


def aurc(p: np.ndarray, y: np.ndarray, t: float) -> float:
    wrong = ((p >= t).astype(int) != y).astype(float)
    order = np.argsort(-np.abs(p - t), kind="stable")
    return float(np.mean(np.cumsum(wrong[order]) / np.arange(1, len(p) + 1)))


def evaluate(rows: list[dict], feats: tuple) -> dict:
    speakers = sorted({r["speaker"] for r in rows})
    fold_of = {s: i % FOLDS for i, s in enumerate(speakers)}
    x = np.array([[f(r) for f in feats] for r in rows], dtype=float)
    y = np.array([r["is_error"] for r in rows], dtype=float)
    folds = np.array([fold_of[r["speaker"]] for r in rows])
    p_out, t_out = np.zeros(len(rows)), np.zeros(len(rows))
    for k in range(FOLDS):
        train, test = folds != k, folds == k
        mu, sd = x[train].mean(0), x[train].std(0) + 1e-9
        w = fit_logistic((x[train] - mu) / sd, y[train])
        p_out[test] = predict(w, (x[test] - mu) / sd)
        t_out[test] = op2_threshold(predict(w, (x[train] - mu) / sd), y[train])
    flagged = p_out >= t_out
    return {
        "pr_auc": average_precision(y.astype(int).tolist(), p_out.tolist()),
        "roc_auc": roc_auc(y.astype(int).tolist(), p_out.tolist()),
        "op2_frr": float(flagged[y == 0].mean()),
        "op2_recall": float(flagged[y == 1].mean()),
        "op2_aurc": st.mean(
            aurc(p_out[folds == k], y[folds == k], t_out[folds == k][0]) for k in range(FOLDS)
        ),
    }


def dev_rows(data: bench.Data, ckpt: Path, scratch: Path) -> list[dict]:
    records, _, _ = bench.posteriors(ckpt, data.dev_ids, data, scratch)
    by_key = {(r.sample_id, r.phone_index): r for r in data.dev_rows if r.label != "insertion"}
    out = []
    for sid in data.dev_ids:
        pred = bench.analyze_loaded(data.m2[sid], records[sid], bench.CFG, bench.INVENTORY)
        for pr in pred["phone_results"]:
            g = by_key.get((sid, pr["phone_index"]))
            values = {
                "log_margin": pr.get("log_margin"),
                "peak_log_margin": (pr.get("evidence") or {}).get("peak_log_margin"),
                "posterior_entropy": pr.get("posterior_entropy"),
                "frames_used": pr.get("frames_used"),
            }
            if g is None or any(v is None for v in values.values()):
                continue
            row = {k: float(v) for k, v in values.items()}
            out.append({"speaker": g.speaker_id, "is_error": int(g.label != "correct"), **row})
    return out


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
    args = p.parse_args()
    args.cal_profile, args.cal_cutoff, args.baseline_artifacts = "epadb_only", 2.0, None
    args.gmu_cache, args.external_sets = None, ""
    data = bench.Data(args)
    per_run: dict[str, list[dict]] = {name: [] for name in CANDIDATES}
    for fold, speaker in bench.FOLD_SPEAKER.items():
        for seed in bench.SEEDS:
            ckpt = args.baseline_runs / f"fold_{fold}" / f"seed_{seed}" / "best.pt"
            rows = dev_rows(data, ckpt, args.out / "m3_dev" / speaker / str(seed))
            for name, feats in CANDIDATES.items():
                per_run[name].append(
                    {"run": f"{speaker}/{seed}", "n": len(rows), **evaluate(rows, feats)}
                )
            print(f"{speaker} seed {seed}: {len(rows)} dev phones", flush=True)
    keys = ("pr_auc", "roc_auc", "op2_frr", "op2_recall", "op2_aurc")
    summary = {
        name: {k: st.mean(r[k] for r in runs) for k in keys} for name, runs in per_run.items()
    }
    base = summary["log_margin"]
    for name, s in summary.items():
        s["passes_gate"] = (
            name != "log_margin"
            and s["pr_auc"] > base["pr_auc"]
            and s["op2_aurc"] < base["op2_aurc"]
            and s["op2_frr"] <= MAX_FRR
        )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "m4_feature_ablation.json").write_text(
        json.dumps({"summary": summary, "runs": per_run}, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

"""Exploratory feasibility check: which confidence knows best when a fixed detector is wrong?

Decisions are fixed (threshold, then flag or accept). Only the confidence changes:
  audio  Platt probability from the detector logit
  text   error rate of the canonical phone in context, no audio
  both   logistic regression on the two
Everything is fitted on held-out calibration speakers who are not Vietnamese and did not train the
detector (5 of L2-ARCTIC, 10 of EpaDB dev), then applied to the Vietnamese sets. Those sets were
inspected before, so this is a feasibility check, not a result.

    python research/analysis/selective_feasibility.py RAW_DIR OUT_JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import speaker_level_and_text_baseline as base
from scipy import optimize, stats

VIETNAMESE_CALIBRATION = "PNV"  # the one Vietnamese speaker of the 6-speaker calibration pool
CAL, TEST = ("l2arctic_6spk_cal", "epadb_dev"), ("eval_600", "gmu")


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_logistic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.column_stack([np.ones(len(x)), x])

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = x @ w
        p = 1 / (1 + np.exp(-z))
        return float(np.mean(np.logaddexp(0, z) - y * z)), x.T @ (p - y) / len(y)

    return optimize.minimize(loss, np.zeros(x.shape[1]), jac=True, method="BFGS").x


def predict(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(np.column_stack([np.ones(len(x)), x]) @ w)))


def best_f1_threshold(wrong: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(-p, kind="stable")
    tp = np.cumsum(wrong[order])
    f1 = 2 * tp / (np.arange(1, len(p) + 1) + wrong.sum())
    return float(p[order][int(np.argmax(f1))])


def augrc(mistake: np.ndarray, confidence: np.ndarray) -> float:
    """Area under (coverage, mistakes kept / all phones); ties share their mean mistake rate."""
    _, group = np.unique(-confidence, return_inverse=True)
    rate = np.bincount(group, mistake) / np.bincount(group)
    kept = np.r_[0, np.cumsum(rate[np.sort(group)])] / len(mistake)
    return float(np.trapezoid(kept, dx=1 / len(mistake)))


def interval(x: np.ndarray) -> dict:
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return {
        "mean": x.mean(),
        "t95": [x.mean() - half, x.mean() + half],
        "sd": x.std(ddof=1),
        "speakers_negative": int((x < 0).sum()),
        "sign_flip_p": base.sign_flip(x),
    }


def main(raw: Path, out: Path) -> None:
    base.SETS = (*CAL, *TEST)
    data = base.load(raw)
    fields = ("wrong", "phone", "tri", "speaker")
    keep = {n: data[n]["speaker"] != VIETNAMESE_CALIBRATION for n in CAL}
    cal = {k: np.concatenate([data[n][k][keep[n]] for n in CAL]) for k in fields}
    people = np.unique(cal["speaker"])
    # The text score of a calibration speaker comes from a table without that speaker.
    cal_text = np.empty(len(cal["wrong"]))
    for s in people:
        m = cal["speaker"] == s
        cal_text[m] = base.text_table(base.take(cal, ~m), base.take(cal, m))["triphone"]
    result: dict = {
        "status": "exploratory feasibility check on inspected sets",
        "calibration_speakers": len(people),
        "sets": {},
    }
    for name in TEST:
        d = data[name]
        text = base.text_table(cal, base.take(d, d["wrong"] | True))["triphone"]
        who = [d["speaker"] == s for s in np.unique(d["speaker"])]
        entry: dict = {}
        for c in base.CONFIGS:
            area: dict = {
                k: np.empty((len(base.SEEDS), len(who))) for k in ("audio", "text", "both")
            }
            frr, recall = np.empty((3, len(who))), np.empty((3, len(who)))
            for i, seed in enumerate(base.SEEDS):
                z_cal = np.concatenate([data[n]["risk"][c, seed][keep[n]] for n in CAL])
                z = d["risk"][c, seed]
                inputs = {
                    "audio": (z_cal[:, None], z[:, None]),
                    "text": (logit(cal_text)[:, None], logit(text)[:, None]),
                    "both": (
                        np.column_stack([z_cal, logit(cal_text)]),
                        np.column_stack([z, logit(text)]),
                    ),
                }
                p, p_cal = {}, {}
                for k, (a, b) in inputs.items():
                    w = fit_logistic(a, cal["wrong"].astype(float))
                    p[k], p_cal[k] = predict(w, b), predict(w, a)
                flag = p["audio"] >= best_f1_threshold(cal["wrong"], p_cal["audio"])
                strict = z > np.quantile(z_cal[~cal["wrong"]], 0.95)  # FRR 5% on calibration
                for j, m in enumerate(who):
                    for k, q in p.items():
                        sure = np.where(flag, q, 1 - q)
                        area[k][i, j] = augrc((flag != d["wrong"])[m].astype(float), sure[m])
                    frr[i, j] = strict[m & ~d["wrong"]].mean()
                    recall[i, j] = strict[m & d["wrong"]].mean()
            by = {k: v.mean(0) for k, v in area.items()}
            entry[c] = {
                "augrc": {k: v.mean() for k, v in by.items()},
                "audio_minus_text": interval(by["audio"] - by["text"]),
                "both_minus_audio": interval(by["both"] - by["audio"]),
                "frr": frr.mean(),
                "frr_minus_target": interval(frr.mean(0) - 0.05),
                "recall_at_that_threshold": recall.mean(),
            }
        result["sets"][name] = entry
    text_out = json.dumps(result, indent=1, default=lambda v: round(float(v), 5))
    out.write_text(text_out + "\n", encoding="utf-8")
    for name, entry in result["sets"].items():
        for c, e in entry.items():
            print(name, c, json.dumps(e, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

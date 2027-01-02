"""How much of the pseudo-labels can be predicted from text alone, and how precise are the test sets?

    python pseudo_label_structure.py COLAB_RAW_DIR OUT_DIR

Writes pseudo_label_summary.json (aggregates only). "Text prior" = leave-one-speaker-out label rate of the same
phone / triphone / word position, with no audio. Inputs are private and stay outside the repository.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student

Q, OUT = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/"
SEEDS = (42, 52, 62)


def auc(y, s):
    p = y.sum()
    return float((rankdata(s)[y].sum() - p * (p + 1) / 2) / (p * (~y).sum()))


def adj_r2(d, y, k):
    res = ((d[y] - d.groupby(k)[y].transform("mean")) ** 2).sum() / ((d[y] - d[y].mean()) ** 2).sum()
    return float(1 - res * (len(d) - 1) / (len(d) - d[k].nunique()))


def prior(d, y, k, back):
    a, b = d.groupby(k)[y], d.groupby([k, "speaker_id"])[y]
    return (a.transform("sum") - b.transform("sum") + back) / (a.transform("size") - b.transform("size") + 1)


def text_auc(d, y):
    lab, base = d[y].values == 1, prior(d, y, "phone", d[y].mean())
    return {"phone": auc(lab, base.values), **{k: auc(lab, prior(d, y, k, base).values) for k in ("triphone", "word_position")}}


def context(d):
    d = d.sort_values(["sample_id", "phone_index"]).copy()
    g = d.groupby("sample_id").phone
    d["triphone"] = g.shift(1).fillna("#") + "-" + d.phone + "+" + g.shift(-1).fillna("#")
    d["word_position"] = d.word.str.lower() + "|" + d.groupby(["sample_id", "word_index"]).cumcount().astype(str) + d.phone
    return d


def shuffle_flip(d, k):
    """Expected share of labels that change when labels are shuffled between rows with the same key."""
    g = d.groupby(k).pseudo_filtered
    m, n = g.transform("mean"), g.transform("size")
    return float((2 * m * (1 - m) * n / (n - 1).clip(lower=1)).mean())


def within(d, c):
    num = den = 0
    for _, x in d.groupby("phone"):
        y = x.y.values == 1
        n = int(y.sum()) * int((~y).sum())
        if n:
            num, den = num + auc(y, x[c].values) * n, den + n
    return num / den


ph = pd.read_csv(Q + "phones.csv", usecols=["sample_id", "phone_index", "phone", "word", "word_index", "label"], low_memory=False)
t = pd.read_parquet(Q + "hanu_teacher_scores.parquet")
t = context(t[t.set == "hanu_train"].merge(ph.drop(columns=["phone", "label"]), on=["sample_id", "phone_index"]))
t["naive"] = t.pseudo_naive.astype(float)
kept = t[t.pseudo_filtered.notna()].copy()
by = kept.groupby("phone").pseudo_filtered.agg(["mean", "size"])
pure = by[(by["mean"] <= 0.05) | (by["mean"] >= 0.95)]
out = {
    "hanu_train": {
        "phones": len(t), "kept_share": float(t.pseudo_filtered.notna().mean()), "error_share_unfiltered": float(t.naive.mean()),
        "error_share_kept": float(kept.pseudo_filtered.mean()), "max_p_error_dual_path": float(t.p_dual.max()),
        "max_p_error_directmd": float(t.p_directmd.max()), "teacher_spearman": float(t[["p_dual", "p_directmd"]].corr("spearman").iloc[0, 1]),
        "text_prior_auc_filtered": text_auc(kept, "pseudo_filtered"), "text_prior_auc_unfiltered": text_auc(t, "naive"),
        "adj_r2_filtered": {k: adj_r2(kept, "pseudo_filtered", k) for k in ("phone", "word_position", "speaker_id")},
        "labels_changed_by_shuffle_within": {k: shuffle_flip(kept, k) for k in ("phone", "word_position")},
        "one_class_phones": {"definition": "at least 95% of kept labels in one class", "n": len(pure), "of": len(by), "share_of_kept": float(pure["size"].sum() / len(kept))},
        "by_phone": {p: {"kept": float(r.pseudo_filtered.notna().mean()), "error_share_kept": float(r.pseudo_filtered.mean())} for p, r in t.groupby("phone")},
    },
    "human_labels": {}, "frr_at_5pct_dev_threshold": {}}

sets = ["eval_600", "gmu", "l2arctic_6spk"]
s = pd.read_parquet(Q + "scores.parquet", filters=[("set", "in", sets)])
s["k"] = s.config + s.seed.astype(str)
w = s.pivot(index=["set", "speaker_id", "sample_id", "phone_index", "phone"], columns="k", values="logit").reset_index()
w = context(w.merge(ph[ph.label.notna()].drop(columns="phone"), on=["sample_id", "phone_index"]))
w["y"] = (w.label != "correct").astype(float)
for name in sets:
    d = w[w.set == name]
    o = out["human_labels"][name] = {"text_prior_auc": text_auc(d, "y"), "error_rate": float(d.y.mean())}
    for group, m in (("one_class", d.phone.isin(pure.index)), ("mixed", ~d.phone.isin(pure.index))):
        o[f"within_phone_auc_C_minus_L_{group}"] = [within(d[m], f"C{x}") - within(d[m], f"L{x}") for x in SEEDS]

dev, gmu = w[w.set == "eval_600"], w[w.set == "gmu"]
for c in "ABCDL":
    r = []
    for x in SEEDS:
        cut = np.quantile(dev.loc[dev.y == 0, f"{c}{x}"], 0.95)
        r.append((gmu[gmu.y == 0][f"{c}{x}"] > cut).groupby(gmu[gmu.y == 0].speaker_id).mean())
    v = np.mean(r, 0)
    sd = float(v.std(ddof=1))
    need = {h: next(k for k in range(3, 9999) if student.ppf(0.975, k - 1) * sd / k**0.5 <= h) for h in (0.02, 0.01)}
    out["frr_at_5pct_dev_threshold"][c] = {"gmu_speaker_mean": float(v.mean()), "sd_between_speakers": sd, "min": float(v.min()),
                                           "max": float(v.max()), "speakers_for_ci_half_width": need}
with open(OUT + "pseudo_label_summary.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump(out, f, indent=1)

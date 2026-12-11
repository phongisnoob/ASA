"""Print the result tables of the multi-dataset upgrade reports from their raw result files.

    python scripts/multidataset/report_tables.py docs/reports/m3_m4_multidataset_upgrade_2026-12-10
    python scripts/multidataset/report_tables.py --edition v2 \\
        docs/reports/m3_m4_multidataset_v2_buckeye_2026-12-10

Every number in the report's tables comes from this script; ``--check REPORT.md`` fails if a
generated table line is missing from the report.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path

SPEAKERS = ("HQTV", "PNV", "THV", "TLV")
M4_KEYS = ("roc_auc", "pr_auc", "selective_f1", "aurc", "coverage", "frr", "far")
M4_HEAD = ("ROC-AUC", "PR-AUC", "Sel. F1", "AURC", "Coverage", "FRR", "FAR")
# ECE/Brier exist only for runs whose `auto` artifact resolved to a probabilistic method (isotonic).
METHOD = {
    "global_threshold": "global",
    "phone_specific_threshold": "phone",
    "isotonic": "iso",
    "platt": "platt",
}


def num(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def ms(v: list[float], d: int = 4) -> str:
    return f"{num(st.mean(v), d)} ± {num(st.pstdev(v), d)}"


def rows_of(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def m3_tables(r: Path) -> list[str]:
    out = [
        "| M3 | PER (mean ± SD, 12 run) | Micro PER | " + " | ".join(SPEAKERS) + " |",
        "|---|---:|---:|" + "---:|" * len(SPEAKERS),
    ]
    names = {
        "baseline_7c19bf8": "`7c19bf8`",
        "stage1": "Stage-1 (zero-shot)",
        "stage2": "Stage-2",
        "joint": "Joint",
    }
    for key, label in names.items():
        e = json.loads((r / f"m3_vn_loso_{key}.json").read_text(encoding="utf-8"))
        per = {s["held_out_speaker"]: s["mean_per_percent"] for s in e["per_speaker"]}
        out.append(
            f"| {label} | {num(e['mean_fold_seed_per'], 2)} ± {num(e['sd_fold_seed_per'], 2)} | "
            f"{num(e['corpus_micro_per'], 2)} | "
            + " | ".join(num(per[s], 2) for s in SPEAKERS)
            + " |"
        )
    out += ["", "| M3 PER | `7c19bf8` (12 checkpoint) | Joint-full (3 seed) |", "|---|---:|---:|"]
    base = json.loads((r / "external_baseline_7c19bf8_extra.json").read_text(encoding="utf-8"))
    new = json.loads((r / "external_extra.json").read_text(encoding="utf-8"))
    for key, label in (("B_gmu_m3_per", "B: GMU Vietnamese"), ("D_epadb_m3_per", "D: EpaDB test")):
        out.append(
            f"| {label} | {ms([x[key] for x in base], 2)} | {ms([x[key] for x in new], 2)} |"
        )
    return out


def m4_row(label: str, rows: list[dict]) -> str:
    methods = sorted({x["resolved_method"] for x in rows})
    count = " ".join(f"{METHOD[m]}×{sum(x['resolved_method'] == m for x in rows)}" for m in methods)
    return (
        f"| {label} | {len(rows)} | {count} | "
        + " | ".join(ms([float(x[k]) for x in rows]) for k in M4_KEYS)
        + " |"
    )


def m4_head(first: str) -> list[str]:
    return [
        f"| {first} | Run | Method | " + " | ".join(M4_HEAD) + " |",
        "|---|---:|---|" + "---:|" * len(M4_HEAD),
    ]


def benchmark_a(r: Path) -> list[str]:
    files = (
        ("`7c19bf8`, calibration gốc (VN dev)", "A_baseline_7c19bf8_vncal_metrics.csv"),
        ("`7c19bf8`, calibration mới", "A_baseline_7c19bf8_metrics.csv"),
        ("Stage-2, calibration mới", "A_stage2_metrics.csv"),
        ("Joint, calibration mới", "A_joint_metrics.csv"),
    )
    out: list[str] = []
    for op in ("OP1", "OP2"):
        out += ["", f"**{op}**", ""] + m4_head("M3 + calibration")
        for label, name in files:
            out.append(m4_row(label, [x for x in rows_of(r / name) if x["operating_point"] == op]))
    return out[1:]


def benchmarks_bcd(r: Path) -> list[str]:
    base, new = (
        rows_of(r / "external_baseline_7c19bf8_metrics.csv"),
        rows_of(r / "external_metrics.csv"),
    )
    cells = (
        ("B_gmu", "all"),
        ("C_so762@2.0", "all"),
        ("C_so762@2.0", "adult"),
        ("C_so762@2.0", "child"),
        ("C_so762@1.5", "all"),
        ("C_so762@1.5", "adult"),
        ("C_so762@1.5", "child"),
        ("D_epadb", "all"),
    )
    out: list[str] = []
    for op in ("OP1", "OP2"):
        out += ["", f"**{op}**", ""] + m4_head("Benchmark \\| nhóm \\| model")
        for bench, group in cells:
            for label, rows in (("`7c19bf8`", base), ("joint-full", new)):
                sel = [
                    x
                    for x in rows
                    if (x["benchmark"], x["group"], x["operating_point"]) == (bench, group, op)
                ]
                out.append(m4_row(f"{bench} \\| {group} \\| {label}", sel))
    return out[1:]


def correlations(r: Path) -> list[str]:
    out = [
        "| Nhóm | n phone | Pearson `7c19bf8` | Pearson joint-full "
        "| Spearman `7c19bf8` | Spearman joint-full |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    base = json.loads((r / "external_baseline_7c19bf8_extra.json").read_text(encoding="utf-8"))
    new = json.loads((r / "external_extra.json").read_text(encoding="utf-8"))
    for g in ("all", "adult", "child"):
        k = f"C_correlation_{g}"
        out.append(
            f"| {g} | {new[0][k]['n']} | {ms([x[k]['pearson'] for x in base])} | "
            f"{ms([x[k]['pearson'] for x in new])} | "
            f"{ms([x[k]['spearman'] for x in base])} | {ms([x[k]['spearman'] for x in new])} |"
        )
    return out


# ---- v2 (Buckeye, calibration profiles, WS1-WS5) ----------------------------------------------
V2_M3 = {
    "baseline_7c19bf8": "`7c19bf8`",
    "stage1": "Stage-1 v1 (zero-shot)",
    "stage1_native": "Stage-1-Native (zero-shot)",
    "stage2": "Stage-2 v1",
    "joint": "Joint v1",
    "s2a_lr2e-4_l0": "Stage-2-Anchored lr 2e-4, λ 0",
    "joint_w3": "Joint-weighted w_vn 3",
}
PROFILES = ("vn", "mixed", "epadb_only", "balanced", "balanced_adult")
A_VARIANTS = {"baseline_7c19bf8": "`7c19bf8`", "stage2": "Stage-2 v1", "joint": "Joint v1"}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def v2_m3(r: Path) -> list[str]:
    out = [
        "| M3 | PER A (mean ± SD) | Micro PER | " + " | ".join(SPEAKERS) + " |",
        "|---|---:|---:|" + "---:|" * len(SPEAKERS),
    ]
    for key, label in V2_M3.items():
        e = load(r / "m3" / f"m3_vn_loso_{key}.json")
        per = {s["held_out_speaker"]: s["mean_per_percent"] for s in e["per_speaker"]}
        out.append(
            f"| {label} | {num(e['mean_fold_seed_per'], 2)} ± {num(e['sd_fold_seed_per'], 2)} | "
            f"{num(e['corpus_micro_per'], 2)} | "
            + " | ".join(num(per[s], 2) for s in SPEAKERS)
            + " |"
        )
    b = load(r / "m3" / "eval_buckeye_native.json")
    out += ["", "| Stage-1 | seed 42 | seed 52 | seed 62 | PER Buckeye test (mean ± SD) |"]
    out.append("|---|---:|---:|---:|---:|")
    for key in ("stage1", "stage1_native"):
        v = b[key]["per_by_seed"]
        out.append(
            f"| {V2_M3[key]} | "
            + " | ".join(num(v[str(seed)], 2) for seed in (42, 52, 62))
            + f" | {num(b[key]['mean_per'], 2)} ± {num(b[key]['sd_per'], 2)} |"
        )
    val = load(r / "m3" / "ws3_validation_per.json")
    out += ["", "| Cấu hình WS3 | Validation PER (chọn) | PER A (mean ± SD) |", "|---|---:|---:|"]
    for key in sorted(val):
        e = load(r / "m3" / f"m3_vn_loso_{key}.json")
        out.append(
            f"| `{key}` | {num(val[key], 2)} | "
            f"{num(e['mean_fold_seed_per'], 2)} ± {num(e['sd_fold_seed_per'], 2)} |"
        )
    return out


def v2_profiles(r: Path) -> list[str]:
    out: list[str] = []
    for op in ("OP1", "OP2"):
        out += ["", f"**{op}**", ""] + m4_head("Calibration \\| M3")
        for prof in PROFILES:
            for key, label in A_VARIANTS.items():
                f = r / f"cal_{prof}" / f"A_{key}_metrics.csv"
                if f.is_file():
                    rows = [x for x in rows_of(f) if x["operating_point"] == op]
                    out.append(m4_row(f"{prof} \\| {label}", rows))
    return out[1:]


def v2_external_profiles(r: Path) -> list[str]:
    cells = (("B_gmu", "all"), ("C_so762@2.0", "all"), ("C_so762@1.5", "all"), ("D_epadb", "all"))
    out: list[str] = []
    for op in ("OP1", "OP2"):
        out += ["", f"**{op}**", ""] + m4_head("Benchmark \\| calibration (joint-full)")
        for bench, group in cells:
            for prof in ("mixed", "epadb_only", "balanced", "balanced_adult", "so762_only"):
                rows = [
                    x
                    for x in rows_of(r / f"cal_{prof}" / "external_metrics.csv")
                    if (x["benchmark"], x["group"], x["operating_point"]) == (bench, group, op)
                ]
                out.append(m4_row(f"{bench} \\| {prof}", rows))
    return out[1:]


def v2_candidates(r: Path) -> list[str]:
    files = {
        "baseline_7c19bf8": r / "cal_epadb_only" / "A_baseline_7c19bf8_metrics.csv",
        "stage2": r / "cal_epadb_only" / "A_stage2_metrics.csv",
        "joint": r / "cal_epadb_only" / "A_joint_metrics.csv",
        "s2a_lr2e-4_l0": r / "ws3" / "A_s2a_lr2e-4_l0_metrics.csv",
        "joint_w3": r / "ws3" / "A_joint_w3_metrics.csv",
    }
    out: list[str] = []
    for op in ("OP1", "OP2"):
        out += ["", f"**{op}** (calibration epadb_only)", ""] + m4_head("M3")
        for key, f in files.items():
            rows = [x for x in rows_of(f) if x["operating_point"] == op]
            out.append(m4_row(V2_M3[key], rows))
    out += [
        "",
        "| Ứng viên | PER A | ROC-AUC | PR-AUC | OP2 FRR | OP2 FAR | Đạt mốc promote |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    base = rows_of(r / "cal_vn" / "A_baseline_7c19bf8_metrics.csv")
    bp = load(r / "m3" / "m3_vn_loso_baseline_7c19bf8.json")["mean_fold_seed_per"]
    b_roc = st.mean(float(x["roc_auc"]) for x in base)
    b_pr = st.mean(float(x["pr_auc"]) for x in base)
    out.append(
        f"| Mốc `7c19bf8` | < {num(bp, 2)} | > {num(b_roc)} | > {num(b_pr)} | ≤ 0,07 | < 0,50 | — |"
    )
    for key in ("stage2", "joint", "s2a_lr2e-4_l0", "joint_w3"):
        rows = [x for x in rows_of(files[key]) if x["operating_point"] == "OP2"]
        per = load(r / "m3" / f"m3_vn_loso_{key}.json")["mean_fold_seed_per"]
        m = {k: st.mean(float(x[k]) for x in rows) for k in ("roc_auc", "pr_auc", "frr", "far")}
        ok = per < bp and m["roc_auc"] > b_roc and m["pr_auc"] > b_pr
        ok = ok and m["frr"] <= 0.07 and m["far"] < 0.50
        out.append(
            f"| {V2_M3[key]} | {num(per, 2)} | {num(m['roc_auc'])} | {num(m['pr_auc'])} | "
            f"{num(m['frr'])} | {num(m['far'])} | {'có' if ok else 'không'} |"
        )
    return out


def v2_gmu(r: Path) -> list[str]:
    out = ["| Mức | M3 | PER B (mean ± SD) |", "|---|---|---:|"]
    for level in ("paragraph", "sentence"):
        for f, label in (("external_baseline_7c19bf8", "`7c19bf8`"), ("external", "joint-full")):
            e = load(r / f"ws4_gmu_{level}" / f"{f}_extra.json")
            out.append(f"| {level} | {label} | {ms([x['B_gmu_m3_per'] for x in e], 2)} |")
    for op in ("OP1", "OP2"):
        out += ["", f"**{op}** (calibration epadb_only)", ""] + m4_head("Mức \\| M3")
        for level in ("paragraph", "sentence"):
            for f, label in (
                ("external_baseline_7c19bf8", "`7c19bf8`"),
                ("external", "joint-full"),
            ):
                rows = [
                    x
                    for x in rows_of(r / f"ws4_gmu_{level}" / f"{f}_metrics.csv")
                    if x["operating_point"] == op
                ]
                out.append(m4_row(f"{level} \\| {label}", rows))
    return out


def v2_ablation(r: Path) -> list[str]:
    out = [
        "| Đặc trưng | PR-AUC | ROC-AUC | AURC (OP2) | FRR (OP2) | Recall (OP2) | Qua tiêu chí |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, v in load(r / "m4_feature_ablation.json")["summary"].items():
        out.append(
            f"| `{name}` | {num(v['pr_auc'])} | {num(v['roc_auc'])} | {num(v['op2_aurc'])} | "
            f"{num(v['op2_frr'])} | {num(v['op2_recall'])} | "
            f"{'—' if name == 'log_margin' else ('có' if v['passes_gate'] else 'không')} |"
        )
    return out


def v2_slide(r: Path) -> list[str]:
    out = [
        "| M3 | Nhóm | OP | Forced F1 | Final-consonant F1 | Substitution diagnosis accuracy |",
        "|---|---|---|---:|---:|---:|",
    ]
    for key, v in load(r / "ws5_slide_parity.json")["summary"].items():
        variant, group, op = key.split("|")
        out.append(
            f"| {V2_M3[variant]} | {group} | {op} | {num(v['forced_f1'])} | "
            f"{num(v['final_consonant_f1'])} | {num(v['substitution_diagnosis_accuracy'])} |"
        )
    return out


def v2_diagnosis(r: Path) -> list[str]:
    d = load(r / "log_margin_diagnosis.json")
    out = [
        "| M3 | Nhãn gold | n | log_margin | Entropy | Logit norm |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key in ("baseline_7c19bf8", "stage2", "joint"):
        for label, v in d["per_class"][key].items():
            out.append(
                f"| {V2_M3[key]} | {label} | {v['n']} | {num(v['log_margin'])} | "
                f"{num(v['entropy'])} | {num(v['logit_norm'], 2)} |"
            )
    out += [
        "",
        "| Phone | n | n lỗi | ROC-AUC `7c19bf8` | ROC-AUC Joint v1 | Δμ `7c19bf8` | Δμ Joint v1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for x in d["top_auc_loss"]["joint"]:
        out.append(
            f"| {x['phone']} | {x['n']} | {x['n_error']} | {num(x['roc_auc_7c19bf8'])} | "
            f"{num(x['roc_auc_joint'])} | {num(x['delta_mu_7c19bf8'], 2)} | "
            f"{num(x['delta_mu_joint'], 2)} |"
        )
    return out


# ---- v3 Phase 1: eval_600_full / eval_466_clean with dual DA and paired bootstrap CIs ----------
V3_SUBSETS = ("600", "466")
V3_OP_METRICS = ("forced_f1", "selective_f1", "coverage", "fc_f1", "da_sub", "da_sub_del")
V3_METRICS = (
    "per", "roc_auc", "pr_auc",
    *(f"{m}_{op}" for op in ("OP1", "OP2") for m in V3_OP_METRICS),
    "ins_precision", "ins_recall", "ins_f1", "ins_auc",
)  # fmt: skip
V3_HEAD = (
    "PER %", "ROC-AUC", "PR-AUC",
    *(f"{h} {op}" for op in ("OP1", "OP2")
      for h in ("Forced F1", "Sel. F1", "Coverage", "Final-cons. F1", "DA_sub", "DA_sub_del")),
    "Ins. P (raw cand.)", "Ins. R (raw cand.)", "Ins. F1 (raw cand.)", "Ins. AUC (raw cand.)",
)  # fmt: skip


def _weighted_auc(y, s, w):
    """ROC-AUC and average precision with row weights; ties are handled by score groups."""
    import numpy as np

    _, inv = np.unique(-s, return_inverse=True)  # group 0 = highest risk score
    pos = np.bincount(inv, weights=w * y)
    neg = np.bincount(inv, weights=w * (1 - y))
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    p_tot, n_tot = tp[-1], fp[-1]
    if p_tot <= 0 or n_tot <= 0:
        return float("nan"), float("nan")
    # P(score_pos > score_neg) + 0.5 P(tie): negatives ranked strictly below each positive group
    below = n_tot - fp
    auc = float((pos * (below + 0.5 * neg)).sum() / (p_tot * n_tot))
    seen = tp + fp  # zero-weight leading groups (bootstrap / subset) carry no precision
    ap = float((pos * np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)).sum() / p_tot)
    return auc, ap


def _f1(tp, fp, fn):
    import numpy as np

    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * tp / (2 * tp + fp + fn)


def _v3_seed(phones, ins, per, gold_ins, uid, n_u, sd, wts) -> dict:
    """All v3 metrics of one seed (four LOSO folds pooled), for every weight row in `wts`."""
    import numpy as np

    out = {}
    pc = np.zeros((n_u, 2))
    for r in per:
        if r["seed"] == sd:
            pc[uid[r["sample_id"]]] += (int(r["S"]) + int(r["D"]) + int(r["I"]), int(r["N"]))
    t = wts @ pc
    out["per"] = 100 * t[:, 0] / t[:, 1]
    for op in ("OP1", "OP2"):
        rows = [r for r in phones if r["seed"] == sd and r["op"] == op]
        k = np.zeros((n_u, 14))
        for r in rows:
            u = uid[r["sample_id"]]
            err, d = r["label"] != "correct", r["decision"]
            flag = d in ("substitution", "deletion")
            hits = (err and flag, (not err) and flag, err and not flag)
            k[u, 0:3] += hits
            if d in ("correct", "substitution", "deletion"):
                k[u, 3:6] += hits
                k[u, 6] += 1
            k[u, 7] += 1
            if r["final_consonant"] == "1":
                k[u, 8:11] += hits
            if r["da_eligible"] == "1" and flag:
                exact = r["label"] == "deletion" or r["predicted_phone"] == r["realized_phone"]
                if r["label"] == "substitution" and d == "substitution":
                    k[u, 11] += 1
                    k[u, 12] += exact
                k[u, 13] += d == r["label"] and exact
        k_sd = np.zeros((n_u, 1))
        for r in rows:
            if r["da_eligible"] == "1" and r["decision"] in ("substitution", "deletion"):
                k_sd[uid[r["sample_id"]]] += 1
        t, t_sd = wts @ k, wts @ k_sd
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"forced_f1_{op}"] = _f1(t[:, 0], t[:, 1], t[:, 2])
            out[f"selective_f1_{op}"] = _f1(t[:, 3], t[:, 4], t[:, 5])
            out[f"coverage_{op}"] = t[:, 6] / t[:, 7]
            out[f"fc_f1_{op}"] = _f1(t[:, 8], t[:, 9], t[:, 10])
            out[f"da_sub_{op}"] = t[:, 12] / t[:, 11]
            out[f"da_sub_del_{op}"] = t[:, 13] / t_sd[:, 0]
    rows = [r for r in phones if r["seed"] == sd and r["op"] == "OP1" and r["log_margin"] != ""]
    y = np.array([r["label"] != "correct" for r in rows], float)
    s = np.array([-float(r["log_margin"]) for r in rows])
    u_row = np.array([uid[r["sample_id"]] for r in rows])
    aucs = np.array([_weighted_auc(y, s, w[u_row]) for w in wts])
    out["roc_auc"], out["pr_auc"] = aucs[:, 0], aucs[:, 1]
    cand = [r for r in ins if r["seed"] == sd and r["op"] == "OP1"]
    ik = np.zeros((n_u, 2))
    for r in cand:
        ik[uid[r["sample_id"]]] += (1, int(r["gold_exact"]))
    t = wts @ np.column_stack([ik, gold_ins])
    with np.errstate(divide="ignore", invalid="ignore"):
        prec, rec = t[:, 1] / t[:, 0], t[:, 1] / t[:, 2]
        out["ins_precision"], out["ins_recall"] = prec, rec
        out["ins_f1"] = 2 * prec * rec / (prec + rec)
    scored = [r for r in cand if r["decoded_confidence"] not in ("", "None")]
    if scored and 0 < sum(int(r["gold_exact"]) for r in scored) < len(scored):
        yi = np.array([int(r["gold_exact"]) for r in scored], float)
        si = np.array([float(r["decoded_confidence"]) for r in scored])
        ui = np.array([uid[r["sample_id"]] for r in scored])
        out["ins_auc"] = np.array([_weighted_auc(yi, si, w[ui])[0] for w in wts])
    else:
        out["ins_auc"] = np.full(len(wts), np.nan)
    return out


def v3_compute(raw: Path, manifest: Path, reference: str, n_boot: int = 1000, seed: int = 20261211):
    """Point estimates, bootstrap 95% CIs and paired differences vs `reference` for every config.

    Point estimate = mean over the three seeds of the metric pooled over the four LOSO folds.
    Resampling unit = utterance, stratified by speaker; one index draw is shared by all configs
    (paired). DA_sub: gold substitutions (da_eligible) predicted as substitution, exact phone.
    DA_sub_del: gold substitutions + deletions (da_eligible) predicted as an error, correct type
    and (for substitutions) exact phone. Insertion metrics are candidate-level exact matches
    (utterance, gap index, phone); M4 v1 insertion candidates are uncalibrated (OP1 rows used).
    """
    import numpy as np

    utts = rows_of(manifest)
    uid = {r["sample_id"]: i for i, r in enumerate(utts)}
    clean = np.array([r["in_eval_466_clean"] == "1" for r in utts])
    by_spk: dict[str, list[int]] = {}
    for i, r in enumerate(utts):
        by_spk.setdefault(r["speaker_id"], []).append(i)
    rng = np.random.default_rng(seed)
    n_u = len(utts)
    draws = np.zeros((n_boot, n_u))
    for idx in by_spk.values():
        pick = rng.choice(idx, size=(n_boot, len(idx)), replace=True)
        for b in range(n_boot):
            np.add.at(draws[b], pick[b], 1)
    configs = sorted(d.name for d in raw.iterdir() if (d / "phones.csv").is_file())
    assert reference in configs, (reference, configs)
    # samples[config][subset][metric] = (point, boot array)
    samples: dict = {}
    for cfg in configs:
        phones = rows_of(raw / cfg / "phones.csv")
        ins = rows_of(raw / cfg / "insertions.csv")
        per = rows_of(raw / cfg / "per_counts.csv")
        gold_ins = np.zeros(n_u)
        for r in rows_of(raw / "gold_with_insertions.csv"):
            gold_ins[uid[r["sample_id"]]] += r["label"] == "insertion"
        seeds = sorted({r["seed"] for r in per})
        samples[cfg] = {}
        for subset in V3_SUBSETS:
            keep = clean if subset == "466" else np.ones(n_u, bool)
            wts = np.vstack([keep.astype(float), draws * keep])  # row 0 = point estimate
            acc: dict[str, list] = {}
            for sd in seeds:
                for m, v in _v3_seed(phones, ins, per, gold_ins, uid, n_u, sd, wts).items():
                    acc.setdefault(m, []).append(v)
            samples[cfg][subset] = {m: np.nanmean(np.vstack(v), axis=0) for m, v in acc.items()}
    out: dict = {"reference": reference, "n_boot": n_boot, "bootstrap_seed": seed, "configs": {}}
    for cfg, subs in samples.items():
        out["configs"][cfg] = {}
        for subset, mets in subs.items():
            block = {}
            for m, v in mets.items():
                ref = samples[reference][subset][m]
                diff = v[1:] - ref[1:]
                block[m] = {
                    "point": float(v[0]),
                    "ci95": [
                        float(np.nanpercentile(v[1:], 2.5)),
                        float(np.nanpercentile(v[1:], 97.5)),
                    ],
                    "diff_vs_reference": float(v[0] - ref[0]),
                    "diff_ci95": [
                        float(np.nanpercentile(diff, 2.5)),
                        float(np.nanpercentile(diff, 97.5)),
                    ],
                }
            out["configs"][cfg][subset] = block
    return out


def v3_tables(r: Path) -> list[str]:
    data = load(r / "phase1_metrics.json")
    pct = {"per"}
    lines = []
    for subset in V3_SUBSETS:
        lines += [
            f"**eval_{subset}** (point [95% CI]; Δ vs {data['reference']} [95% CI])",
            "",
            "| Config | Metric | Value | 95% CI | Δ vs ref | Δ 95% CI |",
            "|---|---|---:|---|---:|---|",
        ]
        for cfg, subs in data["configs"].items():
            for m, head in zip(V3_METRICS, V3_HEAD, strict=True):
                b = subs[subset][m]
                d = 2 if m in pct else 4
                ci = f"[{num(b['ci95'][0], d)}; {num(b['ci95'][1], d)}]"
                dci = f"[{num(b['diff_ci95'][0], d)}; {num(b['diff_ci95'][1], d)}]"
                lines.append(
                    f"| {cfg} | {head} | {num(b['point'], d)} | {ci} | "
                    f"{num(b['diff_vs_reference'], d)} | {dci} |"
                )
        lines.append("")
    return lines


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("results", type=Path)
    p.add_argument(
        "--check", type=Path, help="Report markdown that must contain every generated table line"
    )
    p.add_argument("--edition", choices=("v1", "v2", "v3"), default="v1")
    p.add_argument(
        "--raw",
        type=Path,
        help="v3: folder of score_eval600.py outputs; recomputes RESULTS/phase1_metrics.json",
    )
    p.add_argument("--reference", default="baseline_7c19bf8__vn_loso", help="v3 Δ reference")
    a = p.parse_args()
    if a.edition == "v3" and a.raw:
        metrics = v3_compute(a.raw, a.raw / "vn600_manifest.csv", a.reference)
        (a.results / "phase1_metrics.json").write_text(
            json.dumps(metrics, indent=1), encoding="utf-8"
        )
    if a.edition == "v3":
        sections = {"phase1": v3_tables(a.results)}
    elif a.edition == "v1":
        sections = {
            "M3": m3_tables(a.results),
            "A": benchmark_a(a.results),
            "BCD": benchmarks_bcd(a.results),
            "C_corr": correlations(a.results),
        }
    else:
        sections = {
            "M3": v2_m3(a.results),
            "A_profiles": v2_profiles(a.results),
            "BCD_profiles": v2_external_profiles(a.results),
            "A_candidates": v2_candidates(a.results),
            "diagnosis": v2_diagnosis(a.results),
            "B_gmu": v2_gmu(a.results),
            "ablation": v2_ablation(a.results),
            "slide": v2_slide(a.results),
        }
    if a.check:
        text = a.check.read_text(encoding="utf-8")
        missing = [
            line
            for lines in sections.values()
            for line in lines
            if line.startswith("|") and line not in text
        ]
        total = sum(len(v) for v in sections.values())
        print(f"{total} generated lines, {len(missing)} missing from {a.check}")
        for line in missing:
            print("MISSING", line)
        sys.exit(1 if missing else 0)
    for name, lines in sections.items():
        print(f"<!-- {name} -->", *lines, "", sep="\n")


if __name__ == "__main__":
    main()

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


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("results", type=Path)
    p.add_argument(
        "--check", type=Path, help="Report markdown that must contain every generated table line"
    )
    p.add_argument("--edition", choices=("v1", "v2"), default="v1")
    a = p.parse_args()
    if a.edition == "v1":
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

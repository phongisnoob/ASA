"""Print the result tables of the multi-dataset upgrade report from its raw result files.

    python scripts/multidataset/report_tables.py docs/reports/m3_m4_multidataset_upgrade_2026-12-10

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


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("results", type=Path)
    p.add_argument(
        "--check", type=Path, help="Report markdown that must contain every generated table line"
    )
    a = p.parse_args()
    sections = {
        "M3": m3_tables(a.results),
        "A": benchmark_a(a.results),
        "BCD": benchmarks_bcd(a.results),
        "C_corr": correlations(a.results),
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

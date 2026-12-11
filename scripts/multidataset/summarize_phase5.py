"""v3 Phase 5: external-benchmark tables (B GMU, C speechocean762, D EpaDB, Buckeye) as markdown.

    python scripts/multidataset/summarize_phase5.py \\
        docs/reports/m3_m4_v3_encoder_finetune_2026-12-11/phase5

Reads <phase5>/external_metrics.csv + external_summary.json (score_external_v3.py) and the
committed v2 reference results: `7c19bf8` (12 LOSO heads, OP artifacts fitted on Vietnamese dev
speakers; B sentence-level from WS4) and v2 joint-full (3 seeds, `epadb_only` calibration).
Cells are mean ± SD over runs, operating point OP1, all speakers unless a group is named.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
V1 = REPO / "docs/reports/m3_m4_multidataset_upgrade_2026-12-10"
V2 = REPO / "docs/reports/m3_m4_multidataset_v2_buckeye_2026-12-10"
METRICS = ("roc_auc", "pr_auc", "forced_f1", "selective_f1", "coverage")
BENCHES = ("B_gmu", "C_so762@2.0", "C_so762@1.5", "D_epadb")


def rows_of(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def cell(values: list[float], digits: int = 4) -> str:
    if not values:
        return "—"
    mean = f"{st.mean(values):.{digits}f}".replace(".", ",")
    sd = f"{st.pstdev(values):.{digits}f}".replace(".", ",")
    return f"{mean} ± {sd}" if len(values) > 1 else mean


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("phase5", type=Path)
    a = p.parse_args()
    v3 = rows_of(a.phase5 / "external_metrics.csv")
    units = json.loads((a.phase5 / "external_summary.json").read_text(encoding="utf-8"))["units"]
    models: dict[str, tuple[list[dict], list[dict]]] = {
        "`7c19bf8` (cal. VN dev)": (
            [r for r in rows_of(V1 / "external_baseline_7c19bf8_metrics.csv")
             if r["benchmark"] != "B_gmu"]
            + rows_of(V2 / "ws4_gmu_sentence/external_baseline_7c19bf8_metrics.csv"),
            [  # paragraph-level B PER dropped: the sentence-level one comes from WS4 below
                {k: v for k, v in e.items() if k != "B_gmu_m3_per"}
                for e in json.loads(
                    (V1 / "external_baseline_7c19bf8_extra.json").read_text(encoding="utf-8")
                )
            ],
        ),
        "v2 joint-full (epadb_only)": (
            rows_of(V2 / "cal_epadb_only/external_metrics.csv"),
            [],
        ),
        "v3 Zero-VN (3 seeds)": (
            [r for r in v3 if r["held_out_speaker"] == "zero_vn"],
            [u for u in units if u["label"] == "zero_vn"],
        ),
        "v3 VN-Adapted (12 fold×seed)": (
            [r for r in v3 if r["held_out_speaker"].startswith("vn_adapted")],
            [u for u in units if u["label"] == "vn_adapted"],
        ),
        "v3 Zero-VN proxy s42 e15": (
            [r for r in v3 if r["held_out_speaker"] == "zero_vn_proxy_e15"],
            [u for u in units if u["label"] == "zero_vn_proxy_e15"],
        ),
    }  # fmt: skip
    b_per = {
        "`7c19bf8` (cal. VN dev)": json.loads(
            (V2 / "ws4_gmu_sentence/external_baseline_7c19bf8_extra.json").read_text(
                encoding="utf-8"
            )
        )
    }
    out = []
    for bench in BENCHES:
        groups = ("all", "adult", "child") if bench.startswith("C_") else ("all",)
        out += [f"### {bench}", ""]
        head = "| Model | Group | Runs | ROC-AUC | PR-AUC | Forced F1 | Sel. F1 | Coverage |"
        out += [head, "|---|---|---:|---:|---:|---:|---:|---:|"]
        for name, (rows, _) in models.items():
            for g in groups:
                rs = [
                    r
                    for r in rows
                    if r["benchmark"] == bench and r["group"] == g and r["operating_point"] == "OP1"
                ]
                if not rs:
                    continue
                vals = [
                    cell([float(r[m]) for r in rs if r[m] not in ("", "None")]) for m in METRICS
                ]
                out.append(f"| {name} | {g} | {len(rs)} | " + " | ".join(vals) + " |")
        out.append("")
    out += ["### M3 PER (greedy CTC) and C log-margin correlation", ""]
    out += [
        "| Model | Runs | PER B % | PER D % | PER Buckeye % "
        "| PCC C all | PCC C adult | PCC C child |"
    ]
    out += ["|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, (_, extra) in models.items():
        extra = extra + b_per.get(name, [])
        if not extra:
            continue

        def get(key: str, sub: str | None = None, ex: list = extra) -> list[float]:
            vals = [e[key] if sub is None else e[key].get(sub) for e in ex if key in e]
            return [v for v in vals if v is not None]

        runs = len({(e.get("run"), e.get("seed"), e.get("fold")) for e in extra})
        pers = [cell(get(k), 2) for k in ("B_gmu_m3_per", "D_epadb_m3_per", "buckeye_test_m3_per")]
        pccs = [cell(get(f"C_correlation_{g}", "pearson")) for g in ("all", "adult", "child")]
        out.append(f"| {name} | {runs} | " + " | ".join(pers + pccs) + " |")
    text = "\n".join(out) + "\n"
    (a.phase5 / "tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

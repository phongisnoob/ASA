"""Read rescore-format result folders and turn them into bootstrap tables (Paper 1 tier 2).

A result folder holds phones.csv and per_counts.csv in score_eval600.py's format (optionally a
`p_error` column), and may hold gaps.csv (gap-level insertion rows). `group_of(sample_id)` maps
each utterance to the breakdown groups (speaker, L1, task, format...).
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import tier2_metrics as tm

PHONE_KEYS = ("forced_precision", "forced_recall", "forced_f1", "forced_frr", "forced_far",
              "selective_f1", "selective_frr", "coverage", "roc_auc", "pr_auc", "ece")  # fmt: skip
GAP_KEYS = ("roc_auc", "pr_auc", "forced_f1", "exact_f1", "selective_f1", "coverage")


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as s:
        return list(csv.DictReader(s))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as s:
        w = csv.DictWriter(s, fieldnames=keys or ["empty"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def evaluate_folder(
    folder: Path,
    speaker_of: Callable[[str], str],
    groups: dict[str, Callable[[str], str]] | None = None,
    n_boot: int = 1000,
    seed: int = 20261215,
    mode: str = "cluster",
) -> dict:
    """{"all"|"<group>=<value>": {op: metrics}} with seed-pooled bootstrap CIs."""
    phones = read_csv(folder / "phones.csv")
    per = read_csv(folder / "per_counts.csv")
    gaps = read_csv(folder / "gaps.csv")
    all_ids = sorted({r["sample_id"] for r in phones + per + gaps})
    selections: dict[str, set[str] | None] = {"all": None}
    for name, fn in (groups or {}).items():
        for s in all_ids:
            selections.setdefault(f"{name}={fn(s)}", set()).add(s)  # type: ignore[union-attr]
    out: dict = {}
    for sel_name, keep in selections.items():
        # Each selection is resampled on its own utterances (same seed: paired across folders).
        sids = [s for s in all_ids if keep is None or s in keep]
        unit = {s: i for i, s in enumerate(sids)}
        ww = tm.bootstrap_weights([speaker_of(s) for s in sids], n_boot, seed, mode)
        cell: dict = {"n_utterances": len(sids),
                      "n_speakers": len({speaker_of(s) for s in sids})}  # fmt: skip
        for op in sorted({r["op"] for r in phones}):
            per_seed = []
            for sd in sorted({r["seed"] for r in phones}):
                rows = [r for r in phones if r["op"] == op and r["seed"] == sd
                        and r["sample_id"] in unit]  # fmt: skip
                if rows:
                    m = tm.phone_metrics(rows, ww, unit)
                    pr = [r for r in per if r["seed"] == sd and r["sample_id"] in unit]
                    if pr:
                        m["per"] = tm.per_metric(pr, ww, unit)
                    per_seed.append(m)
            if per_seed:
                cell[op] = tm.seed_pooled(per_seed)
                cell[op]["n_phones_per_seed"] = len(rows)
        gap_seed = []
        for sd in sorted({r["seed"] for r in gaps}):
            rows = [r for r in gaps if r["seed"] == sd and r["sample_id"] in unit]
            if rows and 0 < sum(int(r["y"]) for r in rows) < len(rows):
                gap_seed.append(tm.gap_metrics(rows, ww, unit))
        if gap_seed:
            cell["gaps"] = tm.seed_pooled(gap_seed)
            cell["gaps"]["n_gaps_per_seed"] = len(rows)
            cell["gaps"]["n_positive_per_seed"] = int(sum(int(r["y"]) for r in rows))
        out[sel_name] = cell
    return out


def fmt(cell: dict | None, key: str, scale: float = 1.0, d: int = 3) -> str:
    if not cell or key not in cell or math.isnan(cell[key]["point"]):
        return "—"
    c = cell[key]
    lo, hi = c["ci95"]
    sd = c["seeds"]["std"] * scale
    return (f"{c['point'] * scale:.{d}f} [{lo * scale:.{d}f}; {hi * scale:.{d}f}]"
            + (f" ±{sd:.{d}f}" if c["seeds"]["n"] > 1 else ""))  # fmt: skip


def markdown(results: dict[str, dict], op_keys: tuple[str, ...] = ("OP1", "OP2")) -> str:
    """One table per selection: rows = system x OP, phone metrics; plus a gap table."""
    lines: list[str] = []
    sels = list(dict.fromkeys(k for r in results.values() for k in r))
    for sel in sels:
        lines += [f"### {sel}", "", "| System | OP | PER % | ROC-AUC | Forced P | Forced R | "
                  "Forced F1 | Forced FRR | Forced FAR | Sel. F1 | Sel. FRR | Coverage | ECE |",
                  "|" + "---|" * 13]  # fmt: skip
        for name, res in results.items():
            cell = res.get(sel, {})
            for op in op_keys:
                c = cell.get(op)
                if c:
                    lines.append(
                        f"| {name} | {op} | {fmt(c, 'per', 1, 2)} | {fmt(c, 'roc_auc')} | "
                        + " | ".join(fmt(c, k) for k in PHONE_KEYS[:5])
                        + f" | {fmt(c, 'selective_f1')} | {fmt(c, 'selective_frr')} | "
                        f"{fmt(c, 'coverage')} | {fmt(c, 'ece')} |"
                    )
        gap_rows = [(n, r[sel]["gaps"]) for n, r in results.items() if "gaps" in r.get(sel, {})]
        if gap_rows:
            lines += ["", "| System | Gaps (+) | Gap ROC-AUC | PR-AUC | Forced F1 | Exact F1 | "
                      "Sel. F1 | Coverage |", "|" + "---|" * 8]  # fmt: skip
            for n, g in gap_rows:
                lines.append(f"| {n} | {g['n_gaps_per_seed']} ({g['n_positive_per_seed']}) | "
                             + " | ".join(fmt(g, k) for k in GAP_KEYS) + " |")  # fmt: skip
        lines.append("")
    lines.append("Cells: point estimate (mean over seeds) [95% bootstrap CI] ±SD over seeds.")
    return "\n".join(lines) + "\n"


def dump(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def group_by(rows: list[dict], key: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        out[str(r[key])].append(r)
    return out

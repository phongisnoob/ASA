"""Đánh giá local cho 07: đọc hanu_colab_results.zip, xuất bảng 3 nấc và chênh lệch theo cặp.

    python evaluate_hanu_local.py hanu_colab_results.zip [--out DIR] [--asa-dir DIR]
                                  [--n-boot 1000] [--allow-synthetic]

Công thức chỉ số và bootstrap lấy từ ASA `scripts/multidataset/tier2_metrics.py` (như Bước 1):
Forced = `uncertain` tính là chấp nhận; Selective = chỉ các âm đã quyết định; FRR là của Forced;
PER bỏ sil/sp. Lỗi là lớp dương, điểm rủi ro = -log_margin.

- Chỉ chấm hàng `label_source == "human"`. Không có nhãn: ghi trạng thái và ô [AWAITING_LABELS],
  không tính chỉ số nào, mã thoát 0. Có nhãn giả: từ chối, trừ khi có `--allow-synthetic`; khi đó
  mọi file ra có tiền tố và tiêu đề SYNTHETIC và không được ghi vào `results/`.
- Gộp seed: trung bình chỉ số của các seed trong từng lượt bootstrap (`seed_pooled`). Thiếu seed
  thì bảng ghi rõ seed nào thiếu.
- Hai kiểu bootstrap: `cluster` (lấy lại cả người nói) và `stratified` (lấy lại câu trong từng
  người nói). `stratified` chỉ đo dao động theo câu, nên CI thường hẹp hơn.
- Chênh lệch giữa hai nấc dùng chung trọng số bootstrap, trên đúng cùng tập câu, âm vị và nhãn
  (khác nhau thì dừng), và chỉ trên các seed có ở cả hai bên.
- OP2 fallback (cùng luật với Bước 1): ô không fit được M4 vẫn được giữ, đếm trong chú thích. Ngưỡng
  fallback không có dải uncertain, nên với DirectMD coverage = 1 theo định nghĩa. Với hệ CTC
  (Dual-Path, full_ft) coverage vẫn có thể < 1: M4 còn trả `uncertain` khi điểm số mâu thuẫn với
  chuỗi CTC giải mã.
- ECE chỉ có ở seed mà calibration cho ra p_error; global_threshold (gồm fallback) thì không.
- OP1 không có fallback: seed không fit được có mọi quyết định là `not_evaluated`. Các chỉ số cần
  ngưỡng của seed đó là "không có", không phải 0; AUC vẫn tính.
- Thêm bảng riêng theo bài đọc: W1-T3 và W4-T3 có câu CMU ARCTIC trùng dữ liệu train của
  checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import warnings
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hanu_common as hc  # noqa: E402

DEFAULT_ASA = Path(os.environ.get("ASA_DIR", HERE.parents[3] / "ASA-c55e62e"))
RESULTS = HERE.parents[1] / "results/07-hanu-adaptation"
AWAIT_LABELS, AWAIT_RUN = "[AWAITING_LABELS]", "[AWAITING_COLAB_RUN]"
MODES = ("cluster", "stratified")
LABELS = ("correct", "substitution", "deletion")

CELLS = (
    ("stage1_zeroshot", "dual_path"),
    ("stage1_zeroshot", "directmd_oof"),
    ("stage2_m4cal", "dual_path"),
    ("stage2_m4cal", "directmd_oof"),
    ("stage3a_directmd_ft", "directmd_oof"),
    ("stage3b_lora", "lora_directmd"),
    ("stage3c_full_ft", "full_ft"),
)
# (nấc sau, nấc trước): chênh lệch = sau - trước. Nấc 3 so với hệ cùng kiểu ở Nấc 2.
PAIRS = (
    (CELLS[2], CELLS[0]),
    (CELLS[3], CELLS[1]),
    (CELLS[4], CELLS[3]),
    (CELLS[5], CELLS[3]),
    (CELLS[5], CELLS[2]),
    (CELLS[6], CELLS[2]),
)
TABLE = (
    ("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"), ("forced_f1", "Forced F1"),
    ("selective_f1", "Sel. F1"), ("coverage", "Coverage"), ("forced_frr", "FRR"), ("ece", "ECE"),
    ("per", "PER %"),
)  # fmt: skip


def asa_module(name: str, asa_dir: Path = DEFAULT_ASA):
    """Import một script của ASA (tier2_metrics, eval_paper1_annotations...), chỉ đọc."""
    folder = Path(asa_dir) / "scripts/multidataset"
    if not (folder / f"{name}.py").is_file():
        raise SystemExit(f"không thấy {name}.py trong {folder}; đặt --asa-dir hoặc ASA_DIR")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    return __import__(name)


def load_results(path: Path, allow_synthetic: bool = False) -> dict:
    """Đọc zip trong bộ nhớ. `rows`/`per` chỉ còn hàng được phép chấm; phần bị bỏ được đếm."""
    import pyarrow.parquet as pq

    with zipfile.ZipFile(path) as z:
        def table(name: str) -> list[dict]:
            return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))

        meta = json.loads(z.read("run_meta.json"))
        tab = pq.read_table(io.BytesIO(z.read("predictions_per_phoneme.parquet")))
        per, calibration = table("per_counts.csv"), table("calibration_meta.csv")
    missing = set(hc.PREDICTION_FIELDS) - set(tab.column_names)
    if missing:
        raise SystemExit(f"predictions_per_phoneme.parquet thiếu cột {sorted(missing)}")
    sources = Counter(str(s) for s in tab.column("label_source").to_pylist())
    unknown = set(sources) - {hc.HUMAN, hc.NONE, hc.SYNTHETIC}
    if unknown:
        raise SystemExit(f"label_source lạ: {sorted(unknown)}")
    synthetic = bool(sources[hc.SYNTHETIC]) or meta.get("label_status") == hc.SYNTHETIC
    if synthetic and not allow_synthetic:
        raise SystemExit("file có nhãn synthetic_smoke: không phải kết quả. Chỉ dùng "
                         "--allow-synthetic để thử pipeline")  # fmt: skip
    present = sorted({(a, b) for a, b in zip(tab.column("stage").to_pylist(),
                                             tab.column("system").to_pylist())})  # fmt: skip
    keep = [s != hc.NONE for s in tab.column("label_source").to_pylist()]
    rows = tab.select(list(hc.PREDICTION_FIELDS)).filter(keep).to_pylist()
    scored = []
    for r in rows:
        if r["label"] not in LABELS or r["realized_phone"] == "<unk>":
            continue  # âm bị che <unk>: giữ câu, không chấm âm
        r["seed"], r["phone_index"] = int(r["seed"]), int(r["phone_index"])
        scored.append(r)
    seen = Counter((r["stage"], r["system"], r["seed"], r["op"], r["sample_id"], r["phone_index"])
                   for r in scored)  # fmt: skip
    if seen and max(seen.values()) > 1:
        raise SystemExit(f"hàng dự đoán bị trùng, ví dụ {seen.most_common(1)[0]}")
    sids = {r["sample_id"] for r in scored}
    return {
        "meta": meta,
        "synthetic": synthetic,
        "present": present,
        "rows": scored,
        "per": [r | {"seed": int(r["seed"])} for r in per if r["sample_id"] in sids],
        "calibration": calibration,
        "row_counts": {"by_label_source": dict(sources), "masked": len(rows) - len(scored)},
    }


def fallback_counts(calibration: list[dict]) -> dict[tuple, list[int]]:
    """(stage, system, op) -> các seed dùng luật fallback."""
    out = defaultdict(list)
    for r in calibration:
        if int(r["fallback_used"]):
            out[r["stage"], r["system"], r["op"]].append(int(r["seed"]))
    return {k: sorted(v) for k, v in out.items()}


def check_same_units(groups: dict[tuple, list[dict]], what: str, key) -> None:
    """Mọi ô (nấc, hệ, seed, OP) phải có đúng cùng một tập hàng `key`; khác thì dừng."""
    sets = {cell: {key(r) for r in rows} for cell, rows in groups.items()}
    if not sets:
        return
    ref_cell = next(iter(sets))
    for cell, s in sets.items():
        if s != sets[ref_cell]:
            raise SystemExit(f"tập {what} khác nhau giữa {ref_cell} và {cell} "
                             f"({len(s ^ sets[ref_cell])} phần tử): không so theo cặp được")  # fmt: skip


def calibrated(rows: list[dict]) -> bool:
    """False khi seed này không fit được calibration: mọi quyết định là not_evaluated."""
    return any(r["decision"] not in ("not_evaluated", "missing_prediction") for r in rows)


def paired_difference(after: dict, before: dict, seeds: list[int], key: str, tm) -> dict:
    """Trung bình qua seed của (sau - trước), chỉ trên các seed có chỉ số này ở cả hai nấc."""
    d = [after[s][key] - before[s][key] for s in seeds]
    d = [x for x in d if np.isfinite(x[0])]
    if not d:
        return {"point": float("nan"), "ci95": [float("nan")] * 2, "n_seeds": 0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # lượt mà mọi seed đều nan
        return tm.summarise_draws(np.nanmean(np.vstack(d), 0)) | {"n_seeds": len(d)}


def evaluate(res: dict, tm, n_boot: int = 1000, modes: tuple[str, ...] = MODES) -> dict:
    """Chỉ số của mọi ô và chênh lệch theo cặp, cho từng kiểu bootstrap."""
    phones, pers = defaultdict(list), defaultdict(list)
    for r in res["rows"]:
        phones[r["stage"], r["system"], r["seed"], r["op"]].append(r)
    for r in res["per"]:
        pers[r["stage"], r["system"], r["seed"]].append(r)
    check_same_units(phones, "âm vị", lambda r: (r["sample_id"], r["phone_index"], r["label"]))
    check_same_units(pers, "câu tính PER", lambda r: (r["sample_id"], str(r["N"])))

    speaker = {r["sample_id"]: r["speaker_id"] for r in res["rows"]}
    sids = sorted(speaker)
    unit = {s: i for i, s in enumerate(sids)}
    fallback = fallback_counts(res["calibration"])
    first = next(iter(phones.values()))
    out = {
        "test": {
            "n_utterances": len(sids),
            "n_speakers": len(set(speaker.values())),
            "speakers": sorted(set(speaker.values())),
            "n_phones": len(first),
            "n_errors": sum(r["label"] != "correct" for r in first),
            "n_utterances_per": len({r["sample_id"] for r in res["per"]}),
        },
        "n_boot": n_boot, "bootstrap_seed": 20261215, "cells": [], "paired": [],
    }  # fmt: skip
    draws: dict[tuple, dict[int, dict]] = {}
    for mode in modes:
        ww = tm.bootstrap_weights([speaker[s] for s in sids], n_boot, mode=mode)
        for (stage, system, seed, op), rows in sorted(phones.items()):
            m = tm.phone_metrics(rows, ww, unit)
            if not calibrated(rows):
                m |= {k: np.full(len(ww), np.nan) for k in m if k not in ("roc_auc", "pr_auc")}
            if (stage, system, seed) in pers:
                m["per"] = tm.per_metric(pers[stage, system, seed], ww, unit)
            draws.setdefault((mode, stage, system, op), {})[seed] = m
    for stage, system in sorted({k[1:3] for k in draws}, key=lambda c: CELLS.index(c)):
        for op in hc.OPS:
            cell = {"stage": stage, "system": system, "op": op}
            seeds = sorted(draws.get((modes[0], stage, system, op), {}))
            cell |= {"seeds": seeds, "missing_seeds": [s for s in hc.SEEDS if s not in seeds],
                     "fallback_seeds": fallback.get((stage, system, op), [])}  # fmt: skip
            cell["uncalibrated_seeds"] = [s for s in seeds
                                          if not calibrated(phones[stage, system, s, op])]
            for mode in modes if seeds else ():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # chỉ số không có ở mọi seed
                    cell[mode] = tm.seed_pooled(list(draws[mode, stage, system, op].values()))
            out["cells"].append(cell)
    for after, before in PAIRS:
        for op in hc.OPS:
            a, b = (draws.get((modes[0], *c, op), {}) for c in (after, before))
            seeds = sorted(set(a) & set(b))
            if not seeds:
                continue
            row = {"after": list(after), "before": list(before), "op": op, "seeds": seeds}
            for mode in modes:
                a, b = draws[mode, *after, op], draws[mode, *before, op]
                keys = set.intersection(*(set(d[s]) for d in (a, b) for s in seeds))
                row[mode] = {k: paired_difference(a, b, seeds, k, tm) for k in sorted(keys)}
            out["paired"].append(row)
    return out


# ---- xuất bảng --------------------------------------------------------------------------------


def num(x: float | None, digits: int = 3) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def with_ci(c: dict | None, digits: int = 3) -> str:
    if c is None or not np.isfinite(c["point"]):
        return "—"
    return f"{num(c['point'], digits)} [{num(c['ci95'][0], digits)}; {num(c['ci95'][1], digits)}]"


def seed_note(cell: dict) -> str:
    n = f"{len(cell['seeds'])}/{len(hc.SEEDS)}"
    miss = ", ".join(map(str, cell["missing_seeds"]))
    return n + (f" (thiếu {miss})" if miss else "")


def placeholder(meta: dict, stage: str) -> str:
    """Ô trống vì chưa có nhãn, hay vì có nhãn rồi nhưng chưa chạy nấc đó trên Colab."""
    gate = {"1": "stage1_metrics", "2": "stage2", "3": "stage3"}[stage[5]]
    on = meta.get("gates", {}).get(gate, {}).get("enabled", False)
    return AWAIT_RUN if on else AWAIT_LABELS


def markdown(ev: dict | None, res: dict, mode: str) -> str:
    head = "| Nấc | Hệ | OP | " + " | ".join(t for _, t in TABLE) + " | Seed |"
    lines = [head, "|" + "---|" * (len(TABLE) + 4)]
    cells = {(c["stage"], c["system"], c["op"]): c for c in ev["cells"]} if ev else {}
    notes = []
    for stage, system in CELLS:
        for op in hc.OPS:
            c = cells.get((stage, system, op))
            if not c or not c["seeds"]:
                fill = " | ".join([placeholder(res["meta"], stage)] * len(TABLE))
                lines.append(f"| {stage} | {system} | {op} | {fill} | 0/{len(hc.SEEDS)} |")
                continue
            vals = []
            for key, _ in TABLE:
                m = c[mode].get(key)
                txt = with_ci(m, 2 if key == "per" else 3)
                if m and 0 < m["seeds"]["n"] < len(c["seeds"]):
                    txt += f" ({m['seeds']['n']} seed)"
                vals.append(txt)
            mark = ""
            if c["uncalibrated_seeds"]:
                notes.append(f"({len(notes) + 1}) {stage} / {system} / {op}: seed "
                             f"{', '.join(map(str, c['uncalibrated_seeds']))} không fit được "
                             "calibration, nên không có F1, FRR, coverage, ECE.")  # fmt: skip
                mark = f" ({len(notes)})"
            if c["fallback_seeds"]:
                notes.append(f"({len(notes) + 1}) {stage} / {system} / {op}: "
                             f"{len(c['fallback_seeds'])}/{len(c['seeds'])} seed dùng luật fallback "
                             f"OP2 ({', '.join(map(str, c['fallback_seeds']))}). Các seed này "
                             "không có ECE. " + (
                                 "Coverage = 1 theo định nghĩa." if "directmd" in system else
                                 "Coverage có thể < 1: M4 vẫn trả `uncertain` khi điểm số mâu "
                                 "thuẫn với chuỗi CTC."))  # fmt: skip
                mark += f" ({len(notes)})"
            lines.append(f"| {stage} | {system} | {op}{mark} | " + " | ".join(vals)
                         + f" | {seed_note(c)} |")  # fmt: skip
    return "\n".join(lines + ([""] + [f"{n}  " for n in notes] if notes else []))


def paired_markdown(ev: dict, mode: str) -> str:
    keys = [k for k, _ in TABLE]
    lines = ["| Sau − trước | OP | " + " | ".join(f"Δ {t}" for _, t in TABLE) + " | Seed chung |",
             "|" + "---|" * (len(TABLE) + 3)]  # fmt: skip
    for r in ev["paired"]:
        name = f"{'/'.join(r['after'])} − {'/'.join(r['before'])}"
        vals = [with_ci(r[mode].get(k), 2 if k == "per" else 3)
                + (f" ({r[mode][k]['n_seeds']} seed)"
                   if 0 < r[mode].get(k, {"n_seeds": 0})["n_seeds"] < len(r["seeds"]) else "")
                for k in keys]  # fmt: skip
        lines.append(f"| {name} | {r['op']} | " + " | ".join(vals)
                     + f" | {', '.join(map(str, r['seeds']))} |")  # fmt: skip
    return "\n".join(lines)


def latex(ev: dict | None, res: dict, mode: str) -> str:
    """Bảng booktabs: điểm ước lượng, riêng FRR kèm CI 95%."""
    cells = {(c["stage"], c["system"], c["op"]): c for c in ev["cells"]} if ev else {}
    body = []
    for stage, system in CELLS:
        for op in hc.OPS:
            c = cells.get((stage, system, op))
            name = [x.replace("_", r"\_") for x in (stage, system)] + [op]
            if not c or not c["seeds"]:
                tag = placeholder(res["meta"], stage).replace("_", r"\_")
                body.append(" & ".join(name + [rf"\multicolumn{{{len(TABLE)}}}{{c}}{{{tag}}}"]))
                continue
            if c["fallback_seeds"]:
                name[2] += rf"$^{{\dagger {len(c['fallback_seeds'])}}}$"
            if c["missing_seeds"]:
                name[2] += rf"$^{{\ddagger {len(c['seeds'])}/{len(hc.SEEDS)}}}$"
            vals = []
            for key, _ in TABLE:
                m = c[mode].get(key)
                v = with_ci(m) if key == "forced_frr" else num(m and m["point"],
                                                              2 if key == "per" else 3)  # fmt: skip
                vals.append(v.replace("—", "--"))
            body.append(" & ".join(name + vals))
    cap = "HANU-Test. " + ("SYNTHETIC, not a result. " if res["synthetic"] else "")
    cap += (rf"FRR with 95\% bootstrap CI ({mode}). $\dagger n$: $n$ seeds use the OP2 fallback "
            r"threshold (no ECE; for DirectMD systems, coverage is 1 by construction). $\ddagger$: seeds available.")
    top = " & ".join(["Stage", "System", "OP"] + [t.replace("%", r"\%") for _, t in TABLE])
    return "\n".join([
        *(["% SYNTHETIC"] if res["synthetic"] else []),
        r"\begin{table}[t]", r"\centering\small", rf"\caption{{{cap}}}",
        rf"\begin{{tabular}}{{lll{'r' * len(TABLE)}}}", r"\toprule", top + r" \\", r"\midrule",
        *(b + r" \\" for b in body), r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ])  # fmt: skip


def long_rows(ev: dict, synthetic: bool, subset: str = "all") -> tuple[list[dict], list[dict]]:
    base = {"label_source": "SYNTHETIC" if synthetic else hc.HUMAN, "subset": subset}
    t, metrics, paired = ev["test"], [], []
    for c in ev["cells"]:
        if not c["seeds"]:
            metrics.append({**base, "stage": c["stage"], "system": c["system"],
                            "op": c["op"], "metric": "MISSING",
                            "missing_seeds": " ".join(map(str, c["missing_seeds"]))})  # fmt: skip
        for mode in [m for m in MODES if m in c]:
            for k, m in c[mode].items():
                metrics.append({
                    **base, "stage": c["stage"], "system": c["system"],
                    "op": c["op"], "metric": k, "bootstrap": mode, "point": m["point"],
                    "ci95_low": m["ci95"][0], "ci95_high": m["ci95"][1],
                    "seed_mean": m["seeds"]["mean"], "seed_std": m["seeds"]["std"],
                    "n_seeds": m["seeds"]["n"],
                    "missing_seeds": " ".join(map(str, c["missing_seeds"])),
                    "n_fallback_seeds": len(c["fallback_seeds"]),
                    "n_utterances": t["n_utterances_per"] if k == "per" else t["n_utterances"],
                    "n_speakers": t["n_speakers"], "n_phones": "" if k == "per" else t["n_phones"],
                })  # fmt: skip
    for r in ev["paired"]:
        for mode in [m for m in MODES if m in r]:
            for k, m in r[mode].items():
                paired.append({
                    **base, "after": "/".join(r["after"]),
                    "before": "/".join(r["before"]), "op": r["op"], "metric": k,
                    "bootstrap": mode, "difference": m["point"], "ci95_low": m["ci95"][0],
                    "ci95_high": m["ci95"][1], "seeds": " ".join(map(str, r["seeds"])),
                    "n_seeds": m["n_seeds"],
                })  # fmt: skip
    return metrics, paired


def guard_out(out: Path, synthetic: bool) -> None:
    if synthetic and RESULTS.parent.resolve() in (out.resolve(), *out.resolve().parents):
        raise SystemExit("không ghi kết quả synthetic vào results/: chọn --out khác")


def run(zip_path: Path, out: Path, asa_dir: Path = DEFAULT_ASA, n_boot: int = 1000,
        allow_synthetic: bool = False) -> dict:  # fmt: skip
    res = load_results(zip_path, allow_synthetic)
    guard_out(out, res["synthetic"])
    tm = asa_module("tier2_metrics", asa_dir)
    ev = evaluate(res, tm, n_boot) if res["rows"] else None
    task_of = {r["sample_id"]: r["sample_id"].split("_")[1] for r in res["rows"]}
    by_task = {t: evaluate(res | {k: [r for r in res[k] if task_of[r["sample_id"]] == t]
                                  for k in ("rows", "per")}, tm, n_boot, ("cluster",))
               for t in sorted(set(task_of.values()))}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    pre = "SYNTHETIC_" if res["synthetic"] else ""
    status = {
        "status": "synthetic_smoke" if res["synthetic"] else "evaluated" if ev else
                  "awaiting_labels",
        "input": zip_path.name, "run_meta": res["meta"], "row_counts": res["row_counts"],
        "stages_with_predictions": [list(p) for p in res["present"]],
        "test": ev["test"] if ev else None,
        "fallback_op2_seeds": {"/".join(k): v
                               for k, v in fallback_counts(res["calibration"]).items()},
    }  # fmt: skip
    hc.dump_json(out / f"{pre}evaluation_status.json", status)

    md = ["# SYNTHETIC: chỉ thử pipeline, không phải kết quả" if res["synthetic"]
          else "# Kết quả trên HANU-Test", "",
          "File do `evaluate_hanu_local.py` sinh. Không sửa tay.", ""]  # fmt: skip
    if ev:
        t = ev["test"]
        md += [f"Tập chấm: {t['n_utterances']} câu, {t['n_speakers']} người nói, {t['n_phones']} "
               f"âm vị, {t['n_errors']} lỗi. PER trên {t['n_utterances_per']} câu không có `<unk>`. "
               f"Âm bị che `<unk>`, không chấm: {res['row_counts']['masked']} hàng dự đoán. "
               f"Bootstrap B = {n_boot}.", ""]  # fmt: skip
        for mode in MODES:
            md += [f"## Bảng chính, CI bootstrap `{mode}`", "", markdown(ev, res, mode), ""]
        for mode in MODES:
            md += [f"## Chênh lệch theo cặp, CI bootstrap `{mode}`", "",
                   paired_markdown(ev, mode), ""]  # fmt: skip
        for task, e in by_task.items():
            t = e["test"]
            md += [f"## Riêng bài {task}, CI bootstrap `cluster`", "",
                   f"{t['n_utterances']} câu, {t['n_speakers']} người nói, {t['n_phones']} âm vị, "
                   f"{t['n_errors']} lỗi.", "", markdown(e, res, "cluster"), ""]  # fmt: skip
        hc.dump_json(out / f"{pre}evaluation.json",
                     {"label_source": "SYNTHETIC" if res["synthetic"] else hc.HUMAN, **ev,
                      "by_task": by_task})  # fmt: skip
        metrics, paired = long_rows(ev, res["synthetic"])
        for task, e in by_task.items():
            for total, part in zip((metrics, paired), long_rows(e, res["synthetic"], task)):
                total += part
        hc.write_csv(out / f"{pre}evaluation.csv", metrics, tuple(
            dict.fromkeys(k for r in metrics for k in r)))  # fmt: skip
        if paired:
            hc.write_csv(out / f"{pre}evaluation_paired.csv", paired, tuple(paired[0]))
    else:
        md += ["Chưa có nhãn người trên HANU-Test nên không tính chỉ số nào.", "",
               markdown(None, res, MODES[0]), ""]  # fmt: skip
    for stage, why in res["meta"].get("stages_skipped", {}).items():
        md.append(f"- Không chạy {stage}: {why}")
    (out / f"{pre}evaluation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / f"{pre}evaluation.tex").write_text(
        "\n".join(latex(ev, res, m) for m in (MODES if ev else MODES[:1])), encoding="utf-8")

    print(f"trạng thái: {status['status']}; hàng dự đoán theo nguồn nhãn: "
          f"{res['row_counts']['by_label_source']}")  # fmt: skip
    if ev:
        t = ev["test"]
        print(f"mọi chỉ số MDD: {t['n_utterances']} câu, {t['n_speakers']} người nói, "
              f"{t['n_phones']} âm vị; PER: {t['n_utterances_per']} câu")  # fmt: skip
        for task, e in by_task.items():
            print(f"  bài {task}: {e['test']['n_utterances']} câu, {e['test']['n_speakers']} người nói")
        for c in ev["cells"]:
            print(f"  {c['stage']}/{c['system']}/{c['op']}: seed {seed_note(c)}, "
                  f"fallback {len(c['fallback_seeds'])}")  # fmt: skip
    else:
        print(f"chưa có nhãn người: mọi ô ghi {AWAIT_LABELS}")
    return {"status": status, "evaluation": ev}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_zip", type=Path)
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--asa-dir", type=Path, default=DEFAULT_ASA)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--allow-synthetic", action="store_true")
    a = ap.parse_args()
    if not a.results_zip.is_file():
        ap.error(f"không thấy {a.results_zip}: tải hanu_colab_results.zip từ Drive về trước")
    run(a.results_zip, a.out, a.asa_dir, a.n_boot, a.allow_synthetic)


if __name__ == "__main__":
    main()

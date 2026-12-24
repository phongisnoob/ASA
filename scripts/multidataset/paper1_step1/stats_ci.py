"""Bước 1, thống kê (2/2): bootstrap CI 95% (B = 1000) cho các bảng mới chỉ có mean ± SD.

    ASA_DIR=<repo ASA> <venv>/python scripts/multidataset/paper1_step1/stats_ci.py {02|06|04|05|patch} SCORES [--n-boot 1000]

SCORES là thư mục stats_regen.py đã ghi. Script từ chối chạy nếu gate_*.json có dòng không khớp.
02, 05, 06 ghi vào docs/reports/paper1_tier2/; 04 và patch ghi vào SCORES/lead_patch/.
Đơn vị lấy mẫu là câu (sample_id). `stratified`: lấy lại câu trong từng người nói; `cluster`: lấy lại
cả người nói. Mọi hệ trong một bảng dùng chung lượt lấy mẫu (paired). Mỗi lượt: trung bình chỉ số
qua các seed/checkpoint, như tier2_metrics.seed_pooled. GMU có 1 đoạn/người nói nên `stratified`
suy biến (mọi trọng số bằng 1): chỉ có `cluster`.
"""  # noqa: E501

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(os.environ["ASA_DIR"]) / "scripts/multidataset"))
import tier2_metrics as tm  # noqa: E402
import tier2_report as tr  # noqa: E402

RESULTS = Path(__file__).resolve().parents[3] / "docs/reports/paper1_tier2"
WHAT, SCORES = sys.argv[1], Path(sys.argv[2]).resolve()
B = int(sys.argv[sys.argv.index("--n-boot") + 1]) if "--n-boot" in sys.argv else 1000
PATCH = SCORES / "lead_patch"


def check_gate(*groups: str) -> dict:
    out = {}
    for g in groups:
        d = json.loads((SCORES / f"gate_{g}.json").read_text(encoding="utf-8"))
        if d["mismatches"]:
            raise SystemExit(f"gate {g}: {len(d['mismatches'])} giá trị không khớp bảng gốc")
        out[g] = f"{d['checked']}/{d['checked']}"
    return out


def draws(folder: Path, sids: list[str], ww: np.ndarray) -> dict:
    """{"OP1"|"OP2"|"PER": {metric: [checkpoint x (B + 1)]}}"""
    unit = {s: i for i, s in enumerate(sids)}
    phones, per = tr.read_csv(folder / "phones.csv"), tr.read_csv(folder / "per_counts.csv")
    out: dict = {}
    for op in sorted({r["op"] for r in phones}):
        seeds = sorted({r["seed"] for r in phones})
        ms = [tm.phone_metrics([r for r in phones if r["op"] == op and r["seed"] == s], ww, unit)
              for s in seeds]  # fmt: skip
        # ECE chỉ có khi calibrator được chọn cho ra xác suất: n_checkpoints ghi số checkpoint có.
        out[op] = {k: np.vstack([m[k] for m in ms if k in m]) for k in sorted(set().union(*ms))}
    if per:
        out["PER"] = {"per": np.vstack([
            tm.per_metric([r for r in per if r["seed"] == s], ww, unit)
            for s in sorted({r["seed"] for r in per})])}  # fmt: skip
    return out


def summary(d: np.ndarray) -> dict:
    """Điểm, CI của trung bình qua checkpoint, và SD tổng thể (cách tính của bảng gốc)."""
    return {**tm.summarise_draws(d.mean(0)), "sd_checkpoints": float(d[:, 0].std()),
            "n_checkpoints": len(d)}  # fmt: skip


def bootstrap(folders: dict[str, Path], pairs: list[tuple[str, str]], modes: tuple[str, ...]):
    speaker: dict[str, str] = {}
    ids = {}
    for name, f in folders.items():
        rows = tr.read_csv(f / "per_counts.csv") or tr.read_csv(f / "phones.csv")
        speaker.update({r["sample_id"]: r["speaker_id"].split(":")[-1] for r in rows})
        ids[name] = {r["sample_id"] for r in rows}
    assert len({frozenset(v) for v in ids.values()}) == 1, "các hệ phải cùng tập câu"
    sids = sorted(speaker)
    out: dict = {"n_utterances": len(sids), "n_speakers": len(set(speaker.values())),
                 "systems": {n: {} for n in folders}, "paired": {}}  # fmt: skip
    for mode in modes:
        ww = tm.bootstrap_weights([speaker[s] for s in sids], B, 20261215, mode)
        d = {n: draws(f, sids, ww) for n, f in folders.items()}
        for n, ops in d.items():
            out["systems"][n][mode] = {op: {k: summary(v) for k, v in m.items()}
                                       for op, m in ops.items()}  # fmt: skip
        for a, b in pairs:
            cell = {}
            for op in d[a]:
                cell[op] = {k: tm.summarise_draws(d[a][op][k].mean(0) - d[b][op][k].mean(0))
                            for k in d[a][op] if k in d[b].get(op, {})}  # fmt: skip
            out["paired"].setdefault(f"{a} - {b}", {})[mode] = cell
    return out


def meta(gates: dict, note: str = "") -> dict:
    return {"n_boot": B, "bootstrap_seed": 20261215, "gate_vs_published": gates, "note": note}


def cell(x: dict | None, d: int = 3) -> str:
    if not x:
        return "—"
    lo, hi = x["ci95"]
    return f"{x['point']:.{d}f} [{lo:.{d}f}; {hi:.{d}f}]"


COLS = (("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("Forced F1", "forced_f1"),
        ("Forced FRR", "forced_frr"), ("Sel. F1", "selective_f1"), ("Coverage", "coverage"),
        ("ECE", "ece"))  # fmt: skip


def table(res: dict, mode: str, part: str = "systems") -> list[str]:
    lines = ["| Hệ | OP | PER % | " + " | ".join(c for c, _ in COLS) + " |", "|" + "---|" * 10]
    for n, modes in res[part].items():
        ops = modes[mode]
        per = cell(ops.get("PER", {}).get("per"), 2)
        for op in ("OP1", "OP2"):
            if op in ops:
                lines.append(f"| {n} | {op} | {per} | "
                             + " | ".join(cell(ops[op].get(k)) for _, k in COLS) + " |")  # fmt: skip  # noqa: E501
        if "OP1" not in ops:
            lines.append(f"| {n} | — | {per} |" + " — |" * len(COLS))
    return lines


def write(base: Path, title: str, info: dict, tables: dict[str, dict]) -> None:
    tr.dump(base.with_suffix(".json"), {"meta": info, "tables": tables})
    lines = [f"# {title}", "", f"B = {B}; {info['note']}", ""]
    for name, res in tables.items():
        for mode in next(iter(res["systems"].values())):
            lines += [f"## {name}: {mode} ({res['n_utterances']} câu, {res['n_speakers']} người nói)",  # noqa: E501
                      "", *table(res, mode), ""]  # fmt: skip
            if res["paired"]:
                lines += [f"Hiệu paired, {mode}:", "", *table(res, mode, "paired"), ""]
    base.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


GMU_NOTE = "GMU: 1 đoạn/người nói nên chỉ bootstrap cluster theo người nói (= theo đoạn). "


def gaps_05() -> None:
    """PR-AUC của insertion + hiệu paired l1_refit - vn_loso, từ records.csv (đọc theo dòng)."""
    published = json.loads((RESULTS / "ws5_insertion_multil1/insertion_multil1.json").read_text(
        encoding="utf-8"))["metrics"]  # fmt: skip
    rec = Path(os.environ["ASA_DIR"]) / ".tmp/tier2/ws5/report/records.csv"
    data: dict = {}
    spk = {}
    with rec.open(encoding="utf-8", newline="") as s:
        for r in csv.DictReader(s):
            data.setdefault((r["config"], r["l1"], r["seed"]), []).append(
                (r["sample_id"], int(r["y"]), float(r["score"]), int(r["flag"]))
            )
            spk[r["sample_id"]] = r["speaker_id"]
    l1s = {k[1] for k in data}
    out: dict = {}
    gate = []
    for group in published:
        keep = sorted(l1s - {"EpaDB-test"}) if group == "pooled_l2arctic" else [group]
        sids = sorted({r[0] for k, v in data.items() if k[1] in keep for r in v})
        unit = {s: i for i, s in enumerate(sids)}
        ww = tm.bootstrap_weights([spk[s] for s in sids], B, 20261215, "cluster")
        pooled = {}
        out[group] = {}
        for cfg, pub in published[group].items():
            per_seed: dict[str, list] = {"roc_auc": [], "pr_auc": [], "forced_f1": []}
            for seed in sorted({k[2] for k in data}):
                rows = [r for l1 in keep for r in data[(cfg, l1, seed)]]
                u = np.array([unit[r[0]] for r in rows])
                y, sc, f = (np.array([r[i] for r in rows], float) for i in (1, 2, 3))
                k = np.zeros((len(sids), 3))
                np.add.at(k, u, np.column_stack([y * f, (1 - y) * f, y * (1 - f)]))
                t = ww @ k
                with np.errstate(divide="ignore", invalid="ignore"):
                    per_seed["forced_f1"].append(2 * t[:, 0] / (2 * t[:, 0] + t[:, 1] + t[:, 2]))
                auc = np.array([tm.weighted_auc(y, sc, w[u]) for w in ww])
                per_seed["roc_auc"].append(auc[:, 0])
                per_seed["pr_auc"].append(auc[:, 1])
            pooled[cfg] = {m: np.nanmean(np.vstack(v), 0) for m, v in per_seed.items()}
            c = {m: tm.summarise_draws(v) for m, v in pooled[cfg].items()}
            for m, v in c.items():
                gate.append(np.allclose([v["point"], *v["ci95"]],
                                        [pub[m]["point"], *pub[m]["ci95"]], atol=1e-6))  # fmt: skip
            rate = pub["n_positive"] / pub["n_gaps"]
            out[group][cfg] = {**c, "n_gaps": pub["n_gaps"], "n_positive": pub["n_positive"],
                               "n_speakers": pub["n_speakers"], "chance_pr_auc": rate,
                               "pr_auc_over_chance": c["pr_auc"]["point"] / rate}  # fmt: skip
        out[group]["l1_refit - vn_loso"] = {
            m: tm.summarise_draws(pooled["l1_refit"][m] - pooled["vn_loso"][m])
            for m in pooled["vn_loso"]}  # fmt: skip
        print(group, {c: cell(v["pr_auc"]) for c, v in out[group].items()}, flush=True)
    print(f"gate 05: {sum(gate)}/{len(gate)} (điểm và CI) khớp insertion_multil1.json")
    if not all(gate):
        raise SystemExit(1)
    tr.dump(RESULTS / "ws5_insertion_multil1/insertion_pr_auc_ci.json", {
        "meta": {**meta({"insertion_multil1.json": f"{sum(gate)}/{len(gate)}"}),
                 "mode": "cluster", "chance_pr_auc": "n_positive / n_gaps"}, "tables": out})  # fmt: skip  # noqa: E501


def patch() -> None:
    """PR-AUC đã có trong JSON cũ của 01 và 04 nhưng chưa được đưa vào báo cáo."""
    out = {}
    for rel in (
        "ws1_l2arctic_6spk/l2arctic_6spk.json",
        "ws1_l2arctic_6spk/l2arctic_6spk_std900.json",
        "ws4_ablation/ablation_eval600.json",
        "ws4_ablation/directmd_oof_eval600.json",
        "ws4_ablation/ablation_epadb_test.json",
        "ws4_ablation/directmd_oof_epadb_test.json",
    ):
        res = json.loads((RESULTS / rel).read_text(encoding="utf-8"))
        out[rel] = {n: {k: {"json_key": [n, "all", k, "pr_auc"], **r["all"][k]["pr_auc"]}
                        for k in ("OP1", "OP2", "gaps") if "pr_auc" in r["all"].get(k, {})}
                    for n, r in res.items()}  # fmt: skip
        for n, ops in out[rel].items():
            print(rel.split("/")[-1], n, {k: cell(v) for k, v in ops.items()})
    tr.dump(PATCH / "pr_auc_existing_01_04.json", out)


def main() -> None:
    both = ("stratified", "cluster")
    if WHAT == "02":
        g, tables = check_gate("zero_vn"), {}
        for key, name in (("B GMU", "B_gmu"), ("C so762 <2.0", "C_so762@2.0"),
                          ("C so762 <1.5", "C_so762@1.5"), ("D EpaDB test", "D_epadb"),
                          ("Buckeye", "buckeye")):  # fmt: skip
            tables[key] = bootstrap({"Zero-VN": SCORES / f"zero_vn__{name}"}, [],
                                    ("cluster",) if name == "B_gmu" else both)  # fmt: skip
        write(RESULTS / "ws2_external/external_bootstrap_ci", "02: bootstrap CI 95%",
              meta(g, GMU_NOTE + "Buckeye chỉ có 4 người nói: CI cluster yếu."), tables)  # fmt: skip  # noqa: E501
    elif WHAT == "06":
        g = check_gate("zero_vn", "gmu")
        gmu = {"7c19bf8": "7c19bf8__gmu_sentence", "joint_full": "joint_full__gmu_sentence",
               "l2arctic_all": "l2arctic_all__gmu_sentence", "Zero-VN": "zero_vn__B_gmu"}  # fmt: skip  # noqa: E501
        tables = {
            "l2arctic_all, câu và đoạn": bootstrap(
                {"câu": SCORES / "l2arctic_all__gmu_sentence",
                 "đoạn": SCORES / "l2arctic_all__gmu_paragraph"},
                [("câu", "đoạn")], ("cluster",)),
            "4 hệ, theo câu": bootstrap(
                {n: SCORES / f for n, f in gmu.items()},
                [(n, "Zero-VN") for n in gmu if n != "Zero-VN"], ("cluster",)),
        }  # fmt: skip
        write(RESULTS / "gmu_sentence/gmu_bootstrap_ci", "06: bootstrap CI 95% trên GMU",
              meta(g, GMU_NOTE + "7c19bf8: trung bình 12 checkpoint (4 fold LOSO x 3 seed), các hệ "
                   "khác 3 seed; CI chỉ tính độ bất định do chọn người nói test."), tables)  # fmt: skip  # noqa: E501
    elif WHAT == "04":
        g = check_gate("zero_vn", "trunk")
        res = bootstrap({"SharedTrunk v1": SCORES / "trunk__D_epadb",
                         "Zero-VN": SCORES / "zero_vn__D_epadb"},
                        [("SharedTrunk v1", "Zero-VN")], both)  # fmt: skip
        write(PATCH / "trunk_zero_vn_epadb_test_ci", "04: SharedTrunk v1 và Zero-VN trên EpaDB test",  # noqa: E501
              meta(g, "EpaDB test: 10 người nói."), {"EpaDB test": res})  # fmt: skip
    elif WHAT == "05":
        gaps_05()
    else:
        patch()


if __name__ == "__main__":
    main()

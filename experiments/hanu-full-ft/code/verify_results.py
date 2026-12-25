"""Đối chiếu mọi ô trong các khối <!-- AUTO:... --> của report/07-hanu-full-ft.md với results/.

Chỉ dùng thư viện chuẩn: python experiments/hanu-full-ft/code/verify_results.py
Thoát với mã 1 nếu có số không khớp.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def same(actual, expected, digits) -> bool:
    if isinstance(expected, tuple):
        return all(same(a, e, digits) for a, e in zip(actual, expected, strict=True))
    return abs(float(actual) - float(expected)) <= 0.5 * 10**-digits + 1e-9


AWAIT, AWAIT_LABELS = "[AWAITING_COLAB_RUN]", "[AWAITING_LABELS]"
FT_OPS = ("OP1", "OP2")
FT_METRICS = ("per", "roc_auc", "pr_auc", "forced_f1", "selective_f1", "coverage", "forced_frr", "ece")
FT_GROUPS = ("all", "a_coda", "b_cluster", "c_dental", "d_sibilant", "e_vowel")
FT_TEACHER = ("kept", "kept_error", "naive_error", "dual_uncertain", "directmd_uncertain", "agree")


def ft_ci(c: dict | None, star: bool = False) -> tuple:
    """Ô "điểm [lo; hi]": (các số phải có, có phải mang dấu * hay không)."""
    if not c or c["point"] is None:
        return [None], False
    lo, hi = c["ci95"]
    return [c["point"], lo, hi], star and None not in (lo, hi) and (lo > 0 or hi < 0)


def ft_ok(text: str, want) -> bool:
    """`want`: chuỗi phải khớp nguyên văn, hoặc (danh sách số, có dấu *). None là ô "—"."""
    if isinstance(want, str):
        return text == want
    values, star = want
    parts = re.findall(r"—|[-+]?\d+(?:\.\d+)?", text)
    if len(parts) != len(values) or ("*" in text) != star:
        return False
    return all(q == "—" if v is None else q != "—" and same(v, q, len(q.partition(".")[2]))
               for q, v in zip(parts, values, strict=True))


def ft_nums(*values) -> tuple:
    return list(values), False


def ft_expected(results: Path) -> dict[str, list]:
    """{khối: [bảng: [dòng: [ô]]]} đọc thẳng từ JSON. Khối đang chờ kết quả thì không có ở đây."""

    def read(name: str):
        path = results / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    inv, sp, e, a = map(read, ("hanu_inventory.json", "splits.json", "evaluation.json", "hanu_test_audit.json"))
    out: dict[str, list] = {}
    if inv:
        c, d, u = inv["corpus"], inv["audio"]["duration"], inv["usable"]
        out["inventory"] = [[[None, ft_nums(*v)] for v in (
            (c["speakers"], c["recordings"], d["total_h"]), (inv["pairing"]["pairs"],),
            (d["min_s"], d["median_s"], d["max_s"]),
            tuple(inv["speakers"][f"recordings_{k}"] for k in ("min", "median", "max")), (len(c["qc_flagged"]),),
            (sum(len(g["recordings"]) for g in inv["audio"]["identical_wav_samples"]["groups"]),),
            (inv["automatic_alignment"]["aligned_textgrids"],), (inv["automatic_alignment"]["canonical_phones"],),
            (u["recordings"], u["speakers"], u["hours"]), (inv["human_labels"]["in_dataset"],))]]
    if sp:
        out["splits"] = [[[f"HANU-{k.capitalize()}", *(ft_nums(sp["sizes"][k][x]) for x in (
            "speakers", "recordings", "segments", "hours")), ft_nums(100 * sp["sizes"][k]["hours_share"])]
            for k in ("train", "cal", "test")]]

    def main_rows(s: dict, mode: str) -> list:
        return [[c, op, *(ft_ci(x[op][mode].get(k)) for k in FT_METRICS)] for c, x in s["cells"].items() for op in FT_OPS]

    def paired_rows(s: dict, mode: str) -> list:
        return [[p.replace("-", " − "), op, *(ft_ci(x[op][mode].get(k), True) for k in FT_METRICS)]
                for p, x in s["paired"].items() for op in FT_OPS]

    if e:
        m, sets = e["run_meta"], e["sets"]
        have = list(dict.fromkeys(c for s in sets.values() for c in s["cells"]))
        seeds = {c: next(s["cells"][c]["seeds"] for s in sets.values() if c in s["cells"]) for c in have}
        out["run"] = [[[None, v] for v in (
            m["gpu"], m["dtype"], "; ".join(f"{c}: {', '.join(map(str, seeds[c]))}" for c in have),
            f"`{m['asa_commit'][:7]}`", m["created"])]]
        out["sets"] = [[[n, *(ft_nums(s[k]) for k in ("n_utterances", "n_speakers", "n_phones", "n_errors",
                         "n_utterances_per")), s["calibrated_on"], s["primary"]] for n, s in sets.items()]]
        for n, s in sets.items():
            out[n] = [t for t in (main_rows(s, s["primary"]), paired_rows(s, s["primary"])) if t]

        def fallback(c: dict | None) -> str:
            return "—" if not c else "; ".join([f"{len(c[1]['fallback'])}/{c[1]['n_fits']}", *c[1]["fallback"]])

        out["calibration"] = [[[n, op, *(fallback((c, s["cells"][c][op]) if c in s["cells"] else None) for c in have),
                                *(ft_nums(100 * s["cells"][c][op]["ece_phone_share"] if c in s["cells"] else None)
                                  for c in have)] for n, s in sets.items() for op in FT_OPS]]
        out["training"] = [[[t["config"], str(t["seed"]), f"{t['picked']}/{t['epochs']}", *(ft_nums(t[k]) for k in (
            "cal_pseudo_loss", "val_real_roc_auc", "val_real_per"))] for t in e["training"]]]
        out["compute"] = [[[t["config"], t["gpu"], *(ft_nums(t[k]) for k in (
            "params_m", "trainable_m", "ms_3s", "ms_10s", "infer_vram_mb", "train_vram_mb")),
            ft_nums(None if t["train_wall_s"] is None else t["train_wall_s"] / 60)] for t in e["compute"]]]
    if a:
        x = a["audit"]
        for block, key in (("audit_flag", "flag_rate"), ("audit_uncertain", "uncertain_rate")):
            out[block] = [[[None, op, ft_nums(x["groups"][g]["n_phones"]), *(ft_ci(c[op][g][key]) for c in
                            x["configs"].values())] for g in FT_GROUPS for op in FT_OPS]]
        out["audit_agreement"] = [[[None, op, *(ft_ci(p[op][g]) for p in x["agreement"].values())]
                                   for g in FT_GROUPS for op in FT_OPS]]
        out["teacher"] = [[[n, None, ft_nums(by[g]["n_phones"]), *(ft_ci(by[g][k]) for k in FT_TEACHER)]
                           for n, by in a["teacher"].items() for g in FT_GROUPS]]
        g = a["gold"]
        if g and g["metrics"]:
            s, f = g["metrics"], g["files"]
            out["gold"] = [t for t in (
                [[ft_nums(v) for v in (len(f["files"]), len(f["identical_to_start"]), s["n_utterances"], s["n_speakers"],
                                       s["n_phones"], s["n_errors"], f["uncertain_phones"])]],
                main_rows(s, s["primary"]), paired_rows(s, s["primary"]),
                [[None, c, op, ft_nums(t["n_phones"]), ft_nums(t["n_errors"]), *(ft_ci(x[op]["cluster"].get(k)) for k in (
                    "roc_auc", "pr_auc", "forced_f1", "forced_frr"))]
                 for t in g["groups"].values() for c, x in t["cells"].items() for op in FT_OPS]) if t]
        if g and g["iaa"]:
            k = g["iaa"]["agreement"]
            out["iaa"] = [[[None, ft_ci(k[t]), ft_nums(k[t]["n_phones"] if k[t] else 0)] for t in (
                "detection", "diagnosis", "diagnosis_on_shared_errors")]]
    return out


def full_ft(results: Path, report: Path) -> tuple[int, list[str]]:
    """(số ô đã kiểm, các ô sai) của report 07-hanu-full-ft so với thư mục `results`."""
    text = report.read_text(encoding="utf-8")
    want, n, bad = ft_expected(results), 0, []
    blocks = re.findall(r"<!-- AUTO:(\w+) -->\n(.*?)<!-- /AUTO -->", text, flags=re.S)
    for name in want.keys() - {b for b, _ in blocks}:
        n, bad = n + 1, [*bad, f"KHÔNG KHỚP report 07-hanu-full-ft: thiếu khối {name}"]
    for name, body in blocks:
        got = [[[c.strip() for c in row.strip("|").split("|")] for row in t.splitlines()[2:]]
               for t in re.findall(r"(?:^\|.*\n)+", body, flags=re.M)]  # bỏ dòng đầu cột và dòng gạch
        where = f"report 07-hanu-full-ft, khối {name}"
        if name in ("summary", "findings"):
            n += 1
            if (AWAIT in body) == ("sets" in want):
                bad.append(f"KHÔNG KHỚP {where}: trạng thái chờ kết quả không đúng với results/")
            continue
        if name not in want:  # chưa có kết quả: chỉ được có placeholder
            for row in [r for t in got for r in t] or [[body.strip()]]:
                n += 1
                cells = [c in (f"`{AWAIT}`", f"`{AWAIT_LABELS}`") for c in row]
                if not any(cells) or not all(cells[cells.index(True):]) or any(
                        re.search(r"\d[.,]\d", c) for c in row[: cells.index(True)]):
                    bad.append(f"KHÔNG KHỚP {where}: chưa có kết quả nhưng ô không còn là placeholder: {row}")
            continue
        n += 1
        if [[len(r) for r in t] for t in got] != [[len(r) for r in t] for t in want[name]]:
            bad.append(f"KHÔNG KHỚP {where}: số bảng, dòng hoặc cột khác results/")
            continue
        for row, ref in ((r, w) for t, ts in zip(got, want[name], strict=True) for r, w in zip(t, ts, strict=True)):
            for cell_text, w in zip(row, ref, strict=True):
                if w is None:  # nhãn dòng
                    continue
                n += 1
                if not ft_ok(cell_text, w):
                    bad.append(f"KHÔNG KHỚP {where}: {' / '.join(row[:2])}: ô bảng {cell_text}, results {w}")
    return n, bad


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    n, wrong = full_ft(R / "07-hanu-full-ft", ROOT / "report/07-hanu-full-ft.md")
    print("\n".join([*wrong, f"{n - len(wrong)}/{n} số trong báo cáo khớp results/"]))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())

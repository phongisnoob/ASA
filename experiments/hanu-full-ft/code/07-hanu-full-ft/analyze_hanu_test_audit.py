"""Audit HANU-Test theo 5 nhóm âm vị khó với người Việt.

    python analyze_hanu_test_audit.py COLAB_RAW_DIR --out DIR [--gold-labels DIR]

Thường chạy qua `run_post_colab.py`.

Không có `--gold-labels`: HANU chưa có nhãn người, nên chỉ mô tả hành vi của mô hình: tỷ lệ âm bị báo lỗi,
tỷ lệ `uncertain`, và mức trùng quyết định giữa các cấu hình. **Đây không phải tỷ lệ lỗi phát âm, và không
suy ra F1 hay FRR được.** Thêm thống kê nhãn giả của teacher trên HANU-Train và HANU-Cal.
CI 95%: bootstrap theo người nói, trung bình qua seed trong từng lượt.

`--gold-labels DIR`: thư mục TextGrid đã gán, tên `<mã người nói>_<bài>.TextGrid`, nhãn theo
`paper1_annot/package/HUONG_DAN.md`. DIR là thư mục chứa file, hoặc cả gói (dùng `annotated/`). Cần thư mục
`textgrids/` (bản khởi đầu) ở trong hoặc cạnh DIR. Âm vị canonical thứ k của file = `phone_index` k của bản
thu; chuỗi canonical phải khớp `phones.csv`, lệch thì dừng. Âm `*`/`err` không chấm. File giống hệt bản khởi
đầu không được coi là nhãn, và được liệt kê. Có thêm `annotated_first/` và `annotated_second/` thì tính κ.

Các nhóm chồng lên nhau (T trong "last" thuộc cả âm cuối và cụm phụ âm), không cộng được. Định nghĩa nhóm ở
`07-hanu-adaptation/vietnamese_error_analysis.py`.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import evaluate_full_ft_local as ev  # đặt trước: thêm 07-hanu-adaptation vào sys.path
import fullft_common as fc
import hanu_common as hc
import vietnamese_error_analysis as va
import ws6_human_iaa as ws6

sys.path.insert(0, str(ev.old.DEFAULT_ASA / "modules/m3/src"))
GROUPS = {"all": "Tất cả", **{g: va.GROUPS[g] for g in ("a_coda", "b_cluster", "c_dental", "d_sibilant", "e_vowel")}}
TEACHER = {"kept": "Giữ lại", "kept_error": "Lỗi giả trong phần giữ", "naive_error": "Lỗi giả khi không lọc",
           "dual_uncertain": "Dual-Path uncertain", "directmd_uncertain": "DirectMD uncertain",
           "agree": "Hai teacher cùng phía 0.5"}  # fmt: skip


def group_masks(unit) -> dict[str, np.ndarray]:
    masks = {g: np.zeros(len(unit.u), bool) for g in GROUPS}
    masks["all"][:] = True
    for a, b in zip(*(np.searchsorted(unit.u, np.arange(len(unit.sids)), side) for side in ("left", "right"))):
        canonical = [{"index": i, "word_index": w, "base_phone": p}
                     for i, w, p in zip(range(a, b), unit.word_index[a:b], unit.phone[a:b])]  # fmt: skip
        for i, gs in va.groups_of(canonical).items():
            for g in gs & GROUPS.keys():
                masks[g][i] = True
    return masks


@cache
def speaker_weights(names: tuple[str, ...], n_boot: int) -> np.ndarray:
    return ev.tm.bootstrap_weights(names, n_boot, fc.BOOT_SEED, "cluster")


def speaker_rate(spk: np.ndarray, pairs: list[tuple[np.ndarray, np.ndarray]], n_boot: int) -> dict:
    """Tỷ lệ sum(tử)/sum(mẫu), trung bình qua `pairs` (mỗi seed một cặp), CI bootstrap theo người nói."""
    names, code = np.unique(spk, return_inverse=True)
    w = speaker_weights(tuple(names), n_boot)
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        draws = [(w @ np.bincount(code, a, len(names))) / (w @ np.bincount(code, b, len(names))) for a, b in pairs]
        return ev.tm.summarise_draws(np.nanmean(np.vstack(draws), 0))


# ---- không cần nhãn -----------------------------------------------------------------------------


def unlabeled(data: dict, decisions: dict, n_boot: int) -> dict:
    unit = data["units"]["hanu_test"]
    masks = group_masks(unit)
    seeds = defaultdict(list)
    for c, s, name in sorted(data["logits"]):
        if name == "hanu_test":
            seeds[c].append(s)

    def rate(hit, m: np.ndarray, ss: list[int]) -> dict:
        return speaker_rate(unit.spk[m], [(hit(s)[m].astype(float), np.ones(m.sum())) for s in ss], n_boot)

    out = {"n_segments": len(unit.sids), "n_speakers": len(set(unit.speakers)), "n_phones": len(unit.u),
           "groups": {g: {"title": t, "n_phones": int(masks[g].sum())} for g, t in GROUPS.items()},
           "configs": {}, "agreement": {}}  # fmt: skip
    for c in [c for c in fc.CONFIGS if c in seeds]:
        out["configs"][c] = {op: {g: {
            "flag_rate": rate(lambda s: decisions[c, s, "hanu_test", op][0] == ev.ERR, m, seeds[c]),
            "uncertain_rate": rate(lambda s: decisions[c, s, "hanu_test", op][0] == ev.UNC, m, seeds[c]),
        } for g, m in masks.items()} for op in hc.OPS}  # fmt: skip
    for a, b in ev.PAIRS:
        common = sorted(set(seeds.get(a, [])) & set(seeds.get(b, [])))
        if common:
            out["agreement"][f"{a}-{b}"] = {op: {g: rate(
                lambda s: decisions[a, s, "hanu_test", op][0] == decisions[b, s, "hanu_test", op][0], m, common)
                for g, m in masks.items()} for op in hc.OPS}  # fmt: skip
    return out


def teacher(raw: Path, data: dict, n_boot: int) -> dict:
    """Nhãn giả trên HANU-Train/Cal: bao nhiêu được giữ, hai teacher có đồng ý không."""
    import pyarrow.parquet as pq

    cols = pq.read_table(raw / "hanu_teacher_scores.parquet", columns=[*fc.TEACHER_FIELDS]).to_pydict()
    cols = {k: np.array(cols[k], dtype=object) for k in cols if k != "heard"}
    out = {}
    for name in ("hanu_train", "hanu_cal"):
        at = cols["set"] == name
        if not at.any():
            continue
        t = {k: v[at] for k, v in cols.items()}
        have = set(t["sample_id"])
        unit = ev.Unit([u for u in data["utterances"][name] if u["sample_id"] in have], data["phones"])
        pos = {s: i for i, s in enumerate(unit.sids)}
        key = np.array([pos[s] for s in t["sample_id"]]) * 100_000 + t["phone_index"].astype(int)
        o = np.argsort(key)
        if not np.array_equal(key[o], unit.key):
            raise SystemExit(f"hanu_teacher_scores.parquet/{name}: tập âm vị khác phones.csv")
        t = {k: v[o] for k, v in t.items()}
        kept = np.array([str(x) not in ("None", "", "nan") for x in t["pseudo_filtered"]])
        wrong = np.array([k and float(x) == 1 for k, x in zip(kept, t["pseudo_filtered"])])
        one = np.ones(len(kept))
        dual, md = t["p_dual"].astype(float), t["p_directmd"].astype(float)
        stat = {"kept": (kept, one), "kept_error": (wrong, kept), "naive_error": (t["pseudo_naive"].astype(float), one),
                "dual_uncertain": (t["dual_uncertain"].astype(float), one),
                "directmd_uncertain": (t["directmd_uncertain"].astype(float), one),
                "agree": ((dual >= 0.5) == (md >= 0.5), one)}  # fmt: skip
        out[name] = {g: {"n_phones": int(m.sum()), **{
            k: speaker_rate(unit.spk[m], [(a[m].astype(float), b[m].astype(float))], n_boot)
            for k, (a, b) in stat.items()}} for g, m in group_masks(unit).items()}  # fmt: skip
    return out


# ---- nhãn người (WS6) ---------------------------------------------------------------------------

ARPABET = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y "
                    "Z ZH".split())  # fmt: skip


@dataclass
class Canonical:
    phone: str
    label: str  # C | S | D | U (không chắc)
    realized: str


@dataclass
class Annotation:
    canon: list[Canonical] = field(default_factory=list)
    insertions: list[tuple[int, str]] = field(default_factory=list)  # (sau âm canonical thứ mấy, âm hoặc <unk>)
    issues: list[str] = field(default_factory=list)


def read_annotation(path: Path) -> Annotation:
    """Đọc tầng `phones`. Viết lại `read_annotation` của ASA-platform `eval_paper1_annotations.py`."""
    from asa_m3.textgrid import parse_textgrid

    ann = Annotation()
    for iv in parse_textgrid(path.read_text(encoding="utf-8-sig"))["phones"]:
        parts = [p.strip() for p in iv.text.strip().split(",")]
        if len(parts) == 1:
            if parts[0].lower() not in ev.tm.SIL_TOKENS:
                parts = [parts[0], parts[0], "c"]
            else:
                continue
        cpl, ppl, tag = (parts + ["", ""])[:3]
        unsure, cpl, ppl, tag = ppl.endswith("*") or ppl.lower() == "err", cpl.upper(), ppl.rstrip("*").upper(), tag.lower()
        known = {"c": cpl in ARPABET, "s": cpl in ARPABET and (unsure or ppl in ARPABET),
                 "d": cpl in ARPABET and ppl == "SIL", "a": cpl == "SIL" and (unsure or ppl in ARPABET)}  # fmt: skip
        if len(parts) != 3 or not known.get(tag):
            ann.issues.append(f"{path.name} ở {iv.start:.2f} s: nhãn sai định dạng {iv.text!r}")
        elif tag == "a":
            ann.insertions.append((len(ann.canon) - 1, "<unk>" if unsure else ppl))
        else:
            label = "U" if unsure else "D" if tag == "d" else "C" if ppl == cpl else "S"
            ann.canon.append(Canonical(cpl, label, "" if tag == "d" else "<unk>" if unsure else ppl))
    return ann


def pair(a: Annotation, b: Annotation) -> tuple[list[tuple[int, int]], int]:
    if [c.phone for c in a.canon] != [c.phone for c in b.canon]:
        raise SystemExit("hai người gán nhãn có chuỗi âm vị canonical khác nhau trên cùng một file")
    return [(i, i) for i in range(len(a.canon))], 0


def logged_clean(base: Path) -> set[str]:
    """Bản thu được ghi "khong co loi" trong nhật ký gán nhãn."""
    path = base.parent / "nhat_ky.csv"
    if not path.is_file():
        return set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {r["file"] for r in csv.DictReader(f) if r["result"] == "khong co loi"}


def apply_gold(data: dict, folder: Path) -> tuple[dict, dict, Path]:
    """Bản sao của `data` có nhãn người trên HANU-Test, và thông tin về các file."""
    base = folder if (folder / "annotated").is_dir() or (folder / "textgrids").is_dir() else folder.parent
    labels = folder / "annotated" if (folder / "annotated").is_dir() else folder
    if not (base / "textgrids").is_dir():
        raise SystemExit(f"không thấy {base / 'textgrids'}: cần bản khởi đầu để biết file nào chưa được gán")
    unit = copy.copy(data["units"]["hanu_test"])
    recording = np.array([u["recording"] for u in unit.utts])[unit.u]
    unit.label = np.full(len(unit.u), "", dtype=object)
    info = {"files": [], "identical_to_start": [], "not_in_test": []}
    problems, realized = [], defaultdict(list)
    for path in sorted(labels.glob("*.TextGrid")):
        at = np.flatnonzero(recording == path.stem)
        start = base / "textgrids" / path.name
        if not len(at):
            info["not_in_test"].append(path.stem)
            continue
        if not start.is_file():
            problems.append(f"{path.name}: không có bản khởi đầu trong {start.parent}")
            continue
        if start.read_bytes() == path.read_bytes():
            info["identical_to_start"].append(path.stem)
            continue
        ann = read_annotation(path)
        problems += ann.issues
        if ann.issues:
            continue
        index = unit.index[at]
        got = [ann.canon[k].phone if k < len(ann.canon) else None for k in index]
        wrong = next((k for k, p, q in zip(index, got, unit.phone[at]) if p != q), None)
        if wrong is not None:
            problems.append(f"{path.name}: âm canonical thứ {wrong} khác phones.csv (có thể đã xóa hoặc sửa nhầm khoảng)")
            continue
        info["files"].append(path.stem)
        name = {"C": "correct", "S": "substitution", "D": "deletion", "U": ""}
        unit.label[at] = [name[ann.canon[k].label] for k in index]
        # Chuỗi nghe được của từng đoạn, để tính PER. Âm chêm đi theo âm canonical đứng trước.
        after = defaultdict(list)
        for gap, p in ann.insertions:
            after[max(gap, 0)].append((gap < 0, p))
        for i, k in zip(at, index):
            said = [ann.canon[k].realized] if ann.canon[k].realized else []
            realized[unit.sids[unit.u[i]]] += [p for b, p in after[k] if b] + said + [p for b, p in after[k] if not b]
    if problems:
        raise SystemExit("nhãn cần sửa trước khi chấm:\n- " + "\n- ".join(problems))
    clean = sorted(set(info["identical_to_start"]) & logged_clean(base))
    info["identical_but_logged_no_error"] = clean
    unit.label = unit.label.astype(str)
    unit.labelled, unit.err = unit.label != "", np.isin(unit.label, ("substitution", "deletion"))
    info["uncertain_phones"] = int((np.isin(recording, info["files"]) & ~unit.labelled).sum())
    return data | {"units": data["units"] | {"hanu_test": unit}, "refs": data["refs"] | dict(realized)}, info, base


def gold(data: dict, decisions: dict, calibration: list[dict], folder: Path, n_boot: int) -> dict:
    data, info, base = apply_gold(data, folder)
    out = {"files": info, "metrics": None, "groups": {}, "iaa": None}
    unit = data["units"]["hanu_test"]
    if unit.err.any() and (unit.labelled & ~unit.err).any():
        out["metrics"] = ev.evaluate_set(data, "hanu_test", decisions, calibration, n_boot)
        for g, m in group_masks(unit).items():
            if g != "all" and (m & unit.labelled & unit.err).any() and (m & unit.labelled & ~unit.err).any():
                out["groups"][g] = ev.evaluate_set(data, "hanu_test", decisions, calibration, n_boot, ("cluster",), m, False)
    if all((base / r).is_dir() for r in ws6.RATERS):
        ep = SimpleNamespace(read_annotation=read_annotation, pair=pair)
        raters, files = ws6.read_raters(base, list(ws6.RATERS), ep)
        issues = [x for d in raters.values() for a in d.values() for x in a.issues]
        if issues:
            raise SystemExit("nhãn cần sửa trước khi tính κ:\n- " + "\n- ".join(issues))
        if all(raters.values()):
            phones, pairing = ws6.common_phones(raters, ep)
            if phones:
                out["iaa"] = {"files": files, "pairing": pairing, "agreement": ws6.agreement(
                    ws6.table(phones), [p["speaker"] for p in phones], ev.tm, n_boot)}  # fmt: skip
    return out


# ---- xuất ---------------------------------------------------------------------------------------


def rate_table(a: dict, key: str) -> str:
    cs = list(a["configs"])
    return ev.table(["Nhóm", "OP", "Âm vị", *cs], [
        [GROUPS[g], op, a["groups"][g]["n_phones"], *(ev.text(a["configs"][c][op][g][key]) for c in cs)]
        for g in GROUPS for op in hc.OPS])  # fmt: skip


def agreement_table(a: dict) -> str:
    ps = list(a["agreement"])
    return ev.table(["Nhóm", "OP", *(p.replace("-", " và ") for p in ps)], [
        [GROUPS[g], op, *(ev.text(a["agreement"][p][op][g]) for p in ps)] for g in GROUPS for op in hc.OPS])  # fmt: skip


def teacher_table(t: dict) -> str:
    return ev.table(["Tập", "Nhóm", "Âm vị", *TEACHER.values()], [
        [name, GROUPS[g], r["n_phones"], *(ev.text(r[k]) for k in TEACHER)]
        for name, by in t.items() for g, r in by.items()])  # fmt: skip


GROUP_METRICS = (("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("forced_f1", "Forced F1"), ("forced_frr", "FRR"))


def gold_group_table(groups: dict) -> str:
    return ev.table(["Nhóm", "Cấu hình", "OP", "Âm có nhãn", "Lỗi", *(t for _, t in GROUP_METRICS)], [
        [GROUPS[g], c, op, s["n_phones"], s["n_errors"], *(ev.text(cell[op]["cluster"].get(k)) for k, _ in GROUP_METRICS)]
        for g, s in groups.items() for c, cell in s["cells"].items() for op in hc.OPS])  # fmt: skip


def iaa_table(iaa: dict) -> str:
    a = iaa["agreement"]
    title = {"detection": "Đúng / sai", "diagnosis": "Âm nghe được", "diagnosis_on_shared_errors": "Âm nghe được, chỉ âm cả hai đánh sai"}
    return ev.table(["Cohen's κ", "Giá trị", "Âm vị"], [
        [t, ev.text(a[k]), a[k]["n_phones"] if a[k] else 0] for k, t in title.items()])  # fmt: skip


def markdown(r: dict) -> str:
    a = r["audit"]
    md = ["# " + ("SYNTHETIC: chỉ thử pipeline, không phải kết quả" if r["synthetic"] else "Audit HANU-Test"), "",
          "File do `analyze_hanu_test_audit.py` sinh. Không sửa tay. **Các nhóm chồng lên nhau.**", "",
          f"{a['n_segments']} đoạn, {a['n_speakers']} người nói, {a['n_phones']} âm vị canonical. Phần này không dùng "
          "nhãn người: các tỷ lệ dưới đây mô tả mô hình, không phải tỷ lệ lỗi phát âm.",
          "", "## Tỷ lệ âm bị mô hình báo lỗi", "", rate_table(a, "flag_rate"),
          "", "## Tỷ lệ `uncertain`", "", rate_table(a, "uncertain_rate"),
          "", "## Tỷ lệ âm có cùng quyết định", "", agreement_table(a),
          "", "## Nhãn giả của teacher trên HANU-Train và HANU-Cal", "", teacher_table(r["teacher"])]  # fmt: skip
    g = r["gold"]
    if g:
        f = g["files"]
        md += ["", "## Nhãn người", "", f"{len(f['files'])} bản thu có nhãn; {f['uncertain_phones']} âm `*`/`err` không chấm. "
               f"Giống hệt bản khởi đầu, không coi là nhãn: {', '.join(f['identical_to_start']) or 'không có'}."]  # fmt: skip
        if g["metrics"]:
            m = g["metrics"]
            md += ["", ev.set_note("hanu_test", m)]
            for mode in ev.MODES:
                md += ["", f"CI `{mode}`:", "", ev.main_table(m, mode), "", ev.paired_table(m, mode)]
            md += ["", "Theo nhóm, CI `cluster`:", "", gold_group_table(g["groups"])]
        if g["iaa"]:
            md += ["", iaa_table(g["iaa"])]
    return "\n".join(md) + "\n"


def run(raw: Path, out: Path, gold_dir: Path | None = None, n_boot: int = fc.N_BOOT, data: dict | None = None,
        decided: tuple | None = None) -> dict:  # fmt: skip
    data = data or ev.load(raw)
    decisions, calibration = decided or ev.decide(data, ("hanu_test",))
    r = ev.clean({"synthetic": data["meta"]["synthetic"], "n_boot": n_boot,
                  "audit": unlabeled(data, decisions, n_boot), "teacher": teacher(raw, data, n_boot),
                  "gold": gold(data, decisions, calibration, gold_dir, n_boot) if gold_dir else None})  # fmt: skip
    if r["gold"] and r["gold"]["files"]["identical_but_logged_no_error"]:
        print("CẢNH BÁO: các bản thu sau giống hệt bản khởi đầu nên không được chấm, dù nhật ký ghi 'khong co loi'. "
              "Bỏ chúng làm tỷ lệ lỗi cao hơn thực tế: " + ", ".join(r["gold"]["files"]["identical_but_logged_no_error"]))  # fmt: skip
    hc.dump_json(out / "hanu_test_audit.json", r)
    (out / "hanu_test_audit.md").write_text(markdown(r), encoding="utf-8", newline="\n")
    return r


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gold-labels", type=Path)
    a = ap.parse_args()
    if json.loads((a.raw / "run_meta.json").read_text(encoding="utf-8"))["synthetic"]:
        ev.old.guard_out(a.out, True)
    run(a.raw, a.out, a.gold_labels)


if __name__ == "__main__":
    main()

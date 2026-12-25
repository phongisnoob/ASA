"""WS6: đồng thuận người–người, và hệ thống–người trên đúng các âm vị đó.

    python ws6_human_iaa.py PACKAGE_DIR [--raters annotated_first annotated_second ...]
                            [--results hanu_colab_results.zip] [--out DIR] [--asa-dir DIR]
                            [--allow-synthetic]

Mỗi người gán nhãn là một thư mục con của PACKAGE_DIR chứa `<P1Sxx>_<bài>.TextGrid`, gán độc lập từ
cùng TextGrid khởi đầu. `annotated/` là bản đã chốt sau thảo luận nên không phải một người gán độc
lập. Đọc nhãn và ghép cặp bằng `read_annotation`, `pair`, `iaa` của ASA
`eval_paper1_annotations.py`; nhãn không chắc (`X*`, `err`) bị loại khỏi κ như ở đó.

- 2 người: Cohen's κ, kèm toàn bộ thống kê `iaa` của ASA. Từ 3 người: Fleiss' κ.
- `detection`: đúng / sai. `diagnosis`: C, D hoặc "S:<âm nghe được>" (mọi âm đúng là một lớp).
  `diagnosis_on_shared_errors`: chỉ trên âm mà mọi người đều đánh là sai, nên là tập con bị chọn.
- Chỉ dùng âm vị mọi người đều gán và đều chắc chắn. CI 95%: bootstrap theo người nói, B = 1000.
- File giống hệt TextGrid khởi đầu trong `textgrids/` coi là chưa gán: loại và liệt kê.

Hệ thống–người (`--results`): câu của hệ được nối theo thứ tự rồi ghép với chuỗi canonical của bản
thu. Trên cùng tập âm vị, tính κ hệ–từng người và κ người–người. `forced`: mọi âm, `uncertain` tính
là đúng. `decided`: chỉ âm hệ đã quyết định; đây là tập do chính hệ chọn (thường dễ hơn), nên phải
so với κ người–người trên đúng tập đó, không so với κ người–người ở tập đầy đủ.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

import evaluate_hanu_local as ev
import hanu_common as hc

RATERS = ("annotated_first", "annotated_second")


def fleiss_kappa(counts: np.ndarray) -> float:
    """Fleiss (1971): counts[i, k] = số người xếp mục i vào lớp k; mỗi mục đủ n người."""
    counts = np.asarray(counts, float)
    n = counts.sum(1)
    if not len(counts) or (n != n[0]).any():
        return float("nan")
    p_bar = ((counts**2).sum(1) - n).mean() / (n[0] * (n[0] - 1))
    p_e = ((counts.sum(0) / counts.sum()) ** 2).sum()
    return float("nan") if np.isclose(p_e, 1.0) else float((p_bar - p_e) / (1 - p_e))


def kappa_draws(labels: np.ndarray, speakers: list[str], tm, n_boot: int) -> np.ndarray:
    """κ của [âm vị, người] cho điểm ước lượng (hàng 0) và các lượt bootstrap theo người nói.

    Cohen với 2 cột, Fleiss với >= 3 cột. Cả hai chỉ phụ thuộc tổng theo người nói.
    """
    classes, code = np.unique(labels, return_inverse=True)
    code = code.reshape(labels.shape)
    k, n = len(classes), labels.shape[1]
    names, spk = np.unique(speakers, return_inverse=True)
    w = tm.bootstrap_weights(list(names), n_boot, mode="cluster")
    if n == 2:
        cm = np.zeros((len(names), k * k))
        np.add.at(cm, (spk, code[:, 0] * k + code[:, 1]), 1)
        cm = (w @ cm).reshape(-1, k, k)
        total = cm.sum((1, 2))
        po = np.trace(cm, axis1=1, axis2=2) / total
        pe = (cm.sum(1) * cm.sum(2)).sum(1) / total**2
    else:
        counts = np.zeros((len(labels), k))
        for r in range(n):
            counts[np.arange(len(labels)), code[:, r]] += 1
        by = np.zeros((len(names), k + 2))
        np.add.at(by, spk, np.column_stack(
            [counts, ((counts**2).sum(1) - n) / (n * (n - 1)), np.ones(len(labels))]))  # fmt: skip
        t = w @ by
        po = t[:, k] / t[:, k + 1]
        pe = (t[:, :k] ** 2).sum(1) / (t[:, k + 1] * n) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isclose(pe, 1.0), np.nan, (po - pe) / (1 - pe))


def agreement(labels: np.ndarray, speakers: list[str], tm, n_boot: int) -> dict:
    """κ phát hiện và chẩn đoán của bảng nhãn "C" / "D" / "S:<âm>"."""
    def cell(lab: np.ndarray, spk: list[str]) -> dict | None:
        if not len(lab):
            return None
        return tm.summarise_draws(kappa_draws(lab, spk, tm, n_boot)) | {"n_phones": len(lab)}

    speakers = np.asarray(speakers)
    shared = (labels != "C").all(1)
    return {
        "statistic": "cohen" if labels.shape[1] == 2 else "fleiss",
        "n_phones": len(labels), "n_speakers": len(set(speakers.tolist())),
        "error_rate_per_rater": (labels != "C").mean(0).tolist() if len(labels) else [],
        "detection": cell(np.where(labels == "C", "C", "E"), speakers),
        "diagnosis": cell(labels, speakers),
        "diagnosis_on_shared_errors": cell(labels[shared], speakers[shared]),
    }  # fmt: skip


def category(label: str, realized: str) -> str:
    return f"S:{realized}" if label == "S" else label


def read_raters(package: Path, raters: list[str], ep) -> tuple[dict, dict]:
    """{người: {tên file: Annotation}} và trạng thái file của từng thư mục."""
    data, files = {}, {}
    for r in raters:
        data[r], untouched = {}, []
        for path in sorted((package / r).glob("*.TextGrid")):
            start = package / "textgrids" / path.name
            if start.is_file() and start.read_bytes() == path.read_bytes():
                untouched.append(path.stem)
                continue
            data[r][path.stem] = ep.read_annotation(path)
        files[r] = {"n_files": len(data[r]), "identical_to_starting_textgrid": untouched}
    return data, files


def common_phones(data: dict, ep) -> tuple[list[dict], dict]:
    """Âm vị mà mọi người đều gán và chắc chắn: {file, index theo người đầu, speaker, labels}."""
    raters = list(data)
    names = sorted(set.intersection(*(set(d) for d in data.values())))
    out, info = [], {"files": names, "uncertain_phones": 0, "unpaired_canonical_phones": 0}
    for name in names:
        first = data[raters[0]][name]
        maps = [{i: i for i in range(len(first.canon))}]
        for r in raters[1:]:
            pairs, miss = ep.pair(first, data[r][name])
            maps.append(dict(pairs))
            info["unpaired_canonical_phones"] += miss
        for i in sorted(set.intersection(*(set(m) for m in maps))):
            c = [data[r][name].canon[m[i]] for r, m in zip(raters, maps)]
            if any(x.label == "U" for x in c):
                info["uncertain_phones"] += 1
                continue
            out.append({"file": name, "index": i, "speaker": name.split("_")[0],
                        "labels": [category(x.label, x.realized) for x in c]})  # fmt: skip
    return out, info


def table(phones: list[dict]) -> np.ndarray:
    return np.array([p["labels"] for p in phones], dtype=object).astype(str)


def system_vs_human(phones: list[dict], first: dict, rows: list[dict], raters: list[str], ep, tm,
                    n_boot: int) -> dict:  # fmt: skip
    """κ hệ–người và người–người trên cùng âm vị, cho từng nấc/hệ/OP, trung bình qua seed."""
    runs = defaultdict(lambda: defaultdict(list))
    for r in rows:
        name = r["sample_id"].rsplit("_", 1)[0]
        runs[r["stage"], r["system"], r["op"]][int(r["seed"]), name].append(r)
    verdict = {"correct": "C", "deletion": "D"}
    out = {}
    for (stage, system, op), by_file in sorted(runs.items()):
        seeds = sorted({s for (s, _), rs in by_file.items() if ev.calibrated(rs)})
        # Hệ không đoán âm (DirectMD) thì không có nhãn chẩn đoán.
        names_phone = any(r["predicted_phone"] for rs in by_file.values() for r in rs
                          if r["decision"] == "substitution")  # fmt: skip
        cells: dict = {"seeds": seeds, "has_diagnosis": names_phone, "forced": [], "decided": []}
        for seed in seeds:
            pred: dict[tuple[str, int], dict] = {}
            for name in {p["file"] for p in phones}:
                rs = sorted(by_file.get((seed, name), []),
                            key=lambda r: (r["sample_id"], int(r["phone_index"])))  # fmt: skip
                hyp = ep.Annotation([ep.Canonical(r["target_phone"], "", "", 0) for r in rs])
                pred |= {(name, i): rs[j] for i, j in ep.pair(first[name], hyp)[0]}
            for region in ("forced", "decided"):
                sel, sys_lab = [], []
                for p in phones:
                    r = pred.get((p["file"], p["index"]))
                    if r is None or (region == "decided" and r["decision"] not in tm.DECIDED):
                        continue
                    sel.append(p)
                    sys_lab.append(f"S:{r['predicted_phone']}" if r["decision"] == "substitution"
                                   else verdict.get(r["decision"], "C"))  # fmt: skip
                if not sel:
                    continue
                human, spk = table(sel), [p["speaker"] for p in sel]
                cells[region].append({
                    "seed": seed, "n_phones": len(sel), "n_speakers": len(set(spk)),
                    "human_human": [agreement(human[:, list(ij)], spk, tm, n_boot)
                                    for ij in combinations(range(len(raters)), 2)],
                    "system_human": {r: agreement(np.column_stack([sys_lab, human[:, k]]), spk,
                                                  tm, n_boot) for k, r in enumerate(raters)},
                })  # fmt: skip
        out[f"{stage}/{system}/{op}"] = cells
    return out


def kappa_text(c: dict | None) -> str:
    return ev.with_ci(c) if c else "—"


def markdown(r: dict) -> str:
    title = "SYNTHETIC: chỉ thử pipeline, không phải kết quả" if r["synthetic"] else \
        "WS6: đồng thuận giữa người gán nhãn"  # fmt: skip
    a = r["human_human"]
    name = {"cohen": "Cohen's κ", "fleiss": "Fleiss' κ"}[a["statistic"]]
    lines = [f"# {title}", "", "File do `ws6_human_iaa.py` sinh. Không sửa tay.", "",
             f"{len(r['raters'])} người gán, {len(r['pairing']['files'])} bản thu, "
             f"{a['n_speakers']} người nói, {a['n_phones']} âm vị mọi người đều chắc chắn "
             f"({r['pairing']['uncertain_phones']} âm bị loại vì `*`/`err`).", "",
             f"| {name} | Giá trị [CI 95% theo người nói] | Âm vị |", "|---|---|---|"]  # fmt: skip
    for k in ("detection", "diagnosis", "diagnosis_on_shared_errors"):
        lines.append(f"| {k} | {kappa_text(a[k])} | {a[k]['n_phones'] if a[k] else 0} |")
    if a["n_speakers"] < 10:
        lines += ["", f"Chỉ có {a['n_speakers']} người nói: CI theo người nói không đáng tin."]
    if r.get("system"):
        lines += ["", "## Hệ thống–người và người–người trên cùng âm vị", "",
                  "Cohen's κ trung bình qua seed (và qua các cặp người). `decided` là tập con do chính hệ chọn: chỉ so với cột "
                  "người–người cùng hàng.", "",
                  "| Nấc / hệ / OP | Vùng | Âm vị (theo seed) | Loại | Người–người | "
                  + " | ".join(f"Hệ–{x}" for x in r["raters"]) + " |",
                  "|" + "---|" * (5 + len(r["raters"]))]  # fmt: skip
        for sysname, c in r["system"].items():
            for region in ("forced", "decided"):
                if not c[region]:
                    continue
                n = "/".join(str(x["n_phones"]) for x in c[region])
                for kind in ("detection", "diagnosis"):
                    def mean(get, kind: str = kind) -> str:
                        v = [a[kind]["point"] for x in c[region] for a in get(x)]
                        v = [x for x in v if np.isfinite(x)]
                        return ev.num(float(np.mean(v)) if v else None)

                    sh = [mean(lambda x, k=k: [x["system_human"][k]])
                          if kind == "detection" or c["has_diagnosis"] else "—"
                          for k in r["raters"]]  # fmt: skip
                    lines.append(f"| {sysname} | {region} | {n} | {kind} | "
                                 f"{mean(lambda x: x['human_human'])} | " + " | ".join(sh) + " |")
    return "\n".join(lines) + "\n"


def run(package: Path, out: Path, raters: list[str] = list(RATERS), results: Path | None = None,
        asa_dir: Path = ev.DEFAULT_ASA, n_boot: int = 1000, allow_synthetic: bool = False) -> dict:
    """Ghi ws6_iaa_status.json; khi đủ từ 2 người gán thì ghi thêm ws6_iaa.json và ws6_iaa.md."""
    ep, tm = ev.asa_module("eval_paper1_annotations", asa_dir), ev.asa_module("tier2_metrics", asa_dir)
    missing = [r for r in raters if not (package / r).is_dir()]
    if missing:  # đường dẫn sai không được trông giống "chưa có nhãn"
        raise SystemExit(f"{package} không có thư mục {missing}")
    res = ev.load_results(results, allow_synthetic) if results else None
    synthetic = allow_synthetic
    ev.guard_out(out, synthetic)
    pre = "SYNTHETIC_" if synthetic else ""
    data, files = read_raters(package, raters, ep)
    active = [r for r in raters if data[r]]
    data = {r: data[r] for r in active}
    phones, pairing = common_phones(data, ep) if len(active) >= 2 else ([], {"files": []})
    status = {
        "status": ("synthetic_smoke" if synthetic else "evaluated") if phones else
                  "awaiting_second_rater" if active else "awaiting_labels",
        "package": f"{package.parent.name}/{package.name}",
        "n_raters_with_files": len(active), "n_files_total": sum(f["n_files"] for f in files.values()),
        "n_files_all_raters": len(pairing["files"]), "raters": files,
        "adjudicated_files": len(list((package / "annotated").glob("*.TextGrid"))),
        "kappa": None if not phones else "ws6_iaa.json",
    }  # fmt: skip
    hc.dump_json(out / f"{pre}ws6_iaa_status.json", status)
    print(f"WS6: {status['n_files_total']} file từ {len(active)} người gán nhãn; "
          f"trạng thái {status['status']}")  # fmt: skip
    if not phones:
        print("không tính κ: cần ít nhất 2 người gán có âm vị chung")
        return status
    r = {"synthetic": synthetic, "raters": active, "files": files, "pairing": pairing,
         "n_boot": n_boot,
         "human_human": agreement(table(phones), [p["speaker"] for p in phones], tm, n_boot),
         "label_issues": [x for d in data.values() for a in d.values() for x in a.issues]}  # fmt: skip
    if len(active) == 2:
        r["asa_iaa"] = ep.iaa({n: (data[active[0]][n], data[active[1]][n])
                               for n in pairing["files"]}, n_boot)  # fmt: skip
    if res:
        r["system"] = system_vs_human(phones, data[active[0]], res["rows"], active, ep, tm, n_boot)
    hc.dump_json(out / f"{pre}ws6_iaa.json", r)
    (out / f"{pre}ws6_iaa.md").write_text(markdown(r), encoding="utf-8")
    print(markdown(r))
    return status | {"result": r}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=Path)
    ap.add_argument("--raters", nargs="+", default=list(RATERS))
    ap.add_argument("--results", type=Path)
    ap.add_argument("--out", type=Path, default=ev.RESULTS)
    ap.add_argument("--asa-dir", type=Path, default=ev.DEFAULT_ASA)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--allow-synthetic", action="store_true",
                    help="gói hoặc zip là dữ liệu giả: mọi file ra mang tên SYNTHETIC")
    a = ap.parse_args()
    run(a.package, a.out, a.raters, a.results, a.asa_dir, a.n_boot, a.allow_synthetic)


if __name__ == "__main__":
    main()

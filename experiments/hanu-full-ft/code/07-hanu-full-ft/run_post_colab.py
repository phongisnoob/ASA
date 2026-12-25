"""Bước sau Colab: từ `hanu_finetuned_outputs.zip` tới báo cáo đã điền và đã đối chiếu.

    python run_post_colab.py --zip hanu_finetuned_outputs.zip [--gold-labels DIR] [--out DIR]
    python run_post_colab.py --refresh-report

1. Kiểm tra zip, giải nén vào `results/07-hanu-full-ft/colab_raw/` (không commit).
2. `evaluate_full_ft_local.py`: calibration M4, chỉ số, bootstrap theo cặp.
3. `analyze_hanu_test_audit.py`: audit HANU-Test; `--gold-labels` khi đã có TextGrid gán tay.
4. Điền các khối `<!-- AUTO:tên -->` của `report/07-hanu-full-ft.md`. Chạy lại thì điền lại từ đầu.
5. `verify_results.py`; có số không khớp thì mã thoát là 1.

Cần Python có numpy, scipy, pyarrow và repo ASA (`ASA_DIR`, mặc định `ASA-c55e62e` cạnh repo này).
`--out` khác mặc định: báo cáo trong repo giữ nguyên, bản đã điền nằm trong DIR. Zip có `synthetic: true` bị
từ chối, trừ khi có `--allow-synthetic` và `--out` nằm ngoài repo. `--refresh-report` chỉ điền lại báo cáo
từ các file đang có trong results/ (kiểm kê, chia tập).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO, ROOT = HERE.parents[2], HERE.parents[1]
RESULTS, REPORT = ROOT / "results/07-hanu-full-ft", ROOT / "report/07-hanu-full-ft.md"
ASA = Path(os.environ.get("ASA_DIR", REPO.parent / "ASA-c55e62e"))
FILES = ("run_meta.json", "hanu_teacher_scores.parquet", "teacher_calibration.json", "scores.parquet",
         "decodes.parquet", "training_curves.csv", "compute_colab.csv", "best_checkpoints.json", "utterances.csv",
         "phones.csv", "refs.json", "splits.json")  # fmt: skip
AWAIT, AWAIT_LABELS = "[AWAITING_COLAB_RUN]", "[AWAITING_LABELS]"
SPLITS = ("train", "cal", "test")


def check_environment() -> None:
    if not (ASA / "scripts/multidataset/tier2_metrics.py").is_file():
        raise SystemExit(f"không thấy repo ASA ở {ASA}. Đặt biến môi trường ASA_DIR, hoặc chạy "
                         f"doan-tuan-phong/code/setup_asa.sh")  # fmt: skip
    missing = [m for m in ("numpy", "scipy", "pyarrow") if importlib.util.find_spec(m) is None]
    if missing:
        venvs = [ASA / ".venv-asa/Scripts/python.exe", ASA / ".venv-asa/bin/python"]
        python = next((str(p) for p in venvs if p.is_file()), None)
        cmd = subprocess.list2cmdline([python or sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
        install = "" if python else subprocess.list2cmdline(
            [sys.executable, "-m", "pip", "install", "numpy", "scipy", "pyarrow", "PyYAML"]) + "\n"  # fmt: skip
        raise SystemExit(f"{sys.executable} thiếu {', '.join(missing)}. Chạy đúng lệnh sau:\n{install}{cmd}")


def unpack(path: Path, out: Path, allow_synthetic: bool) -> dict:
    """Kiểm tra zip rồi giải nén vào out/colab_raw; trả về run_meta."""
    if not path.is_file():
        raise SystemExit(f"không thấy {path}: tải hanu_finetuned_outputs.zip từ DRIVE_ROOT/outputs/ về trước")
    with zipfile.ZipFile(path) as z:
        missing = sorted(set(FILES) - set(z.namelist()))
        if missing:
            raise SystemExit(f"{path.name} thiếu {', '.join(missing)}: chạy lại cell đóng gói trên Colab")
        meta = json.loads(z.read("run_meta.json"))
        if meta["synthetic"]:
            if not allow_synthetic:
                raise SystemExit("zip có synthetic = true: đây không phải kết quả")
            if REPO in (out, *out.parents):
                raise SystemExit("không ghi kết quả synthetic vào repo: chọn --out ở ngoài")
        raw = out / "colab_raw"
        raw.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            z.extract(name, raw)
    return meta


# ---- báo cáo ------------------------------------------------------------------------------------


def results_of(out: Path) -> dict:
    """Các file JSON đang có trong thư mục kết quả; thiếu thì None."""
    names = {"inventory": "hanu_inventory.json", "splits": "splits.json", "evaluation": "evaluation.json",
             "audit": "hanu_test_audit.json"}  # fmt: skip
    return {k: json.loads((out / f).read_text(encoding="utf-8")) if (out / f).is_file() else None
            for k, f in names.items()}  # fmt: skip


def number(x: float | None, digits: int) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def findings(sets: dict) -> str:
    """Câu mô tả dấu của các hiệu có CI 95% (kiểu chính) không chứa 0. Không ghi số, số nằm ở bảng."""
    from evaluate_full_ft_local import METRICS

    lines = []
    for pair in dict.fromkeys(p for s in sets.values() for p in s["paired"]):
        better, worse, other = [], [], []
        for name, s in sets.items():
            for op in ("OP1", "OP2") if pair in s["paired"] else ():
                for k, title in METRICS:
                    if op == "OP2" and k in ("per", "roc_auc", "pr_auc"):
                        continue  # không phụ thuộc OP
                    c = s["paired"][pair][op][s["primary"]].get(k)
                    if not c or None in c["ci95"] or c["ci95"][0] <= 0 <= c["ci95"][1]:
                        continue
                    up = c["ci95"][0] > 0
                    tag = f"{name} {title.replace(' %', '')}" + ("" if k in ("per", "roc_auc", "pr_auc") else f" ({op})")
                    if k == "coverage":
                        other.append(f"{tag} {'tăng' if up else 'giảm'}")
                    else:
                        (better if up != (k in ("per", "forced_frr", "ece")) else worse).append(tag)
        lines.append(f"- **{pair.replace('-', ' − ')}.** Tốt hơn: {', '.join(better) or 'không có ô nào'}. "
                     f"Kém hơn: {', '.join(worse) or 'không có ô nào'}. "
                     + (f"Coverage: {', '.join(other)}. " if other else "") + "Các ô còn lại: CI chứa 0.")  # fmt: skip
    return "\n".join(lines + ["", "Nhận xét trên sinh tự động từ dấu `*` của các bảng hiệu. Có nhiều phép so sánh và "
                              "không hiệu chỉnh, nên một vài dấu `*` có thể do ngẫu nhiên."])  # fmt: skip


def blocks(r: dict) -> dict[str, str]:
    """Nội dung mọi khối AUTO. Chưa có kết quả thì bảng vẫn có, ô là placeholder."""
    import analyze_hanu_test_audit as au
    import evaluate_full_ft_local as ev
    import fullft_common as fc

    inv, sp, e, a = r["inventory"], r["splits"], r["evaluation"], r["audit"]
    out = {}
    if inv:
        c, d, al, u = inv["corpus"], inv["audio"]["duration"], inv["automatic_alignment"], inv["usable"]
        out["inventory"] = ev.table(["Mục", "Giá trị"], [
            ["Người nói / bản thu / giờ", f"{c['speakers']} / {c['recordings']} / {d['total_h']:.1f}"],
            ["Cặp audio và transcript hợp lệ", inv["pairing"]["pairs"]],
            ["Thời lượng min / trung vị / max (s)", f"{d['min_s']:.2f} / {d['median_s']:.2f} / {d['max_s']:.2f}"],
            ["Bản thu mỗi người min / trung vị / max", " / ".join(
                f"{inv['speakers'][f'recordings_{k}']:.0f}" for k in ("min", "median", "max"))],
            ["`qc_flag` khác `ok`", len(c["qc_flagged"])],
            ["Bản thu có audio giống hệt bản của bài khác",
             sum(len(g["recordings"]) for g in inv["audio"]["identical_wav_samples"]["groups"])],
            ["Bản thu có alignment tự động", al["aligned_textgrids"]],
            ["Âm vị canonical tự động (không phải nhãn)", al["canonical_phones"]],
            ["Bản thu dùng được / người nói / giờ", f"{u['recordings']} / {u['speakers']} / {u['hours']:.1f}"],
            ["**Nhãn âm vị của người trong dataset**", inv["human_labels"]["in_dataset"]],
        ])  # fmt: skip
    if sp:
        out["splits"] = ev.table(["Tập", "Người nói", "Bản thu", "Đoạn", "Giờ", "% số giờ"], [
            [f"HANU-{k.capitalize()}", *(sp["sizes"][k][x] for x in ("speakers", "recordings", "segments")),
             f"{sp['sizes'][k]['hours']:.2f}", f"{100 * sp['sizes'][k]['hours_share']:.1f}"] for k in SPLITS])  # fmt: skip

    configs = [c for c in fc.CONFIGS if c != "L"]
    pairs = ["C − A", "C − B", "C − D"]
    ops = ("OP1", "OP2")

    def awaiting(head: list[str], keys: list[list[str]]) -> str:
        return ev.table(head, [[*k, *[f"`{AWAIT}`"] * (len(head) - len(k))] for k in keys])

    names = [t for _, t in ev.METRICS]
    run_head, set_head = ["Mục", "Giá trị"], ["Tập", "Câu", "Người nói", "Âm vị", "Lỗi", "Câu tính PER", "Fit calibration trên", "CI chính"]
    cal_head = ["Tập", "OP", *(f"Fallback {c}" for c in configs), *(f"% âm có ECE {c}" for c in configs)]
    train_head = ["Cấu hình", "Seed", "Epoch được chọn", "Loss nhãn giả trên HANU-Cal", "ROC-AUC nhãn thật (val)", "PER nhãn thật (val)"]
    comp_head = ["Cấu hình", "GPU", "Tham số (triệu)", "Train được (triệu)", "ms, câu 3 s", "ms, câu 10 s",
                 "VRAM suy luận (MB)", "VRAM train (MB)", "Train (phút/seed)"]  # fmt: skip
    audit_keys = [[t, op] for t in au.GROUPS.values() for op in ops]
    if not e:
        out["summary"] = ("**Tóm tắt:** dữ liệu, notebook và bước hậu xử lý đã sẵn sàng. Chưa có kết quả train nào: "
                          f"mọi ô `{AWAIT}` chờ lần chạy Colab.")  # fmt: skip
        out["run"] = awaiting(run_head, [["GPU"], ["Kiểu số khi train"], ["Cấu hình và seed"], ["Commit ASA"], ["Ngày chạy"]])
        out["sets"] = awaiting(set_head, [[n] for n in fc.EVAL_SETS])
        for n in fc.EVAL_SETS:
            out[n] = (awaiting(["Cấu hình", "OP", *names], [[c, op] for c in configs for op in ops]) + "\n\n"
                      + awaiting(["Hiệu", "OP", *(f"Δ {t}" for t in names)], [[p, op] for p in pairs for op in ops]))  # fmt: skip
        out["calibration"] = awaiting(cal_head, [[n, op] for n in fc.EVAL_SETS for op in ops])
        out["training"] = awaiting(train_head, [[c, str(s)] for c in "BCD" for s in fc.SEEDS])
        out["compute"] = awaiting(comp_head, [[c] for c in configs])
        out["findings"] = f"`{AWAIT}`"
    else:
        m, sets = e["run_meta"], e["sets"]
        have = [c for c in fc.CONFIGS if any(c in s["cells"] for s in sets.values())]
        seeds = {c: next(s["cells"][c]["seeds"] for s in sets.values() if c in s["cells"]) for c in have}
        cal_head = ["Tập", "OP", *(f"Fallback {c}" for c in have), *(f"% âm có ECE {c}" for c in have)]
        mark = "**SYNTHETIC: chỉ thử pipeline, không phải kết quả.** " if e["synthetic"] else ""
        skipped = [c for c in configs if c not in have]
        partial = [c for c in have if len(seeds[c]) < len(fc.SEEDS)]
        out["summary"] = (f"{mark}**Tóm tắt:** đã có kết quả Colab cho cấu hình {', '.join(have)}. "
                          + (f"Không chạy: {', '.join(skipped)}. " if skipped else "")
                          + (f"**Thiếu seed ở cấu hình {', '.join(partial)}** (xem mục 4.3). " if partial else "")
                          + "Số liệu ở mục 4, dấu của các hiệu ở mục 5.")  # fmt: skip
        out["run"] = ev.table(run_head, [
            ["GPU", m["gpu"]], ["Kiểu số khi train", m["dtype"]],
            ["Cấu hình và seed", "; ".join(f"{c}: {', '.join(map(str, seeds[c]))}" for c in have)],
            ["Commit ASA", f"`{m['asa_commit'][:7]}`"], ["Ngày chạy", m["created"]]])  # fmt: skip
        out["sets"] = ev.table(set_head, [
            [n, *(s[k] for k in ("n_utterances", "n_speakers", "n_phones", "n_errors", "n_utterances_per",
                                 "calibrated_on", "primary"))] for n, s in sets.items()])  # fmt: skip
        for n in fc.EVAL_SETS:
            s = sets.get(n)
            out[n] = "Zip không có tập này." if not s else ev.main_table(s, s["primary"]) + (
                "\n\n" + ev.paired_table(s, s["primary"]) if s["paired"] else "")  # fmt: skip

        def fallback(c: dict | None) -> str:
            return "—" if not c else f"{len(c['fallback'])}/{c['n_fits']}" + "".join(f"; {x}" for x in c["fallback"])

        out["calibration"] = ev.table(cal_head, [
            [n, op, *(fallback(s["cells"].get(c, {}).get(op)) for c in have),
             *(f"{100 * s['cells'][c][op]['ece_phone_share']:.0f}" if c in s["cells"] else "—" for c in have)]
            for n, s in sets.items() for op in ops])  # fmt: skip
        out["training"] = ev.table(train_head, [
            [t["config"], t["seed"], f"{t['picked']}/{t['epochs']}", *(number(t[k], 3) for k in (
                "cal_pseudo_loss", "val_real_roc_auc", "val_real_per"))] for t in e["training"]])  # fmt: skip
        out["compute"] = ev.table(comp_head, [
            [t["config"], t["gpu"], number(t["params_m"], 1), number(t["trainable_m"], 2), number(t["ms_3s"], 1),
             number(t["ms_10s"], 1), number(t["infer_vram_mb"], 0), number(t["train_vram_mb"], 0),
             number(None if t["train_wall_s"] is None else t["train_wall_s"] / 60, 1)] for t in e["compute"]])  # fmt: skip
        out["findings"] = findings(sets)
    if not a:
        head = ["Nhóm", "OP", "Âm vị", *configs]
        out["audit_flag"] = out["audit_uncertain"] = awaiting(head, audit_keys)
        out["audit_agreement"] = awaiting(["Nhóm", "OP", *(p.replace("−", "và") for p in pairs)], audit_keys)
        out["teacher"] = awaiting(["Tập", "Nhóm", "Âm vị", *au.TEACHER.values()],
                                  [[n, g] for n in ("hanu_train", "hanu_cal") for g in au.GROUPS.values()])  # fmt: skip
    else:
        x = a["audit"]
        out["audit_flag"], out["audit_uncertain"] = au.rate_table(x, "flag_rate"), au.rate_table(x, "uncertain_rate")
        out["audit_agreement"], out["teacher"] = au.agreement_table(x), au.teacher_table(a["teacher"])
    g = a and a["gold"]
    if not g or not g["metrics"]:
        out["gold"] = f"`{AWAIT_LABELS}`"
    else:
        s, f = g["metrics"], g["files"]
        out["gold"] = "\n\n".join([
            ev.table(["Bản thu có nhãn", "Giống bản khởi đầu, không chấm", "Câu", "Người nói", "Âm vị", "Lỗi", "Âm `*`/`err`"], [
                [len(f["files"]), len(f["identical_to_start"]), s["n_utterances"], s["n_speakers"], s["n_phones"],
                 s["n_errors"], f["uncertain_phones"]]]),
            ev.main_table(s, s["primary"]), *([ev.paired_table(s, s["primary"])] if s["paired"] else []),
            au.gold_group_table(g["groups"])])  # fmt: skip
    out["iaa"] = au.iaa_table(g["iaa"]) if g and g["iaa"] else f"`{AWAIT_LABELS}`"
    return out


def fill_report(report: Path, out: Path) -> None:
    text = report.read_text(encoding="utf-8")
    new = blocks(results_of(out))
    used = re.findall(r"<!-- AUTO:(\w+) -->", text)
    unknown = [n for n in used if n not in new and n not in ("inventory", "splits")]
    if unknown or set(new) - set(used):
        raise SystemExit(f"khối AUTO của báo cáo không khớp: lạ {unknown}, thiếu {sorted(set(new) - set(used))}")
    text = re.sub(r"(<!-- AUTO:(\w+) -->\n)(.*?)(<!-- /AUTO -->)",
                  lambda m: m[1] + (new[m[2]] + "\n" if m[2] in new else m[3]) + m[4], text, flags=re.S)  # fmt: skip
    report.write_text(text, encoding="utf-8", newline="\n")


def verify(out: Path, report: Path) -> int:
    sys.path.insert(0, str(ROOT / "code"))
    import verify_results

    if out == RESULTS:
        return verify_results.main()
    n, bad = verify_results.full_ft(out, report)
    print("\n".join([*bad, f"{n - len(bad)}/{n} số của {report} khớp {out}"]))
    return 1 if bad else 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--zip", type=Path)
    what.add_argument("--refresh-report", action="store_true")
    ap.add_argument("--gold-labels", type=Path)
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--allow-synthetic", action="store_true")
    a = ap.parse_args()
    check_environment()
    sys.dont_write_bytecode = True
    out, t0 = a.out.resolve(), time.time()
    out.mkdir(parents=True, exist_ok=True)
    report = REPORT
    if out != RESULTS:
        report = out / REPORT.name
        shutil.copyfile(REPORT, report)
        for name in ("hanu_inventory.json", "splits.json"):
            if (RESULTS / name).is_file():
                shutil.copyfile(RESULTS / name, out / name)
    if a.zip:
        unpack(a.zip, out, a.allow_synthetic)
        import analyze_hanu_test_audit as au
        import evaluate_full_ft_local as ev

        raw = out / "colab_raw"
        data = ev.load(raw)
        decided = ev.decide(data)
        print(f"[{time.time() - t0:.0f} s] calibration xong, đang bootstrap (vài phút)", flush=True)
        ev.run(raw, out, data=data, decided=decided)
        print(f"[{time.time() - t0:.0f} s] xong 4 tập có nhãn", flush=True)
        au.run(raw, out, a.gold_labels, data=data, decided=decided)
    fill_report(report, out)
    print(f"[{time.time() - t0:.0f} s] đã điền {report}", flush=True)
    return verify(out, report)


if __name__ == "__main__":
    sys.exit(main())

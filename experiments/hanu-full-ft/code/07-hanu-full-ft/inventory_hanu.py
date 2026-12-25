"""Kiểm kê HANU (paper1-v1) cho thí nghiệm 07-hanu-full-ft. Chỉ đọc dữ liệu gốc.

    python inventory_hanu.py

Quét lại toàn bộ audio bằng các hàm của `07-hanu-adaptation/inventory_hanu.py`, thêm: tỷ lệ ghép cặp,
số bản thu theo mã người nói, ký tự lạ, OOV theo M2, bản đọc quá nhanh/quá chậm, đối chiếu lần trước.
Ghi hanu_inventory.json và hanu_inventory.md. Không ghi `speaker_id` gốc hay transcript.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve()
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[1] / "07-hanu-adaptation"))  # trước thư mục này: trùng tên module
import inventory_hanu as old
import prepare_hanu as ph  # đồng thời thêm M2 và scripts/multidataset của ASA vào sys.path

import eval_paper1_annotations as ann
from asa_m2.config import load_config
from asa_m2.g2p.engine import G2PEngine

OUT = HERE.parents[2] / "results/07-hanu-full-ft"
PREVIOUS = HERE.parents[2] / "results/07-hanu-adaptation/hanu_inventory.json"
PACKAGES = ("package", "package_cal_train")
FAST, SLOW = 3.5, 0.7  # từ/giây, ngưỡng QC trong README của dataset
NORMAL_CHARS = re.compile(r"[A-Za-z0-9 \n.,?!'’;:\"-]")


def pairing(rows: list[dict], audio: dict) -> dict:
    bad = {r for v in audio["bad_wav"].values() for r in v}
    ok = sum(r["attempt_id"] not in bad and bool(r["transcript"].strip()) for r in rows)
    return {"rows": len(rows), "pairs": ok, "rate": ok / len(rows),
            "empty_transcripts": sum(not r["transcript"].strip() for r in rows)}  # fmt: skip


def speakers(rows: list[dict], durations: dict[str, float]) -> dict:
    code, by = ph.speaker_codes(rows), defaultdict(list)
    for r in rows:
        by[code[r["speaker_id"]]].append(r["attempt_id"])
    n = sorted(len(v) for v in by.values())
    return {"count": len(by), "identity": "cột speaker_id (UUID ẩn danh) của metadata.csv, thay bằng mã P1S../H...",
            "recordings_min": n[0], "recordings_median": float(old.np.median(n)), "recordings_max": n[-1],
            "per_speaker": {c: {"recordings": len(v), "hours": round(sum(durations.get(a, 0) for a in v) / 3600, 4)}
                            for c, v in sorted(by.items())}}  # fmt: skip


def text_check(rows: list[dict]) -> dict:
    reads = Counter(r["transcript"] for r in rows)
    engine = G2PEngine.from_config(load_config(ph.ASA / "modules/m2/configs/default.yaml"))
    odd, words, oov = Counter(), set(), Counter()
    for text, n in reads.items():
        for ch in NORMAL_CHARS.sub("", text):
            odd[f"U+{ord(ch):04X}"] += n
        for tok in engine.convert(text).tokens:
            words.add(tok.normalized_token)
            if "oov_cmudict" in tok.flags or tok.resolution_status == "unresolved":
                oov[tok.normalized_token] += n
    return {"distinct_transcripts": len(reads), "odd_characters": dict(odd), "distinct_words": len(words),
            "oov_words": dict(oov), "dictionary": engine.cmudict.source_detail}  # fmt: skip


def differences(a, b, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in a.keys() | b.keys() for d in differences(a.get(k), b.get(k), f"{path}/{k}")]
    return [] if a == b else [path]


def markdown(inv: dict) -> str:
    c, a, al, s, t, p = (inv[k] for k in ("corpus", "audio", "automatic_alignment", "speakers", "text", "pairing"))
    d, sp, lab, u, cmp_ = a["duration"], inv["reading_speed"], inv["human_labels"], inv["usable"], inv["previous"]
    wa = al["without_alignment"]
    rows = [
        ["Cặp audio + transcript", f"{p['pairs']} / {p['rows']} ({p['rate']:.1%})"],
        ["Transcript rỗng", p["empty_transcripts"]],
        ["Định dạng WAV / sample rate / kênh", "; ".join(f"{k}: {v}" for k, v in a["wav_format"].items())],
        ["Định dạng file gốc", ", ".join(f"{k}: {v}" for k, v in a["original_formats"].items())],
        ["Thời lượng min / trung vị / max (s)", f"{d['min_s']} / {d['median_s']} / {d['max_s']}"],
        ["Tổng thời lượng (giờ)", d["total_h"]],
        ["Người nói", s["count"]],
        ["Bản thu mỗi người min / trung vị / max",
         f"{s['recordings_min']} / {s['recordings_median']:g} / {s['recordings_max']}"],
        ["WAV thiếu / không đọc được / rỗng", " / ".join(str(len(v)) for v in a["bad_wav"].values())],
        ["File gốc khớp SHA-256 trong CSV", f"{a['orig_sha256']['match']} / {p['rows']}"],
        ["`qc_flag` != ok", len(c["qc_flagged"])],
        ["Audio trùng hoàn toàn", old.shared(a["identical_wav_samples"])],
        [f"Gần im lặng (RMS cả file < {a['near_silent']['threshold_rms_dbfs']} dBFS)",
         old.ids(a["near_silent"]["recordings"])],
        [f"Quá ngắn so với văn bản (> {FAST} từ/giây)", old.ids(sp["too_short"])],
        [f"Quá dài so với văn bản (< {SLOW} từ/giây)", old.ids(sp["too_long"])],
        ["Ký tự lạ trong transcript", ", ".join(f"{k}: {v}" for k, v in t["odd_characters"].items()) or 0],
        [f"Từ OOV trong {t['distinct_words']} từ khác nhau (M2, `{t['dictionary']}`)",
         ", ".join(f"{k}: {v}" for k, v in t["oov_words"].items()) or 0],
        ["Có / không có alignment M2", f"{al['aligned_textgrids']} / {wa['n']}"],
        ["Âm vị canonical tự động (không phải nhãn)", al["canonical_phones"]],
        ["**Nhãn âm vị do người gán trong dataset**", lab["in_dataset"]],
        ["Bản thu dùng được (qc ok, có alignment, không trùng audio)",
         f"{u['recordings']} ({u['speakers']} người, {u['hours']} giờ)"],
    ]  # fmt: skip
    folders = []
    for pkg, dirs in lab["annotation_packages"].items():
        for name, v in dirs.items():
            folders.append([f"`{pkg}/{name}/`", v["textgrids"], v["identical_to_automatic_start"],
                            *v["phones"].values(), v["insertions"]["I"]])  # fmt: skip
    diff = cmp_["differing_paths"]
    return "\n\n".join([
        "# Kiểm kê dữ liệu HANU (`paper1-v1`)",
        f"Sinh bởi `code/07-hanu-full-ft/inventory_hanu.py` lúc {inv['created']}. Không sửa tay. "
        "Không chứa `speaker_id` gốc hay transcript.",
        old.table(["Chỉ số", "Giá trị"], rows),
        "Người nói được nhận biết bằng cột `speaker_id` ẩn danh của `metadata.csv`. Không kiểm tra được "
        "một người dùng hai mã. Số bản thu của từng mã nằm ở `speakers.per_speaker` trong JSON.",
        "## Số bản thu mỗi người nói",
        old.table(["Số bản thu", "Số người nói"], [list(x) for x in c["speakers_by_tasks_done"].items()]),
        "## Bản thu cần chú ý",
        old.table(["`attempt_id`", "Bài", "Thời lượng (s)", "Từ/giây", "`qc_flag`"],
                  [[f"`{q['attempt_id']}`", *list(q.values())[1:]] for q in c["qc_flagged"]]),
        "Các nhóm audio giống hệt nhau. Mỗi nhóm có nhiều bài khác nhau, nên phần lớn bản trong nhóm "
        "không khớp transcript. Loại cả nhóm.",
        old.table(["Nhóm (bài)", "Cùng người nói"],
                  [["; ".join(f"`{r['attempt_id']}` ({r['task_id']})" for r in g["recordings"]),
                    "có" if g["same_speaker"] else "**không**"]
                   for g in a["identical_wav_samples"]["groups"]]),
        "Lý do không có alignment:",
        old.table(["Lý do", "Bản thu"], [[f"`{k}`", v] for k, v in wa["by_reason"].items()]),
        "## Nhãn do người gán",
        f"Dataset gốc có {lab['in_dataset']} nhãn âm vị: {lab['evidence']} `transcript` là văn bản mẫu, "
        "không phải những gì người nói thực sự đọc.",
        "Gói gán nhãn WS6 nằm ngoài dataset. Bảng dưới là trạng thái lúc quét:",
        old.table(["Thư mục", "TextGrid", "Giống hệt bản khởi đầu MFA", "Đúng", "Thay âm", "Bỏ âm",
                   "Không chắc", "Thêm âm"], folders),
        "TextGrid giống hệt bản khởi đầu không chứa sửa đổi nào của người gán. Riêng file thì không "
        "phân biệt được \"đã nghe, không có lỗi\" với \"chưa nghe\".",
        "## Đối chiếu với lần kiểm kê trước",
        old.table(["Chỉ số", "Lần trước", "Lần này"], [[k, *v] for k, v in cmp_["headline"].items()]),
        "Các phần `corpus`, `audio`, `automatic_alignment` và nhãn của `package/`: "
        + ("giống hệt lần trước." if not diff else "khác ở " + ", ".join(f"`{x}`" for x in diff) + "."),
    ]) + "\n"  # fmt: skip


def main() -> None:
    rows = list(ph.metadata().values())
    audio, durations = old.audio_section(ph.DATA, rows, 4)
    corpus = old.corpus_section(rows, durations)
    alignment = old.alignment_section(ph.START_ALIGN.parent, rows, ann)
    labels = {p: old.label_section(ph.PACKAGE.parent / p, ann) for p in PACKAGES}
    speed = {r["attempt_id"]: int(r["n_words"]) / durations[r["attempt_id"]]
             for r in rows if r["attempt_id"] in durations}  # fmt: skip

    # Nhãn trong dataset: chỉ có thể là file khác audio/README/metadata.csv, hoặc một cột nhãn.
    others = sorted(str(p.relative_to(ph.DATA)) for p in ph.DATA.rglob("*")
                    if p.is_file() and p.suffix not in (".wav", ".webm", ".m4a")
                    and p.name not in ("README.md", "metadata.csv"))  # fmt: skip
    columns = [k for k in rows[0] if re.search(r"phone|label|error|score|annot", k)]
    if others or columns:
        raise SystemExit(f"có thể có nhãn trong dataset, cần xem lại: {others} {columns}")

    drop = {q["attempt_id"] for q in corpus["qc_flagged"]}
    drop |= {m["attempt_id"] for m in alignment["without_alignment"]["recordings"]}
    drop |= {r["attempt_id"] for g in audio["identical_wav_samples"]["groups"] for r in g["recordings"]}
    use = [r for r in rows if r["attempt_id"] not in drop]

    prev = json.loads(PREVIOUS.read_text(encoding="utf-8"))
    now = {"corpus": corpus, "audio": audio, "automatic_alignment": alignment, "labels": labels["package"]}
    now = json.loads(json.dumps(now))
    head = lambda x: {"Người nói": x["corpus"]["speakers"], "Bản thu": x["corpus"]["recordings"],
                      "Tổng giờ": x["audio"]["duration"]["total_h"],
                      "Bản thu có alignment": x["automatic_alignment"]["aligned_textgrids"]}  # fmt: skip
    before, after = head(prev), head(now)
    inv = {
        "dataset": "HANU paper1-v1",
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "pairing": pairing(rows, audio),
        "speakers": speakers(rows, durations),
        "reading_speed": {"too_fast_wps": FAST, "too_slow_wps": SLOW,
                          "too_short": sorted(k for k, v in speed.items() if v > FAST),
                          "too_long": sorted(k for k, v in speed.items() if v < SLOW)},
        "text": text_check(rows),
        "usable": {"recordings": len(use), "speakers": len({r["speaker_id"] for r in use}),
                   "hours": round(sum(durations[r["attempt_id"]] for r in use) / 3600, 3)},
        "human_labels": {"in_dataset": 0,
                         "evidence": "chỉ có README, metadata.csv (không có cột nhãn) và hai thư mục audio.",
                         "annotation_packages": {p: v["human_folders"] for p, v in labels.items()}},
        "corpus": corpus, "audio": audio, "automatic_alignment": alignment,
        "previous": {"headline": {k: [before[k], after[k]] for k in after},
                     "differing_paths": sorted(d for k in now for d in differences(prev[k], now[k], k))},
    }  # fmt: skip
    text, md = json.dumps(inv, ensure_ascii=False, indent=1), markdown(inv)
    if any(r["speaker_id"] in text + md for r in rows):
        raise SystemExit("không ghi: kết quả chứa speaker_id gốc")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hanu_inventory.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    (OUT / "hanu_inventory.md").write_text(md, encoding="utf-8", newline="\n")
    print(f"đã ghi {OUT}")


if __name__ == "__main__":
    main()

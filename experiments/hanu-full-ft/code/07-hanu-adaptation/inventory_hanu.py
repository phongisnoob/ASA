"""Inventory of the HANU dataset (paper1-v1). Reads the data only, never writes there.

    python inventory_hanu.py [--data DIR] [--align-dir DIR] [--package DIR] [--asa-dir DIR]
                             [--out DIR] [--workers 6]

Writes OUT/hanu_inventory.json and OUT/hanu_inventory.md (every number in the md comes from the
json). Outputs are committed: no speaker_id, no transcript, no annotator name.

Human labels are read from PACKAGE/{annotated,annotated_first,annotated_second}/*.TextGrid only.
Phones in ALIGN_DIR and PACKAGE/textgrids are automatic canonical phones (MFA on the prompt text),
never labels. Re-run after the annotators deliver files to update the label numbers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

sys.dont_write_bytecode = True  # --asa-dir is imported from, not written to

HERE = Path(__file__).resolve()
PROJECTS = HERE.parents[4]
ANNOT_DIRS = ("annotated", "annotated_first", "annotated_second")
SILENT_DBFS = -50.0  # whole-file RMS below this = near-silent
CLIP_LEVEL = 32767  # |int16 sample| at or above this = clipped
CLIP_FRACTION = 0.001  # recording flagged above this fraction of clipped samples
DURATION_TOL_S = 0.05
UNREADABLE = "unreadable"


def scan_recording(data: Path, row: dict) -> dict:
    """Audio facts of one recording, plus the SHA-256 of its original file."""
    out: dict = {"id": row["attempt_id"]}
    orig, wav = data / row["audio_orig_path"], data / row["audio_16k_path"]
    if orig.is_file():
        with orig.open("rb") as s:
            out["orig_sha"] = hashlib.file_digest(s, "sha256").hexdigest()
    if not wav.is_file():
        return out | {"error": "missing"}
    try:
        with sf.SoundFile(wav) as f:
            out |= {"rate": f.samplerate, "channels": f.channels, "subtype": f.subtype}
            x = f.read(dtype="int16")
    except Exception:
        return out | {"error": UNREADABLE}
    if not len(x):
        return out | {"error": "empty"}
    rms = float(np.sqrt(np.mean(x.astype(np.float32) ** 2))) / 32768
    return out | {
        "duration": len(x) / out["rate"],
        "pcm_sha": hashlib.sha256(x.tobytes()).hexdigest(),
        "dbfs": 20 * np.log10(max(rms, 1e-9)),
        "clip": float(np.mean(np.abs(x.astype(np.int32)) >= CLIP_LEVEL)),
    }


def shared_hashes(hashes: dict[str, str], meta: dict[str, dict]) -> dict:
    """Groups of recordings with identical content, within and across speakers."""
    groups = defaultdict(list)
    for rid, h in hashes.items():
        groups[h].append(rid)
    groups = [sorted(g) for g in groups.values() if len(g) > 1]
    return {
        "groups": [{"recordings": [{"attempt_id": r, "task_id": meta[r]["task_id"]} for r in g],
                    "same_speaker": len({meta[r]["speaker_id"] for r in g}) == 1}
                   for g in groups],
    }  # fmt: skip


def dist(values: list[float]) -> dict:
    v = np.array(values)
    return {"n": len(v), "total_h": round(v.sum() / 3600, 3), "min_s": round(v.min(), 3),
            "median_s": round(float(np.median(v)), 3), "max_s": round(v.max(), 3)}  # fmt: skip


def audio_section(data: Path, rows: list[dict], workers: int) -> tuple[dict, dict[str, float]]:
    with ThreadPoolExecutor(workers) as pool:
        scans = list(pool.map(lambda r: scan_recording(data, r), rows))
    meta = {r["attempt_id"]: r for r in rows}
    ok = [s for s in scans if "error" not in s]
    durations = {s["id"]: s["duration"] for s in ok}
    diff = {r["attempt_id"]: abs(durations[r["attempt_id"]] - float(r["duration_s"]))
            for r in rows if r["attempt_id"] in durations}  # fmt: skip
    files = {}
    for folder, column in (("audio_16k", "audio_16k_path"), ("audio_orig", "audio_orig_path")):
        disk = {f"{folder}/{p.name}" for p in (data / folder).iterdir()}
        listed = {r[column] for r in rows}
        files[folder] = {"on_disk": len(disk), "in_csv": len(listed),
                         "missing": sorted(listed - disk), "extra": sorted(disk - listed)}  # fmt: skip
    clipped = sorted((s for s in ok if s["clip"] > CLIP_FRACTION), key=lambda s: -s["clip"])
    dbfs = [s["dbfs"] for s in ok]
    junk = data.parent / "__MACOSX"
    return {
        "files": files,
        "macosx_junk_files": sum(p.is_file() for p in junk.rglob("*")) if junk.is_dir() else 0,
        "wav_format": dict(Counter(f"{s['subtype']}/{s['rate']} Hz/{s['channels']} ch" for s in ok)),
        "bad_wav": {k: sorted(s["id"] for s in scans if s.get("error") == k)
                    for k in ("missing", UNREADABLE, "empty")},
        "duration": dist(list(durations.values())),
        "duration_qc_ok": dist([durations[r["attempt_id"]] for r in rows
                                if r["qc_flag"] == "ok" and r["attempt_id"] in durations]),
        "duration_mismatch": {"tolerance_s": DURATION_TOL_S, "max_abs_diff_s": round(max(diff.values()), 4),
                              "recordings": sorted(k for k, d in diff.items() if d > DURATION_TOL_S)},
        "near_silent": {"threshold_rms_dbfs": SILENT_DBFS,
                        "recordings": sorted(s["id"] for s in ok if s["dbfs"] < SILENT_DBFS)},
        "rms_dbfs": {"min": round(min(dbfs), 1), "median": round(float(np.median(dbfs)), 1),
                     "max": round(max(dbfs), 1)},
        "clipping": {"sample_level": CLIP_LEVEL, "flag_fraction": CLIP_FRACTION,
                     "n_any_clipped_sample": sum(s["clip"] > 0 for s in ok),
                     "n_flagged": len(clipped),
                     "worst": [{"attempt_id": s["id"], "fraction": round(s["clip"], 5)}
                               for s in clipped[:10]]},
        "original_formats": dict(Counter(r["orig_format"] for r in rows)),
        "original_format_vs_extension_mismatch": sorted(
            r["attempt_id"] for r in rows
            if Path(r["audio_orig_path"]).suffix.lstrip(".") != r["orig_format"]),
        "orig_sha256": {
            "match": sum(s.get("orig_sha") == r["orig_sha256"] for s, r in zip(scans, rows)),
            "mismatch": sorted(s["id"] for s, r in zip(scans, rows)
                               if s.get("orig_sha") != r["orig_sha256"])},
        "identical_originals": shared_hashes(
            {s["id"]: s["orig_sha"] for s in scans if "orig_sha" in s}, meta),
        "identical_wav_samples": shared_hashes({s["id"]: s["pcm_sha"] for s in ok}, meta),
    }, durations  # fmt: skip


def sentences(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def corpus_section(rows: list[dict], durations: dict[str, float]) -> dict:
    by_speaker, by_task = defaultdict(list), defaultdict(list)
    for r in rows:
        by_speaker[r["speaker_id"]].append(r)
        by_task[r["task_id"]].append(r)
    texts = {t: {r["transcript"] for r in rs} for t, rs in by_task.items()}
    tasks_done = {s: len({r["task_id"] for r in rs}) for s, rs in by_speaker.items()}
    prompt_tasks = defaultdict(set)
    for task, versions in texts.items():
        for text in versions:
            for line in sentences(text):
                prompt_tasks[line.lower()].add(task)
    repeats = Counter((r["speaker_id"], r["task_id"]) for r in rows)
    full = {s for s, n in tasks_done.items() if n == len(by_task)}
    table = []
    for task, rs in sorted(by_task.items()):
        d = [durations[r["attempt_id"]] for r in rs if r["attempt_id"] in durations]
        table.append({"task_id": task, "block": rs[0]["block_code"], "words": int(rs[0]["n_words"]),
                      "sentences": len(sentences(rs[0]["transcript"])), "recordings": len(rs),
                      "m4a": sum(r["orig_format"] == "m4a" for r in rs),
                      "median_s": round(float(np.median(d)), 1),
                      "hours": round(sum(d) / 3600, 2)})  # fmt: skip
    return {
        "speakers": len(by_speaker),
        "recordings": len(rows),
        "duplicate_attempt_ids": len(rows) - len({r["attempt_id"] for r in rows}),
        "prompt_sentences_read": sum(len(sentences(r["transcript"])) for r in rows),
        "words_read": sum(int(r["n_words"]) for r in rows),
        "n_words_column_mismatch": sum(len(r["transcript"].split()) != int(r["n_words"]) for r in rows),
        "tasks": len(by_task),
        "tasks_with_more_than_one_text": sum(len(v) > 1 for v in texts.values()),
        "distinct_prompt_sentences": len(prompt_tasks),
        "prompt_sentences_in_more_than_one_task": sum(len(v) > 1 for v in prompt_tasks.values()),
        "speakers_by_tasks_done": {str(k): v for k, v in sorted(Counter(tasks_done.values()).items())},
        "complete_set_speakers": len(full),
        "complete_set_recordings": sum(r["speaker_id"] in full for r in rows),
        "metadata_column_mismatch": {
            "n_tasks_done": sum(int(r["n_tasks_done"]) != tasks_done[r["speaker_id"]] for r in rows),
            "complete_set": sum((r["complete_set"] == "True") != (r["speaker_id"] in full)
                                for r in rows)},
        "duplicate_speaker_task_pairs": sum(n > 1 for n in repeats.values()),
        "qc_flag": dict(Counter(r["qc_flag"] for r in rows)),
        "qc_flagged": [{k: r[k] for k in ("attempt_id", "task_id", "duration_s", "words_per_sec",
                                          "qc_flag")} for r in rows if r["qc_flag"] != "ok"],
        "by_task": table,
    }  # fmt: skip


def label_section(package: Path, ann) -> dict:
    """Counts of human labels actually present in the annotation package."""
    folders = {}
    for name in ANNOT_DIRS:
        status, inserted, same, issues = Counter(), Counter(), 0, []
        files = sorted((package / name).glob("*.TextGrid"))
        for path in files:
            a = ann.read_annotation(path)
            status.update(c.label for c in a.canon)
            inserted.update(a.insertions.values())
            issues += a.issues
            start = package / "textgrids" / path.name
            same += start.is_file() and ann.read_annotation(start).canon == a.canon and not a.insertions
        folders[name] = {
            "textgrids": len(files), "identical_to_automatic_start": same,
            "phones": {k: status[k] for k in ("C", "S", "D", "U")},
            "insertions": {k: inserted[k] for k in ("I", "U")},
            # malformed labels are absent from `phones`; out-of-set phones are already under U
            "malformed": sum("outside the 39 set" not in i for i in issues),
            "issues": issues}  # fmt: skip
    start_files = sorted((package / "textgrids").glob("*.TextGrid"))
    start = [ann.read_annotation(p) for p in start_files]
    final = folders["annotated"]
    p = final["phones"]
    certain = p["C"] + p["S"] + p["D"]
    first = final["textgrids"] or folders["annotated_first"]["textgrids"]
    n_raters = int(first > 0) + int(folders["annotated_second"]["textgrids"] > 0)
    return {
        "n_phone_labelled_utterances": final["textgrids"],
        "unit": "recording (one TextGrid in annotated/)",
        "n_raters": n_raters,
        "error_rate": round((p["S"] + p["D"]) / certain, 5) if certain else None,
        "error_rate_reason": None if certain else "no human phone labels exist in annotated/",
        "n_iaa_pairs": len({f.name for f in (package / "annotated_first").glob("*.TextGrid")}
                           & {f.name for f in (package / "annotated_second").glob("*.TextGrid")}),
        "human_folders": folders,
        "n_labels_to_unk": p["U"] + final["insertions"]["U"] + final["malformed"],
        "automatic_start_textgrids": {
            "files": len(start_files),
            "speakers": len({f.name.split("_")[0] for f in start_files}),
            "canonical_phones": sum(len(a.canon) for a in start),
            "error_labels": sum(c.label != "C" for a in start for c in a.canon)
            + sum(len(a.insertions) for a in start)},
    }  # fmt: skip


def alignment_section(align_dir: Path, rows: list[dict], ann) -> dict:
    """Automatic canonical phones (MFA). These are not labels."""
    summary = json.loads((align_dir / "alignment_summary.json").read_text(encoding="utf-8"))
    meta = {r["attempt_id"]: r for r in rows}
    tried = {s["sample_id"].removeprefix("P1_"): s for s in summary["samples"]}
    grids = {p.stem.removeprefix("P1_"): p for p in (align_dir / "textgrids").rglob("*.TextGrid")}
    phones, outside, spn_words, spn_files = Counter(), Counter(), Counter(), set()
    for rid, path in grids.items():
        tiers = ann.parse_textgrid(path.read_text(encoding="utf-8-sig"))
        for iv in tiers["phones"]:
            label = re.sub(r"\d$", "", iv.text.strip())
            if label.lower() == "spn":
                mid = (iv.start + iv.end) / 2
                spn_words[next((w.text for w in tiers["words"] if w.start <= mid < w.end), "?")] += 1
                spn_files.add(rid)
            elif label.lower() not in ann.SILENCE:
                (phones if label in ann.PHONES else outside)[label] += 1
    # Words without a CMUdict entry, from the M2 token records: one text per task is enough only
    # if texts are identical per task, so use one record per distinct text.
    no_dict, seen = Counter(), Counter(meta[r]["transcript"] for r in tried)
    done = set()
    for rid, s in tried.items():
        text = meta[rid]["transcript"]
        if text in done:
            continue
        done.add(text)
        record = json.loads((align_dir / "json" / s["json"]).read_text(encoding="utf-8"))
        for tok in record["tokens"]:
            if not any(v["source"] == "cmudict" for v in tok["variants"]):
                no_dict[tok["normalized_token"]] += seen[text]
    missing, reasons, failed_by_speaker = [], Counter(), Counter()
    for rid, r in meta.items():
        if rid in grids:
            continue
        if rid not in tried:
            reason = f"not sent to MFA (qc_flag={r['qc_flag']})"
        else:
            failed_by_speaker[r["speaker_id"]] += 1
            record = json.loads((align_dir / "json" / tried[rid]["json"]).read_text(encoding="utf-8"))
            errors = [f for f in record["quality_flags"] if f["severity"] == "error"]
            reason = "MFA failed: " + ", ".join(sorted({f["code"] for f in errors}))
        reasons[reason] += 1
        missing.append({"attempt_id": rid, "task_id": r["task_id"], "reason": reason})
    aligned = [meta[r] for r in grids if r in meta]
    return {
        "note": "automatic canonical phones from the prompt text, NOT human labels",
        "mfa_version": summary["mfa_version"],
        "sent_to_mfa": len(tried),
        "aligned_textgrids": len(grids),
        "aligned_not_in_metadata": len(set(grids) - set(meta)),
        "aligned_speakers": len({r["speaker_id"] for r in aligned}),
        "aligned_prompt_sentences": sum(len(sentences(r["transcript"])) for r in aligned),
        "canonical_phones": sum(phones.values()) + sum(outside.values()),
        "distinct_phones": len(phones),
        "arpabet39_not_seen": sorted(ann.PHONES - set(phones)),
        "phones_outside_arpabet39": dict(outside),
        "spn_intervals": sum(spn_words.values()),
        "spn_recordings": len(spn_files),
        "spn_words": dict(spn_words.most_common()),
        "words_without_cmudict_entry": dict(no_dict.most_common()),
        "phone_counts": dict(phones.most_common()),
        "without_alignment": {"n": len(missing), "by_reason": dict(reasons),
                              "by_task": dict(sorted(Counter(m["task_id"] for m in missing).items())),
                              "mfa_failures_per_speaker": sorted(failed_by_speaker.values(), reverse=True),
                              "recordings": missing},
    }  # fmt: skip


def table(header: list[str], rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in line) + " |" for line in lines)


def ids(items: list) -> str:
    return f"{len(items)}" + (": " + ", ".join(f"`{i}`" for i in items) if items else "")


def shared(d: dict) -> str:
    cross = sum(not g["same_speaker"] for g in d["groups"])
    return f"{len(d['groups'])} nhóm, trong đó {cross} nhóm có ≥ 2 người nói"


def markdown(inv: dict) -> str:
    c, a, lab, al = inv["corpus"], inv["audio"], inv["labels"], inv["automatic_alignment"]
    d, dq, st = a["duration"], a["duration_qc_ok"], lab["automatic_start_textgrids"]
    rate = lab["error_rate"]
    files = a["files"]
    clip = a["clipping"]
    labelled = lab["n_phone_labelled_utterances"]
    parts = [
        "# Kiểm kê dữ liệu HANU (`paper1-v1`)",
        "File này do `code/07-hanu-adaptation/inventory_hanu.py` sinh từ `hanu_inventory.json`. "
        "Không sửa tay. Không chứa `speaker_id` hay transcript.",
        "## Tóm tắt",
        table(["Chỉ số", "Giá trị"], [
            ["Người nói", c["speakers"]],
            ["Bản thu", c["recordings"]],
            ["Câu mẫu đã đọc (dòng khác rỗng của `transcript`)", c["prompt_sentences_read"]],
            ["Từ đã đọc", c["words_read"]],
            ["Tổng thời lượng (giờ)", d["total_h"]],
            ["Âm vị canonical **tự động** (MFA, không phải nhãn)", al["canonical_phones"]],
            ["**Bản thu có nhãn âm vị do người gán**", labelled],
            ["**Số người gán nhãn**", lab["n_raters"]],
            ["**Tỷ lệ lỗi dương**", "không có (null)" if rate is None else rate]]),
        "## Nhãn do người gán",
        table(["Thư mục trong gói gán nhãn", "TextGrid", "Giống hệt bản khởi đầu", "Đúng", "Thay âm",
               "Bỏ âm", "Không chắc", "Thêm âm"],
              [[f"`{k}/`", v["textgrids"], v["identical_to_automatic_start"], *v["phones"].values(),
                v["insertions"]["I"]] for k, v in lab["human_folders"].items()]),
        ("**Dataset hiện không có nhãn phát âm.** `transcript` là văn bản mẫu, không phải những gì "
         "người nói thực sự đọc. Vì vậy chưa tính được tỷ lệ lỗi, F1, PR-AUC, FRR hay Cohen's κ, và "
         "chưa có nhãn để fine-tune." if not labelled else
         f"Có {labelled} bản thu đã gán nhãn. Lỗi định dạng nhãn: {len(lab['human_folders']['annotated']['issues'])}. "
         f"Cặp bản thu dùng được cho IAA: {lab['n_iaa_pairs']}."),
        f"Gói gán nhãn có {st['files']} TextGrid khởi đầu của {st['speakers']} người nói "
        f"({st['canonical_phones']} âm vị, {st['error_labels']} nhãn lỗi). Các file này do MFA sinh "
        "tự động. **Không được tính là nhãn.**",
        "## Audio",
        table(["Kiểm tra", "Kết quả"], [
            ["Định dạng `audio_16k`", "; ".join(f"{k}: {v}" for k, v in a["wav_format"].items())],
            ["Thời lượng min / trung vị / max (s), mọi bản",
             f"{d['min_s']} / {d['median_s']} / {d['max_s']}"],
            ["Thời lượng min / trung vị / max (s), bản `qc_flag = ok`",
             f"{dq['min_s']} / {dq['median_s']} / {dq['max_s']}"],
            ["Định dạng gốc", ", ".join(f"{k}: {v}" for k, v in a["original_formats"].items())],
            ["Đuôi file khác `orig_format`", ids(a["original_format_vs_extension_mismatch"])],
            *[[f"`{k}`: trên đĩa / trong CSV / thiếu / thừa",
               f"{v['on_disk']} / {v['in_csv']} / {len(v['missing'])} / {len(v['extra'])}"]
              for k, v in files.items()],
            ["SHA-256 file gốc khớp CSV", f"{a['orig_sha256']['match']} / {c['recordings']}"],
            ["WAV thiếu", ids(a["bad_wav"]["missing"])],
            ["WAV không đọc được", ids(a["bad_wav"][UNREADABLE])],
            ["WAV rỗng", ids(a["bad_wav"]["empty"])],
            [f"Lệch `duration_s` > {a['duration_mismatch']['tolerance_s']} s",
             ids(a["duration_mismatch"]["recordings"])],
            [f"Gần như im lặng (RMS cả file < {a['near_silent']['threshold_rms_dbfs']} dBFS)",
             ids(a["near_silent"]["recordings"])],
            ["RMS min / trung vị / max (dBFS)", " / ".join(map(str, a["rms_dbfs"].values()))],
            [f"Có ít nhất 1 mẫu clipping (\\|x\\| ≥ {clip['sample_level']})", clip["n_any_clipped_sample"]],
            [f"Clipping > {clip['flag_fraction']:.1%} số mẫu", clip["n_flagged"]],
            ["File gốc trùng SHA-256", shared(a["identical_originals"])],
            ["WAV trùng nội dung", shared(a["identical_wav_samples"])],
            ["File rác `__MACOSX` (bỏ qua)", a["macosx_junk_files"]]]),
    ]
    if clip["worst"]:
        parts += ["Các bản clipping nặng nhất:",
                  table(["`attempt_id`", "Tỷ lệ mẫu"],
                        [[f"`{w['attempt_id']}`", f"{w['fraction']:.3%}"] for w in clip["worst"]])]
    if a["identical_wav_samples"]["groups"]:
        parts += ["Các bản thu có audio giống hệt nhau. Nếu cùng người nói nhưng khác bài thì ít nhất một "
                  "bản có audio không khớp `transcript`: phải loại hoặc nghe lại. Nếu khác người nói thì "
                  "có nguy cơ leakage.",
                  table(["Bản thu (bài)", "Cùng người nói"],
                        [["; ".join(f"`{r['attempt_id']}` ({r['task_id']})" for r in g["recordings"]),
                          "có" if g["same_speaker"] else "**không**"]
                         for g in a["identical_wav_samples"]["groups"]])]
    parts += [
        "## Người nói và bài đọc",
        table(["Số bài đã đọc", "Số người nói"], list(map(list, c["speakers_by_tasks_done"].items()))),
        f"- Đủ {c['tasks']} bài: {c['complete_set_speakers']} người, {c['complete_set_recordings']} bản thu.\n"
        f"- Cặp (người nói, bài) trùng: {c['duplicate_speaker_task_pairs']}. "
        f"`attempt_id` trùng: {c['duplicate_attempt_ids']}.\n"
        f"- Dòng CSV sai `n_words` / `n_tasks_done` / `complete_set`: {c['n_words_column_mismatch']} / "
        f"{c['metadata_column_mismatch']['n_tasks_done']} / {c['metadata_column_mismatch']['complete_set']}.\n"
        f"- Bài có hơn một phiên bản văn bản: {c['tasks_with_more_than_one_text']}.\n"
        f"- Chỉ có {c['distinct_prompt_sentences']} câu mẫu khác nhau; "
        f"{c['prompt_sentences_in_more_than_one_task']} câu nằm trong hơn một bài. Mọi người nói đọc "
        "cùng văn bản, nên split speaker-disjoint **không** text-disjoint.",
        table(["Bài", "Nhóm", "Từ", "Câu", "Bản thu", "M4A", "Trung vị (s)", "Giờ"],
              [list(t.values()) for t in c["by_task"]]),
        "`qc_flag`: " + ", ".join(f"{k} = {v}" for k, v in c["qc_flag"].items()) + ".",
        table(["`attempt_id`", "Bài", "Thời lượng (s)", "Từ/giây", "`qc_flag`"],
              [[f"`{q['attempt_id']}`", *list(q.values())[1:]] for q in c["qc_flagged"]]),
        "## Âm vị canonical tự động (MFA)",
        "Đây là âm vị chuẩn suy ra từ văn bản mẫu, **không phải nhãn của người**.",
        table(["Kiểm tra", "Kết quả"], [
            ["Phiên bản MFA", al["mfa_version"]],
            ["Bản thu gửi vào MFA / có TextGrid", f"{al['sent_to_mfa']} / {al['aligned_textgrids']}"],
            ["Người nói có ít nhất 1 TextGrid", al["aligned_speakers"]],
            ["Câu mẫu trong các bản có TextGrid", al["aligned_prompt_sentences"]],
            ["Tổng âm vị canonical", al["canonical_phones"]],
            ["Số âm vị ARPAbet khác nhau (bộ chuẩn 39)", al["distinct_phones"]],
            ["Âm vị ARPAbet không xuất hiện", ", ".join(al["arpabet39_not_seen"]) or 0],
            ["Âm vị ngoài bộ 39",
             ", ".join(f"{k}: {v}" for k, v in al["phones_outside_arpabet39"].items()) or 0],
            ["Khoảng `spn` / số bản thu", f"{al['spn_intervals']} / {al['spn_recordings']}"],
            ["Từ OOV bị gán `spn`", ", ".join(f"{k}: {v}" for k, v in al["spn_words"].items()) or 0],
            ["Từ không có trong CMUdict (số lần đọc)",
             ", ".join(f"{k}: {v}" for k, v in al["words_without_cmudict_entry"].items()) or 0],
            ["Bản thu không có alignment", al["without_alignment"]["n"]]]),
        table(["Lý do không có alignment", "Bản thu"],
              [[f"`{k}`", v] for k, v in al["without_alignment"]["by_reason"].items()]),
        "Số bản MFA thất bại của từng người nói có lỗi: "
        + ", ".join(map(str, al["without_alignment"]["mfa_failures_per_speaker"])) + ".",
        "MFA không ghi nguyên nhân chi tiết hơn cho từng bản thất bại. Danh sách `attempt_id` nằm ở "
        "`automatic_alignment.without_alignment` trong JSON.",
        table(["Âm vị", "Số lần"], list(map(list, al["phone_counts"].items()))),
        "## Chính sách `<unk>`",
        "Theo `l2arctic_6spk_masked.py`: nhãn realized là `err`, `X*`, sai định dạng hoặc ngoài bộ âm vị "
        "được thay bằng `<unk>`, không bỏ cả câu. Hàng MDD và insertion gap có `<unk>` bị loại; câu có "
        "`<unk>` không tính PER. Hàm này áp dụng cho nhãn của người. "
        f"Hiện số nhãn phải đổi thành `<unk>` là {lab['n_labels_to_unk']} trên {labelled} bản thu có nhãn. "
        f"Phía canonical có {sum(al['phones_outside_arpabet39'].values()) + al['spn_intervals']} âm vị "
        "ngoài bộ 39 hoặc `spn`.",
        "## Giới hạn",
        "- Chỉ phát hiện được audio trùng hoàn toàn. Không kiểm tra được một người dùng hai "
        "`speaker_id`, cũng không kiểm tra được trùng người với L2-ARCTIC/GMU bằng danh tính.\n"
        "- Không kiểm tra người nói có đọc đúng văn bản mẫu hay không.",
    ]  # fmt: skip
    return "\n\n".join(parts) + "\n"


def main() -> None:
    tmp = PROJECTS / "ASA-platform/.tmp"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, default=os.environ.get("HANU_DATA", "D:/paper1-v1/paper1-v1"))
    ap.add_argument("--align-dir", type=Path, default=tmp / "paper1_eval/m2_alignment")
    ap.add_argument("--package", type=Path, default=tmp / "paper1_annot/package")
    ap.add_argument("--asa-dir", type=Path, default=os.environ.get("ASA_DIR", PROJECTS / "ASA-c55e62e"))
    ap.add_argument("--out", type=Path, default=HERE.parents[2] / "results/07-hanu-adaptation")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    for folder in ANNOT_DIRS:  # a wrong --package must not look like "no labels"
        if not (args.package / folder).is_dir():
            ap.error(f"--package has no {folder}/ folder: {args.package}")
    sys.path.insert(0, str(args.asa_dir / "scripts/multidataset"))
    import eval_paper1_annotations as ann

    with (args.data / "metadata.csv").open(encoding="utf-8-sig", newline="") as s:
        rows = list(csv.DictReader(s))
    audio, durations = audio_section(args.data, rows, args.workers)
    inv = {
        "dataset": "HANU paper1-v1",
        "corpus": corpus_section(rows, durations),
        "audio": audio,
        "labels": label_section(args.package, ann),
        "automatic_alignment": alignment_section(args.align_dir, rows, ann),
    }
    text, md = json.dumps(inv, ensure_ascii=False, indent=1), markdown(inv)
    leaked = [r["speaker_id"] for r in rows if r["speaker_id"] in text + md]
    if leaked:
        raise SystemExit("refusing to write: outputs contain speaker_id values")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "hanu_inventory.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    (args.out / "hanu_inventory.md").write_text(md, encoding="utf-8", newline="\n")
    print(f"wrote hanu_inventory.json and hanu_inventory.md to {args.out}")


if __name__ == "__main__":
    main()

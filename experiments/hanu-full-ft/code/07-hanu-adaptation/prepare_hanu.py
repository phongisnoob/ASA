"""Chia tập HANU theo người nói, dựng `hanu_bundle/` và kiểm tra leakage.

    python prepare_hanu.py split
    python prepare_hanu.py build [--annotated DIR] [--bundle DIR]
    python prepare_hanu.py build --limit 12 --synthetic-labels 1 --bundle SCRATCH/hanu_bundle
    python prepare_hanu.py audit

split  158 người nói -> train/cal/test, cố định trước khi có nhãn. P1S01..P1S20 luôn ở Test. Phân
       tầng theo định dạng thu x tertile tốc độ đọc, vì chưa có tỷ lệ lỗi để phân tầng.
build  Cắt bản thu thành câu (textgrid_to_archives.segments), chạy M2/MFA trên từng câu, ghi
       bundle. Nhãn chỉ lấy từ TextGrid do người sửa trong --annotated, tên `<mã>_<bài>.TextGrid`,
       của bất kỳ người nói nào trong splits.json. Bản thu P1S chưa được gán nhãn dùng TextGrid
       khởi đầu của MFA với label_source = none: có audio và canonical, không có nhãn.
       Nhãn không chắc (`err`, `X*`, sai định dạng) thành `<unk>`: giữ câu, không chấm âm vị đó,
       không đưa câu vào refs.json. Vị trí bị che nằm ở bundle_manifest.json, khóa `masked`.
       --synthetic-labels chỉ để smoke test: nhãn lỗi giả, split giả, label_source =
       synthetic_smoke, không được ghi vào repo hay bundle thật.
audit  Ghi leakage_audit_hanu.txt; exit 1 nếu có vi phạm.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import hanu_common as hc

HERE = Path(__file__).resolve()
PROJECTS = HERE.parents[4]
RESULTS = HERE.parents[2] / "results/07-hanu-adaptation"
DATA = Path(os.environ.get("HANU_DATA", "D:/paper1-v1/paper1-v1"))
ASA = Path(os.environ.get("ASA_DIR", PROJECTS / "ASA-c55e62e"))
PLATFORM = PROJECTS / "ASA-platform"
PACKAGE = PLATFORM / ".tmp/paper1_annot/package"
SELECTION = PACKAGE.parent / "selection.json"
START_ALIGN = PLATFORM / ".tmp/paper1_eval/m2_alignment/textgrids"
EXTERNAL = PLATFORM / "data/manifests/multi_dataset/unified_manifest.csv"
DRIVE = PROJECTS / "icisn2027-asa-drive/doan-tuan-phong/07-hanu-adaptation"
MFA_ENV = Path.home() / "miniforge3/envs/asa-mfa-343"

sys.dont_write_bytecode = True  # chỉ import từ ASA, không ghi vào đó
sys.path[:0] = [str(ASA / "scripts/multidataset")]
sys.path[:0] = [str(ASA / f"modules/{m}/src") for m in ("m2", "m3", "m4")]

SPLIT_SEED = 20261215  # cùng seed với lần chọn P1S01..P1S20
SIZES = {"test": 35, "cal": 28}  # còn lại là train: 95/28/35 = 60/18/22 %
MASK = "<unk>"
PHONES = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW B CH D DH F G HH JH K L M N NG P R S "
                   "SH T TH V W Y Z ZH".split())  # fmt: skip
# Lỗi giả cho smoke test, theo các nhóm lỗi hay gặp ở người Việt.
FAKE_SUB = {"TH": "T", "DH": "D", "IY": "IH", "IH": "IY", "UW": "UH", "UH": "UW", "AE": "EH",
            "EH": "AE", "SH": "S", "ZH": "Z", "CH": "SH", "JH": "Z"}  # fmt: skip
FAKE_DROP = {"T", "D", "S", "Z", "K", "P", "G", "F", "V"}


def metadata() -> dict[str, dict]:
    return {r["attempt_id"]: r for r in hc.read_csv(DATA / "metadata.csv")}


def speaker_codes(rows) -> dict[str, str]:
    """speaker_id -> mã. P1S giữ mã đã đăng ký; còn lại H001.. theo speaker_id đã sắp xếp."""
    items = json.loads(SELECTION.read_text(encoding="utf-8"))["items"]
    codes = {i["speaker_id"]: i["speaker_code"] for i in items}
    rest = sorted({r["speaker_id"] for r in rows} - set(codes))
    return codes | {s: f"H{k:03d}" for k, s in enumerate(rest, 1)}


# ---- split ------------------------------------------------------------------------------------


def excluded_recordings(meta: dict[str, dict]) -> dict[str, str]:
    inv = json.loads((RESULTS / "hanu_inventory.json").read_text(encoding="utf-8"))
    out = {a: f"qc_flag={r['qc_flag']}" for a, r in meta.items() if r["qc_flag"] != "ok"}
    for group in inv["audio"]["identical_wav_samples"]["groups"]:
        for r in group["recordings"]:
            out[r["attempt_id"]] = "audio giống hệt một bản thu của bài khác"
    return out


def assign(strata: dict[str, str]) -> dict[str, str]:
    """Mã -> split. Mỗi chỗ còn trống của Test rồi Cal được trao cho tầng đang thiếu nhiều nhất."""
    split = {c: "test" for c in strata if c.startswith("P1S")}
    size = Counter(strata.values())
    pools = {}
    for s in sorted(size):
        pools[s] = sorted(c for c in strata if strata[c] == s and c not in split)
        random.Random(f"{SPLIT_SEED}:{s}").shuffle(pools[s])
    for name, total in SIZES.items():
        have = Counter(strata[c] for c, v in split.items() if v == name)
        while sum(have.values()) < total:
            s = max((s for s in sorted(size) if pools[s]),
                    key=lambda s: total * size[s] / len(strata) - have[s])  # fmt: skip
            split[pools[s].pop()] = name
            have[s] += 1
    return {c: split.get(c, "train") for c in strata}


def cmd_split(a) -> None:
    meta = metadata()
    code = speaker_codes(meta.values())
    bad = excluded_recordings(meta)
    inv = json.loads((RESULTS / "hanu_inventory.json").read_text(encoding="utf-8"))
    no_align = {r["attempt_id"] for r in inv["automatic_alignment"]["without_alignment"]["recordings"]}
    by_code = defaultdict(list)
    for r in meta.values():
        by_code[code[r["speaker_id"]]].append(r)
    fmt, speed = {}, {}
    for c, rows in by_code.items():
        used = [r for r in rows if r["attempt_id"] not in bad]
        (fmt[c],) = {r["orig_format"] for r in rows}
        speed[c] = sum(float(r["words_per_sec"]) for r in used) / len(used)
    order = sorted(speed.values())
    cuts = [order[len(order) // 3], order[2 * len(order) // 3]]
    tertile = {c: sum(v >= t for t in cuts) for c, v in speed.items()}
    strata = {c: f"{fmt[c]}/t{tertile[c]}" for c in sorted(by_code)}
    split = assign(strata)
    members = {s: sorted(c for c in split if split[c] == s) for s in ("train", "cal", "test")}

    human = [u for u in collect(split_of=split, code=code, meta=meta, bad=bad,
                                annotated=a.annotated)[0] if u["label_source"] == hc.HUMAN]  # fmt: skip
    gates = hc.stage_gate(human)
    speakers = {}
    for c in sorted(by_code):
        recs = [{"attempt_id": r["attempt_id"], "task_id": r["task_id"],
                 "excluded": bad.get(r["attempt_id"]),
                 "automatic_alignment": r["attempt_id"] not in no_align}
                for r in sorted(by_code[c], key=lambda r: r["task_id"])]  # fmt: skip
        speakers[c] = {"split": split[c], "stratum": strata[c], "recordings": recs}
    n_rec = {s: sum(r["excluded"] is None for c in members[s] for r in speakers[c]["recordings"])
             for s in members}  # fmt: skip
    hc.dump_json(RESULTS / "splits.json", {
        "seed": SPLIT_SEED,
        "rule": "P1S01..P1S20 luôn ở Test; phần còn lại phân tầng theo định dạng thu x tertile tốc "
                "độ đọc. Split không phụ thuộc nhãn và không đổi khi có nhãn.",
        "limitation": "Chưa có nhãn nên không phân tầng được theo tỷ lệ lỗi.",
        "metadata_sha256": sha256((DATA / "metadata.csv").read_bytes()).hexdigest(),
        "sizes": {s: {"speakers": len(v), "share": round(len(v) / len(split), 3),
                      "usable_recordings": n_rec[s]} for s, v in members.items()},
        "speed_tertile_cuts_words_per_s": cuts,
        "strata": {s: {k: sum(strata[c] == s for c in v) for k, v in members.items()}
                   for s in sorted(set(strata.values()))},
        "active_regime": {
            "labelled_speakers": len({u["speaker_id"] for u in human}),
            "labelled_utterances": len(human),
            "name": "train_cal_test" if gates["stage3"]["enabled"] else "cal_test_only",
            "note": "cal_test_only: Train đã được chia nhưng chưa dùng.",
            "gates": gates},
        "primary_test": [c for c in members["test"] if c.startswith("P1S")],
        **members,
        "excluded_recordings": [
            {"attempt_id": k, "speaker": code[meta[k]["speaker_id"]], "task_id": meta[k]["task_id"],
             "reason": v} for k, v in sorted(bad.items())],
        "speakers": speakers,
    })  # fmt: skip
    # Bảng nối mã với speaker_id gốc: chỉ để ngoài git và không đưa lên Drive.
    hc.write_csv(DRIVE / "PRIVATE_speaker_map.csv",
                 [{"code": c, "speaker_id": s} for s, c in sorted(code.items(), key=lambda x: x[1])],
                 ("code", "speaker_id"))  # fmt: skip
    print(json.dumps({"n_recordings": n_rec, **{s: len(v) for s, v in members.items()}}))


# ---- build ------------------------------------------------------------------------------------


def tier_labels(path: Path) -> list[str]:
    from asa_m3.textgrid import parse_textgrid

    texts = (iv.text.strip() for iv in parse_textgrid(path.read_text(encoding="utf-8-sig"))["phones"])
    return [re.sub(r"\d$", "", t.upper()) for t in texts if t.lower() not in ("", "sil", "sp")]


def drop_ghost_words(grid: str) -> str:
    """Xóa nhãn từ không chứa âm vị nào.

    Khi cuối bản thu là khoảng lặng dài, MFA đôi khi ghi từ cuối thêm một lần nữa lên khoảng lặng
    đó. Nếu giữ, câu cắt ra có thêm một từ không ai đọc.
    """
    from asa_m3.textgrid import parse_textgrid
    from textgrid_to_archives import SILENT, _textgrid

    tiers = parse_textgrid(grid)
    spoken = [p for p in tiers["phones"] if p.text.strip().lower() not in SILENT]
    words = [(w.start, w.end, w.text if any(p.start < w.end - 1e-6 and p.end > w.start + 1e-6 for p in spoken)
              else "") for w in tiers["words"]]  # fmt: skip
    phones = [(p.start, p.end, p.text) for p in tiers["phones"]]
    return _textgrid([("words", words), ("phones", phones)], phones[-1][1])


def cut(textgrid: Path, wav: Path) -> list[tuple[str, bytes, str]]:
    """`segments` của ASA trên TextGrid đã bỏ từ lặp."""
    from textgrid_to_archives import segments

    with tempfile.TemporaryDirectory() as tmp:
        clean = Path(tmp) / "clean.TextGrid"
        clean.write_text(drop_ghost_words(textgrid.read_text(encoding="utf-8-sig")), encoding="utf-8")
        return list(segments(clean, wav))


def collect(split_of, code, meta, bad, annotated: Path) -> tuple[list[dict], list[dict]]:
    """Mọi câu cắt được (kèm WAV và TextGrid) và danh sách vấn đề cần báo."""
    human = {p.stem: p for p in sorted(annotated.glob("*.TextGrid"))}
    utts, issues = [], []
    for r in sorted(meta.values(), key=lambda r: (code[r["speaker_id"]], r["task_id"])):
        c, att = code[r["speaker_id"]], r["attempt_id"]
        name = f"{c}_{r['task_id']}"
        auto = PACKAGE / f"textgrids/{name}.TextGrid"
        path, source = human.pop(name, None), hc.HUMAN
        if att in bad:
            if path or auto.is_file():
                issues.append({"recording": name, "reason": f"bản thu bị loại: {bad[att]}"})
            continue
        if path:
            start = auto if auto.is_file() else next(START_ALIGN.rglob(f"P1_{att}.TextGrid"), None)
            if start and tier_labels(start) == tier_labels(path):
                source = hc.NONE  # bản MFA chưa ai sửa thì không phải nhãn của người
                issues.append({"recording": name, "reason": "TextGrid giống hệt bản MFA khởi đầu, "
                               "không tính là nhãn"})  # fmt: skip
        elif auto.is_file():
            path, source = auto, hc.NONE
        else:
            continue
        pieces = cut(path, DATA / r["audio_16k_path"])
        if not pieces:
            issues.append({"recording": name, "reason": "không cắt được câu nào"})
        for k, (text, wav, grid) in enumerate(pieces, 1):
            utts.append({"sample_id": f"{name}_{k:03d}", "speaker_id": c, "split": split_of[c],
                         "task_id": r["task_id"], "format": r["orig_format"],
                         "label_source": source, "text": text, "wav": wav, "grid": grid})  # fmt: skip
    issues += [{"recording": n, "reason": "tên file không khớp bản thu nào"} for n in human]
    return utts, issues


def run_m2(utts: list[dict], work: Path, jobs: int) -> tuple[dict[str, Path], dict[str, str]]:
    """prepare-corpus + align-mfa như run_m2.sh. Trả về JSON của câu căn được và lý do câu hỏng."""
    m2 = PLATFORM / ".venv-m2/Scripts/asa-m2.exe"
    config = ["--config", str(PLATFORM / ".tmp/external_l2arctic/m2_skip_oov.yaml")]
    (work / "src").mkdir(parents=True)
    rows = []
    for u in utts:
        wav = work / "src" / f"{u['sample_id']}.wav"
        wav.write_bytes(u["wav"])
        rows.append({"sample_id": u["sample_id"], "audio_path": str(wav),
                     "reference_text": u["text"], "speaker_id": u["speaker_id"]})  # fmt: skip
    hc.write_csv(work / "manifest.csv", rows, tuple(rows[0]))
    env = os.environ | {"PYTHONIOENCODING": "utf-8", "PATH": os.pathsep.join(
        [str(MFA_ENV / "Scripts"), str(MFA_ENV / "Library/bin"), str(MFA_ENV), os.environ["PATH"]])}  # fmt: skip
    corpus, align = str(work / "corpus"), work / "align"
    for step in (["prepare-corpus", *config, "--manifest", str(work / "manifest.csv"), "--output", corpus],
                 ["align-mfa", *config, "--corpus", corpus, "--output", str(align), "--mode", "legacy",
                  "--acoustic-model", "english_us_arpa", "--num-jobs", str(jobs)]):  # fmt: skip
        with (work / f"{step[0]}.log").open("w", encoding="utf-8") as log:
            code = subprocess.run([str(m2), *step], env=env, stdout=log, stderr=log).returncode
        print(step[0], "exit", code, flush=True)  # exit != 0 cả khi chỉ một câu lỗi
    if not (align / "json").is_dir():
        raise SystemExit("M2/MFA không ra JSON:\n" + (work / "align-mfa.log").read_text(
            encoding="utf-8", errors="replace")[-3000:])  # fmt: skip
    out, failed = {}, {u["sample_id"]: "M2 không ra JSON" for u in utts}
    for p in (align / "json").glob("*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        errors = sorted({f["code"] for f in d["quality_flags"] if f["severity"] == "error"})
        failed[p.stem] = ", ".join(errors) or "không có âm vị nào được căn"
        if d["phone_alignments"] and not errors:
            out[p.stem] = p
            del failed[p.stem]
    return out, failed


def gold_rows(u: dict, m2_json: Path, perceived: list[str], inventory, cfg) -> tuple[list[dict], dict]:
    """Căn canonical của M2 với chuỗi nghe được, như build_gold; vị trí `<unk>` không có hàng gold."""
    from asa_m4.adapters.m2_adapter import load_m2
    from asa_m4.diagnosis.sequence_aligner import DecodedToken, TargetToken, align_sequences

    m2 = load_m2(m2_json)
    iv = {i.canonical_phone_index: i for i in m2.phone_intervals if i.canonical_phone_index is not None}
    targets = [TargetToken(k, p.phone_id, p.phone, iv[p.index].phone_index, p.index, p.word_index,
                           iv[p.index].start_time, iv[p.index].end_time)
               for k, p in enumerate(sorted(m2.canonical_phones, key=lambda p: p.index))]  # fmt: skip
    decoded = [DecodedToken(i, -1 if p == MASK else inventory.phone_id(p), p, None, None, None)
               for i, p in enumerate(perceived)]
    rows, phones, gaps, last = [], [], [], ""
    for op in align_sequences(targets, decoded, cfg):
        realized = op.decoded.phone if op.decoded else ""
        if op.op != "insertion":
            last = op.target.phone_index
        if realized == MASK:
            (gaps if op.op == "insertion" else phones).append(last)
            continue
        rows.append({
            "sample_id": u["sample_id"], "speaker_id": u["speaker_id"],
            "label": "correct" if op.op == "match" else op.op,
            "phone_index": "" if op.op == "insertion" else last,
            "target_phone": "" if op.op == "insertion" else op.target.phone,
            "realized_phone": realized,
            "insertion_after_phone_index": last if op.op == "insertion" else "",
            "l1": "Vietnamese", "split": u["split"], "label_source": u["label_source"]})  # fmt: skip
    # Gap có `<unk>` không được chấm. load_gold từ chối hai hàng insertion giống hệt trong một gap.
    seen, kept = set(), []
    for r in rows:
        key = (r["insertion_after_phone_index"], r["realized_phone"])
        if r["label"] == "insertion" and (key[0] in gaps or key in seen):
            continue
        if r["label"] == "insertion":
            seen.add(key)
        kept.append(r)
    return kept, {"phones": phones, "gaps": gaps}


def annotated_canonical(grid: str) -> list[str]:
    """Chuỗi canonical (CPL) mà người gán nhãn đã thấy; nhãn sai định dạng thành `<unk>`."""
    from asa_m3.textgrid import parse_textgrid

    out = []
    for iv in parse_textgrid(grid)["phones"]:
        parts = [x.strip() for x in iv.text.split(",")]
        cpl = re.sub(r"\d$", "", parts[0].rstrip("*").upper())
        if cpl not in ("", "SIL", "SP", "SPN"):
            out.append(cpl if cpl in PHONES else MASK)
    return out


def mask_variants(rows: list[dict], mask: dict, u: dict, m2_json: Path, inventory, cfg) -> list[dict]:
    """Không chấm chỗ M2 chọn biến thể phát âm khác canonical của người gán nhãn.

    Người gán nhãn không hề báo lỗi ở đó; nếu giữ, khác biệt từ điển sẽ thành lỗi giả. Vị trí khác
    biệt lấy từ chính phép căn của gold (M2 với CPL), mở rộng một âm vị mỗi bên vì chỗ hòa điểm
    có thể bị dời khi người đọc có lỗi thật ngay cạnh.
    """
    variant, _ = gold_rows(u, m2_json, annotated_canonical(u["grid"]), inventory, cfg)
    order = [r["phone_index"] for r in variant if r["label"] != "insertion"]
    hit = set()
    for r in variant:
        if r["label"] == "insertion":
            k = -1 if r["insertion_after_phone_index"] == "" else order.index(r["insertion_after_phone_index"])
            hit |= {k, k + 1}
        elif r["label"] != "correct":
            k = order.index(r["phone_index"])
            hit |= {k - 1, k, k + 1}
    phones = {order[k] for k in hit if 0 <= k < len(order)}
    gaps = phones | ({""} if -1 in hit or 0 in hit else set())
    mask["phones"] = sorted({*mask["phones"], *phones})
    mask["gaps"] = sorted({*mask["gaps"], *gaps}, key=str)
    return [r for r in rows if (r["insertion_after_phone_index"] not in gaps
                                if r["label"] == "insertion" else r["phone_index"] not in phones)]


def pick_short(utts: list[dict], limit: int) -> list[dict]:
    """Câu ngắn nhất có từ 6 từ, lần lượt mỗi người nói một câu."""
    ranked, seen = [], Counter()
    for u in sorted(utts, key=lambda u: (len(u["wav"]), u["sample_id"])):
        if len(u["text"].split()) >= 6:
            ranked.append((seen[u["speaker_id"]], u["speaker_id"], u))
            seen[u["speaker_id"]] += 1
    return [u for *_, u in sorted(ranked, key=lambda x: x[:2])[:limit]]


def fake_split(utts: list[dict]) -> None:
    """Smoke test: split giả vẫn speaker-disjoint; Cal nhiều nhất để M4 đủ âm vị."""
    for k, c in enumerate(sorted({u["speaker_id"] for u in utts})):
        for u in utts:
            if u["speaker_id"] == c:
                u["split"] = ("test", "cal", "train", "cal", "test", "cal")[k % 6]


def fake_perceived(canonical: list[str], rng: random.Random) -> list[str]:
    """Nhãn GIẢ: khoảng một phần tư âm vị bị thay, bỏ, thêm hoặc che."""
    out = []
    for p in canonical:
        x = rng.random()
        if x < 0.02:
            out.append(MASK)
        elif p in FAKE_SUB and x < 0.45:
            out.append(FAKE_SUB[p])
        elif p in FAKE_DROP and x < 0.35:
            pass
        else:
            out.append(p)
        if rng.random() < 0.03:
            out.append("AH")
    return out


def cmd_build(a) -> None:
    from asa_m3.cli import inventory as m3_inventory
    from asa_m4.adapters.m2_adapter import load_m2
    from asa_m4.config import load_config
    from asa_m4.pipeline import resolve_inventory
    from l2arctic_6spk_masked import masked_labels

    synthetic = a.synthetic_labels is not None
    if synthetic or a.limit:
        if a.bundle.resolve().is_relative_to(HERE.parents[3]) or a.bundle.resolve().is_relative_to(DRIVE):
            raise SystemExit("--limit/--synthetic-labels chỉ được ghi vào thư mục scratch (--bundle)")
    if a.bundle.exists() and any(a.bundle.iterdir()) and not (a.bundle / "bundle_manifest.json").is_file():
        raise SystemExit(f"{a.bundle} không rỗng và không phải bundle do script này tạo")
    splits = json.loads((RESULTS / "splits.json").read_text(encoding="utf-8"))
    meta = metadata()
    utts, issues = collect({c: v["split"] for c, v in splits["speakers"].items()},
                           speaker_codes(meta.values()), meta,
                           {r["attempt_id"]: r["reason"] for r in splits["excluded_recordings"]},
                           a.annotated)  # fmt: skip
    if a.limit:
        utts = pick_short(utts, a.limit)
    if synthetic:
        fake_split(utts)
        for u in utts:
            u["label_source"] = hc.SYNTHETIC
    print(len(utts), "câu", dict(Counter(u["label_source"] for u in utts)), flush=True)

    known = set(m3_inventory().phone_to_id)
    m4 = load_config(ASA / "modules/m4/configs/real_m2.yaml")
    inventory = resolve_inventory(m4, str(ASA / "modules/m2/configs/phone_to_id.json"))
    seq = replace(load_config(ASA / "modules/m4/configs/default.yaml").sequence, time_tiebreak=False)
    with tempfile.TemporaryDirectory(prefix="hanu_m2_") as tmp:
        work = Path(tmp)
        aligned, failed = run_m2(utts, work, a.jobs)
        wavs = {p.stem: p for p in (work / "corpus/mfa_corpus").rglob("*.wav")}
        if a.bundle.exists():
            shutil.rmtree(a.bundle)
        for sub in ("wav", "m2_json"):
            (a.bundle / sub).mkdir(parents=True)
        rows, gold, refs, masked = [], [], {}, {}
        labels, drift = Counter(), Counter()
        for u in utts:
            sid = u["sample_id"]
            if sid not in aligned:
                continue
            audio = wavs[sid].read_bytes()
            m2 = load_m2(aligned[sid])
            digest = sha256(audio).hexdigest()
            assert m2.audio_sha256 == digest, sid
            (a.bundle / f"wav/{sid}.wav").write_bytes(audio)
            shutil.copyfile(aligned[sid], a.bundle / f"m2_json/{sid}.json")
            rows.append({k: u[k] for k in ("sample_id", "speaker_id", "split", "task_id", "format",
                                           "label_source")}
                        | {"audio_path": f"wav/{sid}.wav", "audio_sha256": digest,
                           "duration_s": round((len(audio) - 44) / 32000, 3),
                           "m2_json": f"m2_json/{sid}.json"})  # fmt: skip
            canonical = [p.phone for p in sorted(m2.canonical_phones, key=lambda p: p.index)]
            perceived = masked_labels(u["grid"], known)[0]
            if synthetic:
                perceived = fake_perceived(canonical, random.Random(f"{a.synthetic_labels}:{sid}"))
            if u["label_source"] == hc.NONE:
                # TextGrid tự động: sau khi che biến thể phát âm, mọi hàng phải là correct.
                auto_rows, m = gold_rows(u, aligned[sid], perceived, inventory, seq)
                auto_rows = mask_variants(auto_rows, m, u, aligned[sid], inventory, seq)
                drift.update(r["label"] for r in auto_rows)
                continue
            g, m = gold_rows(u, aligned[sid], perceived, inventory, seq)
            if not synthetic:
                g = mask_variants(g, m, u, aligned[sid], inventory, seq)
            gold += g
            labels.update(r["label"] for r in g)
            if m["phones"] or m["gaps"]:
                masked[sid] = m
            if MASK not in perceived:
                refs[sid] = perceived
    hc.write_csv(a.bundle / "utterances.csv", rows, hc.UTTERANCE_FIELDS)
    hc.write_csv(a.bundle / "gold.csv", gold, hc.GOLD_FIELDS)
    hc.dump_json(a.bundle / "refs.json", refs)
    shutil.copyfile(RESULTS / "splits.json", a.bundle / "splits.json")
    sources = {r["label_source"] for r in rows}
    counts = {s: {"speakers": len({r["speaker_id"] for r in rows if r["split"] == s}),
                  "utterances": sum(r["split"] == s for r in rows),
                  "labelled": sum(r["split"] == s and r["label_source"] != hc.NONE for r in rows)}
              for s in ("train", "cal", "test")}  # fmt: skip
    manifest = {
        "label_status": sources.pop() if len(sources) == 1 else "mixed",
        "counts": counts, "hours": round(sum(r["duration_s"] for r in rows) / 3600, 3),
        "gold_labels": dict(labels), "masked": masked,
        "automatic_vs_realigned_canonical": dict(drift),
        "failed_alignment": failed, "issues": issues,
        "asa_commit": hc.ASA_COMMIT, "mfa": "3.4.3 english_us_arpa",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }  # fmt: skip
    if synthetic:
        manifest["WARNING"] = "SYNTHETIC: nhãn và split giả, chỉ để smoke test, không phải kết quả"
    hc.dump_json(a.bundle / "bundle_manifest.json", manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != "masked"}, ensure_ascii=False, indent=1))


# ---- audit ------------------------------------------------------------------------------------


def norm(text: str) -> str:
    return re.sub(r"[^a-z' ]", "", text.lower().replace("’", "'").replace("-", " ")).strip()


def cmd_audit(a) -> None:
    meta = metadata()
    code = speaker_codes(meta.values())
    sp = json.loads((RESULTS / "splits.json").read_text(encoding="utf-8"))
    names = ("train", "cal", "test")
    pairs = (("train", "cal"), ("train", "test"), ("cal", "test"))
    lines, bad = ["Kiểm tra leakage của split HANU (prepare_hanu.py audit)", ""], 0

    def check(title: str, violations) -> None:
        nonlocal bad
        violations = sorted(violations)
        bad += len(violations)
        lines.append(f"[{'OK' if not violations else 'VI PHẠM'}] {title}: {len(violations)}"
                     + (f" {violations[:10]}" if violations else ""))  # fmt: skip

    def crossing(items) -> set:
        """Khóa xuất hiện ở hơn một split; items là các cặp (khóa, split)."""
        where = defaultdict(set)
        for key, s in items:
            where[key].add(s)
        return {k for k, v in where.items() if len(v) > 1}

    split_of = {c: s for s in names for c in sp[s]}
    use = [(att["attempt_id"], c) for c, v in sp["speakers"].items() for att in v["recordings"]
           if att["excluded"] is None]  # fmt: skip
    lines += ["## Trong HANU", "Kích thước: " + ", ".join(
        f"{s} {len(sp[s])} người / {sum(split_of[c] == s for _, c in use)} bản thu" for s in names)]
    check("speaker nằm ở hơn một split", crossing((c, s) for s in names for c in sp[s]))
    check("speaker_id gốc nằm ở hơn một split",
          crossing((meta[t]["speaker_id"], split_of[c]) for t, c in use))
    check("bản thu gán sai người nói", {t for t, c in use if code[meta[t]["speaker_id"]] != c})
    check("speaker thiếu hoặc thừa so với metadata", set(code.values()) ^ set(split_of))
    check("P1S01..P1S20 không ở Test",
          {c for c in code.values() if c.startswith("P1S") and split_of.get(c) != "test"})
    check("attempt_id nằm ở hơn một split", crossing((t, split_of[c]) for t, c in use))
    check("orig_sha256 trùng giữa các split", crossing((meta[t]["orig_sha256"], split_of[c]) for t, c in use))
    dup = Counter(meta[t]["orig_sha256"] for t, _ in use)
    check("orig_sha256 trùng giữa các bản thu còn dùng", {k for k, n in dup.items() if n > 1})

    ext = hc.read_csv(EXTERNAL)
    gmu = json.loads((PLATFORM / "data/external/gmu_vietnamese/samples.json").read_text(encoding="utf-8"))
    ext_ids = {r["speaker_id"].lower() for r in ext}
    ext_hash = {r["audio_sha256"] for r in ext} | {g.get("audio_sha256") for g in gmu}
    hashes = {meta[t]["orig_sha256"] for t, _ in use}

    lines += ["", f"## Bundle: {a.bundle.name}"]
    if (a.bundle / "utterances.csv").is_file():
        utts = hc.read_csv(a.bundle / "utterances.csv")
        real = {u["sample_id"]: sha256((a.bundle / u["audio_path"]).read_bytes()).hexdigest() for u in utts}
        hashes |= set(real.values())
        lines.append(f"{len(utts)} câu của {len({u['speaker_id'] for u in utts})} người nói")
        check("nhãn giả synthetic_smoke", {u["sample_id"] for u in utts if u["label_source"] == hc.SYNTHETIC})
        check("sample_id trùng", {k for k, n in Counter(u["sample_id"] for u in utts).items() if n > 1})
        check("câu có split khác splits.json",
              {u["sample_id"] for u in utts if split_of.get(u["speaker_id"]) != u["split"]})
        check("câu có mã trong tên khác speaker_id",
              {u["sample_id"] for u in utts if u["sample_id"].split("_")[0] != u["speaker_id"]})
        gone = {f"{r['speaker']}_{r['task_id']}" for r in sp["excluded_recordings"]}
        check("câu từ bản thu đã loại", {u["sample_id"] for u in utts if u["sample_id"][:-4] in gone})
        check("SHA-256 của WAV khác utterances.csv",
              {u["sample_id"] for u in utts if real[u["sample_id"]] != u["audio_sha256"]})
        check("audio câu trùng giữa các split", crossing((real[u["sample_id"]], u["split"]) for u in utts))
        check("audio câu trùng nhau", {k for k, n in Counter(real.values()).items() if n > 1})
    else:
        lines.append("CHƯA KIỂM TRA: chưa có bundle")

    lines += ["", "## Với L2-ARCTIC, GMU và các corpus khác của checkpoint",
              "Nguồn: unified_manifest.csv, gồm " + ", ".join(
                  f"{d} {len({r['speaker_id'] for r in ext if r['dataset'] == d})} người"
                  for d in sorted({r["dataset"] for r in ext}))]  # fmt: skip
    check("mã HANU hoặc speaker_id trùng ID người nói bên ngoài",
          {c for s, c in code.items() if s.lower() in ext_ids or c.lower() in ext_ids})
    check("SHA-256 audio HANU (file gốc và câu) trùng audio bên ngoài", hashes & ext_hash)

    prompts = defaultdict(set)  # câu mẫu -> các bài
    readers = defaultdict(set)  # câu mẫu -> các split có người đọc
    for t, c in use:
        for line in meta[t]["transcript"].splitlines():
            if norm(line):
                prompts[norm(line)].add(meta[t]["task_id"])
                readers[norm(line)].add(split_of[c])
    lines += ["", "## Trùng văn bản (không phải vi phạm, nhưng phải nêu khi báo cáo)",
              f"HANU có {len(prompts)} câu mẫu khác nhau; mọi người đọc cùng văn bản, nên split "
              "speaker-disjoint KHÔNG text-disjoint."]  # fmt: skip
    lines += [f"- câu mẫu có ở cả {x} và {y}: {sum({x, y} <= v for v in readers.values())}/{len(prompts)}"
              for x, y in pairs]  # fmt: skip
    for d in ("l2arctic", "gmu"):
        text = {norm(r["text"]) for r in ext if r["dataset"] == d}
        both = [p for p in prompts if p in text]
        tasks = Counter(t for p in both for t in prompts[p])
        lines.append(f"- câu mẫu HANU trùng nguyên văn với {d}: {len(both)}/{len(prompts)}"
                     + (f", theo bài {dict(sorted(tasks.items()))}" if both else ""))  # fmt: skip
    lines += [
        "Câu trùng với L2-ARCTIC là câu CMU ARCTIC, và L2-ARCTIC là dữ liệu huấn luyện của các "
        "checkpoint. Vì vậy phải báo cáo riêng bài có câu trùng (như W1-T3) và bài không trùng (như W1-T1).",
        "", "## KHÔNG kiểm tra được",
        "- Một người thật dùng hai speaker_id trong HANU.",
        "- Một người thật có mặt ở cả HANU và L2-ARCTIC/GMU: ở đây chỉ so ID và SHA-256 của audio, "
        "không so giọng nói.",
        "- Bản thu lại, cắt lại hoặc nén lại của cùng một audio: SHA-256 chỉ bắt được bản giống hệt.",
        "- Audio L2-ARCTIC không có trong unified_manifest.csv (câu bị loại vì nhãn không chắc).",
        "- Dữ liệu tự giám sát dùng để pretrain XLS-R.",
        "", f"TỔNG SỐ VI PHẠM: {bad}"]  # fmt: skip
    text = "\n".join(lines) + "\n"
    (RESULTS / "leakage_audit_hanu.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    sys.exit(1 if bad else 0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    b = sub.add_parser("build")
    u = sub.add_parser("audit")
    for x in (s, b):
        x.add_argument("--annotated", type=Path, default=PACKAGE / "annotated",
                       help="thư mục TextGrid do người gán nhãn đã sửa")  # fmt: skip
    for x in (b, u):
        x.add_argument("--bundle", type=Path, default=DRIVE / "hanu_bundle")
    b.add_argument("--jobs", type=int, default=4, help="số tiến trình MFA")
    b.add_argument("--limit", type=int, help="chỉ lấy N câu ngắn (smoke test)")
    b.add_argument("--synthetic-labels", type=int, metavar="SEED", help="nhãn GIẢ, chỉ smoke test")
    a = p.parse_args()
    {"split": cmd_split, "build": cmd_build, "audit": cmd_audit}[a.cmd](a)


if __name__ == "__main__":
    main()

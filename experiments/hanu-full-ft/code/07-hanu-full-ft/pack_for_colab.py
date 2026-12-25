"""Đóng gói dữ liệu và code cho Colab.

    python pack_for_colab.py data [--limit N --out SCRATCH]
    python pack_for_colab.py code [--out DIR]
    python pack_for_colab.py verify [--out DIR]

data    Ghi OUT/hanu_full_splits_pack.tar.gz (gốc `hanu_pack/`): utterances.csv, phones.csv,
        refs.json, splits.json, manifest.json rồi wav/. WAV ghi thẳng vào tar, không có bản sao tạm.
        Nhãn của các tập có nhãn thật lấy bằng chính các hàm của ASA đứng sau bảng Bước 1.
        --limit N: chỉ N câu mỗi tập, xoay vòng theo người nói, để chạy thử; có thêm bản giải nén.
code    Ghi OUT/hanu_full_code.tar.gz: fullft_common.py và ft_*.py. Chạy lại mỗi khi sửa code.
verify  Mở lại gói: đối chiếu SHA-256, định dạng WAV, biên âm vị, và số câu/âm vị/lỗi của Bước 1.
Cả ba cập nhật SHA256SUMS.txt.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
import shutil
import sys
import tarfile
import wave
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import prepare_hanu_splits as ps  # thêm ASA vào sys.path
import fullft_common as fc

ROOT, CODE_ARCHIVE = "hanu_pack", "hanu_full_code.tar.gz"
VN600 = ps.TMP / "v3/vn600"
STD900 = ps.TMP / "tier2/ws1/std900"
GMU = ps.TMP / "multidataset/gmu_sentences"
MASK = "<unk>"
# (câu, âm vị được chấm, âm vị lỗi) của Bước 1: results/01 (900 câu), 04, 06.
STEP1 = {"eval_600": (600, 20122, 4905), "l2arctic_6spk": (900, 29543, 4241),
         "epadb_test": (353, 5698, 979), "epadb_dev": (340, 5426, 1094), "gmu": (44, 2436, 671)}  # fmt: skip


# ---- các tập có nhãn thật ---------------------------------------------------------------------


def asa():
    """Module của ASA, với đường dẫn dữ liệu trỏ về ASA-platform (bản c55e62e không kèm dữ liệu)."""
    import ablate_single_encoder as ab
    import eval_l2arctic_6spk as six

    ab.VN_GOLD, ab.VN_M2 = ps.TMP / "v3/rescore/gold_with_insertions.csv", VN600 / "m2_json600"
    ab.EPADB_M2, ab.MANIFEST = ps.TMP / "multidataset/m2/json_merged", ps.EXTERNAL
    six.REPO = ps.PLATFORM
    six.JOINT = ps.PLATFORM / "data/manifests/multi_dataset/training/joint_full_split.csv"
    six.M2_DIRS = (ps.TMP / "external_l2arctic/m2_alignment/json", VN600 / "m2_json600")
    return ab, six


def phone_rows(m2, labels: dict[int, str]) -> list[dict]:
    """Mọi âm vị canonical của M2; âm vị không có trong `labels` thì nhãn trống."""
    word = {p.index: p.token for p in m2.canonical_phones}
    return [{"phone_index": iv.phone_index, "phone": iv.canonical_target_phone, "word_index": iv.word_index,
             "word": word[iv.canonical_phone_index], "start_s": iv.start_time, "end_s": iv.end_time,
             "label": labels.get(iv.phone_index, "")}
            for iv in m2.phone_intervals if iv.canonical_phone_index is not None]  # fmt: skip


def real_sets() -> list[dict]:
    """Câu có nhãn thật: các cột của UTT_FIELDS, cộng src (WAV nguồn), phones, ref (None nếu thiếu)."""
    import run_m4_benchmarks as bench
    from asa_m4.adapters.m2_adapter import load_m2
    from build_eval600 import events

    ab, six = asa()
    ext = {r["utterance_id"]: r for r in ps.hc.read_csv(ps.EXTERNAL)}
    out = []

    def add(set_: str, corpus: str, sid: str, speaker: str, l1: str, src, text: str, phones, ref,
            recording: str = "") -> None:  # fmt: skip
        out.append({"sample_id": sid, "set": set_, "corpus": corpus, "speaker_id": speaker, "l1": l1,
                    "recording": recording or sid, "task_id": "", "src": Path(src), "text": text,
                    "phones": phones, "ref": ref})  # fmt: skip

    def perceived(sid, speaker, m2, heard) -> dict[int, str]:
        """Nhãn theo luật của Bước 1; âm vị nghe được là `<unk>` thì không chấm."""
        gold = bench.perceived_gold(sid, speaker, m2, heard, Counter())
        return {g.phone_index: g.label for g in gold if g.realized_phone != MASK}

    # labelled_train / labelled_val: hàng l2arctic + epadb của split đã train zero_vn_6spk.
    for r in ps.hc.read_csv(ps.STAGE1):
        if r["dataset"] not in ("l2arctic", "epadb"):
            continue
        sid, heard = r["sample_id"], json.loads(r["phone_labels"])
        dirs = [ab.EPADB_M2] if r["dataset"] == "epadb" else six.M2_DIRS
        m2 = next((load_m2(d / f"{sid}.json") for d in dirs if (d / f"{sid}.json").is_file()), None)
        if m2 and m2.audio_sha256 != r["audio_sha256"]:
            raise SystemExit(f"{sid}: M2 không phải của audio này")
        phones = phone_rows(m2, perceived(sid, r["speaker_id"], m2, heard)) if m2 else []
        add({"train": "labelled_train", "validation": "labelled_val"}[r["split"]], r["dataset"], sid,
            r["speaker_id"], r["l1"], r["audio_path"], ext[sid]["text"], phones, heard)  # fmt: skip

    # eval_600: gold_with_insertions.csv; chuỗi nghe được như score_eval600.py.
    for u in ab.load_vn():
        sid = u["sample_id"]
        ev = events((VN600 / f"annotations/{sid}.TextGrid").read_text(encoding="utf-8-sig"))
        add("eval_600", "l2arctic", sid, u["speaker"], "Vietnamese", VN600 / f"canonical/{sid}.wav",
            u["m2"].reference_text, phone_rows(u["m2"], dict(u["gold"])),
            [e["ppl"] for e in ev if e["ppl"] and e["ppl"] != "ERR"])  # fmt: skip

    # 6 người nói chuẩn (900 câu) và 6 người calibration. Người Việt của hai tập này cũng ở eval_600
    # nhưng luật nhãn khác, nên sample_id có hậu tố.
    test, info = six.test_utterances(STD900)
    cal = six.speaker_utterances(set(six.split_roles()["m4_calibration"]))
    for name, utts in (("l2arctic_6spk", test), ("l2arctic_6spk_cal", cal)):
        for u in utts:
            sid = u.sample_id + (f"@{name}" if u.l1 == "Vietnamese" else "")
            add(name, "l2arctic", sid, u.speaker, u.l1, u.audio_path, u.m2.reference_text,
                phone_rows(u.m2, perceived(sid, u.speaker, u.m2, u.phones)),
                None if MASK in u.phones else u.phones, u.sample_id)  # fmt: skip

    for name, role in (("epadb_dev", "m4_calibration_dev"), ("epadb_test", "test_epadb")):
        for u in ab.load_epadb(role):
            r = ext[u["sample_id"]]
            add(name, "epadb", u["sample_id"], r["speaker_id"], r["l1"], r["audio_path"], r["text"],
                phone_rows(u["m2"], dict(u["gold"])), json.loads(r["actual_phones"]))  # fmt: skip

    # GMU: gold tính trên cả đoạn văn như Bước 1, rồi chia theo clip câu.
    plan = json.loads((GMU / "segmentation.json").read_text(encoding="utf-8"))
    for sid, p in sorted(plan.items()):
        r = ext[sid]
        m2, heard = load_m2(ab.EPADB_M2 / f"{sid}.json"), json.loads(r["actual_phones"])
        sentence = {w: k for k, ws in enumerate(p["sentence_word_indices"]) for w in ws}
        rows = phone_rows(m2, perceived(sid, r["speaker_id"], m2, heard))
        # Âm vị nghe được đi theo âm vị canonical nó căn với; âm chèn đi theo âm vị đứng trước.
        refs, k = defaultdict(list), 0
        for op in bench.align_sequences(bench.targets_of(m2), bench.decoded_of(heard), bench.SEQ_CFG):
            if op.op != "insertion":
                k = sentence[op.target.word_index]
            if op.decoded:
                refs[k].append(op.decoded.phone)
        assert [x for k in sorted(refs) for x in refs[k]] == heard, sid
        words = {t["word_index"]: t["original_token"] for t in json.loads(
            (ab.EPADB_M2 / f"{sid}.json").read_text(encoding="utf-8"))["tokens"]}  # fmt: skip
        for k, c in enumerate(p["clips"]):
            t0 = c["start_sample"] / ps.RATE
            phones = [x | {"start_s": x["start_s"] - t0, "end_s": x["end_s"] - t0}
                      for x in rows if sentence[x["word_index"]] == k]  # fmt: skip
            add("gmu", "gmu", c["clip"], r["speaker_id"], r["l1"], GMU / f"wav/{c['clip']}.wav",
                " ".join(words[w] for w in p["sentence_word_indices"][k]), phones, refs[k], sid)  # fmt: skip
    print("6spk:", info, flush=True)
    return out


def hanu_sets() -> list[dict]:
    """Đoạn HANU. `src` = (WAV bản thu, mẫu đầu, mẫu cuối); âm vị không có nhãn."""
    splits = json.loads((ps.RESULTS / "splits.json").read_text(encoding="utf-8"))
    meta = ps.metadata()
    good, excluded = ps.usable(meta, ps.speaker_codes(meta.values()))
    if excluded != splits["excluded_recordings"]:
        raise SystemExit("Danh sách bản thu bị loại khác splits.json, chạy lại split")
    out = []
    for name, r in good.items():
        with wave.open(str(r["wav"])) as w:
            n = w.getnframes()
        for k, s in enumerate(ps.segments(r["m2"], n), 1):
            out.append({"sample_id": f"{name}_{k:03d}", "set": f"hanu_{splits['speakers'][r['speaker']]['split']}",
                        "corpus": "hanu", "speaker_id": r["speaker"], "l1": "Vietnamese",
                        "recording": name, "task_id": r["task_id"], "src": (r["wav"], s["a"], s["b"]),
                        "text": s["text"], "phones": [p | {"label": ""} for p in s["phones"]],
                        "ref": None})  # fmt: skip
    return out


def pick(utts: list[dict], limit: int) -> list[dict]:
    """`limit` câu đầu của mỗi tập, xoay vòng theo người nói."""
    seen, by_set = Counter(), defaultdict(list)
    for u in utts:
        key = (u["set"], u["speaker_id"])
        by_set[u["set"]].append((seen[key], len(by_set[u["set"]]), u))
        seen[key] += 1
    return [u for v in by_set.values() for *_, u in sorted(v, key=lambda x: x[:2])[:limit]]


# ---- ghi gói ----------------------------------------------------------------------------------


def wav_bytes(src) -> bytes:
    """WAV 16 kHz mono PCM16: file nguyên vẹn, hoặc một đoạn của bản thu HANU."""
    path, a, b = src if isinstance(src, tuple) else (src, 0, None)
    with wave.open(str(path)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (ps.RATE, 1, 2), path
        if b is None:
            return Path(path).read_bytes()
        w.setpos(a)
        frames = w.readframes(b - a)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1, 2, ps.RATE, 0, "NONE", ""))
        w.writeframes(frames)
    return buf.getvalue()


def duration(data: bytes) -> float:
    with wave.open(io.BytesIO(data)) as w:
        return w.getnframes() / w.getframerate()


def csv_bytes(rows: list[dict], fields) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(fields), lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def add_member(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size, info.mode = len(data), 0o644
    tar.addfile(info, io.BytesIO(data))


def update_sums(out: Path) -> None:
    files = [out / n for n in (ps.ARCHIVE, CODE_ARCHIVE) if (out / n).is_file()]
    (out / "SHA256SUMS.txt").write_text("".join(f"{ps.digest(f)}  {f.name}\n" for f in files),
                                        encoding="utf-8", newline="\n")  # fmt: skip


def counts(utts: list[dict]) -> dict:
    out = {}
    for s in fc.SETS:
        us = [u for u in utts if u["set"] == s]
        labels = Counter(p["label"] for u in us for p in u["phones"])
        out[s] = {"utterances": len(us), "speakers": len({u["speaker_id"] for u in us}),
                  "hours": round(sum(u["duration_s"] for u in us) / 3600, 3),
                  "phones": labels.total(), "scored_phones": labels.total() - labels[""],
                  "errors": labels["substitution"] + labels["deletion"],
                  "utterances_with_ref": sum(u["ref"] is not None for u in us),
                  "utterances_without_alignment": sum(not u["phones"] for u in us)}  # fmt: skip
    return out


def cmd_data(out: Path, limit: int | None) -> None:
    if limit and out.resolve() == ps.OUT.resolve():
        raise SystemExit("--limit chỉ dùng với --out là thư mục scratch")
    utts = real_sets() + hanu_sets()
    if limit:
        utts = pick(utts, limit)
    order = {s: i for i, s in enumerate(fc.SETS)}
    utts.sort(key=lambda u: (order[u["set"]], u["sample_id"]))
    # Lượt 1: SHA-256 và thời lượng, vì CSV đứng trước WAV trong tar. Audio giống nhau chỉ ghi một lần.
    wav_of, sources, size = {}, {}, 0
    for u in utts:
        data = wav_bytes(u["src"])
        sha = sha256(data).hexdigest()
        if sha not in wav_of:
            wav_of[sha] = f"wav/{u['sample_id'].split('@')[0]}.wav"
            if wav_of[sha] in sources:
                raise SystemExit(f"Hai audio khác nhau cùng tên {wav_of[sha]}")
            sources[wav_of[sha]] = (u["src"], sha)
            size += len(data)
        u.update(wav=wav_of[sha], wav_sha256=sha, duration_s=round(duration(data), 6))
        for p in u["phones"]:
            p.update(sample_id=u["sample_id"], start_s=round(p["start_s"], 4),
                     end_s=round(min(p["end_s"], u["duration_s"]), 4))  # fmt: skip
    ids = [u["sample_id"] for u in utts]
    assert len(set(ids)) == len(ids), "sample_id trùng"
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free
    print(f"{len(utts)} hàng, {len(sources)} WAV, {size / 1e9:.2f} GB chưa nén, ổ còn {free / 1e9:.1f} GB", flush=True)
    if free < size + 1e9:
        raise SystemExit("Không đủ chỗ trống")
    text = {"utterances.csv": csv_bytes(utts, fc.UTT_FIELDS),
            "phones.csv": csv_bytes([p for u in utts for p in u["phones"]], fc.PHONE_FIELDS),
            "refs.json": json.dumps({u["sample_id"]: u["ref"] for u in utts if u["ref"] is not None}).encode(),
            "splits.json": (ps.RESULTS / "splits.json").read_bytes()}  # fmt: skip
    text["manifest.json"] = json.dumps({
        "asa_commit": fc.ASA_COMMIT, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "limit": limit, "counts": counts(utts), "wav_files": len(sources),
        "sha256": {n: sha256(b).hexdigest() for n, b in text.items()},
        "notes": ["HANU không có nhãn người: cột label luôn trống.",
                  "Người Việt của l2arctic_6spk và l2arctic_6spk_cal cũng ở eval_600 nhưng luật nhãn khác: "
                  "sample_id có hậu tố @<set>, WAV dùng chung.",
                  "Câu l2arctic_6spk có nhãn không chắc không có trong refs.json (không tính PER).",
                  "Tập gmu: mỗi hàng là một clip câu; recording là cả đoạn văn, phone_index theo recording."],
    }, ensure_ascii=False, indent=1).encode()  # fmt: skip
    part = out / f"{ps.ARCHIVE}.part"
    with part.open("wb") as raw, gzip.GzipFile("", "wb", 5, raw, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:  # fmt: skip
        for name, data in text.items():
            add_member(tar, f"{ROOT}/{name}", data)
        for name, (src, sha) in sources.items():
            data = wav_bytes(src)
            assert sha256(data).hexdigest() == sha, name
            add_member(tar, f"{ROOT}/{name}", data)
    part.replace(out / ps.ARCHIVE)
    update_sums(out)
    if limit:
        shutil.rmtree(out / ROOT, ignore_errors=True)
        with tarfile.open(out / ps.ARCHIVE) as tar:
            tar.extractall(out, filter="data")
    print(json.dumps(counts(utts), indent=1))
    print(f"{out / ps.ARCHIVE}: {(out / ps.ARCHIVE).stat().st_size / 1e9:.3f} GB")


def cmd_code(out: Path) -> None:
    files = [ps.HERE.parent / "fullft_common.py", *sorted(ps.HERE.parent.glob("ft_*.py"))]
    out.mkdir(parents=True, exist_ok=True)
    with (out / CODE_ARCHIVE).open("wb") as raw, gzip.GzipFile("", "wb", 9, raw, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:  # fmt: skip
        for f in files:
            add_member(tar, f"code/{f.name}", f.read_bytes())
    update_sums(out)
    print(CODE_ARCHIVE, [f.name for f in files])


# ---- kiểm tra lại ------------------------------------------------------------------------------


def cmd_verify(out: Path) -> None:
    bad: list[str] = []

    def check(ok, what: str) -> None:
        if not ok:
            bad.append(what)

    for line in (out / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        sha, name = line.split("  ")
        check(ps.digest(out / name) == sha, f"SHA256SUMS: {name}")
    text, wavs = {}, {}
    with tarfile.open(out / ps.ARCHIVE, "r|gz") as tar:
        for m in tar:
            name = m.name.removeprefix(f"{ROOT}/")
            data = tar.extractfile(m).read()
            if not name.startswith("wav/"):
                text[name] = data
                continue
            check(name not in wavs, f"WAV lặp: {name}")
            with wave.open(io.BytesIO(data)) as w:
                check((w.getframerate(), w.getnchannels(), w.getsampwidth()) == (ps.RATE, 1, 2), f"định dạng {name}")
                wavs[name] = (sha256(data).hexdigest(), w.getnframes() / ps.RATE)
    manifest = json.loads(text["manifest.json"])
    for name, sha in manifest["sha256"].items():
        check(sha256(text[name]).hexdigest() == sha, f"manifest.sha256: {name}")
    for name, data in text.items():
        s = data.decode("utf-8")
        check(not re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-", s, re.I), f"có UUID trong {name}")
        check(not re.search(r"\b[A-Za-z]:[\\/]", s), f"có đường dẫn Windows trong {name}")
    rows = {n: list(csv.DictReader(io.StringIO(text[n].decode("utf-8"), newline=""))) for n in ("utterances.csv", "phones.csv")}
    utts, refs = {u["sample_id"]: u for u in rows["utterances.csv"]}, json.loads(text["refs.json"])
    check(tuple(rows["utterances.csv"][0]) == fc.UTT_FIELDS and tuple(rows["phones.csv"][0]) == fc.PHONE_FIELDS, "tên cột")
    check(len(utts) == len(rows["utterances.csv"]), "sample_id trùng")
    check({u["wav"] for u in utts.values()} == set(wavs), "danh sách WAV khác utterances.csv")
    for u in utts.values():
        sha, dur = wavs[u["wav"]]
        check(sha == u["wav_sha256"] and abs(dur - float(u["duration_s"])) < 1e-4, f"SHA-256 hoặc thời lượng {u['sample_id']}")
    by = defaultdict(list)
    for p in rows["phones.csv"]:
        by[p["sample_id"]].append(p)
        u = utts[p["sample_id"]]
        check(0 <= float(p["start_s"]) < float(p["end_s"]) <= float(u["duration_s"]) + 1e-4,
              f"âm vị ngoài WAV: {p['sample_id']} #{p['phone_index']} {p['start_s']}-{p['end_s']}")  # fmt: skip
        check(not (u["corpus"] == "hanu" and p["label"]), f"HANU có nhãn: {p['sample_id']}")
        check(p["label"] in ("", "correct", "substitution", "deletion"), f"nhãn lạ {p['label']}")
    check(set(refs) <= set(utts) and not any(utts[s]["corpus"] == "hanu" for s in refs), "refs.json")
    recordings = defaultdict(list)
    for s, u in utts.items():
        if u["corpus"] in ("hanu", "gmu"):
            recordings[u["recording"]] += [int(p["phone_index"]) for p in by[s]]
    if not manifest["limit"]:
        for r, idx in recordings.items():
            check(sorted(idx) == list(range(len(idx))), f"{r}: phone_index không liên tục")
        for s, (n, scored, errors) in STEP1.items():
            c = manifest["counts"][s]
            print(f"{s}: {c['utterances']} câu, {c['scored_phones']} âm vị, {c['errors']} lỗi; Bước 1: {n}, {scored}, {errors}")
            check((c["utterances"], c["scored_phones"], c["errors"]) == (n, scored, errors), f"{s} khác Bước 1")
    oov = Counter(p for r in refs.values() for p in r if not re.fullmatch(r"[A-Z]{1,2}", p))
    print(f"{len(utts)} hàng, {len(rows['phones.csv'])} âm vị, {len(wavs)} WAV; ký hiệu ngoài ARPAbet trong refs: {dict(oov)}")
    print(f"LỖI: {len(bad)}", *bad[:20], sep="\n") if bad else print("OK: không có lỗi")
    sys.exit(1 if bad else 0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("data", "code", "verify"))
    p.add_argument("--out", type=Path, default=ps.OUT)
    p.add_argument("--limit", type=int, help="chỉ N câu mỗi tập (chạy thử)")
    a = p.parse_args()
    {"data": lambda: cmd_data(a.out, a.limit), "code": lambda: cmd_code(a.out),
     "verify": lambda: cmd_verify(a.out)}[a.cmd]()  # fmt: skip


if __name__ == "__main__":
    main()

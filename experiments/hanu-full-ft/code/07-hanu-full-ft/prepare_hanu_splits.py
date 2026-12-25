"""Chia 158 người nói HANU thành train/cal/test và kiểm tra leakage của gói dữ liệu.

    python prepare_hanu_splits.py split
    python prepare_hanu_splits.py audit [--pack FILE.tar.gz]

split  110/24/24 người nói, seed 42. Cố định: P1S01..P1S20 ở test, người nói vòng 1 của
       annotation_selection.json ở cal, người nói các vòng sau ở train. Phần còn lại: thử N_DRAWS
       cách chia ngẫu nhiên, giữ cách cân bằng nhất về số giờ, số đoạn và tầng (định dạng thu x
       tertile tốc độ đọc).
audit  Đọc utterances.csv và phones.csv trong gói đã nén (chạy pack_for_colab.py trước), đối chiếu
       với metadata HANU, manifest các corpus ngoài và provenance của checkpoint Zero-VN 6-spk.
       Ghi leakage_audit_hanu.txt; exit 1 nếu có vi phạm.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import tarfile
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "07-hanu-adaptation")]
import fullft_common as fc  # noqa: E402
import hanu_common as hc  # noqa: E402
from prepare_hanu import (  # noqa: E402
    DATA, EXTERNAL, PLATFORM, PROJECTS, excluded_recordings, metadata, norm, speaker_codes)  # fmt: skip

RESULTS = HERE.parents[2] / "results/07-hanu-full-ft"
OLD = HERE.parents[2] / "results/07-hanu-adaptation"
OUT = PROJECTS / "icisn2027-asa-drive/doan-tuan-phong/07-hanu-full-ft"
ARCHIVE = "hanu_full_splits_pack.tar.gz"
TMP = PLATFORM / ".tmp"
M2_JSON = TMP / "paper1_eval/m2_alignment/json"
STAGE1 = TMP / "tier2/ws1/pkg6/stage1_6spk_split.csv"
SEED, N_DRAWS = 42, 50_000
SIZES = {"train": 110, "cal": 24, "test": 24}
RATE, MIN_PAUSE = 16000, 0.3  # MIN_PAUSE như textgrid_to_archives.segments của ASA


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


# ---- cắt bản thu thành đoạn -------------------------------------------------------------------


def aligned(attempt_id: str) -> dict | None:
    """JSON M2 của bản thu, hoặc None nếu MFA không căn được."""
    path = M2_JSON / f"P1_{attempt_id}.json"
    if not path.is_file():
        return None
    m2 = json.loads(path.read_text(encoding="utf-8"))
    failed = any(f["severity"] == "error" for f in m2["quality_flags"])
    return None if failed or not m2["canonical_phones"] else m2


def segments(m2: dict, n_samples: int) -> list[dict]:
    """Đoạn cắt giữa các khoảng nghỉ >= MIN_PAUSE: {a, b (mẫu), text, phones}.

    Cùng luật với prepare_hanu.cut. Từ được suy ra từ âm vị, nên từ lặp mà MFA ghi lên khoảng lặng
    cuối (không có âm vị) tự mất. phone_index là chỉ số trong cả bản thu.
    """
    word = {p["index"]: (p["word_index"], p["token"]) for p in m2["canonical_phones"]}
    phones = [p for p in m2["phone_alignments"] if p["canonical_phone_index"] is not None]
    assert [p["phone_index"] for p in phones] == list(range(len(word))), m2["sample_id"]
    total = n_samples / RATE
    cuts, last = [0.0], 0.0
    for p, prev in zip(phones, [None, *phones]):
        if (prev is None or prev["word_index"] != p["word_index"]) and p["start_time"] - last >= MIN_PAUSE:
            cuts.append((last + p["start_time"]) / 2)
        last = p["end_time"]
    if total - last >= MIN_PAUSE:
        cuts.append((last + total) / 2)
    cuts.append(total)
    out = []
    for a, b in zip(cuts, cuts[1:]):
        inside = [p for p in phones if a <= p["start_time"] < b]
        if not inside:
            continue
        lo, hi = int(a * RATE), min(int(b * RATE), n_samples)
        rows, words = [], {}
        for p in inside:
            w, token = word[p["canonical_phone_index"]]
            words[w] = token
            end = min(p["end_time"] - lo / RATE, (hi - lo) / RATE)
            rows.append({"phone_index": p["phone_index"], "phone": p["canonical_target_phone"],
                         "word_index": w, "word": token,
                         "start_s": round(max(p["start_time"] - lo / RATE, 0), 4),
                         "end_s": round(end, 4)})  # fmt: skip
        out.append({"a": lo, "b": hi, "text": " ".join(words.values()), "phones": rows})
    return out


def usable(meta: dict[str, dict], code: dict[str, str]) -> tuple[dict[str, dict], list[dict]]:
    """Tên bản thu `<mã>_<bài>` -> {attempt_id, speaker, task_id, m2}, và các bản thu bị loại."""
    bad = excluded_recordings(meta)
    good, out = {}, []
    for att, r in sorted(meta.items(), key=lambda x: (code[x[1]["speaker_id"]], x[1]["task_id"])):
        c = code[r["speaker_id"]]
        name = f"{c}_{r['task_id']}"
        m2 = None if att in bad else aligned(att)
        if m2 is None:
            out.append({"recording": name, "speaker": c,
                        "reason": bad.get(att, "MFA không căn được bản thu")})  # fmt: skip
        else:
            assert name not in good, name
            good[name] = {"attempt_id": att, "speaker": c, "task_id": r["task_id"], "m2": m2,
                          "wav": DATA / r["audio_16k_path"], "seconds": float(r["duration_s"])}  # fmt: skip
    return good, out


# ---- split ------------------------------------------------------------------------------------


def fixed_split(codes) -> dict[str, str]:
    items = json.loads((OLD / "annotation_selection.json").read_text(encoding="utf-8"))["items"]
    fixed = {c: "test" for c in codes if c.startswith("P1S")}
    for i in items:
        want = "cal" if i["round"] == 1 else "train"
        if fixed.setdefault(i["speaker_code"], want) != want:
            raise SystemExit(f"{i['speaker_code']}: ràng buộc split mâu thuẫn")
    return fixed


def choose(info: dict[str, dict], fixed: dict[str, str]) -> tuple[dict[str, str], float]:
    """Cách chia có độ lệch nhỏ nhất trong N_DRAWS cách ngẫu nhiên tất định."""
    import numpy as np

    codes = sorted(info)
    strata = sorted({v["stratum"] for v in info.values()})
    # Cột: giờ, số đoạn, rồi một cột 0/1 cho mỗi tầng.
    x = np.array([[info[c]["hours"], info[c]["segments"], *(info[c]["stratum"] == s for s in strata)]
                  for c in codes], float)  # fmt: skip
    pos = {c: i for i, c in enumerate(codes)}
    free = [pos[c] for c in codes if c not in fixed]
    base = {s: x[[pos[c] for c in fixed if fixed[c] == s]].sum(0) for s in SIZES}
    need = {s: n - sum(v == s for v in fixed.values()) for s, n in SIZES.items()}
    goal = {s: x.sum(0) * n / len(codes) for s, n in SIZES.items()}
    rng, best = np.random.default_rng(SEED), (float("inf"), None)
    for _ in range(N_DRAWS):
        p = rng.permutation(free)
        part = {"test": p[: need["test"]], "cal": p[need["test"] : need["test"] + need["cal"]],
                "train": p[need["test"] + need["cal"] :]}  # fmt: skip
        loss = 0.0
        for s in SIZES:
            d = base[s] + x[part[s]].sum(0) - goal[s]
            loss += float(((d[:2] / goal[s][:2]) ** 2).sum() + (d[2:] ** 2 / goal[s][2:]).sum() / SIZES[s])
        if loss < best[0]:
            best = (loss, part)
    split = dict(fixed) | {codes[i]: s for s, idx in best[1].items() for i in idx}
    return {c: split[c] for c in codes}, best[0]


def cmd_split() -> None:
    meta = metadata()
    code = speaker_codes(meta.values())
    good, excluded = usable(meta, code)
    by_speaker = defaultdict(list)
    for name, r in good.items():
        by_speaker[r["speaker"]].append(name)
    lost = sorted(set(code.values()) - set(by_speaker))
    if lost:
        raise SystemExit(f"Người nói không còn bản thu nào: {lost}")
    fmt = {code[r["speaker_id"]]: r["orig_format"] for r in meta.values()}
    speed = {c: sum(float(meta[good[n]["attempt_id"]]["words_per_sec"]) for n in v) / len(v)
             for c, v in by_speaker.items()}  # fmt: skip
    order = sorted(speed.values())
    cuts = [order[len(order) // 3], order[2 * len(order) // 3]]
    info = {}
    for c, names in sorted(by_speaker.items()):
        info[c] = {"stratum": f"{fmt[c]}/t{sum(speed[c] >= t for t in cuts)}", "recordings": len(names),
                   "segments": sum(len(segments(good[n]["m2"], round(good[n]["seconds"] * RATE))) for n in names),
                   "hours": round(sum(good[n]["seconds"] for n in names) / 3600, 5)}  # fmt: skip
    fixed = fixed_split(info)
    split, loss = choose(info, fixed)
    members = {s: sorted(c for c in split if split[c] == s) for s in SIZES}
    total = sum(v["hours"] for v in info.values())
    sizes = {s: {"speakers": len(m), **{k: sum(info[c][k] for c in m) for k in ("recordings", "segments")},
                 "hours": round(sum(info[c]["hours"] for c in m), 3),
                 "hours_share": round(sum(info[c]["hours"] for c in m) / total, 3)}
             for s, m in members.items()}  # fmt: skip
    hc.dump_json(RESULTS / "splits.json", {
        "seed": SEED, "draws": N_DRAWS, "imbalance": round(loss, 5),
        "rule": "Chia theo người nói. Ràng buộc cố định trước, phần còn lại lấy cách chia cân bằng "
                "nhất về số giờ, số đoạn và tầng trong các cách chia ngẫu nhiên có seed. Không dùng "
                "nhãn hay điểm mô hình.",
        "constraints": {
            "test": {"why": "P1S01..P1S20: người nói test đã đăng ký trước",
                     "speakers": sorted(c for c in fixed if fixed[c] == "test")},
            "cal": {"why": "vòng 1 của annotation_selection.json",
                    "speakers": sorted(c for c in fixed if fixed[c] == "cal")},
            "train": {"why": "vòng 2 trở đi của annotation_selection.json, đang được gán nhãn",
                      "speakers": sorted(c for c in fixed if fixed[c] == "train")}},
        "limitations": ["Chưa có nhãn người nên không phân tầng được theo tỷ lệ lỗi.",
                        "P1S01..P1S20 đều đọc nhiều bài, nên test có thể nhiều giờ hơn 15 %.",
                        "Mọi người đọc cùng văn bản: split không text-disjoint.",
                        "Khác split của 07-hanu-adaptation (95/28/35); hai thí nghiệm không dùng chung split."],
        "metadata_sha256": digest(DATA / "metadata.csv"),
        "sizes": sizes,
        "speed_tertile_cuts_words_per_s": cuts,
        "strata": {k: {s: sum(info[c]["stratum"] == k for c in m) for s, m in members.items()}
                   for k in sorted({v["stratum"] for v in info.values()})},
        **members,
        "speakers": {c: {"split": split[c], **info[c]} for c in info},
        "excluded_recordings": excluded,
    })  # fmt: skip
    print(json.dumps({"sizes": sizes, "excluded": dict(Counter(r["reason"] for r in excluded)),
                      "imbalance": loss}, ensure_ascii=False, indent=1))  # fmt: skip


# ---- audit ------------------------------------------------------------------------------------


def read_pack(path: Path) -> tuple[list[dict], list[dict], dict]:
    """utterances, phones, splits của gói; các file này nằm ở đầu tar nên đọc nhanh."""
    want, got = {"utterances.csv", "phones.csv", "splits.json"}, {}
    with tarfile.open(path, "r|gz") as tar:
        for m in tar:
            name = m.name.removeprefix("hanu_pack/")
            if name in want:
                got[name] = tar.extractfile(m).read().decode("utf-8")
            if len(got) == len(want):
                break
    table = {n: list(csv.DictReader(io.StringIO(got[n], newline=""))) for n in want if n.endswith("csv")}
    return table["utterances.csv"], table["phones.csv"], json.loads(got["splits.json"])


def cmd_audit(pack: Path) -> None:
    utts, phones, shipped = read_pack(pack)
    sp = json.loads((RESULTS / "splits.json").read_text(encoding="utf-8"))
    meta = metadata()
    code = speaker_codes(meta.values())
    ext = hc.read_csv(EXTERNAL)
    lines, bad = ["Kiểm tra leakage của 07-hanu-full-ft (prepare_hanu_splits.py audit)",
                  f"Gói: {pack.name}, {len(utts)} hàng utterances.csv, {len(phones)} hàng phones.csv", ""], 0  # fmt: skip

    def check(title: str, violations) -> None:
        nonlocal bad
        v = sorted(map(str, violations))
        bad += len(v)
        lines.append(f"[{'VI PHẠM' if v else 'OK'}] {title}: {len(v)}" + (f" {v[:10]}" if v else ""))

    def crossing(items) -> set:
        where = defaultdict(set)
        for key, s in items:
            where[key].add(s)
        return {k for k, v in where.items() if len(v) > 1}

    hanu = [u for u in utts if u["corpus"] == "hanu"]
    real = [u for u in utts if u["corpus"] != "hanu"]
    split_of = {c: s for s in fc.HANU_SPLITS for c in sp[s]}
    raw_of = {f"{code[r['speaker_id']]}_{r['task_id']}": r for r in meta.values()}

    lines += ["## 1. Giữa các split HANU"]
    lines += [f"- {s}: {v['speakers']} người, {v['recordings']} bản thu, {v['segments']} đoạn, {v['hours']} giờ"
              for s, v in sp["sizes"].items()]  # fmt: skip
    check("splits.json trong gói khác splits.json trong repo", [] if shipped == sp else ["khác"])
    check("người nói thiếu hoặc thừa so với metadata", set(code.values()) ^ set(split_of))
    check("người nói ở hơn một split", crossing((u["speaker_id"], u["set"]) for u in hanu))
    check("speaker_id gốc ở hơn một split",
          crossing((raw_of[u["recording"]]["speaker_id"], u["set"]) for u in hanu))  # fmt: skip
    check("bản thu ở hơn một split", crossing((u["recording"], u["set"]) for u in hanu))
    check("đoạn (sample_id) ở hơn một split", crossing((u["sample_id"], u["set"]) for u in hanu))
    check("đường dẫn wav ở hơn một split", crossing((u["wav"], u["set"]) for u in hanu))
    check("SHA-256 của đoạn ở hơn một split", crossing((u["wav_sha256"], u["set"]) for u in hanu))
    check("SHA-256 của file gốc ở hơn một split",
          crossing((raw_of[u["recording"]]["orig_sha256"], u["set"]) for u in hanu))  # fmt: skip
    check("set trong gói khác splits.json",
          {u["sample_id"] for u in hanu if u["set"] != f"hanu_{split_of.get(u['speaker_id'])}"})  # fmt: skip
    check("P1S01..P1S20 không ở test",
          {c for c in code.values() if c.startswith("P1S") and split_of.get(c) != "test"})  # fmt: skip
    check("người nói vòng gán nhãn sai split",
          {c for c, s in fixed_split(code.values()).items() if split_of.get(c) != s})  # fmt: skip
    gone = {r["recording"] for r in sp["excluded_recordings"]}
    check("đoạn từ bản thu đã loại", {u["recording"] for u in hanu} & gone)
    check("bản thu hợp lệ không có trong gói", set(raw_of) - gone - {u["recording"] for u in hanu})
    hanu_ids = {u["sample_id"] for u in hanu}
    check("hàng phones.csv của HANU có nhãn",
          {p["sample_id"] for p in phones if p["label"] and p["sample_id"] in hanu_ids})  # fmt: skip

    lines += ["", "## 2. HANU với L2-ARCTIC, GMU, EpaDB và các corpus khác"]
    ext_ids = {r["speaker_id"].lower() for r in ext} | {u["speaker_id"].lower() for u in real}
    ext_hash = {r["audio_sha256"] for r in ext} | {u["wav_sha256"] for u in real}
    hanu_hash = {u["wav_sha256"] for u in hanu} | {raw_of[u["recording"]]["orig_sha256"] for u in hanu}
    lines.append("Nguồn: unified_manifest.csv (" + ", ".join(
        f"{d} {n} câu" for d, n in sorted(Counter(r["dataset"] for r in ext).items())) + ") và gói.")  # fmt: skip
    check("mã HANU hoặc speaker_id gốc trùng ID người nói ngoài",
          {c for s, c in code.items() if {s.lower(), c.lower()} & ext_ids})  # fmt: skip
    check("sample_id HANU trùng sample_id ngoài", hanu_ids & {u["sample_id"] for u in real})
    check("SHA-256 audio HANU (file gốc, đoạn) trùng audio ngoài", hanu_hash & ext_hash)

    lines += ["", "## 3. Tập huấn luyện có nhãn với các tập đánh giá và calibration (quan trọng nhất)"]
    train = [u for u in utts if u["set"].startswith("labelled_")]
    who = lambda us: {(u["corpus"], u["speaker_id"]) for u in us}  # noqa: E731
    for name in ("labelled_train", "labelled_val"):
        ids = sorted({f"{c}:{s}" for c, s in who(u for u in train if u["set"] == name)})
        lines.append(f"- {name}: {len(ids)} người: {', '.join(ids)}")
    check("người nói ở cả labelled_train và labelled_val", crossing(((u["corpus"], u["speaker_id"]), u["set"]) for u in train))
    held = [s for s in fc.SETS if not s.startswith(("labelled_", "hanu_"))]
    for name in held:
        other = [u for u in utts if u["set"] == name]
        if not other:
            check(f"tập {name} không có trong gói", [name])
        check(f"người nói labelled_* trùng {name} ({len(who(other))} người, {len(other)} câu)", who(train) & who(other))
    check("SHA-256 audio labelled_* trùng tập đánh giá hoặc calibration",
          {u["wav_sha256"] for u in train} & {u["wav_sha256"] for u in real if u["set"] in held})  # fmt: skip
    check("labelled_* có người nói Việt", {u["speaker_id"] for u in train if u["l1"] == "Vietnamese"})
    for cal, test in (("l2arctic_6spk_cal", "l2arctic_6spk"), ("epadb_dev", "epadb_test")):
        check(f"người nói calibration {cal} trùng {test}",
              who(u for u in utts if u["set"] == cal) & who(u for u in utts if u["set"] == test))  # fmt: skip
    lines.append("Ghi chú: TLV ở cả eval_600 và l2arctic_6spk. Đó là hai tập đánh giá, không phải leakage.")

    lines += ["", "## 4. Checkpoint zero_vn_6spk đã train trên đúng split này"]
    with STAGE1.open(encoding="utf-8", newline="") as f:
        stage1 = [r for r in csv.DictReader(f)]
    want = {r["sample_id"]: r["split"] for r in stage1 if r["dataset"] in ("l2arctic", "epadb")}
    have = {u["sample_id"]: {"labelled_train": "train", "labelled_val": "validation"}[u["set"]] for u in train}
    check("labelled_* khác các hàng l2arctic + epadb của stage1_6spk_split.csv", set(want.items()) ^ set(have.items()))
    split_sha = digest(STAGE1)
    lines.append(f"SHA-256 stage1_6spk_split.csv: {split_sha}")
    manifest = json.loads((HERE.parents[1] / "drive_manifest.json").read_text(encoding="utf-8"))
    published = {f["sha256"] for f in manifest["files"]}
    for seed, epoch in {42: 11, 52: 13, 62: 12}.items():
        run = f"espeak6spk_seed_{seed}"
        prov = json.loads((TMP / f"tier2/colab/runs/{run}/provenance.json").read_text(encoding="utf-8"))
        check(f"{run}: provenance.split_sha256 khác split trên", [] if prov["split_sha256"] == split_sha else [run])
        ckpt = digest(TMP / f"tier2/ws1_f32/runs/{run}/epoch_{epoch}.pt")
        check(f"{run}/epoch_{epoch}.pt không khớp SHA-256 trong drive_manifest.json", [] if ckpt in published else [ckpt])
    buckeye = {r["speaker_id"] for r in stage1 if r["dataset"] == "buckeye"}
    lines.append(f"Checkpoint còn học {len(buckeye)} người nói Buckeye (người Mỹ bản ngữ), không có trong gói.")
    check("người nói Buckeye trùng tập đánh giá", buckeye & {u["speaker_id"] for u in real if u["set"] in held})

    lines += ["", "## 5. Trùng văn bản (KHÔNG tính là vi phạm, phải nêu khi báo cáo)"]
    prompts, readers = set(), defaultdict(set)
    for u in {u["recording"]: u for u in hanu}.values():
        for line in filter(None, map(norm, raw_of[u["recording"]]["transcript"].splitlines())):
            prompts.add(line)
            readers[line].add(u["set"])
    lines.append(f"- HANU có {len(prompts)} câu mẫu khác nhau, mọi người đọc cùng văn bản; "
                 f"{sum(len(v) == 3 for v in readers.values())} câu có người đọc ở cả ba split.")  # fmt: skip
    for d in ("l2arctic", "gmu", "epadb"):
        text = {norm(r["text"]) for r in ext if r["dataset"] == d}
        lines.append(f"- câu mẫu HANU trùng nguyên văn với {d}: {len(prompts & text)}/{len(prompts)}")
    text = {norm(u["text"]) for u in train}
    for name in held:
        other = {norm(u["text"]) for u in utts if u["set"] == name}
        lines.append(f"- câu của {name} trùng văn bản với labelled_*: {len(other & text)}/{len(other)}")

    lines += ["", "## 6. KHÔNG kiểm tra được",
              "- Một người thật dùng hai speaker_id trong HANU, hoặc có mặt ở cả HANU và corpus ngoài: "
              "chỉ so ID và SHA-256, không so giọng nói.",
              "- Bản thu lại, cắt lại hoặc nén lại của cùng một audio: SHA-256 chỉ bắt bản giống hệt.",
              "- Dữ liệu pretrain của XLS-R và wav2vec2-xlsr-53-espeak-cv-ft.",
              "- provenance.json do chính lượt train ghi; ở đây chỉ đối chiếu SHA-256, không train lại.",
              "", f"TỔNG SỐ VI PHẠM: {bad}"]  # fmt: skip
    text = "\n".join(lines) + "\n"
    (RESULTS / "leakage_audit_hanu.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    sys.exit(1 if bad else 0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split")
    sub.add_parser("audit").add_argument("--pack", type=Path, default=OUT / ARCHIVE)
    a = p.parse_args()
    cmd_split() if a.cmd == "split" else cmd_audit(a.pack)


if __name__ == "__main__":
    main()

"""Phân tích lỗi đặc thù người Việt trên HANU-Test, theo nhóm âm vị canonical và vị trí trong từ.

    python vietnamese_error_analysis.py --bundle hanu_bundle [--results hanu_colab_results.zip]
                                        [--out DIR] [--asa-dir DIR] [--allow-synthetic]

Vị trí lấy từ `canonical_phones` của M2 JSON (`index`, `word_index`, `base_phone`). M2 không chia
âm tiết, nên chỉ dùng hai vị trí xác định được chắc chắn (ER tính là nguyên âm):

- onset đầu từ: mọi phụ âm đứng trước nguyên âm đầu tiên của từ;
- coda cuối từ: mọi phụ âm đứng sau nguyên âm cuối cùng của từ. Âm cuối của coda này chính là
  `slide_parity.final_consonants` của ASA.

Từ không có nguyên âm không có onset hay coda. Phụ âm giữa từ (như /k t/ trong "doctor") bị bỏ qua
ở nhóm (a) và (b) vì không biết ranh giới âm tiết.

Nhóm:
  a_coda       /t d s z k p g f v/ trong coda cuối từ
  b_cluster    mọi phụ âm của onset đầu từ hoặc coda cuối từ có từ 2 phụ âm trở lên
  c_dental     TH, DH ở mọi vị trí
  d_sibilant   SH, ZH, CH, JH ở mọi vị trí
  e_vowel      IY IH UW UH AE EH; kèm ba cặp con e1 (IY-IH), e2 (UW-UH), e3 (AE-EH)

**Các nhóm chồng lên nhau** (T trong "last" thuộc cả a và b), nên không cộng số giữa các nhóm.
Âm chêm (epenthesis) là insertion, không nằm trong các hàng âm vị canonical này.

Chỉ số là Forced, tính từng seed rồi ghi trung bình ± SD. Diagnosis accuracy: trong các thay âm
(nhãn vàng) mà hệ cũng báo là thay âm, tỷ lệ đoán đúng âm nghe được. Hệ không đoán âm thì để trống.
Seed không fit được calibration bị bỏ và cột Seed cho thấy điều đó.
Không có nhãn người thì chỉ ghi số âm vị canonical (đếm được từ M2) và [AWAITING_LABELS].
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import evaluate_hanu_local as ev
import hanu_common as hc

VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
CODA = frozenset("T D S Z K P G F V".split())
PHONE_GROUPS = {
    "c_dental": {"TH", "DH"},
    "d_sibilant": {"SH", "ZH", "CH", "JH"},
    "e_vowel": {"IY", "IH", "UW", "UH", "AE", "EH"},
    "e1_IY_IH": {"IY", "IH"},
    "e2_UW_UH": {"UW", "UH"},
    "e3_AE_EH": {"AE", "EH"},
}
GROUPS = {
    "a_coda": "Âm cuối từ /t d s z k p g f v/",
    "b_cluster": "Cụm phụ âm đầu/cuối từ",
    "c_dental": "Âm răng TH, DH",
    "d_sibilant": "Xuýt, tắc xát SH ZH CH JH",
    "e_vowel": "Nguyên âm căng/lỏng (cả 3 cặp)",
    "e1_IY_IH": "IY–IH",
    "e2_UW_UH": "UW–UH",
    "e3_AE_EH": "AE–EH",
}
# Dưới mức này F1/FRR dao động mạnh; đây là quy ước cảnh báo, không phải kiểm định.
MIN_ERRORS, MIN_CORRECT = 30, 30
METRICS = ("f1", "precision", "recall", "frr")


def groups_of(canonical: list[dict]) -> dict[int, set[str]]:
    """index âm vị -> các nhóm chứa nó, từ `canonical_phones` của một câu."""
    words = defaultdict(list)
    for p in sorted(canonical, key=lambda p: p["index"]):
        words[p["word_index"]].append(p)
    out: dict[int, set[str]] = {}
    for word in words.values():
        phones = [p["base_phone"] for p in word]
        vowels = [i for i, p in enumerate(phones) if p in VOWELS]
        onset = range(vowels[0]) if vowels else range(0)
        coda = range(vowels[-1] + 1, len(phones)) if vowels else range(0)
        for i, p in enumerate(phones):
            g = {name for name, members in PHONE_GROUPS.items() if p in members}
            if i in coda and p in CODA:
                g.add("a_coda")
            if (i in onset and len(onset) > 1) or (i in coda and len(coda) > 1):
                g.add("b_cluster")
            out[word[i]["index"]] = g
    return out


def load_test(bundle: Path) -> tuple[dict[str, dict[int, tuple[str, set[str]]]], dict]:
    """sample_id -> {phone_index: (âm canonical, nhóm)} của HANU-Test, và số đếm mô tả."""
    test = [u for u in hc.read_csv(bundle / "utterances.csv") if u["split"] == "test"]
    index, counts, by_phone = {}, Counter(), defaultdict(Counter)
    for u in test:
        canonical = json.loads((bundle / u["m2_json"]).read_text("utf-8"))["canonical_phones"]
        groups = groups_of(canonical)
        index[u["sample_id"]] = {p["index"]: (p["base_phone"], groups[p["index"]])
                                 for p in canonical}  # fmt: skip
        for phone, gs in index[u["sample_id"]].values():
            for g in gs:
                counts[g] += 1
                by_phone[g][phone] += 1
    return index, {
        "n_utterances": len(test),
        "n_speakers": len({u["speaker_id"] for u in test}),
        "n_labelled_utterances": sum(u["label_source"] == hc.HUMAN for u in test),
        "n_canonical_phones": sum(map(len, index.values())),
        "groups": {g: {"n_canonical": counts[g], "phones": dict(by_phone[g].most_common())}
                   for g in GROUPS},
    }  # fmt: skip


def top_pairs(pairs: list[tuple[str, str]], n: int = 5) -> list[dict]:
    return [{"target": a, "realized": b or "∅", "count": k}
            for (a, b), k in Counter(pairs).most_common(n)]  # fmt: skip


def analyse(rows: list[dict], index: dict, tm) -> dict:
    """{nhóm: {gold..., systems: {"stage/system/op": chỉ số}}} từ các hàng đã có nhãn."""
    for r in rows:
        phone = index.get(r["sample_id"], {}).get(r["phone_index"], (None,))[0]
        if phone != r["target_phone"]:
            raise SystemExit(f"bundle và kết quả không khớp ở {r['sample_id']}#{r['phone_index']}: "
                             f"M2 {phone}, dự đoán {r['target_phone']}")  # fmt: skip
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cells[r["stage"], r["system"], r["op"]][r["seed"]].append(r)
    gold = {(r["sample_id"], r["phone_index"]): r for r in rows}
    out = {}
    for g in GROUPS:
        def member(r: dict, g: str = g) -> bool:
            return g in index[r["sample_id"]][r["phone_index"]][1]

        gr = [r for r in gold.values() if member(r)]
        kinds = Counter(r["label"] for r in gr)
        n_err = kinds["substitution"] + kinds["deletion"]
        block = {
            "n_phones": len(gr), "n_errors": n_err, "n_substitutions": kinds["substitution"],
            "n_deletions": kinds["deletion"], "n_speakers": len({r["speaker_id"] for r in gr}),
            "small_sample": n_err < MIN_ERRORS or kinds["correct"] < MIN_CORRECT,
            "top_gold": top_pairs([(r["target_phone"], "" if r["label"] == "deletion" else
                                    r["realized_phone"]) for r in gr if r["label"] != "correct"]),
            "systems": {},
        }  # fmt: skip
        for (stage, system, op), by_seed in sorted(cells.items()):
            per_seed, hit, both, predicted = [], [], [], []
            names = False
            used = [s for s, rs in sorted(by_seed.items()) if ev.calibrated(rs)]
            for rs in (by_seed[s] for s in used):
                names = names or any(r["predicted_phone"] for r in rs
                                     if r["decision"] == "substitution")  # fmt: skip
                rs = [r for r in rs if member(r)]
                per_seed.append(tm.leung_metrics(tm.leung_counts(
                    [r["label"] for r in rs], [r["decision"] for r in rs])))  # fmt: skip
                sub = [r for r in rs if r["label"] == r["decision"] == "substitution"]
                both.append(len(sub))
                hit.append(sum(r["predicted_phone"] == r["realized_phone"] for r in sub))
                predicted += [(r["target_phone"], "" if r["decision"] == "deletion" else
                               r["predicted_phone"] or "?") for r in rs
                              if r["decision"] in tm.ERROR_DECISIONS]  # fmt: skip
            block["systems"][f"{stage}/{system}/{op}"] = {
                "seeds": used,
                **{m: tm.mean_std(k[m] for k in per_seed) for m in METRICS},
                "diagnosis_accuracy": tm.mean_std(h / b for h, b in zip(hit, both) if b)
                if names else None,
                "n_diagnosed_per_seed": both if names else None,
                "top_predicted": top_pairs(predicted),
            }  # fmt: skip
        out[g] = block
    return out


def pairs_text(pairs: list[dict]) -> str:
    return ", ".join(f"{p['target']}→{p['realized']} ({p['count']})" for p in pairs) or "—"


def markdown(counts: dict, result: dict | None, synthetic: bool) -> str:
    lines = ["# SYNTHETIC: chỉ thử pipeline, không phải kết quả" if synthetic
             else "# Phân tích lỗi âm vị theo nhóm đặc thù người Việt", "",
             "File do `vietnamese_error_analysis.py` sinh. Không sửa tay. Định nghĩa nhóm nằm ở đầu "
             "script. **Các nhóm chồng lên nhau, không cộng được.**", "",
             "## Số âm vị canonical trong HANU-Test", "",
             f"{counts['n_utterances']} câu, {counts['n_speakers']} người nói, "
             f"{counts['n_canonical_phones']} âm vị canonical. Đây là âm vị suy ra tự động từ văn "
             "bản mẫu (MFA/M2), **không phải nhãn phát âm**.", "",
             "| Nhóm | Âm vị canonical | Theo âm | Âm có nhãn | Lỗi |", "|---|---|---|---|---|"]  # fmt: skip
    for g, title in GROUPS.items():
        c = counts["groups"][g]
        detail = ", ".join(f"{p} {n}" for p, n in c["phones"].items())
        lab = (f"{result[g]['n_phones']} | {result[g]['n_errors']}" if result
               else f"{ev.AWAIT_LABELS} | {ev.AWAIT_LABELS}")  # fmt: skip
        lines.append(f"| {title} | {c['n_canonical']} | {detail} | {lab} |")
    if not result:
        return "\n".join(lines + ["", f"F1, precision, recall, FRR, diagnosis accuracy và cặp nhầm "
                                  f"lẫn: {ev.AWAIT_LABELS}"]) + "\n"  # fmt: skip
    for g, title in GROUPS.items():
        b = result[g]
        lines += ["", f"## {title}", "",
                  f"{b['n_phones']} âm có nhãn của {b['n_speakers']} người nói: "
                  f"{b['n_substitutions']} thay âm, {b['n_deletions']} bỏ âm. "
                  f"Nhầm lẫn nhiều nhất theo nhãn người: {pairs_text(b['top_gold'])}."]  # fmt: skip
        if b["small_sample"]:
            lines.append(f"\n**Mẫu nhỏ** (dưới {MIN_ERRORS} lỗi hoặc {MIN_CORRECT} âm đúng): "
                         "chỉ đọc như mô tả, không so sánh các hệ.")  # fmt: skip
        lines += ["", "| Nấc / hệ / OP | F1 | Precision | Recall | FRR | Diag. acc. | Seed | "
                  "Hệ đoán nhiều nhất (cộng các seed) |", "|" + "---|" * 8]  # fmt: skip
        for name, s in b["systems"].items():
            vals = [f"{ev.num(s[m]['mean'])} ± {ev.num(s[m]['std'])}" for m in METRICS]
            d = s["diagnosis_accuracy"]
            vals.append(f"{ev.num(d['mean'])} (n = {'/'.join(map(str, s['n_diagnosed_per_seed']))})"
                        if d else "—")  # fmt: skip
            lines.append(f"| {name} | " + " | ".join(vals) + f" | {len(s['seeds'])}/"
                         f"{len(hc.SEEDS)} | {pairs_text(s['top_predicted'])} |")  # fmt: skip
    lines += ["", "`∅` = bỏ âm. `?` = hệ báo thay âm nhưng không đoán âm nào."]
    return "\n".join(lines) + "\n"


def run(bundle: Path, results: Path | None, out: Path, asa_dir: Path = ev.DEFAULT_ASA,
        allow_synthetic: bool = False) -> dict:  # fmt: skip
    status = json.loads((bundle / "bundle_manifest.json").read_text("utf-8"))["label_status"]
    synthetic = status == hc.SYNTHETIC
    res = ev.load_results(results, allow_synthetic) if results else None
    synthetic |= bool(res and res["synthetic"])
    if synthetic and not allow_synthetic:
        raise SystemExit("bundle có nhãn synthetic_smoke: cần --allow-synthetic")
    ev.guard_out(out, synthetic)
    index, counts = load_test(bundle)
    result = analyse(res["rows"], index, ev.asa_module("tier2_metrics", asa_dir)
                     ) if res and res["rows"] else None  # fmt: skip
    pre = "SYNTHETIC_" if synthetic else ""
    state = "synthetic_smoke" if synthetic else "evaluated" if result else "awaiting_labels"
    obj = {"status": state, "groups_overlap": True, "canonical_counts": counts, "analysis": result}
    hc.dump_json(out / f"{pre}vietnamese_errors.json", obj)
    text = markdown(counts, result, synthetic)
    (out / f"{pre}vietnamese_errors.md").write_text(text, encoding="utf-8")
    print(text)
    return obj


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--out", type=Path, default=ev.RESULTS)
    ap.add_argument("--asa-dir", type=Path, default=ev.DEFAULT_ASA)
    ap.add_argument("--allow-synthetic", action="store_true")
    a = ap.parse_args()
    run(a.bundle, a.results, a.out, a.asa_dir, a.allow_synthetic)


if __name__ == "__main__":
    main()

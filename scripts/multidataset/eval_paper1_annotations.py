"""paper1 annotations: inter-annotator agreement and system scores on the manual labels (WS6).

    python scripts/multidataset/eval_paper1_annotations.py iaa PACKAGE_DIR OUT_DIR
    python scripts/multidataset/eval_paper1_annotations.py system OUT_DIR \\
        --selection PACKAGE/../selection.json --system 7c19bf8=RESCORE_DIR --system ...
    python scripts/multidataset/eval_paper1_annotations.py --synthetic-smoke-test OUT_DIR

Labels (docs/paper1_annotation_guide.md, the L2-ARCTIC convention) on the `phones` tier:
  X          canonical phone, correct           CPL,PPL,s  substitution (PPL* / err: uncertain)
  CPL,sil,d  deletion                           sil,PPL,a  insertion (PPL* / err: uncertain)
  "" / sil / sp                                 silence, not a phone

iaa     Annotator 1 = PACKAGE/annotated_first/<file>.TextGrid (copied before discussing),
        annotator 2 = PACKAGE/annotated_second/<file>.TextGrid (labelled independently from the
        same MFA starting TextGrid). The canonical phone sequences are paired (identical by
        construction; otherwise a minimum-edit alignment on the canonical phones, unpaired phones
        reported).
        Phone level, over phones both annotators labelled with certainty: raw agreement, Cohen's
        kappa for correct vs mispronounced and for the 3 classes {C, S, D}, one-vs-rest kappa for
        substitution and deletion, a confusion matrix (rows = annotator 1) and same-phone agreement
        on shared substitutions. Gap level (after every canonical phone and before the first):
        kappa for insertion vs none, gaps with an uncertain insertion excluded. 95% CIs: bootstrap
        over speakers (`speaker`) and over words resampled inside each speaker (`word`).
system  Scores result folders in score_eval600.py's rescore format (phones.csv, per_counts.csv,
        optional p_error / gaps.csv) produced on the paper1 test set: PER, ROC-AUC, forced and
        selective F1, OP2 FRR/FAR, coverage, ECE; all, by task (W1-T1 passage vs W1-T3 sentences)
        and by recording format (m4a vs webm, from selection.json); CIs over the 20 speakers.

Writes OUT_DIR/{iaa.json, iaa.md, iaa_confusion.csv} or {system.json, system.md}. Aggregates only:
no audio, transcript or per-speaker identity beyond the pseudonymous P1S codes.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m3/src")]
import tier2_metrics as tm  # noqa: E402
import tier2_report as tr  # noqa: E402

from asa_m3.textgrid import parse_textgrid  # noqa: E402

PHONES = frozenset(
    "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW B CH D DH F G HH JH K L M N NG P R S SH T TH "
    "V W Y Z ZH".split()
)
SILENCE = frozenset({"", "sil", "sp", "spn", "<sil>"})
CLASSES = ("C", "S", "D")
SAMPLE = re.compile(r"^(P1S\d+)_(W1-T\d)")


@dataclass
class Canonical:
    phone: str
    label: str  # C | S | D | U (uncertain)
    realized: str
    word: int


@dataclass
class Annotation:
    canon: list[Canonical] = field(default_factory=list)
    insertions: dict[int, str] = field(default_factory=dict)  # gap -> "I" | "U"
    issues: list[str] = field(default_factory=list)


def parse_label(text: str) -> tuple[str, str, str, str] | None:
    """(kind, canonical, realized, status) of one phones-tier label; None for silence."""
    t = text.strip()
    if t.lower() in SILENCE:
        return None
    parts = [p.strip() for p in t.split(",")]
    if len(parts) == 1:
        return ("canon", parts[0].upper(), parts[0].upper(), "C")
    if len(parts) != 3:
        raise ValueError(f"malformed label {text!r}")
    cpl, ppl, tag = parts[0].upper(), parts[1], parts[2].lower()
    unsure = ppl.endswith("*") or ppl.lower() == "err"
    ppl = ppl.rstrip("*").upper()
    if tag == "a":
        if cpl.lower() != "sil":
            raise ValueError(f"insertion without sil canonical {text!r}")
        return ("insertion", "", ppl, "U" if unsure else "I")
    if tag == "d":
        return ("canon", cpl, "", "U" if unsure else "D")
    if tag == "s":
        if unsure:
            return ("canon", cpl, ppl, "U")
        return ("canon", cpl, ppl, "C" if ppl == cpl else "S")
    raise ValueError(f"unknown tag in {text!r}")


def read_annotation(path: Path) -> Annotation:
    tiers = parse_textgrid(path.read_text(encoding="utf-8-sig"))
    words = [iv for iv in tiers.get("words", []) if iv.text.strip()]
    ann = Annotation()
    for iv in tiers["phones"]:
        try:
            parsed = parse_label(iv.text)
        except ValueError as exc:
            ann.issues.append(f"{path.name}@{iv.start:.2f}: {exc}")
            continue
        if parsed is None:
            continue
        kind, cpl, ppl, status = parsed
        bad = [p for p in (cpl, ppl) if p and p not in PHONES and status != "U"]
        if bad:
            ann.issues.append(f"{path.name}@{iv.start:.2f}: phone outside the 39 set {bad}")
            status = "U"
        if kind == "insertion":
            gap = len(ann.canon) - 1
            ann.insertions[gap] = "U" if "U" in (status, ann.insertions.get(gap)) else "I"
            continue
        mid = (iv.start + iv.end) / 2
        w = next((k for k, x in enumerate(words) if x.start <= mid < x.end), -1)
        ann.canon.append(Canonical(cpl, status, ppl, w))
    return ann


def pair(a: Annotation, b: Annotation) -> tuple[list[tuple[int, int]], int]:
    """Index pairs of the two canonical sequences and the number of unpaired phones."""
    sa, sb = [c.phone for c in a.canon], [c.phone for c in b.canon]
    if sa == sb:
        return [(i, i) for i in range(len(sa))], 0
    pairs = []
    for blk in difflib.SequenceMatcher(a=sa, b=sb, autojunk=False).get_matching_blocks():
        pairs += [(blk.a + k, blk.b + k) for k in range(blk.size)]
    return pairs, len(sa) + len(sb) - 2 * len(pairs)


def kappa_cm(cm: np.ndarray) -> float:
    n = cm.sum()
    if n <= 0:
        return float("nan")
    po = np.trace(cm) / n
    pe = float((cm.sum(1) * cm.sum(0)).sum() / n**2)
    return float("nan") if np.isclose(pe, 1.0) else float((po - pe) / (1 - pe))


def iaa(pairs_by_file: dict[str, tuple[Annotation, Annotation]], n_boot: int = 1000) -> dict:
    """Agreement statistics with speaker-cluster and word-stratified bootstrap CIs."""
    units, speakers, phone_cm, gap_cm, sub_same = [], [], [], [], []
    unpaired, issues, skipped = 0, [], {"uncertain_phone": 0, "uncertain_gap": 0}
    for name, (a, b) in sorted(pairs_by_file.items()):
        issues += a.issues + b.issues
        idx, miss = pair(a, b)
        unpaired += miss
        m = SAMPLE.match(name)
        spk = m.group(1) if m else name.split("_")[0]
        per_word: dict[int, np.ndarray] = {}
        for i, j in idx:
            x, y = a.canon[i], b.canon[j]
            if "U" in (x.label, y.label):
                skipped["uncertain_phone"] += 1
                continue
            cm = per_word.setdefault(x.word, np.zeros((3, 3)))
            cm[CLASSES.index(x.label), CLASSES.index(y.label)] += 1
            if x.label == y.label == "S":
                sub_same.append((f"{name}#{x.word}", x.realized == y.realized))
        gap_map: dict[int, int] = {-1: -1, **dict(idx)}
        gap_w: dict[int, np.ndarray] = {}
        for i in range(-1, len(a.canon)):
            if i not in gap_map:
                continue
            j = gap_map[i]
            ga, gb = a.insertions.get(i), b.insertions.get(j)
            if "U" in (ga, gb):
                skipped["uncertain_gap"] += 1
                continue
            w = a.canon[i].word if i >= 0 else -1
            cm = gap_w.setdefault(w, np.zeros((2, 2)))
            cm[int(ga == "I"), int(gb == "I")] += 1
        for w in sorted(set(per_word) | set(gap_w)):
            units.append(f"{name}#{w}")
            speakers.append(spk)
            phone_cm.append(per_word.get(w, np.zeros((3, 3))))
            gap_cm.append(gap_w.get(w, np.zeros((2, 2))))
    P, G = np.array(phone_cm), np.array(gap_cm)

    def stats(wt: np.ndarray) -> dict[str, float]:
        cm = np.tensordot(wt, P, axes=1)
        gm = np.tensordot(wt, G, axes=1)
        binary = np.array([[cm[0, 0], cm[0, 1:].sum()], [cm[1:, 0].sum(), cm[1:, 1:].sum()]])
        out = {"raw_agreement": float(np.trace(cm) / cm.sum()) if cm.sum() else float("nan"),
               "kappa_binary": kappa_cm(binary), "kappa_3class": kappa_cm(cm),
               "kappa_insertion": kappa_cm(gm),
               "raw_agreement_insertion": float(np.trace(gm) / gm.sum()) if gm.sum() else float(
                   "nan")}  # fmt: skip
        for k, c in ((1, "substitution"), (2, "deletion")):
            rest = np.delete(np.delete(cm, k, 0), k, 1).sum()
            o = np.array([[rest, np.delete(cm[:, k], k).sum()],
                          [np.delete(cm[k], k).sum(), cm[k, k]]])  # fmt: skip
            out[f"kappa_{c}"] = kappa_cm(o)
        return out

    result: dict = {
        "n_files": len(pairs_by_file),
        "n_speakers": len(set(speakers)),
        "n_phones_paired_certain": int(P.sum()),
        "n_gaps_certain": int(G.sum()),
        "unpaired_canonical_phones": unpaired,
        "skipped": skipped,
        "label_issues": issues,
        "confusion_3class": {"rows_annotator1": CLASSES, "matrix": P.sum(0).astype(int).tolist()},
        "confusion_insertion": G.sum(0).astype(int).tolist(),
        "substitution_same_phone": float(np.mean([s for _, s in sub_same])) if sub_same else None,
    }
    if not units:
        result["metrics"] = {}
        return result
    for mode, clusters, how in (("speaker", speakers, "cluster"),
                                ("word", speakers, "stratified")):  # fmt: skip
        wts = tm.bootstrap_weights(clusters, n_boot, 20261215, how)
        draws = [stats(wt) for wt in wts]
        result.setdefault("metrics", {})
        for key in draws[0]:
            vals = np.array([d[key] for d in draws])
            cell = result["metrics"].setdefault(key, {"point": float(vals[0])})
            cell[f"ci95_{mode}"] = tm.summarise_draws(vals)["ci95"]
    return result


def iaa_markdown(r: dict) -> str:
    lines = [f"Files {r['n_files']}, speakers {r['n_speakers']}, certain paired phones "
             f"{r['n_phones_paired_certain']}, certain gaps {r['n_gaps_certain']}, unpaired "
             f"canonical phones {r['unpaired_canonical_phones']}, skipped {r['skipped']}.", "",
             "| Statistic | Point | 95% CI (speakers) | 95% CI (words in speaker) |",
             "|---|---|---|---|"]  # fmt: skip
    for k, c in r.get("metrics", {}).items():
        lines.append(f"| {k} | {c['point']:.3f} | " + " | ".join(
            "[{:.3f}; {:.3f}]".format(*c[f"ci95_{m}"]) for m in ("speaker", "word")) + " |")
    m = r["confusion_3class"]["matrix"]
    lines += ["", "Confusion (rows annotator 1, columns annotator 2):", "",
              "| | C | S | D |", "|---|---|---|---|"]  # fmt: skip
    lines += [f"| {c} | " + " | ".join(str(v) for v in row) + " |"
              for c, row in zip(CLASSES, m, strict=True)]  # fmt: skip
    g = r["confusion_insertion"]
    lines += ["", f"Insertion gaps (rows annotator 1: none / inserted): {g}",
              f"Same realised phone on shared substitutions: {r['substitution_same_phone']}"]
    if r["label_issues"]:
        lines += ["", f"Label issues ({len(r['label_issues'])}), first 20:"]
        lines += [f"- {x}" for x in r["label_issues"][:20]]
    return "\n".join(lines) + "\n"


def run_iaa(package: Path, out: Path, n_boot: int) -> dict:
    first, second = package / "annotated_first", package / "annotated_second"
    names = sorted(p.stem for p in second.glob("*.TextGrid"))
    if not names:
        raise SystemExit(f"no TextGrid in {second}: the second annotation is not there yet")
    missing = [n for n in names if not (first / f"{n}.TextGrid").is_file()]
    if missing:
        raise SystemExit(f"annotator-1 files missing: {missing}")
    pairs = {n: (read_annotation(first / f"{n}.TextGrid"),
                 read_annotation(second / f"{n}.TextGrid")) for n in names}  # fmt: skip
    r = iaa(pairs, n_boot)
    out.mkdir(parents=True, exist_ok=True)
    tr.dump(out / "iaa.json", r)
    (out / "iaa.md").write_text(iaa_markdown(r), encoding="utf-8")
    tr.write_csv(out / "iaa_confusion.csv", [
        {"annotator1": c, **{f"annotator2_{d}": v for d, v in zip(CLASSES, row, strict=True)}}
        for c, row in zip(CLASSES, r["confusion_3class"]["matrix"], strict=True)])  # fmt: skip
    return r


def run_system(out: Path, selection: Path, systems: list[str], n_boot: int) -> dict:
    fmt = {it["speaker_code"]: it["format"].lower()
           for it in json.loads(selection.read_text(encoding="utf-8"))["items"]}  # fmt: skip

    def speaker(s: str) -> str:
        m = SAMPLE.match(s)
        return m.group(1) if m else s.split("_")[0]

    def task(s: str) -> str:
        m = SAMPLE.match(s)
        return m.group(2) if m else "unknown"

    groups = {"task": task, "format": lambda s: fmt.get(speaker(s), "unknown")}
    results = {}
    for spec in systems:
        name, folder = spec.split("=", 1)
        results[name] = tr.evaluate_folder(Path(folder), speaker, groups, n_boot)
    tr.dump(out / "system.json", results)
    (out / "system.md").write_text(tr.markdown(results), encoding="utf-8")
    return results


# ---- synthetic smoke test ---------------------------------------------------------------------


def synthetic_package(root: Path, seed: int = 7) -> dict:
    """Two annotators on 4 speakers x 2 tasks, with known disagreements; returns expected counts."""
    from textgrid_to_archives import _textgrid

    rng = np.random.default_rng(seed)
    phones = sorted(PHONES)
    for sub in ("annotated_first", "annotated_second"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    expect = {"agree": 0, "total": 0}
    for spk in range(1, 5):
        for task in ("W1-T1", "W1-T3"):
            canon = [phones[k] for k in rng.integers(0, len(phones), 40)]
            labs = [canon[:] for _ in range(2)]
            for k, c in enumerate(canon):
                kind = rng.choice(["c", "s", "d"], p=[0.7, 0.2, 0.1])
                alt = phones[(phones.index(c) + 1) % len(phones)]
                lab = c if kind == "c" else f"{c},{alt},s" if kind == "s" else f"{c},sil,d"
                labs[0][k] = lab
                labs[1][k] = lab if rng.random() < 0.85 else c
                expect["total"] += 1
                expect["agree"] += labs[0][k] == labs[1][k] or (
                    lab == c and labs[1][k] == c)  # fmt: skip
            for a, lab in enumerate(labs):
                ivs, t = [], 0.0
                words = []
                for k, x in enumerate(lab):
                    ivs.append((round(t, 2), round(t + 0.1, 2), x))
                    if k % 4 == 0:
                        words.append((round(t, 2), round(t + 0.4, 2), f"w{k}"))
                    t += 0.1
                    if a == 0 and k == 10:
                        ivs.append((round(t, 2), round(t + 0.05, 2), "sil,AH,a"))
                        t += 0.05
                    elif a == 1 and k == 10:
                        ivs.append((round(t, 2), round(t + 0.05, 2), ""))
                        t += 0.05
                tg = _textgrid([("words", words), ("phones", ivs)], round(t, 2))
                sub = "annotated_first" if a == 0 else "annotated_second"
                (root / sub / f"P1S{spk:02d}_{task}.TextGrid").write_text(tg, encoding="utf-8")
    return expect


def smoke(out: Path) -> None:
    pkg = out / "synthetic_package"
    expect = synthetic_package(pkg)
    r = run_iaa(pkg, out / "iaa", 200)
    raw = r["metrics"]["raw_agreement"]["point"]
    assert abs(raw - expect["agree"] / expect["total"]) < 1e-9, (raw, expect)
    assert r["confusion_insertion"][1][0] == 8, r["confusion_insertion"]  # 8 one-sided insertions
    # A synthetic rescore folder for the system path.
    rows, per = [], []
    rng = np.random.default_rng(3)
    for spk in range(1, 5):
        for task in ("W1-T1", "W1-T3"):
            sid = f"P1S{spk:02d}_{task}_001"
            per.append({"speaker_id": f"P1S{spk:02d}", "seed": 42, "sample_id": sid,
                        "S": 3, "D": 1, "I": 1, "N": 40})  # fmt: skip
            for k in range(40):
                lab = "correct" if rng.random() < 0.75 else "substitution"
                m = rng.normal(1.0 if lab == "correct" else -0.5, 1.0)
                dec = "uncertain" if abs(m) < 0.2 else "correct" if m > 0 else "substitution"
                for op in ("OP1", "OP2"):
                    rows.append({"speaker_id": f"P1S{spk:02d}", "seed": 42, "op": op,
                                 "sample_id": sid, "phone_index": k, "label": lab,
                                 "log_margin": m, "decision": dec,
                                 "p_error": 1 / (1 + np.exp(3 * m))})  # fmt: skip
    folder = out / "synthetic_rescore"
    tr.write_csv(folder / "phones.csv", rows)
    tr.write_csv(folder / "per_counts.csv", per)
    sel = out / "selection.json"
    sel.write_text(json.dumps({"items": [{"speaker_code": f"P1S{s:02d}",
                                          "format": "m4a" if s == 1 else "webm"}
                                         for s in range(1, 5)]}), encoding="utf-8")  # fmt: skip
    res = run_system(out / "system", sel, [f"synthetic={folder}"], 200)
    per_pt = res["synthetic"]["all"]["OP1"]["per"]["point"]
    assert abs(per_pt - 12.5) < 1e-9, per_pt
    assert {"task=W1-T1", "task=W1-T3", "format=m4a", "format=webm"} <= set(res["synthetic"])
    print("synthetic smoke test passed:", json.dumps(
        {k: round(v["point"], 4) for k, v in r["metrics"].items()}))  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synthetic-smoke-test", type=Path, metavar="OUT_DIR")
    p.add_argument("--n-boot", type=int, default=1000)
    sub = p.add_subparsers(dest="cmd")
    a = sub.add_parser("iaa")
    a.add_argument("package", type=Path)
    a.add_argument("out", type=Path)
    s = sub.add_parser("system")
    s.add_argument("out", type=Path)
    s.add_argument("--selection", type=Path, required=True)
    s.add_argument("--system", action="append", required=True, metavar="NAME=RESCORE_DIR")
    args = p.parse_args()
    if args.synthetic_smoke_test:
        smoke(args.synthetic_smoke_test)
    elif args.cmd == "iaa":
        print(iaa_markdown(run_iaa(args.package, args.out, args.n_boot)))
    elif args.cmd == "system":
        run_system(args.out, args.selection, args.system, args.n_boot)
        print((args.out / "system.md").read_text(encoding="utf-8"))
    else:
        p.error("choose iaa, system or --synthetic-smoke-test")


if __name__ == "__main__":
    main()

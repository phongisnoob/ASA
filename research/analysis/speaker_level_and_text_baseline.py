"""Exploratory re-analysis of the HANU full fine-tuning scores on the PUBLIC labelled sets.

1. Speaker-level ROC-AUC differences between configurations (t interval, exact sign-flip test).
2. A text-only table (no audio): error rate of the canonical phone in its left/right phone context.

Reads the raw export of the Colab run (phones.csv, utterances.csv, scores.parquet; private, not in
Git). HANU rows are dropped on load. The labelled sets were inspected before this script existed, so
nothing here is confirmatory.

    python research/analysis/speaker_level_and_text_baseline.py RAW_DIR OUT_JSON
"""

from __future__ import annotations

import csv
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

SETS = ("eval_600", "gmu", "l2arctic_6spk", "epadb_test")
CONFIGS, SEEDS = "ABCDL", (42, 52, 62)


def auc(wrong: np.ndarray, risk: np.ndarray) -> float:
    n = int(wrong.sum())
    ranks = stats.rankdata(risk)[wrong].sum()
    return float((ranks - n * (n + 1) / 2) / (n * (len(wrong) - n)))


def same_phone_auc(wrong: np.ndarray, risk: np.ndarray, phone: np.ndarray) -> float:
    """AUC over pairs that share the canonical phone, so knowing the phone is worth 0.5."""
    total = pairs = 0.0
    for p in np.unique(phone):
        m = phone == p
        n = int(wrong[m].sum()) * int((~wrong[m]).sum())
        if n:
            total, pairs = total + auc(wrong[m], risk[m]) * n, pairs + n
    return total / pairs


def sign_flip(d: np.ndarray) -> float:
    signs = np.array(list(itertools.product((1, -1), repeat=len(d))))
    return float((abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def load(raw: Path) -> dict[str, dict]:
    """Per set: wrong, phone, triphone context, speaker and logits (higher = more likely wrong)."""
    import pyarrow.compute as pa
    import pyarrow.parquet as pq

    with open(raw / "utterances.csv", encoding="utf-8", newline="") as f:
        utt = {r["sample_id"]: r for r in csv.DictReader(f) if r["set"] in SETS}
    phones = defaultdict(list)
    with open(raw / "phones.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["sample_id"] in utt:
                phones[r["sample_id"]].append((int(r["phone_index"]), r["phone"], r["label"]))
    out: dict[str, dict] = {}
    for name in SETS:
        key: dict[tuple[str, int], int] = {}
        rows: list[tuple[bool, str, str, str]] = []
        for sid, ps in phones.items():
            if utt[sid]["set"] != name:
                continue
            ps.sort()
            text = ["#", *(p for _, p, _ in ps), "#"]
            for i, (index, p, label) in enumerate(ps):
                if label:  # masked phones carry no label
                    key[sid, index] = len(rows)
                    tri = f"{text[i]}-{p}-{text[i + 2]}"
                    rows.append((label != "correct", p, tri, utt[sid]["speaker_id"]))
        cols = [np.array(c) for c in zip(*rows, strict=True)]
        out[name] = dict(zip(("wrong", "phone", "tri", "speaker"), cols, strict=True), key=key)
        out[name]["risk"] = {(c, s): np.full(len(rows), np.nan) for c in CONFIGS for s in SEEDS}
    table = pq.read_table(raw / "scores.parquet")
    for name in SETS:
        d = out[name]
        t = table.filter(pa.equal(table["set"], name))
        fields = ("config", "seed", "sample_id", "phone_index", "logit")
        for c, s, sid, i, z in zip(*(t[k].to_pylist() for k in fields), strict=True):
            at = d["key"].get((sid, i))
            if at is not None:
                d["risk"][c, s][at] = z
        assert all(np.isfinite(v).all() for v in d["risk"].values()), name
    return out


def rates(keys: np.ndarray, back: np.ndarray, seen: np.ndarray, wrong: np.ndarray) -> np.ndarray:
    """Error rate of each key in the fitting data, shrunk to `back` with weight 2."""
    n, e = Counter(seen.tolist()), Counter(seen[wrong].tolist())
    return np.array([(e[k] + 2 * b) / (n[k] + 2) for k, b in zip(keys.tolist(), back, strict=True)])


def text_table(fit: dict, at: dict) -> dict[str, np.ndarray]:
    prior = np.full(len(at["phone"]), fit["wrong"].mean())
    phone = rates(at["phone"], prior, fit["phone"], fit["wrong"])
    return {"phone": phone, "triphone": rates(at["tri"], phone, fit["tri"], fit["wrong"])}


def take(d: dict, m: np.ndarray) -> dict:
    return {k: d[k][m] for k in ("wrong", "phone", "tri", "speaker")}


def main(raw: Path, out: Path) -> None:
    data = load(raw)
    result: dict = {"status": "exploratory; labelled sets were inspected before", "sets": {}}
    for name, d in data.items():
        who = [d["speaker"] == s for s in np.unique(d["speaker"])]
        by = {c: np.array([[auc(d["wrong"][m], d["risk"][c, s][m]) for m in who] for s in SEEDS])
              for c in CONFIGS}  # fmt: skip
        entry: dict = {"speakers": len(who), "phones": len(d["wrong"]),
                       "errors": int(d["wrong"].sum()), "smallest_two_sided_p": 2 / 2 ** len(who),
                       "pooled_auc": {c: float(np.mean([auc(d["wrong"], d["risk"][c, s])
                                                        for s in SEEDS])) for c in CONFIGS},
                       "contrasts": {}}  # fmt: skip
        for other in "ABDL":
            x = (by["C"] - by[other]).mean(0)
            half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            entry["contrasts"][f"C-{other}"] = {
                "speaker_mean": x.mean(), "t95": [x.mean() - half, x.mean() + half],
                "speakers_positive": int((x > 0).sum()), "sign_flip_p": sign_flip(x)}  # fmt: skip
        result["sets"][name] = entry

    e, g = data["eval_600"], data["gmu"]
    loso = {k: np.empty(len(e["wrong"])) for k in ("phone", "triphone")}
    for s in np.unique(e["speaker"]):
        m = e["speaker"] == s
        for k, v in text_table(take(e, ~m), take(e, m)).items():
            loso[k][m] = v
    result["text_only"] = {}
    for name, d, table, note in (
        ("eval_600", e, loso, "table from the 3 other speakers, who read the same sentences"),
        ("gmu", g, text_table(e, g), "table from eval_600: other speakers and other text"),
    ):
        risks = {k: [v] for k, v in table.items()}
        risks |= {c: [d["risk"][c, s] for s in SEEDS] for c in CONFIGS}
        who = [d["speaker"] == s for s in np.unique(d["speaker"])]
        result["text_only"][name] = {"note": note, "systems": {
            k: {"auc": np.mean([auc(d["wrong"][m], r[m]) for r in rs for m in who]),
                "same_phone_auc": np.mean([same_phone_auc(d["wrong"][m], r[m], d["phone"][m])
                                           for r in rs for m in who])}
            for k, rs in risks.items()}}  # fmt: skip
    text = json.dumps(result, indent=1, default=lambda v: round(float(v), 5))
    out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

"""Checks added after the results were known, following the independent review. Descriptive only.

python -m scripts.xai_v2.phase2_exploratory --data-root D:/Project/ASA-platform
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.xai_v2 import phase1_stats as st
from scripts.xai_v2 import phase2_bands as pb
from scripts.xai_v2 import phase2_entrance as en
from scripts.xai_v2.phase0_baseline import write_json
from scripts.xai_v2.phase2_judges import JUDGES, NAMES, SAYS, SETS
from scripts.xai_v2.phase2_tokens import GROUPS, group, pairs, read


def share_a_symbol(p: str, q: str) -> bool:
    """The two phones are partly the same symbol to a judge, so it cannot tell them apart fully."""

    def symbols(x: str) -> set[str]:
        return {s for says in SAYS[x] if says in NAMES for s in SETS[says].split()}

    return bool(symbols(p) & symbols(q))


def judges(root: Path) -> dict:
    items = [(n, x) for n, x in enumerate(pairs(read(root)))]
    total = len(items)
    items = [(n, x) for n, x in items if not share_a_symbol(x[1], x[2])]
    rows = np.array([n for n, _ in items])
    p, q = (np.array([x[k] for _, x in items]) for k in (1, 2))
    said = np.array([x[0].said for _, x in items])
    speakers = np.array([f"{x[0].corpus}/{x[0].speaker}" for _, x in items])
    fold, groups = en.folds_of(speakers), np.array([group(x) for x in p])
    out: dict = {"share_of_tokens_kept": len(items) / total}
    for name in JUDGES:
        scores, hit = en.load(name, total)[rows], np.zeros(len(rows), bool)
        for f in range(en.FOLDS):
            fit = fold != f
            rule = en.Rule(scores[fit], p[fit], q[fit], said[fit])
            for i in np.flatnonzero(~fit):
                hit[i] = rule.says(scores[i], p[i], q[i]) == said[i]
        out[name] = {g: en.with_interval(hit[r], (said == q)[r], speakers[r])
                     for g in GROUPS for r in [groups == g]}  # fmt: skip
    return out


def correct_against_correct(root: Path) -> dict:
    """Can a judge tell correctly said p from correctly said q? These are the phones that a splice
    would use. Thresholds come from other speakers; a pair counts by its number of errors."""
    items = pairs(read(root))
    p, q, said, corpus, speaker = (np.array(v) for v in zip(
        *((a, b, t.said, t.corpus, f"{t.corpus}/{t.speaker}") for t, a, b in items),
        strict=True))  # fmt: skip
    ok, fold = said == p, en.folds_of(speaker)
    names, who = np.unique(speaker, return_inverse=True)
    errors = Counter(zip(corpus[~ok], p[~ok], q[~ok], strict=True))
    boot = np.random.default_rng(en.SEED).multinomial(
        len(names), np.full(len(names), 1 / len(names)), en.BOOTSTRAP)  # fmt: skip
    weights = np.vstack([np.ones(len(names)), boot])  # first row: the sample itself
    out: dict = {}
    for name in JUDGES:
        scores, parts = en.load(name, len(items)), {}
        for (c, a, b), n_errors in errors.items():
            sides = [np.flatnonzero(ok & (corpus == c) & (p == x)) for x in (b, a)]
            if min(map(len, sides)) < 20:
                continue
            llr = [en.llr_of(scores[r], [b] * len(r), [a] * len(r)) for r in sides]
            hits = [np.zeros(len(r), bool) for r in sides]
            for f in range(en.FOLDS):
                out_of = [fold[r] == f for r in sides]
                cut = en.best_threshold(*(v[~o] for v, o in zip(llr, out_of, strict=True)))
                hits[0][out_of[0]] = llr[0][out_of[0]] > cut
                hits[1][out_of[1]] = llr[1][out_of[1]] <= cut
            shares = []
            for h, r in zip(hits, sides, strict=True):
                n = np.bincount(who[r], minlength=len(names))
                good = np.bincount(who[r], h, minlength=len(names))
                shares.append(weights @ good / np.maximum(weights @ n, 1))
            parts[c, a, b] = n_errors, (shares[0] + shares[1]) / 2
        out[name] = {}
        for g in GROUPS:
            mine = [v for k, v in parts.items() if group(k[1]) == g]
            every = sum(n for k, n in errors.items() if group(k[1]) == g)
            total = sum(n for n, _ in mine)
            curve = np.sum([n * v for n, v in mine], axis=0) / total
            out[name][g] = {"pairs": len(mine), "share_of_errors_covered": total / every,
                            "balanced_accuracy": float(curve[0]),
                            "ci95": [float(x) for x in np.quantile(curve[1:], (0.025, 0.975))],
                            "worst_pair": float(min(v[0] for _, v in mine))}  # fmt: skip
    return out


def difference(rows: list[dict], kind: str) -> dict:
    def of(prefix: str) -> dict:
        return st.summary(pb.by_utterance(rows, lambda r: pb.p3(r, kind, prefix)))

    return {"P3": of(""), "whole_regions": of("whole_")}


def bands() -> dict:
    lines = (pb.WORK / "bands.jsonl").read_text(encoding="utf-8").splitlines()
    out: dict = {}
    for c in pb.CORPORA:
        rows = [r for r in map(json.loads, lines) if r["corpus"] == c]
        rest, other = ([r for r in rows if (r["group"] == "other") == k] for k in (False, True))
        ratio = "energy_of_control_over_characteristic"
        out[c] = {
            "other_group": {
                "control_bands": dict(Counter(str(r["info"]["control_bands"]) for r in other)),
                "median_control_over_characteristic_energy":
                    float(np.median([r["info"][ratio] for r in other])),
                "phones": dict(Counter(r["phone"] for r in other)),
            },
            "close_energies_by_group": dict(Counter(r["group"] for r in rows if pb.is_close(r))),
            "without_the_other_group": {},
            "control_bands_of_vowels": dict(Counter(
                str(r["info"]["control_bands"]) for r in rows if r["group"] == "vowel")),
            "phones_with_a_stronger_control": sum(r["info"][ratio] > 1 for r in rows),
            "control_stronger": {k: difference([r for r in rows if r["info"][ratio] > 1], k)
                                 for k in pb.KINDS},
            "close_energies": {k: difference([r for r in rows if pb.is_close(r)], k)
                               for k in pb.KINDS},
        }  # fmt: skip
        for kind in pb.KINDS:
            out[c]["without_the_other_group"][kind] = difference(rest, kind)
    return out


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--data-root", type=Path, required=True)
    root = a.parse_args().data_root
    out = {"judges_on_correct_against_correct": correct_against_correct(root),
           "judges_without_pairs_that_share_a_symbol": judges(root),
           "bands": bands()}  # fmt: skip
    write_json(pb.RESULTS / "exploratory.json", out)


if __name__ == "__main__":
    main()

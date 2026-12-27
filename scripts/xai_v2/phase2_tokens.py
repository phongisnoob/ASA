"""Phones with a human label of what was really said, from speakers outside the test partitions."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from scripts.xai_v2.phase2_judges import PHONES

SEED = 20261227
MIN_SECONDS = 0.04
VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
FRICATIVES, STOPS = frozenset("S Z SH ZH F V TH DH".split()), frozenset("P B T D K G".split())
GROUPS = ("vowel", "fricative", "stop", "other")


def group(p: str) -> str:
    sets = ((VOWELS, "vowel"), (FRICATIVES, "fricative"), (STOPS, "stop"))
    return next((name for s, name in sets if p in s), "other")


@dataclass(frozen=True)
class Token:
    corpus: str
    speaker: str
    sid: str
    start: float
    end: float
    target: str  # the phone that should be said
    said: str  # the phone that the annotators heard
    said_all: tuple[str, ...]  # what they heard in the whole utterance
    at: int  # position of this phone in said_all
    wav: Path


def read(root: Path, test: bool = False) -> list[Token]:
    """Every correct or substituted phone of EpaDB dev and train and of the 20 other L2-ARCTIC
    voices; with `test`, of the test partitions of the two detectors instead. Times come from the
    M2 alignment of the canonical phones, labels from people."""
    from scripts.xai import run_xai_demo  # noqa: F401  puts the project modules on the path

    import run_m4_benchmarks as bench  # isort: skip
    from asa_m4.adapters.m2_adapter import load_m2  # isort: skip

    csv.field_size_limit(10**8)
    where = {("epadb", "m4_calibration_dev"): root / ".tmp/multidataset/m2/json_merged",
             ("epadb", "m3_stage1_train"): root / ".tmp/multidataset/m2/json_merged",
             ("l2arctic", "m3_stage1_train"): root / ".tmp/external_l2arctic/m2_alignment/json",
             }  # fmt: skip
    if test:
        where = {("epadb", "test_epadb"): root / ".tmp/multidataset/m2/json_merged",
                 ("l2arctic", "vn_loso"): root / ".tmp/v3/vn600/m2_json600"}  # fmt: skip
    out = []
    manifest = root / "data/manifests/multi_dataset/unified_manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            folder = where.get((r["dataset"], r["split_role"]))
            if folder is None or r["actual_phones_verified"] != "true":
                continue
            path = folder / f"{r['utterance_id']}.json"
            if not path.is_file():
                continue
            m2 = load_m2(path)
            times = {iv.phone_index: (iv.start_time, iv.end_time) for iv in m2.phone_intervals}
            heard = json.loads(r["actual_phones"])
            ops = bench.align_sequences(bench.targets_of(m2), bench.decoded_of(heard),
                                        bench.SEQ_CFG)  # fmt: skip
            wav = Path(r["audio_path"].replace("\\", "/"))
            keep = [i for i, p in enumerate(heard) if p in PHONES]
            for op in ops:
                if op.op not in ("match", "substitution"):
                    continue
                a, b = times[op.target.phone_index]
                i = op.decoded.seq_index
                if None in (a, b) or b - a < MIN_SECONDS or i not in keep:
                    continue
                if op.target.phone not in PHONES:
                    continue
                out.append(Token(r["dataset"], r["speaker_id"], r["utterance_id"], a, b,
                                 op.target.phone, heard[i], tuple(heard[k] for k in keep),
                                 keep.index(i), wav))  # fmt: skip
    return out


def pairs(tokens: list[Token]) -> list[tuple[Token, str, str]]:
    """(token, p, q): all substitutions p -> q and as many correct p, drawn with a fixed seed."""
    wrong, right = defaultdict(list), defaultdict(list)
    for t in tokens:
        if t.said == t.target:
            right[t.corpus, t.target].append(t)
        else:
            wrong[t.corpus, t.target, t.said].append(t)
    out = []
    for c, p in sorted(right):
        pool = right[c, p]
        random.Random(f"{SEED}/{c}/{p}").shuffle(pool)
        used = 0
        for q in sorted(q for c2, p2, q in wrong if (c2, p2) == (c, p)):
            w = wrong[c, p, q]
            r = pool[used : used + len(w)]  # a correct phone serves one pair only
            used += len(r)
            out += [(t, p, q) for t in (*w, *r)]
    return out


def usual_errors(tokens: list[Token]) -> dict[str, dict[str, str]]:
    """{corpus: {p: the phone most often said instead of p}}"""
    counts: dict = defaultdict(Counter)
    for t in tokens:
        if t.said != t.target:
            counts[t.corpus, t.target][t.said] += 1
    out: dict = defaultdict(dict)
    for (c, p), n in counts.items():
        out[c][p] = min(n, key=lambda q: (-n[q], q))
    return dict(out)

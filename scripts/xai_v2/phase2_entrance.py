"""Do the judges agree with the human labels on natural speech? Plan: sections 4 and 8.

python -m scripts.xai_v2.phase2_entrance score    --data-root D:/Project/ASA-platform --judge NAME
python -m scripts.xai_v2.phase2_entrance evaluate --data-root D:/Project/ASA-platform
python -m scripts.xai_v2.phase2_entrance diagnose --data-root D:/Project/ASA-platform
"""

from __future__ import annotations

import argparse
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.xai_v2.phase0_baseline import OUT, REPO, write_json
from scripts.xai_v2.phase2_judges import JUDGES, PHONES, best_threshold, sequence_scores
from scripts.xai_v2.phase2_tokens import GROUPS, SEED, group, pairs, read

WORK, RESULTS = REPO / ".tmp/xai_v2/phase2", OUT / "phase_2"
MIN_PAIR, FOLDS, BOOTSTRAP = 10, 5, 1000
GOP_QUANTILE = 0.05
PASS_LOW, PASS_SPEAKER = 0.75, 0.70  # conventions of the plan
MIN_SPEAKER_TOKENS = 10  # of either answer: fewer give no balanced accuracy of a speaker


def score(root: Path, name: str, shard: int, shards: int, device: str) -> None:
    """[n tokens, 39] log-likelihoods for the tokens of every shards-th utterance."""
    import torch

    from scripts.xai.adapters import load_raw_wave

    torch.set_num_threads(2)
    items = pairs(read(root))
    by_utt = defaultdict(list)
    for n, (t, _, _) in enumerate(items):
        by_utt[t.sid].append(n)
    judge = JUDGES[name](REPO / ".tmp/xai_v2/judges", device)
    ids, rows = [], []
    for k, sid in enumerate(sorted(by_utt)[shard::shards]):
        emission = judge(load_raw_wave(items[by_utt[sid][0]][0].wav))
        for n in by_utt[sid]:
            t = items[n][0]
            ids.append(n)
            rows.append(sequence_scores(emission, list(t.said_all), t.at))
        if k % 100 == 0:
            print(name, shard, k, "of", len(by_utt) // shards, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(WORK / f"natural_{name}_{shard}of{shards}.npz", ids=ids, scores=np.array(rows))


def load(name: str, n: int) -> np.ndarray:
    out = np.full((n, len(PHONES)), np.nan)
    for p in WORK.glob(f"natural_{name}_*of*.npz"):
        with np.load(p) as z:
            if np.isfinite(out[z["ids"]]).any():
                raise SystemExit(f"{name}: two files hold the same tokens; remove the old one")
            out[z["ids"]] = z["scores"]
    if not np.isfinite(out).all():
        raise SystemExit(f"{name}: finish the score step first")
    return out


class Rule:
    """Thresholds of one judge, from the tokens given: see section 8 of the plan."""

    def __init__(self, scores: np.ndarray, p: np.ndarray, q: np.ndarray, said: np.ndarray):
        self.llr: dict = {}
        llr = llr_of(scores, q, p)
        groups = np.array([group(x) for x in p])
        for key, rows in (
            *((g, groups == g) for g in GROUPS),
            *(((a, b), (p == a) & (q == b)) for a, b in sorted(set(zip(p, q, strict=True)))),
        ):
            hi, lo = llr[rows & (said == q)], llr[rows & (said == p)]
            if min(len(hi), len(lo)) >= (MIN_PAIR if isinstance(key, tuple) else 1):
                self.llr[key] = best_threshold(hi, lo)
        ok = said == p
        gop = gop_of(scores, p)
        self.gop = {g: float(np.quantile(gop[ok & (groups == g)], GOP_QUANTILE)) for g in GROUPS}

    def threshold(self, p: str, q: str) -> float:
        """For LLR(q, p). A pair seen only the other way round uses minus that threshold."""
        if (p, q) in self.llr:
            return self.llr[p, q]
        return -self.llr[q, p] if (q, p) in self.llr else self.llr[group(p)]

    def says(self, scores: np.ndarray, p: str, q: str) -> str:
        """The phone of {p, q} that the judge hears."""
        return q if llr_of(scores[None], [q], [p])[0] > self.threshold(p, q) else p

    def accepts(self, scores: np.ndarray, wanted: str, other: str) -> bool:
        """`wanted` rather than `other`, and as good a `wanted` as natural ones."""
        good = gop_of(scores[None], [wanted])[0] >= self.gop[group(wanted)]
        return bool(good) and self.says(scores, other, wanted) == wanted


def column(scores: np.ndarray, phones) -> np.ndarray:
    return scores[np.arange(len(scores)), [PHONES.index(x) for x in phones]]


def llr_of(scores: np.ndarray, a, b) -> np.ndarray:
    return column(scores, a) - column(scores, b)


def gop_of(scores: np.ndarray, p) -> np.ndarray:
    return column(scores, p) - scores.max(1)


def balanced(hit: np.ndarray, is_error: np.ndarray) -> float:
    if is_error.all() or not is_error.any():
        return float("nan")
    return float((hit[is_error].mean() + hit[~is_error].mean()) / 2)


def with_interval(hit, is_error, speakers) -> dict:
    """Balanced accuracy, bootstrap over speakers, and the accuracy of every speaker."""
    names = np.unique(speakers)
    rows = [np.flatnonzero(speakers == s) for s in names]
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(BOOTSTRAP):
        r = np.concatenate([rows[i] for i in rng.integers(len(names), size=len(names))])
        draws.append(balanced(hit[r], is_error[r]))
    per = [balanced(hit[r], is_error[r]) for r in rows
           if min(is_error[r].sum(), (~is_error[r]).sum()) >= MIN_SPEAKER_TOKENS]  # fmt: skip
    return {"n_correct": int((~is_error).sum()), "n_error": int(is_error.sum()),
            "n_speakers": len(names), "balanced_accuracy": balanced(hit, is_error),
            "ci95": [float(v) for v in np.nanquantile(draws, (0.025, 0.975))],
            "hears_the_correct_phone": float(hit[~is_error].mean()),
            "hears_the_error": float(hit[is_error].mean()),
            "speakers_counted": len(per),
            "median_speaker": float(np.median(per)) if per else None,
            "worst_speaker": float(min(per)) if per else None}  # fmt: skip


def folds_of(speakers: np.ndarray) -> np.ndarray:
    names = np.unique(speakers)
    fold = dict(zip(np.random.default_rng(SEED).permutation(names),
                    itertools.cycle(range(FOLDS)), strict=False))  # fmt: skip
    return np.array([fold[s] for s in speakers])


def evaluate(root: Path) -> None:
    items = pairs(read(root))
    p, q = (np.array([x[k] for x in items]) for k in (1, 2))
    said = np.array([t.said for t, _, _ in items])
    corpus = np.array([t.corpus for t, _, _ in items])
    speakers = np.array([f"{t.corpus}/{t.speaker}" for t, _, _ in items])
    groups, error, fold = np.array([group(x) for x in p]), said == q, folds_of(speakers)
    out: dict = {"pass_if": {"ci95_low": PASS_LOW, "median_speaker": PASS_SPEAKER}, "judges": {}}
    hits = {}
    for name in JUDGES:
        scores, hit = load(name, len(items)), np.zeros(len(items), bool)
        for f in range(FOLDS):
            fit = fold != f
            rule = Rule(scores[fit], p[fit], q[fit], said[fit])
            for i in np.flatnonzero(~fit):
                hit[i] = rule.says(scores[i], p[i], q[i]) == said[i]
        hits[name] = hit
    hits["both"] = hits["wav2vec2"] & hits["allosaurus"]
    for name, hit in hits.items():
        out["judges"][name] = {}
        for c in ("all", "epadb", "l2arctic"):
            for g in ("all", *GROUPS):
                r = ((corpus == c) | (c == "all")) & ((groups == g) | (g == "all"))
                one = with_interval(hit[r], error[r], speakers[r])
                middle = one["median_speaker"] or 0.0
                one["passes"] = bool(one["ci95"][0] >= PASS_LOW and middle >= PASS_SPEAKER)
                out["judges"][name][f"{c}/{g}"] = one
    write_json(RESULTS / "judges_natural.json", out)
    for name, r in out["judges"].items():
        for k, v in r.items():
            print(f"{name:10} {k:20} {v['balanced_accuracy']:.3f} [{v['ci95'][0]:.3f}; "
                  f"{v['ci95'][1]:.3f}] correct {v['hears_the_correct_phone']:.2f} error "
                  f"{v['hears_the_error']:.2f} median speaker {v['median_speaker']} "
                  f"{'PASS' if v['passes'] else '-'}")  # fmt: skip


def diagnose(root: Path) -> None:
    """Is a low agreement a fault of the code? The heard phone against a random phone of another
    group must be easy, and the label should be near the top of the 39."""
    items = pairs(read(root))
    said = np.array([t.said for t, _, _ in items])
    ok = said == np.array([p for _, p, _ in items])
    of = np.array([group(x) for x in PHONES])
    rng, out = np.random.default_rng(0), {}
    far = np.array([rng.choice(np.flatnonzero(of != group(x))) for x in said])
    for name in JUDGES:
        s = load(name, len(items))
        own = column(s, said)
        rank, easy = (s > own[:, None]).sum(1), own > s[np.arange(len(s)), far]
        found = {
            "beats_random_phone_of_another_group": easy,
            "label_is_best_of_39": rank == 0,
            "label_in_top_3": rank < 3,
        }
        out[name] = {
            k: {"correct": float(v[ok].mean()), "error": float(v[~ok].mean())}
            for k, v in found.items()
        }
    write_json(RESULTS / "judges_diagnosis.json", out)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=("score", "evaluate", "diagnose"))
    a.add_argument("--data-root", type=Path, required=True)
    a.add_argument("--judge", choices=tuple(JUDGES))
    a.add_argument("--shard", type=int, default=0)
    a.add_argument("--shards", type=int, default=1)
    a.add_argument("--device", default="cpu")
    o = a.parse_args()
    if o.step == "score":
        score(o.data_root, o.judge, o.shard, o.shards, o.device)
    elif o.step == "evaluate":
        evaluate(o.data_root)
    else:
        diagnose(o.data_root)


if __name__ == "__main__":
    main()

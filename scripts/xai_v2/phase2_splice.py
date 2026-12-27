"""P1: does the error score rise when a correct phone p is replaced by another phone q, more than
when it is replaced by another p? Plan: phase_2_plan.md, section 11: a second gate, set AFTER the
first one failed. "Accepted" means accepted by software, not judged natural by people.

Steps, each with --data-root D:/Project/ASA-platform:
  plan --which controls | test      choose phones and donors
  hear --which ... --judge NAME [--shard K --shards N]
  gate                              conditions (a) to (d), speakers outside the test partitions
  lock                              which test edits are accepted; before any detector score
  score                             both detectors
  aggregate
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

from scripts.xai_v2 import phase1_stats as st
from scripts.xai_v2 import phase2_audio as au
from scripts.xai_v2.phase0_baseline import REPO, sha256, write_json
from scripts.xai_v2.phase2_entrance import (
    FOLDS,
    GOP_QUANTILE,
    PASS_LOW,
    RESULTS,
    WORK,
    balanced,
    folds_of,
    gop_of,
    llr_of,
    load,
    with_interval,
)
from scripts.xai_v2.phase2_judges import JUDGES, best_threshold, sequence_scores
from scripts.xai_v2.phase2_tokens import GROUPS, SEED, VOWELS, Token, group, pairs, read

CORPORA = ("epadb", "l2arctic")
KINDS = ("directmd", "linear_l18")
MIN_ERRORS, MIN_CORRECT = 10, 20  # for a pair (p, q)
PER_CORPUS_AND_GROUP, PER_SPEAKER, DONORS = 50, 10, 3
MIN_OWN, RANGE = 8, (0.05, 0.95)  # phones of the speaker needed for a range of that speaker
PASS_BAD, PASS_SELF, MIN_UTTERANCES = 0.90, 0.80, 3
FAR = {"vowel": "S", "fricative": "AA", "stop": "IY", "other": "S"}  # a phone of another group


@lru_cache(maxsize=64)
def wave(path: Path) -> np.ndarray:
    from scripts.xai.adapters import load_raw_wave

    return load_raw_wave(path)


def cut(t: Token) -> np.ndarray:
    w = wave(t.wav)
    a, b = au.samples(t.start, t.end, len(w))
    return w[a:b]


# ---- thresholds of the judges --------------------------------------------------------------------


class Rule:
    """One judge, one corpus. Thresholds from phones that people labelled correct."""

    def __init__(self, scores: np.ndarray, phone: np.ndarray, chosen: list[tuple[str, str]]):
        self.llr = {}
        for p, q in chosen:
            of_q, of_p = (scores[phone == x] for x in (q, p))
            self.llr[p, q] = best_threshold(
                llr_of(of_q, [q] * len(of_q), [p] * len(of_q)),
                llr_of(of_p, [q] * len(of_p), [p] * len(of_p)),
            )
        gop, groups = gop_of(scores, phone), np.array([group(x) for x in phone])
        self.gop = {g: float(np.quantile(gop[groups == g], GOP_QUANTILE)) for g in set(groups)}

    def hears(self, scores: np.ndarray, p: str, q: str) -> str:
        return q if llr_of(scores[None], [q], [p])[0] > self.llr[p, q] else p

    def accepts(self, scores: np.ndarray, wanted: str, p: str, q: str) -> bool:
        good = gop_of(scores[None], [wanted])[0] >= self.gop[group(wanted)]
        return bool(good) and self.hears(scores, p, q) == wanted


class Natural:
    """Scores of the correct phones of the first entrance test."""

    def __init__(self, tokens: list[Token]):
        items = pairs(tokens)
        ok = np.array([t.said == t.target for t, _, _ in items])
        kept = [t for (t, _, _), k in zip(items, ok, strict=True) if k]
        self.phone, self.corpus = (np.array(v) for v in zip(
            *((t.target, t.corpus) for t in kept), strict=True))  # fmt: skip
        self.speaker = np.array([f"{t.corpus}/{t.speaker}" for t in kept])
        self.scores = {n: load(n, len(items))[ok] for n in JUDGES}
        self.fold = folds_of(self.speaker)
        self.fold_of = dict(zip(self.speaker, self.fold, strict=True))

    def rule(self, judge: str, corpus: str, chosen, without_fold: int | None = None) -> Rule:
        r = (self.corpus == corpus) & (self.fold != without_fold)
        return Rule(self.scores[judge][r], self.phone[r], chosen)

    def accuracy(self, judge: str, corpus: str, p: str, q: str) -> tuple[np.ndarray, ...]:
        """(hit, is q, speaker) over correct p and correct q, thresholds from other speakers."""
        rows = np.flatnonzero((self.corpus == corpus) & np.isin(self.phone, (p, q)))
        is_q, hit = self.phone[rows] == q, np.zeros(len(rows), bool)
        llr = llr_of(self.scores[judge][rows], [q] * len(rows), [p] * len(rows))
        for f in range(FOLDS):
            here = self.fold[rows] == f
            cut_ = best_threshold(llr[~here & is_q], llr[~here & ~is_q])
            hit[here] = (llr[here] > cut_) == is_q[here]
        return hit, is_q, self.speaker[rows]


def comparable(p: str, q: str) -> bool:
    """Two vowels, two consonants, or ER and R. Anything else is an alignment slip, not an error."""
    return (p in VOWELS) == (q in VOWELS) or {p, q} == {"ER", "R"}


def choose_pairs(tokens: list[Token], natural: Natural) -> dict[str, dict[str, str]]:
    """{corpus: {p: q}}: the most frequent error that both judges can tell from p."""
    out: dict = {c: {} for c in CORPORA}
    errors = Counter((t.corpus, t.target, t.said) for t in tokens if t.said != t.target)
    for (c, p, q), n in sorted(errors.items(), key=lambda x: (-x[1], x[0])):
        have = [int(((natural.corpus == c) & (natural.phone == x)).sum()) for x in (p, q)]
        if n < MIN_ERRORS or min(have) < MIN_CORRECT or p in out[c] or not comparable(p, q):
            continue
        if all(balanced(*natural.accuracy(j, c, p, q)[:2]) >= PASS_LOW for j in JUDGES):
            out[c][p] = q
    return out


# ---- choice of phones and donors -----------------------------------------------------------------


class Pool:
    """Phones that people labelled correct, by speaker, with their level."""

    def __init__(self, tokens: list[Token]):
        self.of = defaultdict(list)
        self.level = {}
        for t in sorted(tokens, key=lambda t: (t.sid, t.start)):  # one utterance after the other
            if t.said == t.target:
                self.of[t.corpus, t.speaker, t.target].append(t)
                self.level[t] = au.rms(cut(t)) + 1e-6

    def donors(self, t: Token, phone: str, n: int) -> list[Token]:
        """Same speaker, other utterance, allowed stretch; nearest in log duration and level."""

        def distance(d: Token) -> tuple[float, float]:
            return (abs(np.log((d.end - d.start) / (t.end - t.start))),
                    abs(np.log(self.level[d] / self.level[t])))  # fmt: skip

        near = [(sum(distance(d)), d.sid, d.start, d)
                for d in self.of.get((t.corpus, t.speaker, phone), ())
                if d.sid != t.sid and distance(d)[0] <= np.log(au.MAX_STRETCH)]  # fmt: skip
        return [x[-1] for x in sorted(near, key=lambda x: x[:3])[:n]]


def spec(t: Token, q: str, donors: dict[str, Token]) -> dict:
    return {"token": t, "p": t.target, "q": q, "donors": donors}


def plan_controls(pool: Pool, chosen: dict) -> list[dict]:
    rng, out = np.random.default_rng([SEED, 11]), []
    right = [t for v in pool.of.values() for t in v if t.target in chosen[t.corpus]]
    for c, g in itertools.product(CORPORA, GROUPS):
        mine, taken = [t for t in right if t.corpus == c and group(t.target) == g], 0
        for i in rng.permutation(len(mine)):
            t, q = mine[i], chosen[c][mine[i].target]
            found = {"same_phone": pool.donors(t, t.target, 1), "changed": pool.donors(t, q, 1),
                     "wrong_phone": pool.donors(t, FAR[g], 1)}  # fmt: skip
            if all(found.values()):
                out.append(spec(t, q, {k: v[0] for k, v in found.items()}))
                taken += 1
            if taken == PER_CORPUS_AND_GROUP:
                break
    return out


def plan_test(pool: Pool, chosen: dict, seen: dict[str, set[str]]) -> list[dict]:
    """At most PER_SPEAKER utterances of a speaker, one correct phone each."""
    fits: dict = defaultdict(lambda: defaultdict(list))
    for v in pool.of.values():
        for t in v:
            if t.sid in seen[t.corpus] or t.target not in chosen[t.corpus]:
                continue
            q = chosen[t.corpus][t.target]
            same, other = pool.donors(t, t.target, DONORS), pool.donors(t, q, DONORS)
            if min(len(same), len(other)) == DONORS:
                donors = {f"{k}{i}": d for k, ds in (("same", same), ("changed", other))
                          for i, d in enumerate(ds)}  # fmt: skip
                fits[t.corpus, t.speaker][t.sid].append(spec(t, q, donors))
    out = []
    for k, who in enumerate(sorted(fits)):
        rng, sids = np.random.default_rng([SEED, 12, k]), sorted(fits[who])
        for j in rng.choice(len(sids), min(PER_SPEAKER, len(sids)), replace=False):
            some = sorted(fits[who][sids[j]], key=lambda s: s["token"].start)
            out.append(some[int(rng.integers(len(some)))])
    return out


def as_json(specs: list[dict]) -> list[dict]:
    def plain(t: Token) -> dict:
        return asdict(t) | {"wav": t.wav.as_posix()}

    def all_plain(donors: dict[str, Token]) -> dict:
        return {k: plain(d) for k, d in donors.items()}

    return [s | {"token": plain(s["token"]), "donors": all_plain(s["donors"])} for s in specs]


def read_plan(which: str) -> list[dict]:
    path = WORK / f"splice_{which}.json"
    locked = json.loads((RESULTS / f"splice_{which}_plan.json").read_text(encoding="utf-8"))
    if sha256(path) != locked["sha256"]:
        raise SystemExit(f"{path} is not the planned sample")

    def token(d: dict) -> Token:
        return Token(**(d | {"wav": Path(d["wav"]), "said_all": tuple(d["said_all"])}))

    return [s | {"token": token(s["token"]), "donors": {k: token(d) for k, d in
                                                        s["donors"].items()}}
            for s in json.loads(path.read_text(encoding="utf-8"))]  # fmt: skip


def plan(root: Path, which: str) -> None:
    tokens = read(root)
    chosen = choose_pairs(tokens, Natural(tokens))
    if which == "controls":
        specs = plan_controls(Pool(tokens), chosen)
    else:
        from scripts.xai_v2 import phase1_run as run
        from scripts.xai_v2 import phase1_sample as ps

        s = run.Session(root, "cuda")
        seen = {c: ps.seen_utterances(s.ctx, c, ps.reference_rows()) for c in CORPORA}
        published = {(u.sid, round(u.segments[i].t_start, 4)) for c in CORPORA
                     for u in s.ctx["utts"][c] for i, x in u.phones.items()
                     if x["label"] == "correct"}  # fmt: skip
        mine = [t for t in read(root, test=True) if t.said != t.target
                or (t.sid, round(t.start, 4)) in published]  # fmt: skip
        specs = plan_test(Pool(mine), chosen, seen)
        donor_table(specs)
    path = WORK / f"splice_{which}.json"
    path.write_text(json.dumps(as_json(specs), ensure_ascii=False), encoding="utf-8")
    speakers = Counter(f"{s['token'].corpus}/{s['token'].speaker}" for s in specs)
    write_json(RESULTS / f"splice_{which}_plan.json", {
        "pairs": chosen, "phones": len(specs), "sha256": sha256(path),
        "by_group": dict(Counter(f"{s['token'].corpus}/{group(s['p'])}" for s in specs)),
        "speakers": dict(speakers) if which == "test" else len(speakers),
    })  # fmt: skip
    print(json.dumps(json.loads((RESULTS / f"splice_{which}_plan.json").read_text())))


def donor_table(specs: list[dict]) -> None:
    licence = {"epadb": "research use; see plan section 2", "l2arctic": "CC BY-NC 4.0"}
    with (RESULTS / "splice_donors.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["target_utterance", "target_start", "role", "donor_id", "corpus", "phone",
                    "start", "end", "stretch", "rms", "sample_rate", "label_source",
                    "time_source", "licence"])  # fmt: skip
        for s in specs:
            t = s["token"]
            for role, d in s["donors"].items():
                name = hashlib.sha256(f"{d.sid}/{d.start}".encode()).hexdigest()[:12]
                w.writerow([t.sid, f"{t.start:.4f}", role, name, d.corpus, d.said,
                            f"{d.start:.4f}", f"{d.end:.4f}",
                            f"{(t.end - t.start) / (d.end - d.start):.3f}",
                            f"{au.rms(cut(d)):.5f}", au.SR, "corpus annotators",
                            "M2 forced alignment", licence[d.corpus]])  # fmt: skip


# ---- audio and judges ----------------------------------------------------------------------------


def waves_of(s: dict, which: str, n: int) -> dict[str, np.ndarray]:
    t = s["token"]
    wav, span = wave(t.wav), (t.start, t.end)
    out = {"original": wav, "self": au.replace_phone(wav, span, cut(t))}
    out |= {k: au.replace_phone(wav, span, cut(d)) for k, d in s["donors"].items()}
    if which == "controls":
        noise = np.random.default_rng([SEED, 13, n]).normal(0, 1, len(cut(t)))
        out["noise"] = au.replace_phone(wav, span, noise)
        out["hard_cut"] = au.replace_phone(wav, span, cut(s["donors"]["same_phone"]), 0)
    return out


def hear(which: str, name: str, shard: int, shards: int, device: str) -> None:
    import torch

    torch.set_num_threads(2)
    judge, specs = JUDGES[name](REPO / ".tmp/xai_v2/judges", device), read_plan(which)
    keys, rows = [], []
    for n in range(shard, len(specs), shards):
        t = specs[n]["token"]
        for kind, w in waves_of(specs[n], which, n).items():
            keys.append(f"{n}/{kind}")
            rows.append(sequence_scores(judge(w), list(t.said_all), t.at))
        if n % 50 == shard:
            print(which, name, n, "of", len(specs), flush=True)
    plan_id = sha256(WORK / f"splice_{which}.json")
    np.savez(WORK / f"heard_{which}_{name}_{shard}of{shards}.npz", keys=keys, plan=plan_id,
             scores=np.array(rows))  # fmt: skip


def heard(which: str, name: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    plan_id = sha256(WORK / f"splice_{which}.json")
    for path in sorted(WORK.glob(f"heard_{which}_{name}_*of*.npz")):
        with np.load(path) as z:
            if str(z["plan"]) != plan_id or set(map(str, z["keys"])) & set(out):
                raise SystemExit(f"{path.name} belongs to another plan or repeats another file")
            out |= dict(zip(map(str, z["keys"]), z["scores"], strict=True))
    return out


# ---- acceptance ----------------------------------------------------------------------------------


def measures(wav: np.ndarray, t: Token, phone: str) -> tuple | None:
    """F1 and F2 of a vowel, the spectral centre of any other phone."""
    a = max(0.0, t.start - 0.1)
    part = wav[round(a * au.SR) : round((t.end + 0.1) * au.SR)]
    span = (t.start - a, t.end - a)
    return au.formants(part, span) if phone in VOWELS else (au.centroid(part, span),)


class Acoustics:
    def __init__(self, pool: Pool, natural: list[Token]):
        self.pool, self.ranges = pool, {}  # type: ignore[var-annotated]
        rng = np.random.default_rng([SEED, 14])
        some = [natural[i] for i in rng.choice(len(natural), 1000, replace=False)]
        jumps = [au.join_jump(wave(t.wav), (t.start, t.end))
                 for t in sorted(some, key=lambda t: t.sid)]  # fmt: skip
        self.max_jump = float(np.quantile(jumps, 0.95))

    def range_of(self, t: Token, phone: str) -> np.ndarray | None:
        key = (t.corpus, t.speaker, phone)
        if key not in self.ranges:
            own = self.pool.of.get(key, [])
            if len(own) < MIN_OWN:
                own = [x for k, v in sorted(self.pool.of.items())
                       if (k[0], k[2]) == (t.corpus, phone) for x in v]  # fmt: skip
            own = own[:: max(1, len(own) // 60)]
            found = [m for x in own if (m := measures(wave(x.wav), x, phone)) is not None]
            self.ranges[key] = np.quantile(found, RANGE, axis=0) if len(found) >= MIN_OWN else None
        return self.ranges[key]

    def __call__(self, wav: np.ndarray, t: Token, wanted: str) -> dict[str, bool]:
        limits, found = self.range_of(t, wanted), measures(wav, t, wanted)
        inside = False
        if limits is not None and found is not None:
            inside = bool(np.all((limits[0] <= found) & (found <= limits[1])))
        jump = au.join_jump(wav, (t.start, t.end))
        return {"acoustic": inside, "join": jump <= self.max_jump,
                "level": bool(np.abs(wav).max() <= 1)}  # fmt: skip


def verdicts(which: str, specs: list[dict], rules, acoustics: Acoustics) -> list[dict]:
    """One row per edited wave. `rules(judge, token)` gives the thresholds to use."""
    scores, out = {j: heard(which, j) for j in JUDGES}, []
    for n, s in enumerate(specs):
        t = s["token"]
        for kind, w in waves_of(s, which, n).items():
            wanted = s["q"] if kind.startswith("changed") else s["p"]
            row = {"n": n, "kind": kind, "corpus": t.corpus, "speaker": f"{t.corpus}/{t.speaker}",
                   "group": group(s["p"])}  # fmt: skip
            for j in JUDGES:
                rule, x = rules(j, t), scores[j][f"{n}/{kind}"]
                row[j] = rule.accepts(x, wanted, s["p"], s["q"])
                row[f"{j}_right"] = rule.hears(x, s["p"], s["q"]) == wanted
            row |= acoustics(w, t, wanted)
            if kind == "original":
                row["join"] = True  # nothing was joined
            row["accepted"] = all(row[k] for k in (*JUDGES, "acoustic", "join", "level"))
            out.append(row)
    return out


def gate(root: Path) -> None:
    tokens = read(root)
    natural, pool, specs = Natural(tokens), Pool(tokens), read_plan("controls")
    chosen = {c: list(q.items()) for c, q in choose_pairs(tokens, natural).items()}

    @cache
    def rule(judge: str, corpus: str, fold: int) -> Rule:
        return natural.rule(judge, corpus, chosen[corpus], fold)

    def of(judge: str, t: Token) -> Rule:
        return rule(judge, t.corpus, natural.fold_of[f"{t.corpus}/{t.speaker}"])

    acoustics = Acoustics(pool, [t for v in pool.of.values() for t in v])
    rows = verdicts("controls", specs, of, acoustics)
    out: dict = {"set_after_the_first_gate_failed": True, "max_jump_db": acoustics.max_jump,
                 "natural": {}, "spliced": {}, "share_passing": {}}  # fmt: skip
    for j in JUDGES:
        out["natural"][j], out["spliced"][j] = {}, {}
        for g in GROUPS:
            parts = [natural.accuracy(j, c, p, q) for c in CORPORA for p, q in chosen[c]
                     if group(p) == g]  # fmt: skip
            out["natural"][j][g] = with_interval(*(np.concatenate(x) for x in
                                                   zip(*parts, strict=True)))  # fmt: skip
            mine = [r for r in rows if r["group"] == g and r["kind"] in ("same_phone", "changed")]
            out["spliced"][j][g] = with_interval(
                np.array([r[f"{j}_right"] for r in mine]),
                np.array([r["kind"] == "changed" for r in mine]),
                np.array([r["speaker"] for r in mine]))  # fmt: skip
    checks = (*JUDGES, "acoustic", "join", "level", "accepted")
    for g in ("all", *GROUPS):
        mine = [r for r in rows if g in ("all", r["group"])]
        out["share_passing"][g] = {
            k: {c: float(np.mean([r[c] for r in mine if r["kind"] == k])) for c in checks}
            for k in dict.fromkeys(r["kind"] for r in mine)}  # fmt: skip
    fine = {r["n"] for r in rows if r["kind"] == "original" and r["accepted"]}
    kept = [r["accepted"] for r in rows if r["kind"] == "self" and r["n"] in fine]
    bad = {k: 1 - out["share_passing"]["all"][k]["accepted"] for k in ("noise", "wrong_phone")}
    low = {g: min(out[w][j][g]["ci95"][0] for w in ("natural", "spliced") for j in JUDGES)
           for g in GROUPS}  # fmt: skip
    groups = [g for g in GROUPS if low[g] >= PASS_LOW]
    out["result"] = {
        "a_b_groups_that_pass": groups,
        "c_rejected": bad,
        "d_self_kept": float(np.mean(kept)), "d_natural_accepted": len(fine),
        "passes": bool(groups) and min(bad.values()) >= PASS_BAD and np.mean(kept) >= PASS_SELF,
    }  # fmt: skip
    out["result"]["passes"] = bool(out["result"]["passes"])
    write_json(RESULTS / "splice_gate.json", out)
    for w in ("natural", "spliced"):
        for j in JUDGES:
            print(w, j, {g: (round(v["balanced_accuracy"], 3), [round(x, 3) for x in v["ci95"]])
                         for g, v in out[w][j].items()})  # fmt: skip
    for k, v in out["share_passing"]["all"].items():
        print(f"{k:12}", {c: round(x, 2) for c, x in v.items()})
    print(out["result"])


def lock(root: Path) -> None:
    result = json.loads((RESULTS / "splice_gate.json").read_text(encoding="utf-8"))["result"]
    if not result["passes"]:
        raise SystemExit("The gate is not passed")
    tokens, specs = read(root), read_plan("test")
    natural = Natural(tokens)
    chosen = {c: list(q.items()) for c, q in choose_pairs(tokens, natural).items()}
    rules = {(j, c): natural.rule(j, c, chosen[c]) for j in JUDGES for c in CORPORA}
    acoustics = Acoustics(Pool(read(root, test=True)), [t for t in tokens if t.said == t.target])
    rows = verdicts("test", specs, lambda j, t: rules[j, t.corpus], acoustics)
    for r in rows:
        r["group_passes"] = r["group"] in result["a_b_groups_that_pass"]
    write_json(RESULTS / "splice_accepted.json", rows)
    for c in CORPORA:
        who = {r["n"]: r["speaker"] for r in rows if r["corpus"] == c}
        usable = Counter(who[n] for n in usable_phones(rows) if n in who)
        share = {k: round(float(np.mean([r["accepted"] for r in rows if r["corpus"] == c
                                         and r["kind"].startswith(k)])), 2)
                 for k in ("original", "self", "same", "changed")}  # fmt: skip
        print(c, "usable utterances", dict(sorted(usable.items())), "accepted", share)


def usable_phones(rows: list[dict], check: str = "accepted") -> set[int]:
    """Phones with at least one accepted edit of either kind."""
    by = {k: {r["n"] for r in rows if r["kind"].startswith(k) and r[check] and r["group_passes"]}
          for k in ("same", "changed")}  # fmt: skip
    return by["same"] & by["changed"]


# ---- detectors -----------------------------------------------------------------------------------


def score(root: Path) -> None:
    from scripts.xai_v2 import phase1_run as run

    if not (RESULTS / "splice_accepted.json").is_file():
        raise SystemExit("Lock the accepted edits first")
    s, specs, out = run.Session(root, "cuda"), read_plan("test"), []
    models = s.rd.load_models(list(CORPORA), list(KINDS), "cuda")
    utts = {(c, u.sid): u for c in CORPORA for u in s.ctx["utts"][c]}
    for n, x in enumerate(specs):
        t = x["token"]
        u = utts[t.corpus, t.sid]
        idx = next(i for i, g in enumerate(u.segments) if abs(g.t_start - t.start) < 1e-6)
        assert u.segments[idx].phone == x["p"] and u.phones[idx]["label"] == "correct"
        waves = waves_of(x, "test", n)
        wav = waves["original"]
        assert np.array_equal(wav, u.wave())
        stats = (float(wav.mean()), float(wav.std()))
        row: dict = {"n": n, "logit": {}, "decision": {}}
        for kind in KINDS:
            m = models[s.rd.fold_of(t.corpus, t.speaker), kind]
            got = m.predict_batch(np.stack(list(waves.values())), u.segments, idx, stats)
            row["logit"][kind] = dict(zip(waves, map(float, got["logit"]), strict=True))
            row["decision"][kind] = dict(zip(waves, map(bool, got["decision_op1"]), strict=True))
        out.append(row)
        if n % 20 == 0:
            print(n, "of", len(specs), flush=True)
    write_json(RESULTS / "splice_scores.json", out)


def values(rows: list[dict], scores: list[dict], kind: str, check: str) -> list[dict]:
    """One entry per usable phone: P1 and the descriptive differences."""
    logit, out = {x["n"]: x["logit"][kind] for x in scores}, []
    good = defaultdict(lambda: defaultdict(list))  # type: ignore[var-annotated]
    for r in rows:
        if r[check]:
            good[r["n"]][r["kind"].rstrip("0123456789")].append(r["kind"])
    about = {r["n"]: r for r in rows}
    for n in sorted(usable_phones(rows, check)):
        f = logit[n]
        same, changed = ([f[k] for k in good[n][w]] for w in ("same", "changed"))
        out.append({"n": n, "speaker": about[n]["speaker"], "corpus": about[n]["corpus"],
                    "group": about[n]["group"], "P1": float(np.mean(changed) - np.mean(same)),
                    "same_minus_original": float(np.mean(same) - f["original"]),
                    "abs_same_minus_original":
                        float(np.mean([abs(x - f["original"]) for x in same])),
                    "changed_minus_original": float(np.mean(changed) - f["original"]),
                    "self_minus_original": f["self"] - f["original"]})  # fmt: skip
    per = Counter(v["speaker"] for v in out)
    return [v for v in out if per[v["speaker"]] >= MIN_UTTERANCES]


def flips(rows: list[dict], scores: list[dict], kind: str, corpus: str) -> dict:
    decision = {x["n"]: x["decision"][kind] for x in scores}
    out = {}
    for w in ("original", "self", "same", "changed"):
        d = [decision[r["n"]][r["kind"]] for r in rows if r["corpus"] == corpus
             and r["accepted"] and r["group_passes"] and r["kind"].startswith(w)]  # fmt: skip
        out[w] = {"n_edits": len(d), "share_flagged": float(np.mean(d)) if d else None}
    return out


def aggregate() -> None:
    rows, scores, bands = (json.loads((RESULTS / f"{f}.json").read_text(encoding="utf-8"))
                           for f in ("splice_accepted", "splice_scores", "bands"))  # fmt: skip
    for r in rows:
        r["any"] = True
    out: dict = {"set_after_the_first_gate_failed": True, "corpora": {}}
    p = {f"P2_{k}": st.NAN for k in KINDS} | {
        f"P3_{k}": bands["corpora"]["epadb"]["models"][k]["P3"]["p"] for k in KINDS
    }
    names = ("P1", "same_minus_original", "abs_same_minus_original", "changed_minus_original",
             "self_minus_original")  # fmt: skip
    for c in CORPORA:
        out["corpora"][c] = {}
        for kind in KINDS:
            mine = [v for v in values(rows, scores, kind, "accepted") if v["corpus"] == c]
            m: dict = {}
            for name in names:
                m[name] = st.summary([(v["speaker"], v[name]) for v in mine],
                                     c == "epadb" and name == "P1")  # fmt: skip
            m["P1_by_group"] = {g: st.summary([(v["speaker"], v["P1"]) for v in mine
                                               if v["group"] == g]) for g in GROUPS}  # fmt: skip
            for check, title in (("any", "P1_without_any_check"), ("allosaurus", "P1_allosaurus")):
                some = [v for v in values(rows, scores, kind, check) if v["corpus"] == c]
                m[title] = st.summary([(v["speaker"], v["P1"]) for v in some])
            m["share_of_utterances_above_0"] = float(np.mean([v["P1"] > 0 for v in mine]))
            m["flagged"] = flips(rows, scores, kind, c)
            out["corpora"][c][kind] = m
            if c == "epadb":
                p[f"P1_{kind}"] = m["P1"].get("p", st.NAN)
    assert len(p) == 6
    out["holm"] = {k: None if np.isnan(v) else v for k, v in st.holm(p).items()}
    write_json(RESULTS / "splice.json", out)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=("plan", "hear", "gate", "lock", "score", "aggregate"))
    a.add_argument("--data-root", type=Path, required=True)
    a.add_argument("--which", choices=("controls", "test"))
    a.add_argument("--judge", choices=tuple(JUDGES))
    a.add_argument("--shard", type=int, default=0)
    a.add_argument("--shards", type=int, default=1)
    a.add_argument("--device", default="cpu")
    o = a.parse_args()
    if o.step == "plan":
        plan(o.data_root, o.which)
    elif o.step == "hear":
        hear(o.which, o.judge, o.shard, o.shards, o.device)
    elif o.step == "aggregate":
        aggregate()
    else:
        {"gate": gate, "lock": lock, "score": score}[o.step](o.data_root)


if __name__ == "__main__":
    main()

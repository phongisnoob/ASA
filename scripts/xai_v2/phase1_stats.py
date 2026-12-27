"""Phase 1 statistics on stored maps. Plan: phase_1_plan.md, sections 5 to 8. Runs no model.

Direction: every similarity is higher = more alike. A map enters only if its status is `ok`; low
|f(x) - f(x')| and unconverged maps stay in, and are left out once as a sensitivity analysis.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from scipy.stats import t as student

from scripts.xai import metrics as mt
from scripts.xai.adapters import SR, frame_centers, frames_of_interval
from scripts.xai.perturbations import subtract_intervals
from scripts.xai_v2 import phase1_heads as ph
from scripts.xai_v2.phase0_baseline import write_json

NAN = float("nan")
EDITS = ("noise_30db", "silence_swap", "shift_100ms")
FRACTION = 0.10
MIN_UTTERANCES = 5
ALPHA = 0.05
STABLE_RHO = 0.7
BOOTSTRAP, SEED = 1000, 42
VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())

SIMILARITIES = ("spearman_abs", "spearman_signed", "cosine", "top10_jaccard", "top10_same_sign")
STRATA = ("correct", "error", "substitution", "deletion", "vowel", "consonant")

# ---- comparing two maps --------------------------------------------------------------------------


def spearman(a, b) -> float:
    a, b = rankdata(a), rankdata(b)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return NAN  # ranks of a constant map are not defined
    return float(np.corrcoef(a, b)[0, 1])


def top_frames(a: np.ndarray) -> set[int]:
    n = math.ceil(FRACTION * len(a) - 1e-9)
    return set(np.argsort(-np.abs(a), kind="stable")[:n].tolist())


def similarity(a, b) -> dict[str, float]:
    """a is the reference map; both must be on the same frames."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError(f"Maps on different time lines: {a.shape} and {b.shape}")
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    top, other = top_frames(a), top_frames(b)
    k = sorted(top)
    return {
        "spearman_abs": spearman(np.abs(a), np.abs(b)), "spearman_signed": spearman(a, b),
        "cosine": float(a @ b) / norm if norm else NAN,
        "top10_jaccard": len(top & other) / len(top | other),
        "top10_same_sign": float(np.mean(np.sign(a[k]) == np.sign(b[k]))),
    }  # fmt: skip


def region_frames(segments, idx: int, silences, T: int) -> dict[str, np.ndarray]:
    """Frames by the region their centre lies in. Near speech starts within 100 ms of the target,
    the split of the reference branch; the four regions are disjoint and cover the utterance."""
    s, end = segments[idx], T * 320 / SR + 1
    target = [(s.t_start, s.t_end)]
    silence = subtract_intervals(silences, target)
    speech = subtract_intervals(subtract_intervals([(0.0, end)], target), silence)
    far = subtract_intervals(speech, [(s.t_start - 0.1, s.t_end + 0.1)])
    spans = {"target": target, "near_speech": subtract_intervals(speech, far),
             "far_speech": far, "silence": silence}  # fmt: skip
    c = frame_centers(T)
    return {k: np.flatnonzero(np.any([(c >= a) & (c < b) for a, b in v], 0)) if v
            else np.zeros(0, int) for k, v in spans.items()}  # fmt: skip


def mass40(attr, segments, idx: int) -> float:
    """Share of |attr| within 40 ms of the target phone; NaN if the phone has no frame or the map
    puts nothing there, because its logarithm is used."""
    s, a = segments[idx], np.asarray(attr, float)
    frames = frames_of_interval(len(a), s.t_start, s.t_end)
    if not len(frames):
        return NAN
    m = mt.in_span_mass(a, mt.expand_frames(frames, len(a), 40))
    return m if m > 0 else NAN


# ---- inference -----------------------------------------------------------------------------------


def sign_flip_p(x: Sequence[float] | np.ndarray) -> float:
    """Exact two-sided sign-flip test of mean = 0 over all 2^n sign patterns."""
    v = np.asarray(x, float)
    signs = np.array(list(itertools.product((1, -1), repeat=len(v))))
    means = np.abs(signs @ v) / len(v)
    return float(np.mean(means >= abs(v.mean()) - 1e-12))


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values. A missing (NaN) test counts in the family and is never rejected."""
    order = sorted(p, key=lambda k: (math.isnan(p[k]), p[k]))
    out, worst = {}, 0.0
    for i, k in enumerate(order):
        if math.isnan(p[k]):
            out[k] = NAN
            continue
        worst = max(worst, min(1.0, (len(p) - i) * p[k]))
        out[k] = worst
    return out


def summary(rows: Iterable[tuple[str, float]], test: bool = False) -> dict:
    """rows: (speaker, value of one utterance). Point = mean of the speaker means. `t_ci95` speaks
    about new speakers, `utterance_ci95` only about these ones."""
    by: dict[str, list[float]] = defaultdict(list)
    n_undefined = 0
    for speaker, v in rows:
        if math.isfinite(v):
            by[speaker].append(v)
        else:
            n_undefined += 1
    names = sorted(by)
    means = np.array([np.mean(by[s]) for s in names])
    n = sum(map(len, by.values()))
    out: dict = {"n_utterances": n, "n_speakers": len(names), "n_undefined": n_undefined}
    if n < MIN_UTTERANCES or len(names) < 2:
        return out  # counts only
    half = student.ppf(0.975, len(means) - 1) * means.std(ddof=1) / math.sqrt(len(means))
    rng = np.random.default_rng(SEED)
    draws = np.mean([rng.choice(by[s], (BOOTSTRAP, len(by[s]))).mean(1) for s in names], 0)
    out |= {"mean": float(means.mean()), "sd_between_speakers": float(means.std(ddof=1)),
            "t_ci95": [float(means.mean() - half), float(means.mean() + half)],
            "utterance_ci95": [float(q) for q in np.quantile(draws, (0.025, 0.975))],
            "speaker_means": means.tolist()}  # fmt: skip
    if test:
        out["p"] = sign_flip_p(means)
    return out


# ---- stored maps ---------------------------------------------------------------------------------


class Maps:
    """Read access to the records of the `maps` step."""

    def __init__(self, data: dict[str, dict], drop_flagged: bool = False):
        self.data, self.drop = data, drop_flagged

    def attr(self, target: str, kind: str, variant: str, name: str = "zero") -> np.ndarray | None:
        key = f"{target}/{kind}/{variant}/{name}"
        if key not in self.data:
            raise SystemExit(f"Missing map {key}: finish the maps step first")
        r = self.data[key]
        if r["status"] != "ok":
            return None
        # a model without learned labels hardly reacts to its input: no fault of its map
        low = r.get("low_delta") and not variant.startswith(("random_", "perm_", "again_"))
        if self.drop and (low or r.get("not_converged")):
            return None
        return np.array(r["attr"], float)

    def rho(self, a: tuple, b: tuple) -> float:
        x, y = self.attr(*a), self.attr(*b)
        return NAN if x is None or y is None else spearman(np.abs(x), np.abs(y))


def mean(values: Iterable[float]) -> float:
    """NaN as soon as one value is undefined: a missing part never changes what is averaged."""
    return float(np.mean(list(values)))


Utterance = tuple[str, str, str]  # speaker, key of the mispronounced phone, key of the correct one


def h1(m: Maps, e: str, c: str, kind: str, model: str = "trained") -> float:
    own = mean(m.rho((t, kind, model, "zero"), (t, kind, model, "pink")) for t in (e, c))
    return own - reference(m, e, c, kind, model)


def h2(m: Maps, e: str, c: str, kind: str, model: str = "trained") -> float:
    own = mean(m.rho((t, kind, model, "zero"), (t, kind, model, x))
               for t in (e, c) for x in EDITS)  # fmt: skip
    return own - reference(m, e, c, kind, model)


def reference(m: Maps, e: str, c: str, kind: str, model: str = "trained") -> float:
    """How alike the maps of two phones of one utterance are (same baseline, other target)."""
    return m.rho((e, kind, model, "zero"), (c, kind, model, "zero"))


def h3(m: Maps, e: str, c: str, kind: str, mass: Callable[[np.ndarray, str], float]) -> float:
    def log_mass(t: str, variant: str) -> float:
        a = m.attr(t, kind, variant)
        return NAN if a is None else math.log2(mass(a, t))

    return mean(log_mass(t, "trained") - mean(log_mass(t, f"random_s{s}") for s in (1, 2, 3))
                for t in (e, c))  # fmt: skip


def h4(m: Maps, e: str, c: str, kind: str = "directmd") -> float:
    true = [h for h in ph.MAPPED_HEADS if h.startswith("true")]
    perm = [h for h in ph.MAPPED_HEADS if h.startswith("perm")]
    return mean(
        mean(m.rho((t, kind, a), (t, kind, b)) for a, b in itertools.combinations(true, 2))
        - mean(m.rho((t, kind, a), (t, kind, b)) for a in true for b in perm) for t in (e, c)
    )  # fmt: skip


WITHHELD = "withheld_label_null_failed"


def confirmatory(m: Maps, utterances: list[Utterance], mass, test: bool, h4_valid: bool) -> dict:
    """The seven tests of the plan. Holm runs over all seven, also when one is undefined. If the
    permuted-label heads do not perform at chance, H4 is not computed at all (section 7)."""
    out = {}
    for kind in ("directmd", "linear_l18"):
        for name, f in (("H1", h1), ("H2", h2)):
            out[f"{name}/{kind}"] = summary([(s, f(m, e, c, kind)) for s, e, c in utterances], test)
        out[f"H3/{kind}"] = summary([(s, h3(m, e, c, kind, mass)) for s, e, c in utterances], test)
    out["H4/directmd"] = (
        summary([(s, h4(m, e, c)) for s, e, c in utterances], test) if h4_valid else {}
    )
    if test:
        for k, p in holm({k: v.get("p", NAN) for k, v in out.items()}).items():
            r = out[k]
            r["p_holm"] = None if math.isnan(p) else p
            r["result"] = ("undefined" if math.isnan(p) else "not_detected" if p >= ALPHA
                           else "as_predicted" if r["mean"] > 0 else "opposite")  # fmt: skip
    if not h4_valid:
        out["H4/directmd"]["result"] = WITHHELD
    return out


# ---- label randomisation: performance ------------------------------------------------------------


def label_performance(heads: Path, folds: Sequence[str]) -> dict:
    """AUC on the untouched test speakers. The gate for H4 pairs tokens of the same speaker AND
    phone: the permutation keeps the error rate of both, so a head may still learn which voices err
    often, and pairs across speakers would then exceed 0.5 without any leak."""
    import torch

    out: dict = {}
    for name in ph.HEADS:
        rows = [torch.load(heads / f"{f}_{name}.pt", weights_only=True) for f in folds]
        # a fold has its own head, so pairs are only formed inside a fold
        auc = [ph.within_phone_auc(r["logits"], r["y"], r["phone"]) for r in rows]
        pairs = sum(n for _, n in auc)
        by_speaker = {}
        for r in rows:
            who = np.array(r["speaker"])
            for s in sorted(set(who)):
                k = who == s
                by_speaker[s] = ph.within_phone_auc(
                    r["logits"].numpy()[k], r["y"].numpy()[k], np.array(r["phone"])[k]
                )[0]
        cells = []
        for r in rows:
            cell = [f"{s}|{p}" for s, p in zip(r["speaker"], r["phone"], strict=True)]
            cells.append(ph.within_phone_auc(r["logits"], r["y"], cell))
        cells = [c for c in cells if c[1]]
        n_cells = sum(n for _, n in cells)
        out[name] = {"within_speaker_phone_auc": sum(a * n for a, n in cells) / n_cells,
                     "within_speaker_phone_pairs": n_cells,
                     "within_phone_auc": sum(a * n for a, n in auc) / pairs, "pairs": pairs,
                     "mean_of_speakers": float(np.nanmean(list(by_speaker.values())))}  # fmt: skip
    null = float(
        np.mean([v["within_speaker_phone_auc"] for k, v in out.items() if k.startswith("perm")])
    )
    return {"heads": out, "permuted_mean": null, "null_as_expected": abs(null - 0.5) <= 0.05}


# ---- secondary, descriptive ----------------------------------------------------------------------


def per_utterance(utterances: list[Utterance], value: Callable[[str], float]) -> dict:
    return summary([(s, mean((value(e), value(c)))) for s, e, c in utterances])


def by_utterance(rows: Iterable[tuple[str, str, float]]) -> dict:
    """rows: (speaker, target key, value). Phones of one utterance are averaged first: they are not
    independent, and the minimum of five counts utterances."""
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for speaker, key, v in rows:
        groups[speaker, key.rsplit("/", 1)[0]].append(v)
    return summary([(speaker, mean(v)) for (speaker, _), v in groups.items()])


def compare(m: Maps, utterances: list[Utterance], kind: str, a: tuple, b: tuple) -> dict:
    """All similarity metrics of map b with reference map a."""
    rows: dict[str, dict[str, float]] = {}
    for _, *targets in utterances:
        for t in targets:
            x, y = m.attr(t, kind, *a), m.attr(t, kind, *b)
            rows[t] = {} if x is None or y is None else similarity(x, y)
    return {k: per_utterance(utterances, {t: v.get(k, NAN) for t, v in rows.items()}.__getitem__)
            for k in SIMILARITIES}  # fmt: skip


def strata_of(session) -> dict[str, set[str]]:
    """target key -> labels; a target can be in several strata."""
    out = {}
    for t in session.targets:
        label, seg = t.utt.phones[t.idx]["label"], t.utt.segments[t.idx]
        out[t.key] = {label, "error" if label != "correct" else "correct",
                      "vowel" if seg.phone in VOWELS else "consonant"}  # fmt: skip
    return out


def stability(m: Maps, session, utterances: list[Utterance], kind: str) -> dict:
    """Task 2: every metric per edit, the change of mass per region, and strata."""
    targets = {t.key: t for t in session.targets}
    speaker = {t: s for s, *ts in utterances for t in ts}
    strata = strata_of(session)
    out: dict = {}
    for name in EDITS:
        z, x = ("trained", "zero"), ("trained", name)
        r: dict = {"similarity": compare(m, utterances, kind, z, x)}
        change: dict[str, dict[str, float]] = {}
        rho = {}
        for k in speaker:
            a, b = m.attr(k, kind, *z), m.attr(k, kind, *x)
            rho[k] = m.rho((k, kind, *z), (k, kind, *x))
            if a is None or b is None:
                continue
            t = targets[k]
            regions = region_frames(t.utt.segments, t.idx, t.utt.silences, len(a))
            change[k] = {q: mt.in_span_mass(b, f) - mt.in_span_mass(a, f) if len(f) else NAN
                         for q, f in regions.items()}  # fmt: skip
        r["mass_change"] = {
            q: per_utterance(
                utterances, {k: change.get(k, {}).get(q, NAN) for k in speaker}.__getitem__)
            for q in ("target", "near_speech", "far_speech", "silence")}  # fmt: skip
        op2 = {k: [m.data[f"{k}/{kind}/trained/{x}"]["op2"] for x in ("zero", name)]
               for k in speaker}  # fmt: skip
        known = [k for k in speaker if None not in op2[k]]
        groups = {g: [k for k in speaker if g in strata[k]] for g in STRATA}
        groups["decision_changed"] = [k for k in known if op2[k][0] != op2[k][1]]
        groups["decision_kept"] = [k for k in known if op2[k][0] == op2[k][1]]
        r["spearman_abs_by_stratum"] = {
            g: by_utterance([(speaker[k], k, rho[k]) for k in ks]) for g, ks in groups.items()
        }
        r["spearman_abs_per_target"] = {
            k: v if math.isfinite(v) else None for k, v in rho.items()}  # fmt: skip
        out[name] = r
    return out


def quality(data: dict[str, dict], corpus: str, kind: str) -> dict:
    """How many maps were unusable or flagged, per variant and map."""
    out: dict[str, Counter] = defaultdict(Counter)
    for key, r in data.items():
        if key.startswith("weights/"):
            continue
        c, _, _, k, variant, name = key.split("/")
        if (c, k) == (corpus, kind):
            n = out[f"{variant}/{name}"]
            n["maps"] += 1
            n[r["status"]] += 1
            n["low_delta"] += bool(r.get("low_delta"))
            n["not_converged"] += bool(r.get("not_converged"))
    return {k: dict(v) for k, v in out.items()}


def randomisation(m: Maps, utterances, subset, kind: str, mass) -> dict:
    """Task 3: each randomised model against the trained one, next to what an unrelated map with
    the same shape reaches (the trained map rolled by random offsets)."""
    from scripts.xai_v2.phase1_run import VARIANTS

    def lift_change(variant: str) -> Callable[[str], float]:
        def f(t: str) -> float:
            a, b = m.attr(t, kind, "trained"), m.attr(t, kind, variant)
            return NAN if a is None or b is None else math.log2(mass(a, t) / mass(b, t))

        return f

    out: dict = {}
    for v in (v for v in VARIANTS if v.parts):
        rows = subset if v.subset else utterances
        if rows:
            out[v.name] = {
                "parts": v.parts, "seed": v.seed,
                "similarity": compare(m, rows, kind, ("trained", "zero"), (v.name, "zero")),
                "log2_mass40_trained_over_random": per_utterance(rows, lift_change(v.name)),
            }  # fmt: skip
    # H1 and H2 on the same utterances: what a model that has learned nothing reaches
    out["h1_h2_of_a_random_model"] = {
        f"{name}/{model}": summary([(s, f(m, e, c, kind, model)) for s, e, c in subset])
        for name, f in (("H1", h1), ("H2", h2)) for model in ("trained", "random_s1")
    } if subset else {}  # fmt: skip
    out["control_shifted_map"] = per_utterance(utterances, lambda t: shifted_rho(m, t, kind))
    out["control_input_x_gradient"] = compare(
        m, utterances, kind, ("trained", "zero"), ("trained", "input_x_gradient"))  # fmt: skip
    return out


def shifted_rho(m: Maps, target: str, kind: str) -> float:
    from scripts.xai_v2.phase1_maps import shifted

    a = m.attr(target, kind, "trained")
    if a is None:
        return NAN
    return mean(spearman(np.abs(a), np.abs(b)) for b in shifted(a, target))


def faith_summary(data: dict[str, dict], utterances, kind: str) -> dict:
    """Paired on the same phones. Comprehensiveness: higher is better; sufficiency: lower."""

    def value(system: str, metric: str, scale: str) -> Callable[[str], float]:
        def f(t: str) -> float:
            r = data.get(f"{t}/{kind}")
            if r is None or r["status"] != "ok":
                return NAN
            if system == "shifted":
                return mean(x[metric][scale] for x in r["shifted"])
            return r[system][metric][scale]

        return f

    out: dict = {}
    for metric, scale in itertools.product(("comprehensiveness", "sufficiency"), ("logit", "p")):
        f = {s: value(s, metric, scale) for s in ("ig", "occlusion", "shifted")}
        out[f"{metric}_{scale}"] = {
            **{s: per_utterance(utterances, g) for s, g in f.items()},
            "ig_minus_occlusion": per_utterance(
                utterances, lambda t, f=f: f["ig"](t) - f["occlusion"](t)),  # type: ignore[misc]
            "ig_minus_shifted": per_utterance(
                utterances, lambda t, f=f: f["ig"](t) - f["shifted"](t)),  # type: ignore[misc]
        }  # fmt: skip
    return out


def baseline_rows(m: Maps, corpus: str, kind: str, utterances) -> list[dict]:
    names = ("zero", "pink", "matched", "context", "pink_free")
    rows = []
    for a, b in itertools.combinations(names, 2):
        for metric, r in compare(m, utterances, kind, ("trained", a), ("trained", b)).items():
            lo, hi = r.get("t_ci95", (None, None))
            rows.append({"corpus": corpus, "model": kind, "baseline_a": a, "baseline_b": b,
                         "metric": metric, "mean": r.get("mean"), "t_ci95_low": lo,
                         "t_ci95_high": hi, "n_utterances": r["n_utterances"],
                         "n_undefined": r["n_undefined"]})  # fmt: skip
    return rows


def label_controls(m: Maps, subset: list[Utterance]) -> dict:
    """What H4 alone cannot tell: training twice on the SAME permuted labels against twice on the
    same true labels. If both are alike, H4 only says that other labels give another map."""
    true, perm = (
        [h for h in ph.MAPPED_HEADS if h.startswith(p)] for p in ("true", "perm")
    )  # fmt: skip
    pairs = {
        "same_true_labels": list(itertools.combinations(true, 2)),
        "same_permuted_labels": [(f"perm_{h[-1]}", h) for h in ph.AGAIN_HEADS],
        "different_permuted_labels": list(itertools.combinations(perm, 2)),
    }

    def value(ps: list[tuple[str, str]]) -> Callable[[str], float]:
        return lambda t: mean(m.rho((t, "directmd", a), (t, "directmd", b)) for a, b in ps)

    out = {k: per_utterance(subset, value(ps)) for k, ps in pairs.items()}
    same, noise = value(pairs["same_true_labels"]), value(pairs["same_permuted_labels"])
    out["same_true_minus_same_permuted"] = per_utterance(subset, lambda t: same(t) - noise(t))
    return out


def check_complete(session, maps, faith, out: Path) -> None:
    from scripts.xai_v2.phase1_run import KINDS, VARIANTS, jobs, map_key

    want = [map_key(t, k, v.name, x) for v in VARIANTS for t, k, x in jobs(session.targets, v)]
    want += [f"weights/{v.name}" for v in VARIANTS if jobs(session.targets, v)]
    if missing := [k for k in want if k not in maps.data]:
        raise SystemExit(f"{len(missing)} records missing, e.g. {missing[0]}: finish the maps step")
    path = out / "recheck.json"
    check = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if check.get("maps_fingerprint") != maps.fp or check.get("n_bad") != 0:
        raise SystemExit("Run the recheck step on these maps first; it must find no bad map")
    ok = [f"{t.key}/{k}" for t in session.targets for k in KINDS
          if maps.data[map_key(t, k, "trained", "zero")]["status"] == "ok"]  # fmt: skip
    if faith.data and any(k not in faith.data for k in ok):  # none at all: the step was left out
        raise SystemExit("The faith step is not finished")


def aggregate(session, maps, faith, heads: Path, out: Path) -> None:
    from scripts.xai_v2.phase1_run import KINDS, SUBSET_UTTERANCES

    check_complete(session, maps, faith, out)
    targets = {t.key: t for t in session.targets}

    def mass(attr: np.ndarray, key: str) -> float:
        t = targets[key]
        return mass40(attr, t.utt.segments, t.idx)

    tests: dict = {"alpha": ALPHA, "correction": "Holm over 7 tests, EpaDB only", "corpora": {}}
    stable: dict = {"stable_if_t_ci_low_at_least": STABLE_RHO, "corpora": {}}
    sanity: dict = {"weights": {k: v for k, v in maps.data.items() if k.startswith("weights/")},
                    "corpora": {}}  # fmt: skip
    labels, faithful, baselines = {}, {}, []
    folds = {"epadb": ("epadb",), "l2arctic": session.rd.VN}
    for corpus, sample in session.sample.items():
        utterances = [(s, f"{corpus}/{sid}/{e}", f"{corpus}/{sid}/{c}") for s, sid, e, c in sample]
        drawn: Counter = Counter()
        subset = []
        for u in utterances:
            if corpus == "epadb" and drawn[u[0]] < SUBSET_UTTERANCES:
                subset.append(u)
            drawn[u[0]] += 1
        m, strict = Maps(maps.data), Maps(maps.data, drop_flagged=True)
        test = corpus == "epadb"
        labels[corpus] = label_performance(heads, folds[corpus])
        valid = labels[corpus]["null_as_expected"]
        tests["corpora"][corpus] = {
            "role": "confirmatory" if test else "descriptive",
            "all_maps": confirmatory(m, utterances, mass, test, valid),
            "without_flagged_maps": confirmatory(strict, utterances, mass, test, valid),
            "label_null_as_expected": valid,
            "reference_two_phones_of_one_utterance": {k: summary(
                [(s, reference(m, e, c, k)) for s, e, c in utterances]) for k in KINDS},
        }  # fmt: skip
        if test:
            a, b = (tests["corpora"][corpus][k] for k in ("all_maps", "without_flagged_maps"))
            # with few speakers left no test can be significant: show how many there were
            tests["changed_without_flagged_maps"] = {
                k: {"from": a[k]["result"], "to": b[k]["result"],
                    "speakers": [a[k]["n_speakers"], b[k]["n_speakers"]]}
                for k in a if a[k]["result"] != b[k]["result"]}  # fmt: skip
        stable["corpora"][corpus] = {k: stability(m, session, utterances, k) for k in KINDS}
        sanity["corpora"][corpus] = {k: {
            "models": randomisation(m, utterances, subset, k, mass),
            "map_quality": quality(maps.data, corpus, k)} for k in KINDS}  # fmt: skip
        if faith.data:
            faithful[corpus] = {k: faith_summary(faith.data, utterances, k) for k in KINDS}
        baselines += [r for k in KINDS for r in baseline_rows(m, corpus, k, utterances)]
        if not valid:  # look for the leak before any map of these heads is read
            continue
        labels[corpus]["head_similarity"] = {
            f"{a}~{b}": compare(m, utterances, "directmd", (a, "zero"), (b, "zero"))["spearman_abs"]
            for a, b in itertools.combinations(ph.MAPPED_HEADS, 2)}  # fmt: skip
        if subset:
            labels[corpus]["controls_on_subset"] = label_controls(m, subset)
    write_json(out / "confirmatory.json", tests)
    write_json(out / "attribution_stability.json", stable)
    write_json(out / "sanity_randomization.json", sanity)
    write_json(out / "label_randomization.json", labels)
    if faithful:
        write_json(out / "faithfulness.json", faithful)
    with (out / "baseline_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(baselines[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(baselines)
    print("wrote", out / "baseline_comparison.csv")

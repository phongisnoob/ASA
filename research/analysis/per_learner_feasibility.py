"""Exploratory: does a false-alarm budget (FRR 5%) hold for each learner, or only on average?

1. spread    FRR of each speaker at a threshold set on other speakers, and how much of its spread
             is sampling noise (bootstrap over that speaker's utterances), not the speaker.
2. rules     pooled threshold against speaker-level rules, with and without label-free centring.
3. source    does the L1 of the calibration speakers matter? Pooled threshold, applied to GMU.
4. in_domain random splits of the speakers into calibration and test, so that they are
             exchangeable by construction. A speaker-level rule only picks a stricter cut, so
             compare scores at the same share of protected speakers.
5. matched   raw against centred scores when the same share of a target's speakers is protected. The
             cut is chosen on the target itself, so this compares scores, not usable thresholds.

Caveat: the EpaDB dev speakers also selected the epoch of the model the detectors start from.

The speaker-level rule takes each calibration speaker's own 95% quantile of correct-phone scores and
uses the k-th smallest, k = ceil((n + 1) * share), so that a new exchangeable speaker stays within
budget with probability >= share. These sets were inspected before: not confirmatory.

    python research/analysis/per_learner_feasibility.py RAW_DIR OUT_JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import speaker_level_and_text_baseline as base

VIETNAMESE = {"HQTV", "PNV", "THV", "TLV"}
CAL = ("l2arctic_6spk_cal", "epadb_dev")
TARGETS = ("eval_600", "gmu", "l2arctic_6spk", "epadb_test")
GROUPS: dict[str, tuple[str, ...]] = {
    **{name: (name,) for name in TARGETS},
    "l2arctic_all": ("eval_600", "l2arctic_6spk_cal", "l2arctic_6spk"),
    "epadb_all": ("epadb_dev", "epadb_test"),
}
BUDGET, BOOT, SPLITS = 0.05, 300, 500
RULES = {"pooled": None, "speaker_80": 0.8, "speaker_90": 0.9}


def speakers(data: dict, name: str, config: str, seed: int, centre: bool) -> dict:
    """Speaker -> (scores, wrong, utterance). L2-ARCTIC Vietnamese speakers count under eval_600."""
    d = data[name]
    utterance = np.empty(len(d["wrong"]), dtype=object)
    for (sid, _), row in d["key"].items():
        utterance[row] = sid
    out = {}
    for s in np.unique(d["speaker"]):
        if name.startswith("l2arctic") and s in VIETNAMESE:
            continue
        m = d["speaker"] == s
        z = d["risk"][config, seed][m]
        out[s] = (z - np.median(z) if centre else z, d["wrong"][m], utterance[m])
    return out


def merged(data: dict, sets: tuple[str, ...], config: str, seed: int, centre: bool) -> dict:
    return {s: p for n in sets for s, p in speakers(data, n, config, seed, centre).items()}


def own_cut(correct: np.ndarray) -> float:
    """Smallest score that at most 5% of these correct phones exceed."""
    return float(np.sort(correct)[int(np.ceil((1 - BUDGET) * len(correct))) - 1])


def threshold(cal: list, share: float | None) -> float:
    if share is None:
        return own_cut(np.concatenate([z[~w] for z, w, _ in cal]))
    own = np.sort([own_cut(z[~w]) for z, w, _ in cal])
    k = int(np.ceil((len(own) + 1) * share))
    return float(own[k - 1]) if k <= len(own) else float("inf")


def rates(person: tuple, cut: float) -> tuple[float, float]:
    z, w, _ = person
    return float((z[~w] > cut).mean()), float((z[w] > cut).mean())


def noise_variance(person: tuple, cut: float, rng: np.random.Generator) -> float:
    """Variance of one speaker's FRR when that speaker's utterances are resampled."""
    z, w, utt = person
    _, index = np.unique(utt[~w].astype(str), return_inverse=True)
    n = np.bincount(index)
    hit = np.bincount(index, z[~w] > cut)
    pick = rng.integers(len(n), size=(BOOT, len(n)))
    frr = hit[pick].sum(1) / n[pick].sum(1)
    return float(frr.var(ddof=1) * len(n) / (len(n) - 1))  # the bootstrap is short by (n - 1) / n


def plain(v: np.ndarray) -> float | list:
    return np.round(v, 5).tolist()


def main(raw: Path, out: Path) -> None:
    base.SETS = (*CAL, *TARGETS)  # type: ignore[assignment]
    data, rng = base.load(raw), np.random.default_rng(0)
    result: dict = {
        "status": "exploratory, inspected sets",
        "budget": BUDGET,
        "spread": {},
        "rules": {},
        "source": {},
        "matched": {},
        "in_domain": {},
    }
    for c in base.CONFIGS:
        for name, sets in GROUPS.items():
            total, noise, inside = [], [], []
            for seed in base.SEEDS:
                people = merged(data, sets, c, seed, False)
                cuts = {
                    s: threshold([p for q, p in people.items() if q != s], None) for s in people
                }
                frr = np.array([rates(people[s], cuts[s])[0] for s in people])
                total.append(frr)
                noise.append([noise_variance(people[s], cuts[s], rng) for s in people])
                inside.append((frr <= BUDGET).mean())
            a, e = np.array(total), np.array(noise)
            pick = rng.integers(a.shape[1], size=(2000, a.shape[1]))  # speakers, for the interval
            gap = a[:, pick].var(axis=2, ddof=1).mean(0) - e[:, pick].mean(axis=2).mean(0)
            between = a.var(axis=1, ddof=1).mean() - e.mean()
            result["spread"][f"{c} {name}"] = {
                "speakers": a.shape[1],
                "mean_frr": a.mean(),
                "min_frr": a.mean(0).min(),
                "max_frr": a.mean(0).max(),
                "share_within_budget": np.mean(inside),
                "sd_sampling": np.sqrt(e.mean()),
                "sd_between": np.sqrt(max(between, 0)),
                "sd_between_bootstrap95": np.sqrt(
                    np.clip(np.quantile(gap, (0.025, 0.975)), 0, None)
                ),
            }
            for centre in (False, True):
                for level in (0.8, 0.9):
                    recall = []
                    for seed in base.SEEDS:
                        group = list(merged(data, sets, c, seed, centre).values())
                        own = np.sort([own_cut(z[~w]) for z, w, _ in group])
                        cut = own[int(np.ceil(level * len(own))) - 1]
                        recall.append([rates(p, cut)[1] for p in group])
                    key = f"{c} {name} protected {level}"
                    result["matched"].setdefault(key, {})["centred" if centre else "raw"] = np.mean(
                        recall
                    )
        for centre in (False, True):
            table: dict = {}
            for seed in base.SEEDS:
                cal = [p for n in CAL for p in speakers(data, n, c, seed, centre).values()]
                for rule, share in RULES.items():
                    cut = threshold(cal, share)
                    for name in TARGETS:
                        people = speakers(data, name, c, seed, centre)
                        table.setdefault((rule, name), []).append(
                            [rates(p, cut) for p in people.values()]
                        )
            for (rule, name), v in table.items():
                a = np.mean(v, axis=0)
                result["rules"][f"{c} {'centred' if centre else 'raw'} {rule} -> {name}"] = {
                    "calibration_speakers": len(cal),
                    "mean_frr": a[:, 0].mean(),
                    "speakers_over_budget_per_seed": [
                        int((np.array(x)[:, 0] > BUDGET).sum()) for x in v
                    ],
                    "speakers": len(a),
                    "recall": a[:, 1].mean(),
                }
        for source, sets in {"vietnamese": ("eval_600",), "not_vietnamese": CAL}.items():
            v = []
            for seed in base.SEEDS:
                fit = [p for n in sets for p in speakers(data, n, c, seed, False).values()]
                gmu = speakers(data, "gmu", c, seed, False).values()
                v.append([rates(p, threshold(fit, None)) for p in gmu])
            a = np.mean(v, axis=0)
            result["source"][f"{c} {source} -> gmu"] = {
                "calibration_speakers": len(fit),
                "mean_frr": a[:, 0].mean(),
                "recall": a[:, 1].mean(),
            }
        for centre in (False, True):
            pool = [
                merged(data, GROUPS["l2arctic_all"] + GROUPS["epadb_all"], c, s, centre)
                for s in base.SEEDS
            ]
            names = sorted(pool[0])
            ok = [[np.sort(p[s][0][~p[s][1]]) for s in names] for p in pool]
            bad = [[np.sort(p[s][0][p[s][1]]) for s in names] for p in pool]
            own = np.array([[own_cut(z) for z in row] for row in ok])
            got: dict = {r: [] for r in RULES}
            for _ in range(SPLITS):
                order, s = rng.permutation(len(names)), rng.integers(len(pool))
                fit_ids, test = order[:20], order[20:]
                for rule, share in RULES.items():
                    if share is None:
                        cut = own_cut(np.concatenate([ok[s][i] for i in fit_ids]))
                    else:
                        cut = np.sort(own[s][fit_ids])[int(np.ceil(21 * share)) - 1]
                    frr = np.array(
                        [1 - np.searchsorted(ok[s][i], cut, "right") / len(ok[s][i]) for i in test]
                    )
                    hit = [
                        1 - np.searchsorted(bad[s][i], cut, "right") / len(bad[s][i]) for i in test
                    ]
                    got[rule].append([(frr <= BUDGET + 1e-12).mean(), frr.mean(), np.mean(hit)])
            key = f"{c} {'centred' if centre else 'raw'}"
            result["in_domain"][key] = {"speakers": len(names), "calibration_speakers": 20} | {
                r: dict(
                    zip(
                        ("share_within_budget", "mean_frr", "recall"),
                        np.mean(v, axis=0),
                        strict=True,
                    )
                )
                for r, v in got.items()
            }
    out.write_text(json.dumps(result, indent=1, default=plain) + "\n", "utf-8")
    for part in ("spread", "rules", "source", "matched", "in_domain"):
        for k, e in result[part].items():
            print(k, json.dumps(e, default=plain))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

"""Simulation for the protocol: stability, fair comparison and power. NOT empirical evidence.

Score of a phone (unit = SD of the residual), larger = more likely wrong:
    correct: a_speaker + u_utterance + c_phone + e
    wrong  : the same + D_WRONG + b_speaker
a ~ N(0, SD_SPEAKER) is the nuisance that makes FRR differ between learners. The error prevalence of
a speaker is Beta with mean 0.2. All constants are assumptions, set by hand so that the pooled FRR
spread (about 2-4 points) and AUC (about 0.85) resemble the exploratory results.

    python research/analysis/protocol_simulation.py OUT_JSON      (about a minute, seeds fixed)
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import learner_rules as rules
import numpy as np
from scipy import stats

SEED, BUDGET, PROTECTION, PHONES = 20261229, 0.05, 0.8, 25  # PHONES per utterance
KINDS = 40  # phone types
D_WRONG, SD_SPEAKER, SD_SEPARATION, SD_UTTERANCE, SD_KIND = 1.6, 0.3, 0.3, 0.2, 0.35


def draw(
    rng: np.random.Generator,
    speakers: int,
    utterances: int,
    kind_effect: np.ndarray,
    kind_logit: np.ndarray,
    shift: float = 0.0,
    sd_speaker: float = SD_SPEAKER,
    prevalence: float = 0.2,
    scale: float = 1.0,
    phones: int = PHONES,
    concentration: float = 20,
    skill_corr: float = 0.0,
) -> dict[str, np.ndarray]:
    """skill_corr: correlation of the score offset with the speaker's error rate (normal scale)."""
    shape = (speakers, utterances * phones)
    kind = rng.integers(KINDS, size=shape)
    beta = (concentration * prevalence, concentration * (1 - prevalence))
    rate = rng.beta(*beta, speakers)
    skill = stats.logistic.ppf(np.clip(rate, 0.02 if concentration == 20 else 0.002, 0.98))[:, None]
    wrong = rng.random(shape) < 1 / (1 + np.exp(-(skill + kind_logit[kind])))
    wrong[:, :2] = (True, False)  # every speaker has one phone of each class
    a = shift + np.sqrt(1 - skill_corr**2) * rng.normal(0, sd_speaker, (speakers, 1))
    if skill_corr:
        rank = np.clip(stats.beta.cdf(rate, *beta), 1e-3, 1 - 1e-3)
        a += skill_corr * sd_speaker * stats.norm.ppf(rank)[:, None]
    b = rng.normal(0, SD_SEPARATION, (speakers, 1))
    u = np.repeat(rng.normal(0, SD_UTTERANCE, (speakers, utterances)), phones, axis=1)
    score = a + u + kind_effect[kind] + rng.normal(0, scale, shape) + wrong * (D_WRONG + b)
    return {"score": score, "wrong": wrong, "kind": kind, "a": a}


def world(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    return rng.normal(0, SD_KIND, KINDS), rng.normal(0, 0.8, KINDS)


def kind_tables(dev: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """From development speakers: 95% quantile of correct scores and log-odds of error, per phone.

    Development speakers are never calibration or test speakers, so the scores stay exchangeable.
    """
    cut, odds = np.zeros(KINDS), np.zeros(KINDS)
    for k in range(KINDS):
        m = dev["kind"] == k
        cut[k] = np.quantile(dev["score"][m & ~dev["wrong"]], 1 - BUDGET)
        e, n = dev["wrong"][m].sum() + 1, m.sum() + 2
        odds[k] = np.log(e / (n - e))
    return cut, odds


def enrolled(group: dict[str, np.ndarray], utterances: int) -> np.ndarray:
    """Personal reference from the first utterances, whose human labels are assumed to be known."""
    m = utterances * PHONES
    good = np.where(group["wrong"][:, :m], np.nan, group["score"][:, :m])
    return np.nanmedian(good, axis=1, keepdims=True)


def transforms(group: dict, cut: np.ndarray, odds: np.ndarray) -> dict[str, np.ndarray]:
    s, k = group["score"], group["kind"]
    return {
        "raw": s,
        "phone_specific": s - cut[k],
        "text_only": odds[k] + 1e-9 * s,  # ties broken by audio, else the cut is not attainable
        "audio_plus_text": s + 0.6 * odds[k],
        "centred_unlabelled": s - np.median(s, axis=1, keepdims=True),
        "enrolled_4_labelled": s - enrolled(group, 4),
    }


def compare(
    rng: np.random.Generator,
    reps: int,
    n_cal: int,
    utt_cal: int,
    utt_test: int,
    shift: float = 0.0,
    sd_speaker: float = SD_SPEAKER,
    prevalence: float = 0.2,
    scale: float = 1.0,
) -> dict[str, dict[str, float]]:
    out: dict[str, list] = {}
    for _ in range(reps):
        w = world(rng)
        dev = draw(rng, 12, 40, *w)
        cut, odds = kind_tables(dev)
        cal = draw(rng, n_cal, utt_cal, *w, sd_speaker=sd_speaker)
        test = draw(rng, 20, utt_test, *w, shift, sd_speaker, prevalence, scale)
        # The enrolment utterances are not evaluated, for any method, in calibration and in test.
        skip = 4 * PHONES
        c, t = transforms(cal, cut, odds), transforms(test, cut, odds)
        cw, tw = cal["wrong"][:, skip:], test["wrong"][:, skip:]
        for name in c:
            cs, ts = c[name][:, skip:], t[name][:, skip:]
            limit = {"speaker": rules.speaker_cut(rules.own_cuts(cs, cw, BUDGET), PROTECTION)}
            if name == "raw":
                limit["pooled"] = rules.pooled_cut(cs, cw, BUDGET)
            for rule, x in limit.items():
                frr, recall = rules.rates(ts, tw, x)
                out.setdefault(f"{name}/{rule}", []).append(
                    ((frr <= BUDGET + 1e-12).mean(), frr.mean(), np.nanmean(recall))
                )
    return {
        k: dict(zip(("protected", "macro_frr", "macro_recall"), np.mean(v, axis=0), strict=True))
        | {"sd_recall_over_replications": float(np.std([x[2] for x in v]))}
        for k, v in out.items()
    }


def groups(rng: np.random.Generator, reps: int, per_group: int) -> dict[str, float]:
    """Two known groups, B shifted by one speaker SD. Pooled against per-group calibration."""
    got = []
    for _ in range(reps):
        w = world(rng)
        row = []
        cal = [draw(rng, per_group, 40, *w, shift=g) for g in (0.0, SD_SPEAKER)]
        own = [rules.own_cuts(x["score"], x["wrong"], BUDGET) for x in cal]
        for g, x in enumerate((0.0, SD_SPEAKER)):
            test = draw(rng, 20, 40, *w, shift=x)
            for cut in (np.concatenate(own), own[g]):
                frr, recall = rules.rates(
                    test["score"], test["wrong"], rules.speaker_cut(cut, PROTECTION)
                )
                row += [(frr <= BUDGET + 1e-12).mean(), np.nanmean(recall)]
        got.append(row)
    names = ("marginal_protected", "marginal_recall", "group_protected", "group_recall")
    keys = [f"{g}_{n}" for g in ("A", "B") for n in names]
    return dict(zip(keys, np.mean(got, axis=0), strict=True))


def as_speakers(score: np.ndarray, wrong: np.ndarray, min_errors: int = 1) -> rules.Speakers:
    return rules.Speakers(list(score), list(wrong), BUDGET, min_errors)


def test_size(
    rng: np.random.Generator, reps: int, people: int, min_errors: int = 1, **design: float
) -> dict[str, float]:
    """How often each test rejects at 5% when the two scores are equally good."""
    naive, valid = [], []
    for _ in range(reps):
        g = draw(rng, people, 20, *world(rng), **design)  # type: ignore[arg-type]
        two = [
            as_speakers(
                g["score"]
                + rng.normal(0, 0.5, g["score"].shape)
                + rng.normal(0, 0.15, (people, 1)),
                g["wrong"],
                min_errors,
            )
            for _ in range(2)
        ]
        valid.append(
            rules.recalibrated_bootstrap([(1, two[0]), (-1, two[1])], PROTECTION, 400, rng)["p"]
        )
        each = []
        for s in two:
            cuts = [rules.speaker_cut(np.delete(s.own, i), PROTECTION) for i in range(people)]
            each.append([s.recall[i, np.where(s.own == c)[0][0]] for i, c in enumerate(cuts)])
        naive.append(np.nan_to_num(np.subtract(each[0], each[1])))
    p = rules.sign_flip(np.array(naive), 999, rng)
    return {
        "sign_flip_shared_thresholds": float((p <= 0.05).mean()),
        "recalibrated_bootstrap": float((np.array(valid) <= 0.05).mean()),
    }


def power(
    rng: np.random.Generator,
    reps: int,
    people: int,
    sd: float,
    min_errors: int = 1,
    **design: float,
) -> dict[str, float]:
    """Centred against raw scores with the recalibrated bootstrap, no corpus shift."""
    p, gain, counted = [], [], []
    for _ in range(reps):
        g = draw(rng, people, 20, *world(rng), sd_speaker=sd, **design)  # type: ignore[arg-type]
        centred = g["score"] - np.median(g["score"], axis=1, keepdims=True)
        got = rules.recalibrated_bootstrap(
            [
                (1, as_speakers(centred, g["wrong"], min_errors)),
                (-1, as_speakers(g["score"], g["wrong"], min_errors)),
            ],
            PROTECTION,
            400,
            rng,
        )
        p.append(got["p"])
        counted.append((g["wrong"].sum(1) >= min_errors).sum())
        gain.append(got["difference"])
    return {
        "speakers_counted_in_recall": float(np.mean(counted)),
        "mean_gain": float(np.mean(gain)),
        "sd_of_gain": float(np.std(gain)),
        "power": float((np.array(p) <= 0.05).mean()),
    }


def main(out: Path) -> None:
    base = {"n_cal": 20, "utt_cal": 24, "utt_test": 24}
    scenarios: dict[str, dict] = {
        **{f"calibration speakers {n}": {**base, "n_cal": n} for n in (5, 10, 20, 40)},
        **{f"evaluated utterances {m}": {**base, "utt_cal": m + 4, "utt_test": m + 4}
           for m in (4, 20, 60)},
        "calibration 60 utterances, test 4": {"n_cal": 20, "utt_cal": 64, "utt_test": 8},
        "corpus shift +0.3": {**base, "shift": 0.3},
        "corpus shift +0.6": {**base, "shift": 0.6},
        "test prevalence 0.4": {**base, "prevalence": 0.4},
        "test residual SD 1.3": {**base, "scale": 1.3},
        "no speaker offset": {**base, "sd_speaker": 0.0},
        "large speaker offset 0.6": {**base, "sd_speaker": 0.6},
    }  # fmt: skip
    jobs: list[tuple] = [("methods", k, compare, (200,), v) for k, v in scenarios.items()]
    jobs += [("groups", f"{n} speakers per group", groups, (300, n), {}) for n in (4, 6, 10, 20)]
    jobs += [("test_size", f"people={n}", test_size, (400, n), {}) for n in (14, 24, 45, 70)]
    jobs += [
        ("power_centred_vs_raw", f"people={n}, speaker offset SD={sd}", power, (200, n, sd), {})
        for n in (14, 24, 45, 70)
        for sd in (0.2, 0.3, 0.45)
    ]
    # Like speechocean762 under majority labels: 18 scoreable phones per utterance and error counts
    # close to the real label counts (median 4 per speaker; 118 of 250 speakers have 5 or more).
    many = {"phones": 18, "prevalence": 0.04, "concentration": 5}
    jobs += [
        (
            "test_size",
            f"speechocean762-like 250, at least {e} errors",
            test_size,
            (400, 250, e),
            many,
        )
        for e in (3, 5)
    ]
    jobs += [
        ("power_centred_vs_raw",
         f"speechocean762-like 250, at least {e} errors, speaker offset SD={sd}, "
         f"offset-error correlation {c}",
         power, (200, 250, sd, e), {**many, "skill_corr": c})
        for e in (3, 5)
        for sd in (0.2, 0.3)
        for c in (0.0, 0.5)
    ]  # fmt: skip
    seeds = np.random.SeedSequence(SEED).spawn(len(jobs))
    result: dict = {
        "status": "simulation under assumed constants, not evidence about real learners",
        "seed": SEED,
        "constants": {
            "budget": BUDGET, "protection": PROTECTION, "phones_per_utterance": PHONES,
            "phone_types": KINDS, "separation": D_WRONG, "sd_speaker": SD_SPEAKER,
            "sd_separation": SD_SEPARATION, "sd_utterance": SD_UTTERANCE, "sd_phone_type": SD_KIND,
        },
        "speakers_needed": {
            f"protect {p}": {
                "on_average": rules.speakers_needed(p, None),
                "confidence_0.90": rules.speakers_needed(p, 0.90),
                "confidence_0.95": rules.speakers_needed(p, 0.95),
            }
            for p in (0.8, 0.9, 0.95)
        },
        "protected_share_90pct_range": {
            f"n={n}, target {p}": rules.protected_share_interval(n, p)
            for p in (0.8, 0.9)
            for n in (10, 14, 20, 40, 125, 250)
        },
        "transfer_power": {
            f"calibration 125, {n} new speakers, alpha {alpha}": {
                f"true share {q}": rules.transfer_power(125, PROTECTION, n, q, alpha)
                for q in (0.7, 0.6, 0.5, 0.4)
            }
            for alpha in (0.05, 0.0125)  # 0.0125: first Holm step of four tests
            for n in (10, 20, 43)
        },
        "kappa_phones": {
            f"kappa {k}, half width {h}, design effect 2": rules.kappa_phones(k, 0.2, h, 2)
            for k in (0.5, 0.7)
            for h in (0.05, 0.1)
        },
    }  # fmt: skip
    with ProcessPoolExecutor(6) as pool:
        futures = [
            pool.submit(f, np.random.default_rng(s), *a, **kw)
            for (_, _, f, a, kw), s in zip(jobs, seeds, strict=True)
        ]
        for (section, key, *_), future in zip(jobs, futures, strict=True):
            result.setdefault(section, {})[key] = future.result()
    text = json.dumps(result, default=float)
    rounded = json.loads(text, parse_float=lambda x: round(float(x), 4))
    out.write_text(json.dumps(rounded, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

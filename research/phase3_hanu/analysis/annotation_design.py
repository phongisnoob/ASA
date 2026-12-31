"""Sample-size simulation for phone-level human annotation (design only, no real labels).

    python annotation_design.py OUTPUT.json

Every phone has a latent severity: speaker + phone slot of the prompt (shared by all speakers)
+ reading of the sentence + residual. A rater hears the severity with noise and marks an error
above a cut. Rater noise is solved so that the expected Cohen's kappa equals the target.
All constants are assumptions. Nothing printed here is evidence about real learners or raters.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.special import owens_t
from scipy.stats import beta, norm

SEED = 20270115
Z = 1.959964
SPEAKERS = (20, 40, 60, 100, 150)
SENTENCES = (5, 10, 20, 40)
SETS = 250  # prompt sets; two speaker groups are drawn for each


@dataclass(frozen=True)
class Scenario:
    prevalence: float = 0.24
    kappa: float = 0.45
    phones: int = 33
    sd_speaker: float = 0.35
    sd_slot: float = 1.0
    sd_reading: float = 0.15
    sd_rater_speaker: float = 0.15
    model_corr: float = 0.65
    masked: float = 0.0
    mask_unclear: bool = False
    sd_rater_cut: float = 0.0
    sd_rater_noise: float = 0.0


def kappa_from_corr(corr: float, prevalence: float) -> float:
    """Kappa of two raters with equal prevalence and bivariate-normal severities."""
    cut = norm.ppf(prevalence)
    both = prevalence - 2 * owens_t(cut, np.sqrt((1 - corr) / (1 + corr)))
    return float((both - prevalence**2) / (prevalence * (1 - prevalence)))


def rater_noise(sc: Scenario) -> tuple[float, float]:
    """(severity variance, SD of rater noise) giving the target kappa."""
    corr = brentq(lambda r: kappa_from_corr(r, sc.prevalence) - sc.kappa, 0.001, 0.9999)
    severity = 1 + sc.sd_speaker**2 + sc.sd_slot**2 + sc.sd_reading**2
    return severity, float(np.sqrt(severity * (1 / corr - 1) - sc.sd_rater_speaker**2))


def simulate(
    rng: np.random.Generator,
    sc: Scenario,
    groups: int,
    speakers: int,
    sentences: int,
    slots: np.ndarray | None = None,
) -> np.ndarray:
    """Counts (group, speaker, sentence, 16) of the pattern A + 2B + 4 label + 8 model."""
    shape = (groups, speakers, sentences, sc.phones)
    severity, noise = rater_noise(sc)

    def draw(size: tuple[int, ...], sd: float) -> np.ndarray:
        return rng.standard_normal(size, dtype=np.float32) * np.float32(sd)

    if slots is None:
        slots = draw((sentences, sc.phones), sc.sd_slot)
    z = (
        draw((groups, speakers, 1, 1), sc.sd_speaker)
        + slots
        + draw((groups, speakers, sentences, 1), sc.sd_reading)
        + draw(shape, 1)
    )
    quantile = norm.ppf(1 - sc.prevalence)
    cut = quantile * np.sqrt(severity + noise**2 + sc.sd_rater_speaker**2)

    def rater() -> np.ndarray:
        own_cut = cut + rng.normal() * sc.sd_rater_cut * np.sqrt(severity)
        own_noise = noise * np.exp(rng.normal() * sc.sd_rater_noise)
        strict = draw((groups, speakers, 1, 1), sc.sd_rater_speaker)
        return z + strict + draw(shape, own_noise) > own_cut

    a, b, third = rater(), rater(), rater()
    label = np.where(a == b, a, third)
    model_noise = np.sqrt(severity * (1 / sc.model_corr**2 - 1))
    model = z + draw(shape, model_noise) > quantile * np.sqrt(severity) / sc.model_corr
    code = a + 2 * b + 4 * label + 8 * model
    if sc.masked:
        unclear = np.abs(z - cut) if sc.mask_unclear else rng.random(shape, dtype=np.float32)
        code = np.where(unclear < np.quantile(unclear, sc.masked), 16, code)
    cell = np.arange(groups * speakers * sentences).reshape(groups, speakers, sentences, 1)
    counts = np.bincount((cell * 17 + code).ravel(), minlength=cell.size * 17)
    return counts.reshape(groups, speakers, sentences, 17)[..., :16]


def table(counts: np.ndarray, first: int, second: int) -> tuple[np.ndarray, ...]:
    """Shares (both, only first, only second, neither) for two bits of the pattern."""
    code = np.arange(16)
    x, y = (code >> first) & 1, (code >> second) & 1
    total = counts.sum(-1)
    return tuple(
        counts @ (m.astype(float)) / total
        for m in (x & y, x & (1 - y), (1 - x) & y, (1 - x) & (1 - y))
    )


def cohen(cells: tuple[Any, ...]) -> Any:
    both, first, second, neither = cells
    p, q = both + first, both + second
    chance = p * q + (1 - p) * (1 - q)
    return (both + neither - chance) / (1 - chance)


def metrics(counts: np.ndarray) -> dict[str, np.ndarray]:
    ab, lm = table(counts, 0, 1), table(counts, 2, 3)
    human = cohen(ab)
    return {
        "kappa": human,
        "positive_agreement": 2 * ab[0] / (2 * ab[0] + ab[1] + ab[2]),
        "negative_agreement": 2 * ab[3] / (2 * ab[3] + ab[1] + ab[2]),
        "disagreement": ab[1] + ab[2],
        "error_prevalence": lm[0] + lm[1],
        "model_fpr": lm[2] / (lm[2] + lm[3]),
        "model_recall": lm[0] / (lm[0] + lm[1]),
        "model_kappa_minus_human_kappa": (cohen(table(counts, 0, 3)) + cohen(table(counts, 1, 3)))
        / 2
        - human,
    }


def half_widths(estimates: np.ndarray) -> dict[str, float]:
    """95% half-widths from (prompt set, two groups): same prompts, and new prompts."""
    same = np.mean((estimates[:, 0] - estimates[:, 1]) ** 2) / 2
    new = np.mean(estimates.var(axis=0, ddof=1))
    return {
        "mean": estimates.mean(),
        "same_prompts": Z * np.sqrt(same),
        "new_prompts": Z * np.sqrt(new),
    }


def evaluate(
    rng: np.random.Generator,
    sc: Scenario,
    cells: list[tuple[int, int]],
    matrix_design: bool = False,
) -> dict[str, dict]:
    """Half-widths for (speakers, sentences) subsets of one nested simulation."""
    top_s, top_u = max(s for s, _ in cells), max(u for _, u in cells)
    keys = [f"{s}x{u}" for s, u in cells]
    if matrix_design:  # each speaker reads 10 of 40 sentences, in four rotating blocks
        keys += [f"{s}x10of40" for s in SPEAKERS]
        block = (np.arange(top_s)[:, None] % 4) * 10 + np.arange(10)
    found: dict[str, list[dict[str, np.ndarray]]] = {k: [] for k in keys}
    for _ in range(SETS):
        counts = simulate(rng, sc, 2, top_s, top_u)
        for s, u in cells:
            found[f"{s}x{u}"].append(metrics(counts[:, :s, :u].sum((1, 2))))
        if matrix_design:
            chosen = np.take_along_axis(counts, block[None, :, :, None], axis=2).sum(2)
            for s in SPEAKERS:
                found[f"{s}x10of40"].append(metrics(chosen[:, :s].sum(1)))
    return {
        k: {name: half_widths(np.array([r[name] for r in rows])) for name in rows[0]}
        for k, rows in found.items()
    }


def kappa_unit_variance(kappa: float, prevalence: float) -> float:
    """Large-sample variance of kappa times n, equal margins, independent phones."""
    spread = 2 * prevalence * (1 - prevalence)
    return (1 - kappa) * ((1 - kappa) * (1 - 2 * kappa) + kappa * (2 - kappa) / spread)


def bootstrap_intervals(
    rng: np.random.Generator, counts: np.ndarray, draws: int = 400
) -> dict[str, np.ndarray]:
    """Percentile intervals for kappa from (speaker, sentence, 16) counts."""
    speakers, sentences, _ = counts.shape
    ws = rng.multinomial(speakers, np.full(speakers, 1 / speakers), size=draws)
    wu = rng.multinomial(sentences, np.full(sentences, 1 / sentences), size=draws)
    by_sentence = (ws @ counts.reshape(speakers, -1)).reshape(draws, sentences, 16)
    both_ways = np.einsum("bu,buk->bk", wu, by_sentence)
    pooled = counts.sum((0, 1))
    k = float(cohen(table(pooled, 0, 1)))
    p = float(
        np.mean([sum(table(pooled, 0, 1)[:2]), table(pooled, 0, 1)[0] + table(pooled, 0, 1)[2]])
    )
    naive = Z * np.sqrt(kappa_unit_variance(k, p) / pooled.sum())
    limits = [2.5, 97.5]
    return {
        "phones_as_independent": np.array([k - naive, k + naive]),
        "speaker_bootstrap": np.percentile(cohen(table(by_sentence.sum(1), 0, 1)), limits),
        "speaker_and_sentence_bootstrap": np.percentile(cohen(table(both_ways, 0, 1)), limits),
    }


def coverage(
    rng: np.random.Generator, speakers: int, sets: int = 100, each: int = 10
) -> dict[str, dict[str, float]]:
    """Share of 95% intervals holding the truth: for these ten sentences, and for new ones."""
    sc = Scenario()
    hits: dict[str, list[tuple[bool, bool]]] = {}
    for _ in range(sets):
        slots = rng.standard_normal((10, sc.phones), dtype=np.float32) * np.float32(sc.sd_slot)
        here = float(metrics(simulate(rng, sc, 1, 1500, 10, slots).sum((0, 1, 2)))["kappa"])
        for data in simulate(rng, sc, each, speakers, 10, slots):
            for name, (low, high) in bootstrap_intervals(rng, data).items():
                hits.setdefault(name, []).append((low <= here <= high, low <= sc.kappa <= high))
    truths = ("same_prompts", "new_prompts")
    return {
        name: dict(zip(truths, np.mean(h, axis=0).tolist(), strict=True))
        for name, h in hits.items()
    }


def sensitivity(rng: np.random.Generator) -> dict[str, dict]:
    base = Scenario()
    changes: dict[str, dict] = {
        "base": {},
        "prevalence 0.10": {"prevalence": 0.10},
        "prevalence 0.15": {"prevalence": 0.15},
        "prevalence 0.30": {"prevalence": 0.30},
        "kappa 0.30": {"kappa": 0.30},
        "kappa 0.60": {"kappa": 0.60},
        "kappa 0.75": {"kappa": 0.75},
        "phones 20": {"phones": 20},
        "phones 45": {"phones": 45},
        "sd_speaker 0.20": {"sd_speaker": 0.20},
        "sd_speaker 0.60": {"sd_speaker": 0.60},
        "sd_rater_speaker 0.40": {"sd_rater_speaker": 0.40},
        "sd_slot 0": {"sd_slot": 0.0},
        "sd_slot 1.5": {"sd_slot": 1.5},
        "masked 10% at random": {"masked": 0.10},
        "masked 10% least clear": {"masked": 0.10, "mask_unclear": True},
        "masked 20% least clear": {"masked": 0.20, "mask_unclear": True},
        "raters drawn at random": {"sd_rater_cut": 0.2, "sd_rater_noise": 0.2},
    }
    return {
        name: evaluate(rng, replace(base, **c), [(20, 10), (100, 10)])
        for name, c in changes.items()
    }


def scenario_facts(rng: np.random.Generator) -> dict[str, float]:
    """What the assumed variances imply, to compare with what is known."""
    sc = Scenario()
    severity, noise = rater_noise(sc)
    counts = simulate(rng, sc, 1, 4000, 10)[0]
    codes = np.arange(16)
    per_reading = counts.sum(1)
    errors = per_reading @ (((codes >> 2) & 1).astype(float)) / per_reading.sum(1)
    split = counts @ (((codes & 1) != ((codes >> 1) & 1)).astype(float))
    slot = rng.standard_normal(4000)
    rest = np.sqrt(severity - sc.sd_slot**2 + noise**2)
    wrong = sc.sd_slot * slot + rng.standard_normal(4000) * rest
    is_error = wrong > norm.ppf(1 - sc.prevalence) * np.sqrt(severity + noise**2)
    return {
        "speaker_icc_latent": sc.sd_speaker**2 / severity,
        "sd_of_speaker_error_rate": errors.std(ddof=1),
        "sentences_with_a_disagreement": (split > 0).mean(),
        "auc_of_perfect_text_only_guess": (slot[is_error][:, None] > slot[~is_error][None]).mean(),
    }


def reannotation_n08() -> dict[str, float]:
    """Solve the 2x2 table behind N08 Table 1 (FRR, FAR, diagnosis-weighted precision, recall)."""
    frr, far, precision, recall = 0.0838, 0.4924, 0.4463, 0.4010
    odds = (recall / precision - (1 - far)) / frr  # correct rows per error row
    errors = 1 / (1 + odds)
    both, only_first = errors * (1 - far), errors * far
    only_second = (1 - errors) * frr
    cells = (both, only_first, only_second, 1 - both - only_first - only_second)
    return {
        "implied_error_share": errors,
        "implied_kappa": float(cohen(cells)),
        "implied_positive_agreement": 2 * both / (2 * both + only_first + only_second),
        "implied_disagreement": only_first + only_second,
        "check_overall_error_reported_0.1747": only_first + only_second + both - errors * recall,
    }


def prevalence_effect(sensitivity_: float = 0.75, specificity: float = 0.95) -> dict[str, dict]:
    """Same two raters, only the share of true errors changes."""
    out = {}
    for share in (0.05, 0.10, 0.15, 0.24, 0.30, 0.50):
        both = share * sensitivity_**2 + (1 - share) * (1 - specificity) ** 2
        one = share * sensitivity_ * (1 - sensitivity_) + (1 - share) * specificity * (
            1 - specificity
        )
        cells = (both, one, one, 1 - both - 2 * one)
        out[f"{share:.2f}"] = {
            "exact": 1 - 2 * one,
            "kappa": float(cohen(cells)),
            "positive_agreement": both / (both + one),
            "negative_agreement": cells[3] / (cells[3] + one),
        }
    return out


def old_numbers() -> dict[str, float | list[float]]:
    """Test the earlier 4,034 phones and 200 correct phones per learner."""
    simple = (0.84 * 0.16) / (1 - 0.68) ** 2
    proper = kappa_unit_variance(0.5, 0.2)
    return {
        "phones_simple_variance_deff2": 2 * simple * (Z / 0.05) ** 2,
        "phones_proper_variance_deff1": proper * (Z / 0.05) ** 2,
        "phones_proper_variance_deff2": 2 * proper * (Z / 0.05) ** 2,
        "interval_10_alarms_in_200": [
            float(beta.ppf(0.025, 10, 191)),
            float(beta.ppf(0.975, 11, 190)),
        ],
        "kappa_half_width_30_phones": Z * np.sqrt(kappa_unit_variance(0.45, 0.24) / 30),
    }


def simple_precision() -> dict[str, dict]:
    """Binomial half-widths, inflated by an assumed design effect."""

    def width(p: float, n: float, deff: float) -> float:
        return Z * np.sqrt(deff * p * (1 - p) / n)

    # Counts and error counts per 46,380 phones, m3_m4_multidataset_v2_buckeye_2026-12-10.md.
    corpus = {
        "IH": (2895, 564),
        "D": (2310, 966),
        "R": (1902, 684),
        "DH": (1365, 939),
        "ER": (1212, 798),
        "V": (1050, 387),
        "UW": (834, 72),
        "Y": (417, 45),
        "AW": (396, 36),
        "JH": (282, 195),
    }
    phones = {}
    for name, (n, wrong) in corpus.items():
        share, rate = n / 46380, wrong / n
        unit = kappa_unit_variance(0.45, rate)
        phones[name] = {
            "share": share,
            "error_rate": rate,
            "kappa_need_for_0.10": 1.5 * unit * (Z / 0.10) ** 2 / (330 * share),
        }
        for s in (20, 100):
            phones[name][f"n_{s}"] = s * 330 * share
            phones[name][f"errors_{s}"] = s * 330 * share * rate
            phones[name][f"kappa_half_{s}"] = Z * np.sqrt(1.5 * unit / (s * 330 * share))
    detected = {s: s * 330 * 0.24 * 0.674 * 0.5 for s in SPEAKERS}
    return {
        "one_speaker_330_phones": {
            "error_rate": width(0.24, 330, 1),
            "fpr_0.05": width(0.05, 250, 1),
            "recall_0.50": width(0.5, 80, 1),
            "kappa": Z * np.sqrt(kappa_unit_variance(0.45, 0.24) / 330),
        },
        "phones_10_sentences": phones,
        "diagnosis": {
            str(s): {"substitutions_found": n, "half_width": width(0.8, n, 2)}
            for s, n in detected.items()
        },
        "insertions": {
            str(s): {
                "low_0.9%": s * 330 * 0.009,
                "high_2.7%": s * 330 * 0.027,
                "agreement_half_low": width(0.5, s * 330 * 0.009, 2),
                "agreement_half_high": width(0.5, s * 330 * 0.027, 2),
            }
            for s in SPEAKERS
        },
    }


def workload(disagreement: float) -> dict[str, dict]:
    """One recording per speaker = 10 sentences, about 330 phones; two raters and a third."""
    minutes = 21.059 * 60 / 1313
    out = {}
    for s in SPEAKERS:
        judged = s * 330
        out[str(s)] = {
            "phones": judged,
            "first_pass_judgements": 2 * judged,
            "phones_to_adjudicate": judged * disagreement,
            "sentence_listening_units": 2 * s * 10,
            "audio_minutes": s * minutes,
            "hours_two_raters_factor_35": 2 * s * minutes * 35 / 60,
            "hours_two_raters_factor_60": 2 * s * minutes * 60 / 60,
        }
    return out


def tidy(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): tidy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [tidy(v) for v in value]
    return round(float(value), 4) if isinstance(value, (float, np.floating)) else value


def run() -> dict[str, object]:
    rng = np.random.default_rng(SEED)
    grid = evaluate(rng, Scenario(), [(s, u) for s in SPEAKERS for u in SENTENCES], True)
    n08 = reannotation_n08()
    unit = kappa_unit_variance(0.45, 0.24)
    deff = {
        k: {
            w: (v["kappa"][w] / Z) ** 2
            / (unit / (int(k.split("x")[0]) * 33 * int(k.split("x")[1].split("of")[0])))
            for w in ("same_prompts", "new_prompts")
        }
        for k, v in grid.items()
    }
    return {
        "status": "simulated under assumed constants, not evidence about real learners",
        "seed": SEED,
        "base_scenario": asdict(Scenario()),
        "implied": scenario_facts(rng),
        "n08": n08,
        "grid": grid,
        "design_effect_kappa": deff,
        "sensitivity": sensitivity(rng),
        "coverage_kappa_95": {str(s): coverage(rng, s) for s in (20, 60)},
        "prevalence_effect": prevalence_effect(),
        "old_numbers": old_numbers(),
        "simple_precision": simple_precision(),
        "workload": workload(n08["implied_disagreement"]),
    }


if __name__ == "__main__":
    text = json.dumps(tidy(run()), indent=1) + "\n"
    Path(sys.argv[1]).write_text(text, encoding="utf-8", newline="\n")

"""Phase 4, added AFTER the results at the reviewer's request. Not confirmatory. CPU only.

1. AUC between mispronounced and correct cases of the SAME phone, and the detectors against knowing
   the target phone only.  2. How strong a background cue must be for the probe to find it.
3. The level that the "room" noise really has in the silence.

python -m scripts.xai_v2.phase4_exploratory --data-root D:/Project/ASA-platform
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts.xai_v2 import phase1_stats as st
from scripts.xai_v2 import phase4_conditions as pc
from scripts.xai_v2 import phase4_probes as pp
from scripts.xai_v2 import phase4_run as p4
from scripts.xai_v2.phase0_baseline import write_json

STRENGTHS, DRAWS = (0.3, 0.5, 0.8, 1.0), 10


def same_phone_auc(score: np.ndarray, wrong: np.ndarray, phone: np.ndarray) -> float:
    """Share of (wrong, correct) pairs of the same phone in the right order."""
    total, pairs = 0.0, 0
    for p in set(phone):
        k = phone == p
        n = int(wrong[k].sum()) * int((~wrong[k]).sum())
        if n:
            total, pairs = total + n * p4.auc(score[k], wrong[k]), pairs + n
    return total / pairs if pairs else st.NAN


def against_the_phone(rows: list[dict], folds, kind: str) -> dict:
    guess: dict[str, np.ndarray] = {}
    for train, test in folds:
        score = pp.probe(train, test, None)
        at = np.cumsum([0, *(len(u.phones) for u in test)])
        guess |= {u.key: score[a:b] for u, a, b in zip(test, at[:-1], at[1:], strict=True)}
    t = p4.Table(rows, kind)
    clean = [r["scores"][kind]["logit"]["clean"] for r in rows]
    ok = np.isfinite(np.concatenate(clean))
    phone_only = np.concatenate([guess[r["key"]] for r in rows])[ok]
    x = t.logit("clean")
    detector = t.auc("clean")
    prior = np.array([p4.auc(phone_only[k], t.wrong[k]) for k in t.of.values()])
    same = np.array([same_phone_auc(x[k], t.wrong[k], t.phone[k]) for k in t.of.values()])
    return {"auc_detector": p4.over_speakers(detector), "auc_phone_only": p4.over_speakers(prior),
            "detector_minus_phone_only": p4.over_speakers(detector - prior, True),
            "auc_between_cases_of_the_same_phone": p4.over_speakers(same)}  # fmt: skip


def plant(data: dict[str, list], strength: float, rng: np.random.Generator) -> dict[str, list]:
    """The last feature becomes one that correlates `strength`, inside every speaker, with how much
    more often than its phones suggest an utterance is mispronounced."""
    rate = defaultdict(list)
    for u in (u for v in data.values() for u in v):
        for p, w in zip(u.phones, u.wrong, strict=True):
            rate[p].append(w)
    out = {}
    for part, some in data.items():
        z = np.array([u.wrong.mean() - np.mean([np.mean(rate[p]) for p in u.phones]) for u in some])
        who = np.array([u.speaker for u in some])
        for s in set(who):
            z[who == s] = (z[who == s] - z[who == s].mean()) / z[who == s].std()
        z = strength * z + np.sqrt(1 - strength**2) * rng.normal(size=len(z))
        out[part] = [replace(u, features=np.append(u.features[:-1], v))
                     for u, v in zip(some, z, strict=True)]  # fmt: skip
    return out


def power(data: dict[str, list], corpus: str) -> dict:
    def gains(d, columns) -> np.ndarray:
        test, full, base = [], [], []
        for a, b in pp.folds_of(d, corpus):
            test += b
            full.append(pp.probe(a, b, columns))
            base.append(pp.probe(a, b, None))
        x, y = (pp.auc_by_speaker(test, np.concatenate(v)) for v in (full, base))
        return np.array([x[s] - y[s] for s in x])

    rng, out = np.random.default_rng(pp.SEED), {}
    for strength in STRENGTHS:
        got: dict = {"all": [], "alone": []}
        for _ in range(DRAWS if strength < 1 else 1):
            d = plant(data, strength, rng)
            for name, columns in (("all", slice(0, 25)), ("alone", slice(24, 25))):
                got[name].append(p4.over_speakers(gains(d, columns)))
        out[str(strength)] = {k: {"mean_gain": float(np.mean([g["mean"] for g in v])),
                                  "share_of_draws_found": float(np.mean(
                                      [g["t_ci95"][0] > 0 for g in v]))}
                              for k, v in got.items()}  # fmt: skip
    return out


def room_noise(x: p4.Inputs, corpus: str) -> list[float]:
    """Speech RMS over noise RMS inside the silence when the nominal value is 10 dB: quantiles."""
    out = []
    for u in x.s.ctx["utts"][corpus][::2]:
        wav = u.wave()
        talk = pc.an.speech_samples(len(wav), u.segments)
        if (~talk).sum() < 800:
            continue
        noise = pc.noise_of("room", u, "", len(wav), [], x.pools[corpus][u.speaker]["wav"], pc.SEED)
        quiet, loud = pc.an._rms(noise[~talk]), pc.an._rms(noise[talk])
        out.append(10 + 20 * np.log10(loud / max(quiet, 1e-9)))
    return [float(q) for q in np.quantile(out, (0.05, 0.25, 0.5, 0.75, 0.95))]


def without_renormalising(rows: list[dict], kind: str) -> dict:
    """The planned test of noise in the silence, with the mean and spread of the clean utterance."""
    t = p4.Table(rows, kind)
    change = np.mean([t.auc(f"{n}/frozen") for n in p4.FROZEN], 0) - t.auc("clean")
    return p4.over_speakers(change, True)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--data-root", type=Path, required=True)
    root = a.parse_args().data_root
    data, rows, x = pp.read(root), p4.read_rows("population"), p4.Inputs(root, "cpu")
    out: dict = {}
    for c in p4.CORPORA:
        mine = [r for r in rows if r["corpus"] == c]
        some = {k: v for k, v in data.items() if v[0].key.startswith(c)}
        out[c] = {
            "detectors": {k: against_the_phone(mine, pp.folds_of(data, c), k) for k in p4.KINDS},
            "noise_in_silence_10db_without_renormalising": {
                k: without_renormalising(mine, k) for k in p4.KINDS
            },
            "probe_finds_a_planted_cue": power(some, c),
            "room_noise_in_the_silence_db_at_nominal_10_quantiles_5_25_50_75_95": room_noise(x, c),
        }
    write_json(p4.RESULTS / "exploratory.json", out)


if __name__ == "__main__":
    main()

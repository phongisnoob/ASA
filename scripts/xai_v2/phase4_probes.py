"""Phase 4, Task 3: can the recording conditions alone predict the labels, and do the detectors'
scores follow them? Plan: phase_4_plan.md. CPU only.

python -m scripts.xai_v2.phase4_probes --data-root D:/Project/ASA-platform
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.xai.adapters import SR, load_raw_wave, segments_from_m2, silence_intervals_from_m2
from scripts.xai_v2 import phase4_run as p4
from scripts.xai_v2.additive_noise import _rms, speech_samples
from scripts.xai_v2.phase0_baseline import write_json

SEED = 20261230
BANDS = (0, 250, 500, 1000, 2000, 3000, 4000, 6000, 8000)
SETS = {"silence_sound": slice(0, 10), "silence_duration": slice(10, 15),
        "speech_channel": slice(15, 25), "all": slice(0, 25)}  # fmt: skip
CONTROLS = 20


@dataclass
class Utterance:
    key: str
    speaker: str
    features: np.ndarray
    phones: list[str]
    wrong: np.ndarray


def spectrum(x: np.ndarray) -> np.ndarray:
    """dB of each band relative to the whole."""
    n = 512
    if len(x) < n:
        return np.full(len(BANDS) - 1, np.nan)
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[:: n // 2] * np.hanning(n)
    power = (np.abs(np.fft.rfft(frames)) ** 2).mean(0)
    hz = np.fft.rfftfreq(n, 1 / SR)
    band = [power[(hz >= a) & (hz < b)].sum() for a, b in zip(BANDS[:-1], BANDS[1:], strict=True)]
    return 10 * np.log10(np.array(band) / power.sum() + 1e-10)


def features(wav: np.ndarray, segments, silences) -> np.ndarray:
    """25 numbers per utterance that say nothing about how a phone was pronounced; NaN = unknown.
    The spectrum of the speech is not pure channel: it depends on the voice and the text too."""
    wav = wav.astype(np.float64)
    pieces = [wav[round((a + 0.02) * SR) : round((b - 0.02) * SR)]
              for a, b in silences if b - a >= 0.1]  # fmt: skip
    quiet = np.concatenate(pieces) if pieces else np.zeros(0)
    level = 20 * np.log10(_rms(quiet) + 1e-7) if len(quiet) else np.nan
    talk = wav[speech_samples(len(wav), segments)]
    loud = 20 * np.log10(_rms(talk) + 1e-7)
    end = len(wav) / SR
    first, last = segments[0].t_start, end - segments[-1].t_end
    total = sum(b - a for a, b in silences)
    return np.array([level, loud - level, *spectrum(quiet),
                     first, last, total - min(total, first + last), len(silences), end,
                     loud, 20 * np.log10(np.abs(wav).max() + 1e-7), *spectrum(talk)])  # fmt: skip


def read(root: Path) -> dict[str, list[Utterance]]:
    """Training and test partition of the DirectMD heads; 7c19bf8 is calibrated on the former."""
    from scripts.xai import run_xai_demo  # noqa: F401  puts the project modules on the path

    import ablate_single_encoder as ab  # isort: skip

    for name in ("VN_GOLD", "VN_M2", "EPADB_M2", "MANIFEST"):
        setattr(ab, name, root / getattr(ab, name).relative_to(ab.REPO))
    x = p4.Inputs(root, "cpu")
    wav_of = {f"{c}/{u.sid}": u.wav_path for c in p4.CORPORA for u in x.s.ctx["utts"][c]}
    with (root / "data/manifests/multi_dataset/unified_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        for r in p4.csv.DictReader(f):
            if r["split_role"] == "m4_calibration_dev" and r["dataset"] == "epadb":
                wav_of[f"epadb/{r['utterance_id']}"] = Path(r["audio_path"].replace("\\", "/"))
    out: dict[str, list[Utterance]] = {}
    for part, corpus, utts in (("epadb_train", "epadb", ab.load_epadb("m4_calibration_dev")),
                               ("epadb_test", "epadb", ab.load_epadb("test_epadb")),
                               ("l2arctic", "l2arctic", ab.load_vn())):  # fmt: skip
        out[part] = []
        for u in utts:
            segments = segments_from_m2(u["m2"])
            phone = {s.phone_index: s.phone for s in segments}
            gold = [(phone[i], label != "correct") for i, label in u["gold"] if i in phone]
            if not gold:
                continue
            key = f"{corpus}/{u['sample_id']}"
            wav = load_raw_wave(wav_of[key])
            out[part].append(Utterance(
                key, u["speaker"], features(wav, segments, silence_intervals_from_m2(u["m2"])),
                [p for p, _ in gold], np.array([w for _, w in gold])))  # fmt: skip
    return out


# ---- probes --------------------------------------------------------------------------------------


class Design:
    """Phone identity (one column each) next to scaled utterance features."""

    def __init__(self, train: list[Utterance], columns: slice | None, center: bool = False):
        self.columns, self.center = columns, center
        self.phones = sorted({p for u in train for p in u.phones})
        if columns is not None:
            x = np.stack([self.own(u, train) for u in train])
            self.fill = np.nan_to_num(np.nanmean(x, 0))
            self.scale = np.nanstd(x, 0) + 1e-9

    def own(self, u: Utterance, among: list[Utterance]) -> np.ndarray:
        x = u.features[self.columns]
        if self.center:  # only what varies inside a speaker
            x = x - np.nanmean(
                [v.features[self.columns] for v in among if v.speaker == u.speaker], 0
            )
        return x

    def matrix(self, some: list[Utterance]) -> np.ndarray:
        out = []
        for u in some:
            one = np.array([[p == q for q in self.phones] for p in u.phones], float)
            if self.columns is not None:
                x = self.own(u, some)
                x = np.where(np.isfinite(x), (x - self.fill) / self.scale, 0)
                one = np.hstack([one, np.tile(np.clip(x, -5, 5), (len(one), 1))])
            out.append(one)
        return np.concatenate(out)


def probe(train: list[Utterance], test: list[Utterance], columns: slice | None,
          center: bool = False) -> np.ndarray:  # fmt: skip
    from sklearn.linear_model import LogisticRegression

    d = Design(train, columns, center)
    m = LogisticRegression(C=0.1, max_iter=500)
    m.fit(d.matrix(train), np.concatenate([u.wrong for u in train]))
    return m.decision_function(d.matrix(test))


def auc_by_speaker(test: list[Utterance], score: np.ndarray) -> dict[str, float]:
    who = np.array([u.speaker for u in test for _ in u.phones])
    wrong = np.concatenate([u.wrong for u in test])
    return {s: p4.auc(score[who == s], wrong[who == s]) for s in sorted(set(who))}


def moved(some: list[Utterance], rng: np.random.Generator) -> list[Utterance]:
    """Control: every utterance gets the features of another utterance of the same speaker."""
    out = []
    for s in sorted({u.speaker for u in some}):
        mine = [u for u in some if u.speaker == s]
        for u, k in zip(mine, rng.permutation(len(mine)), strict=True):
            out.append(Utterance(u.key, s, mine[k].features, u.phones, u.wrong))
    return out


def folds_of(data: dict[str, list[Utterance]], corpus: str) -> list[tuple[list, list]]:
    """(train, test) without a common speaker, as the detectors were trained."""
    if corpus == "epadb":
        return [(data["epadb_train"], data["epadb_test"])]
    names = sorted({u.speaker for u in data["l2arctic"]})
    return [([u for u in data["l2arctic"] if u.speaker != s],
             [u for u in data["l2arctic"] if u.speaker == s]) for s in names]  # fmt: skip


def leave_one_out(some: list[Utterance]) -> list[tuple[list, list]]:
    return [([u for u in some if u.speaker != s], [u for u in some if u.speaker == s])
            for s in sorted({u.speaker for u in some})]  # fmt: skip


def inside_speakers(some: list[Utterance]) -> list[tuple[list, list]]:
    """Five folds of utterances; every speaker is on both sides, on purpose."""
    order = np.random.default_rng(SEED).permutation(len(some))
    return [([some[i] for i in order if i % 5 != k], [some[i] for i in order if i % 5 == k])
            for k in range(5)]  # fmt: skip


def gain(folds: list[tuple[list, list]], columns: slice, center: bool = False) -> dict:
    """AUC inside each test speaker of phone identity + features, minus phone identity alone."""

    def run(change=lambda x: x, columns: slice | None = columns) -> dict[str, float]:
        test, score = [], []
        for a, b in folds:
            b = change(b)
            test += b
            score.append(probe(change(a), b, columns, center))
        return auc_by_speaker(test, np.concatenate(score))

    phone, full = run(columns=None), run()
    names = list(phone)
    rng = np.random.default_rng(SEED)
    null = [np.mean([v - phone[s] for s, v in run(lambda x: moved(x, rng)).items()])
            for _ in range(CONTROLS)]  # fmt: skip
    return {"auc_phone_only": float(np.mean(list(phone.values()))),
            "gain": p4.over_speakers(np.array([full[s] - phone[s] for s in names])),
            "gain_with_features_of_another_utterance": {
                "mean": float(np.mean(null)), "largest": float(np.max(null))}}  # fmt: skip


def speaker_identity(some: list[Utterance], columns: slice) -> dict:
    """How well the features name the speaker of an unseen utterance of a known speaker."""
    from sklearn.linear_model import LogisticRegression

    hit = []
    for train, test in inside_speakers(some):
        d = Design(train, columns)
        x, y = (np.stack([np.where(np.isfinite(v := u.features[columns]),
                                   (v - d.fill) / d.scale, 0) for u in part])
                for part in (train, test))  # fmt: skip
        m = LogisticRegression(max_iter=1000).fit(x, [u.speaker for u in train])
        hit += list(m.predict(y) == np.array([u.speaker for u in test]))
    most = Counter(u.speaker for u in some).most_common(1)[0][1] / len(some)
    return {"accuracy": float(np.mean(hit)), "always_the_most_frequent_speaker": most}


def score_follows(rows: list[dict], some: list[Utterance], kind: str, columns: slice) -> dict:
    """Share of the variance of the detector's score that the features explain in speakers not
    used for the fit, after the mean of every phone x label cell is taken out."""
    from sklearn.linear_model import Ridge

    t = p4.Table(rows, kind)
    y = t.logit("clean").copy()
    cell = np.array([f"{p}|{w}" for p, w in zip(t.phone, t.wrong, strict=True)])
    ok = np.isfinite(y)
    for c in set(cell):
        k = ok & (cell == c)
        y[k] -= y[k].mean() if k.any() else 0
    by = {u.key: u.features[columns] for u in some}
    keys = sorted(set(t.utterance) & set(by))
    x = np.stack([by[k] for k in keys])
    target = np.array([y[ok & (t.utterance == k)].mean() if (ok & (t.utterance == k)).any() else 0
                       for k in keys])  # fmt: skip
    who = np.array([t.speaker[np.flatnonzero(t.utterance == k)[0]] for k in keys])
    guess, base = np.zeros(len(keys)), np.zeros(len(keys))
    for s in set(who):
        a, b = who != s, who == s
        mean, sd = np.nan_to_num(np.nanmean(x[a], 0)), np.nanstd(x[a], 0) + 1e-9
        z = np.clip(np.where(np.isfinite(x), (x - mean) / sd, 0), -5, 5)
        guess[b] = Ridge(alpha=10).fit(z[a], target[a]).predict(z[b])
        base[b] = target[a].mean()
    r2 = 1 - ((target - guess) ** 2).sum() / ((target - base) ** 2).sum()
    return {"utterances": len(keys), "r2_unseen_speakers": float(r2)}


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--data-root", type=Path, required=True)
    data = read(a.parse_args().data_root)
    split = {k: sorted({u.speaker for u in v}) for k, v in data.items()}
    if set(split["epadb_train"]) & set(split["epadb_test"]):
        raise SystemExit("A speaker is on both sides of the EpaDB split")
    keys = [u.key for v in data.values() for u in v]
    assert len(keys) == len(set(keys)), "an utterance is in two partitions"
    rows = p4.read_rows("population")
    out: dict = {"split": {k: {"speakers": len(split[k]), "utterances": len(v),
                               "phones": sum(len(u.phones) for u in v),
                               "error_rate_by_speaker": {s: float(np.mean(np.concatenate(
                                   [u.wrong for u in v if u.speaker == s]))) for s in split[k]}}
                           for k, v in data.items()}}  # fmt: skip
    for c in p4.CORPORA:
        test = data["epadb_test" if c == "epadb" else "l2arctic"]
        train = data["epadb_train" if c == "epadb" else "l2arctic"]
        mine = [r for r in rows if r["corpus"] == c]
        out[c] = {}
        for name, columns in SETS.items():
            out[c][name] = {
                "other_speakers": gain(folds_of(data, c), columns),
                "in_the_training_partition": gain(leave_one_out(train), columns),
                "inside_speakers": gain(inside_speakers(test), columns, center=True),
                "names_the_speaker": speaker_identity(test, columns),
                "score_follows": {k: score_follows(mine, test, k, columns) for k in p4.KINDS},
            }
            print(c, name, {k: round(v["gain"]["mean"], 4) for k, v in out[c][name].items()
                            if "gain" in v}, out[c][name]["names_the_speaker"],
                  out[c][name]["score_follows"], flush=True)  # fmt: skip
    write_json(p4.RESULTS / "nuisance_probes.json", out)


if __name__ == "__main__":
    main()

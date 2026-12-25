"""Can the correct / mispronounced label be predicted from silence alone? (02, section 7)

python scripts/xai/silence_probe.py      # -> docs/reports/xai_audit/results/silence_probe.json
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.xai import run_xai_demo as rd  # noqa: E402

SR, SEED, N_PERM, N_BOOT = 16000, 42, 200, 1000
ERODE_S, MIN_S, GATE_DB = 0.030, 0.100, 15.0
PENALTIES = (1e0, 1e1, 1e2, 1e3, 1e4)
SETS = {"acoustic": ("acoustic",), "duration": ("duration",), "both": ("acoustic", "duration"),
        "acoustic_raw": ("acoustic_raw",), "speech": ("speech",)}  # fmt: skip
PRIMARY = ("acoustic", "duration")
FEATURES = rd.CACHE / "silence_probe_features.npz"


# ---- features: one vector per utterance ----------------------------------------------------------


def frame_db(x: np.ndarray) -> np.ndarray:
    f = x[: len(x) // 320 * 320].reshape(-1, 320)
    return 10 * np.log10((f**2).mean(1) + 1e-12)


def silence_audio(wav: np.ndarray, sil: list, speech: list, strict: bool) -> np.ndarray:
    """The silence of one utterance, joined. strict: trimmed edges, no speech-level frames."""
    e = ERODE_S if strict else 0.0
    parts = [wav[round((a + e) * SR) : round((b - e) * SR)] for a, b in sil if b - a > 2 * e]
    if strict:
        ref = np.median(frame_db(np.concatenate([wav[round(a * SR) : round(b * SR)]
                                                 for a, b in speech])))  # fmt: skip
        parts = [p[: len(p) // 320 * 320].reshape(-1, 320)[frame_db(p) <= ref - GATE_DB].ravel()
                 for p in parts]  # fmt: skip
    return np.concatenate([np.zeros(0, np.float32), *parts])


def log_mel(x: np.ndarray) -> np.ndarray:
    import librosa

    m = librosa.feature.melspectrogram(y=x, sr=SR, n_fft=400, hop_length=160, n_mels=40)
    m = np.log(m + 1e-10)
    return np.concatenate([[10 * np.log10((x**2).mean() + 1e-12)], m.mean(1), m.std(1)])


def durations(sil: list, segs: list) -> list[float]:
    first, last = segs[0].t_start, segs[-1].t_end
    lead = sum(b - a for a, b in sil if b <= first + 1e-6)
    trail = sum(b - a for a, b in sil if a >= last - 1e-6)
    inner = [b - a for a, b in sil if b > first + 1e-6 and a < last - 1e-6]
    return [lead + trail + sum(inner), lead, trail, max(inner, default=0.0), len(inner)]


def load(name: str) -> list[dict]:
    import ablate_single_encoder as ab

    return ab.load_vn() if name == "l2arctic" else ab.load_epadb(name)


def build_features() -> dict:
    import ablate_single_encoder as ab
    import tier2_report as tr

    from scripts.xai import adapters as ad

    audio = {r["utterance_id"]: Path(r["audio_path"]) for r in tr.read_csv(rd.MANIFEST)
             if r["dataset"] == "epadb"}  # fmt: skip
    trunk = ad.XLSRTrunk.load(rd.XLSR)

    def embed(x: np.ndarray) -> np.ndarray:
        """Computed until two runs agree: this GPU rarely returns a wrong result silently."""
        prev = None
        for _ in range(5):
            trunk._cache.clear()
            trunk._cache_bytes = 0
            h = trunk.hidden(x[None])[0].mean(0).cpu().numpy()
            if prev is not None and np.allclose(h, prev, atol=1e-3):
                return h
            prev = h
        raise SystemExit("GPU results do not agree")

    out: dict = {}
    for name in ("l2arctic", "m4_calibration_dev", "test_epadb"):
        utts = {u["sample_id"]: u for u in load(name)}
        ex = ab.md_examples(list(utts.values()))
        cols: dict = {k: [] for k in ("sid", "speaker", "duration", "acoustic", "acoustic_raw",
                                      "speech", "seconds")}  # fmt: skip
        utt, phone, y = [], [], []
        for k, e in enumerate(ex):
            sid, m2 = e["sample_id"], utts[e["sample_id"]]["m2"]
            segs, sil = ad.segments_from_m2(m2), ad.silence_intervals_from_m2(m2)
            wav = ad.load_raw_wave(rd.VN_WAV / f"{sid}.wav" if name == "l2arctic" else audio[sid])
            for key, strict in (("acoustic", True), ("acoustic_raw", False)):
                x = silence_audio(wav, sil, [(s.t_start, s.t_end) for s in segs], strict)
                ok = len(x) >= MIN_S * SR
                cols[key].append(np.concatenate([log_mel(x), embed(x)]) if ok
                                 else np.full(81 + 1024, np.nan))  # fmt: skip
                if strict:
                    cols["seconds"].append(len(x) / SR)
            cols["duration"].append(durations(sil, segs))
            cols["speech"].append(np.concatenate([e["x"][a:b] for a, b in e["seg"]]).mean(0))
            cols["sid"].append(sid)
            cols["speaker"].append(e["speaker"].split(":")[-1])
            utt += [k] * len(e["y"])
            phone += e["phone"].tolist()
            y += e["y"].tolist()
        out |= {f"{name}/{k}": np.array(v) for k, v in cols.items()}
        out |= {f"{name}/utt": np.array(utt), f"{name}/phone": np.array(phone),
                f"{name}/y": np.array(y, float)}  # fmt: skip
        print(name, len(ex), "utterances,", len(y), "phones", flush=True)
    np.savez_compressed(FEATURES, **out)
    return out


# ---- probe ---------------------------------------------------------------------------------------


def fit(Z: np.ndarray, utt, y, offset, lam: float) -> tuple[np.ndarray, float]:
    """L2 logistic regression with an offset; the features are constant within an utterance."""

    def loss(t):
        s = offset + (Z @ t[:-1])[utt] + t[-1]
        r = np.bincount(utt, 1 / (1 + np.exp(-s)) - y, len(Z))
        return ((np.logaddexp(0, s) - y * s).sum() + lam / 2 * t[:-1] @ t[:-1],
                np.append(Z.T @ r + lam * t[:-1], r.sum()))  # fmt: skip

    t = minimize(loss, np.zeros(Z.shape[1] + 1), jac=True, method="L-BFGS-B",
                 options={"maxiter": 200}).x  # fmt: skip
    return t[:-1], t[-1]


def standardise(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale by the train set, fill missing silence with its mean, rotate to at most n dims."""
    mean, std = np.nanmean(train, 0), np.nanstd(train, 0)
    f = lambda a: np.nan_to_num((a - mean) / np.where(std > 1e-8, std, 1)) / np.sqrt(a.shape[1])  # noqa: E731
    a, b = f(train), f(test)
    if a.shape[1] <= 32:
        return a, b
    v = np.linalg.svd(a, full_matrices=False)[2]
    return a @ v.T, b @ v.T


def phone_offset(phone, y, on) -> np.ndarray:
    """Smoothed log-odds of an error per canonical phone, learned on (phone, y), minus the overall
    log-odds."""
    n, k, p = np.bincount(phone, minlength=64), np.bincount(phone, y, 64), y.mean()
    q = (k + 5 * p) / (n + 5)
    return np.log(q / (1 - q))[on] - np.log(p / (1 - p))


def speaker_offset(d: dict) -> np.ndarray:
    """Overall log-odds of an error of each phone's speaker (constant inside a speaker, so it never
    changes the within-speaker AUC; it only keeps speaker differences out of the weights)."""
    out, spk = np.zeros(len(d["y"])), d["speaker"][d["utt"]]
    for k in np.unique(spk):
        p = (d["y"][spk == k].sum() + 0.5) / ((spk == k).sum() + 1)
        out[spk == k] = np.log(p / (1 - p))
    return out


def centred(d: dict) -> np.ndarray:
    """Features minus their mean over the utterances of the same speaker (no labels used)."""
    X = d["X"].astype(float)
    for k in np.unique(d["speaker"]):
        X[d["speaker"] == k] -= np.nanmean(X[d["speaker"] == k], 0)
    return X


def subset(d: dict, keep: np.ndarray) -> dict:
    """The utterances in the boolean mask, with phones re-indexed."""
    new, m = np.cumsum(keep) - 1, keep[d["utt"]]
    return {"X": d["X"][keep], "speaker": d["speaker"][keep], "utt": new[d["utt"][m]],
            "phone": d["phone"][m], "y": d["y"][m]}  # fmt: skip


def train_predict(tr: dict, te: dict, with_phone: bool) -> np.ndarray:
    """Phone-level scores of `te`; the penalty is chosen by speaker folds inside `tr`."""

    def run(a: dict, b: dict, lams) -> list[np.ndarray]:
        za, zb = standardise(centred(a), centred(b))
        oa, ob = speaker_offset(a), speaker_offset(b)
        if with_phone:
            oa = oa + phone_offset(a["phone"], a["y"], a["phone"])
            ob = ob + phone_offset(a["phone"], a["y"], b["phone"])
        out = []
        for lam in lams:
            w, c = fit(za, a["utt"], a["y"], oa, lam)
            out.append(ob + (zb @ w)[b["utt"]] + c)
        return out

    speakers = np.unique(tr["speaker"])
    nll = np.zeros(len(PENALTIES))
    for held in np.array_split(speakers, min(5, len(speakers))):
        m = np.isin(tr["speaker"], held)
        b = subset(tr, m)
        for i, s in enumerate(run(subset(tr, ~m), b, PENALTIES)):
            nll[i] += (np.logaddexp(0, s) - b["y"] * s).sum()
    return run(tr, te, [PENALTIES[int(nll.argmin())]])[0]


def probe(folds: list[tuple[dict, dict]], with_phone: bool = False) -> list[np.ndarray]:
    return [train_predict(a, b, with_phone) for a, b in folds]


def auc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = y.sum()
    n0 = len(y) - n1
    return (rankdata(s)[y > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def macro_auc(folds: list, scores: list[np.ndarray]) -> float:
    """Mean over test speakers of the AUC inside that speaker."""
    out = []
    for (_, te), s in zip(folds, scores, strict=True):
        spk = te["speaker"][te["utt"]]
        out += [auc(te["y"][spk == k], s[spk == k]) for k in np.unique(spk)]
    return float(np.nanmean(out))


def bootstrap(folds: list, score_lists: list[list[np.ndarray]]) -> np.ndarray:
    """[N_BOOT, len(score_lists)] macro AUCs; utterances are redrawn inside each speaker."""
    rng, cells = np.random.default_rng(SEED), []
    for f, (_, te) in enumerate(folds):
        rows = [np.flatnonzero(te["utt"] == u) for u in range(len(te["X"]))]
        cells += [(f, [rows[u] for u in np.flatnonzero(te["speaker"] == k)])
                  for k in np.unique(te["speaker"])]  # fmt: skip
    out = np.zeros((N_BOOT, len(score_lists)))
    for b in range(N_BOOT):
        per = []
        for f, rows in cells:
            i = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
            per.append([auc(folds[f][1]["y"][i], s[f][i]) for s in score_lists])
        out[b] = np.nanmean(per, 0)
    return out


def make_folds(feats: dict, corpus: str, feature_set: str, perm_seed: int | None = None) -> list:
    def data(name: str) -> dict:
        d = {k: feats[f"{name}/{k}"] for k in ("speaker", "utt", "phone", "y")}
        X = np.concatenate([feats[f"{name}/{k}"] for k in SETS[feature_set]], 1)
        if perm_seed is not None:  # break the silence-label link inside each speaker
            rng, order = np.random.default_rng([SEED, perm_seed]), np.arange(len(X))
            for k in np.unique(d["speaker"]):
                i = np.flatnonzero(d["speaker"] == k)
                order[i] = rng.permutation(i)
            X = X[order]
        return d | {"X": X}

    if corpus == "epadb":
        return [(data("m4_calibration_dev"), data("test_epadb"))]
    d = data("l2arctic")
    return [(subset(d, d["speaker"] != k), subset(d, d["speaker"] == k))
            for k in np.unique(d["speaker"])]  # fmt: skip


@lru_cache(maxsize=1)
def features() -> dict:
    return dict(np.load(FEATURES))


def null_auc(job: tuple) -> float:
    corpus, feature_set, k = job
    folds = make_folds(features(), corpus, feature_set, k)
    return macro_auc(folds, probe(folds))


def cell(point: float, draws: np.ndarray) -> dict:
    return {"point": point, "ci95": np.percentile(draws, [2.5, 97.5]).tolist()}


def observed(job: tuple) -> dict:
    corpus, feature_set = job
    folds = make_folds(features(), corpus, feature_set)
    alone, joint = probe(folds), probe(folds, with_phone=True)
    prior = [phone_offset(a["phone"], a["y"], b["phone"]) for a, b in folds]
    rate = [(np.bincount(b["utt"], b["y"]) / np.bincount(b["utt"]))[b["utt"]] for _, b in folds]
    draws = bootstrap(folds, [alone, joint, prior])
    point = [macro_auc(folds, s) for s in (alone, joint, prior)]
    te = [b for _, b in folds]
    return {"auc": cell(point[0], draws[:, 0]), "auc_phone_only": cell(point[2], draws[:, 2]),
            "auc_phone_plus_silence": cell(point[1], draws[:, 1]),
            "gain_over_phone": cell(point[1] - point[2], draws[:, 1] - draws[:, 2]),
            "auc_ceiling_utterance_score": macro_auc(folds, rate),
            "missing_share": float(np.mean(np.concatenate([np.isnan(b["X"]).any(1) for b in te]))),
            "n_phones": sum(len(b["y"]) for b in te), "n_utterances": sum(len(b["X"]) for b in te),
            "n_speakers": len(np.unique(np.concatenate([b["speaker"] for b in te])))}  # fmt: skip


def verdict(c: dict) -> str:
    if c["p_holm"] < 0.05:
        return "signal" if c["auc"]["point"] >= 0.55 else "weak_signal"
    return "negligible" if c["auc"]["ci95"][1] < 0.55 else "inconclusive"


def main() -> None:
    if not FEATURES.is_file():
        build_features()
    cells = [(c, s) for c in rd.CORPORA for s in SETS]
    jobs = [(c, s, k) for c, s in cells for k in range(N_PERM)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 4)) as pool:
        obs = pool.map(observed, cells)
        null = np.array(list(pool.map(null_auc, jobs, chunksize=10))).reshape(len(cells), N_PERM)
        res: dict = {c: {} for c in rd.CORPORA}
        for (c, s), r, n in zip(cells, obs, null, strict=True):
            r["p_perm"] = (1 + int((n >= r["auc"]["point"]).sum())) / (1 + N_PERM)
            r["null_mean"], r["null_p95"] = float(n.mean()), float(np.percentile(n, 95))
            res[c][s] = r
    primary = sorted((res[c][s] for c in rd.CORPORA for s in PRIMARY), key=lambda r: r["p_perm"])
    worst = 0.0
    for i, r in enumerate(primary):  # Holm
        worst = max(worst, min(1.0, r["p_perm"] * (len(primary) - i)))
        r["p_holm"] = worst
        r["verdict"] = verdict(r)
    rd.dump(rd.REPO / "docs/reports/xai_audit/results/silence_probe.json",
            {"seed": SEED, "n_permutations": N_PERM, "n_bootstrap": N_BOOT,
             "corpora": res})  # fmt: skip
    for c, s in cells:
        r = res[c][s]
        gain, top = r["gain_over_phone"], r["auc_ceiling_utterance_score"]
        print(f"{c:9}{s:13} AUC {r['auc']['point']:.3f} {np.round(r['auc']['ci95'], 3)} "
              f"p={r['p_perm']:.3f} null {r['null_mean']:.3f} gain {gain['point']:+.4f} "
              f"{np.round(gain['ci95'], 4)} ceiling {top:.3f} "
              f"missing {r['missing_share']:.2f} {r.get('verdict', '')}")  # fmt: skip


if __name__ == "__main__":
    main()

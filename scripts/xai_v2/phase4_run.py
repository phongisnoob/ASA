"""Phase 4: both detectors on all test phones under noise, reverberation and narrow bands.
Plan: phase_4_plan.md.

python -m scripts.xai_v2.phase4_run score     --data-root D:/Project/ASA-platform [--limit N]
python -m scripts.xai_v2.phase4_run local     --data-root D:/Project/ASA-platform [--limit N]
python -m scripts.xai_v2.phase4_run aggregate --data-root D:/Project/ASA-platform
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from scipy.stats import t as student

from scripts.xai.adapters import SR
from scripts.xai_v2 import additive_noise as an
from scripts.xai_v2 import phase1_run as run
from scripts.xai_v2 import phase1_stats as st
from scripts.xai_v2 import phase3_groups as gr
from scripts.xai_v2 import phase3_run as p3
from scripts.xai_v2 import phase4_conditions as pc
from scripts.xai_v2.phase0_baseline import OUT, REPO, write_json
from scripts.xai_v2.phase2_tokens import GROUPS, group

WORK, RESULTS = REPO / ".tmp/xai_v2/phase4", OUT / "phase_4"
CORPORA, KINDS = ("epadb", "l2arctic"), run.KINDS
HEAD_SEEDS = tuple(f"true_s{s}" for s in (42, 52, 62, 72, 82))
CHUNK, BOOTSTRAP = 8, 500
FROZEN = tuple(f"{k}/silence_only/10" for k in pc.NOISES)  # once more without renormalising
# family of the plan: mean over the conditions of each entry
PRIMARY = {
    "noise_in_silence_10db": FROZEN,
    "noise_everywhere_10db": tuple(f"{k}/full/10" for k in pc.NOISES),
    "reverberation_0.6s": ("reverb/0.6",),
    "telephone": ("telephone",),
}


class Inputs:
    def __init__(self, root: Path, device: str):
        self.s = run.Session(root, device)
        csv.field_size_limit(10**8)
        self.text: dict[str, str] = {}
        self.talk: dict[str, list[an.Talk]] = {c: [] for c in CORPORA}
        with (root / "data/manifests/multi_dataset/unified_manifest.csv").open(
            encoding="utf-8", newline=""
        ) as f:
            for r in csv.DictReader(f):
                if r["dataset"] not in CORPORA:
                    continue
                prompt = " ".join(r["text"].lower().split())
                self.text[r["utterance_id"]] = prompt
                if r["split_role"] == "m3_stage1_train":  # no test and no calibration voice
                    path = Path(r["audio_path"].replace("\\", "/"))
                    self.talk[r["dataset"]].append(
                        an.Talk(r["utterance_id"], r["speaker_id"], prompt, path)
                    )
        self.pools = {c: self.s.rd.make_donors(self.s.ctx["utts"][c], set()) for c in CORPORA}

    def noises(self, u, n: int, seed: int) -> dict[str, np.ndarray]:
        pool = self.pools[u.corpus][u.speaker]["wav"]
        prompt = self.text.get(u.sid, "")
        return {k: pc.noise_of(k, u, prompt, n, self.talk[u.corpus], pool, seed)
                for k in pc.NOISES}  # fmt: skip


def fingerprint() -> str:
    """Changes with the conditions, the noise and the groups, and with nothing else: after a change of
    the models, the data or the scoring code, move the old records away by hand."""
    code = [Path(str(m.__file__)).read_bytes() for m in (pc, an, gr)]
    return hashlib.sha256(b"".join(code)).hexdigest()[:12]


def finished(path: Path) -> set[str]:
    """Keys on file. A last line cut off by a crash is removed, so its utterance is scored again."""
    if not path.is_file():
        return set()
    whole = path.read_bytes()
    if not whole.endswith(b"\n"):
        path.write_bytes(whole[: whole.rfind(b"\n") + 1])
    return {json.loads(x)["key"] for x in path.read_text(encoding="utf-8").splitlines()}


def predict(models: dict, waves: np.ndarray, u, only: list[int], stats=None) -> dict:
    """{model: {"logit" | "op1" | "op2": [wave, phone]}}; both models share one encoder pass."""
    got: dict = defaultdict(lambda: defaultdict(list))
    for a in range(0, len(waves), CHUNK):
        part = waves[a : a + CHUNK]
        for name, m in models.items():
            r = m.predict_all(part, u.segments, stats, only)
            got[name]["logit"].append(r["logit"])
            if name in KINDS:
                got[name]["op1"].append(r["decision_op1"])
                got[name]["op2"].append(r["decision_op2"])
    return {m: {k: np.concatenate(v) for k, v in d.items()} for m, d in got.items()}


def pack(result: dict, names: list[str]) -> dict:
    out: dict = {}
    for m, d in result.items():
        out[m] = {k: {n: [round(float(x), 5) if k == "logit" else int(x) for x in row]
                      for n, row in zip(names, v, strict=True)} for k, v in d.items()}  # fmt: skip
    return out


def heads_of(s: run.Session, models: dict, fold: str) -> dict:
    """The two detectors and five DirectMD heads that differ in their training seed only."""
    import torch

    from asa_m3.single_encoder import DirectMDHead
    from scripts.xai.adapters import MDDExplainableModel

    out = {k: models[fold, k] for k in KINDS}
    for name in HEAD_SEEDS:
        saved = torch.load(run.WORK / f"heads/{fold}_{name}.pt", weights_only=True)
        head = DirectMDHead()
        head.load_state_dict(saved["state_dict"])
        out[name] = MDDExplainableModel(out["directmd"].trunk, "directmd", head)
    return out


def score(root: Path, limit: int | None, local: bool) -> None:
    import torch

    x = Inputs(root, "cuda")
    s = x.s
    loaded = s.rd.load_models(list(CORPORA), list(KINDS), "cuda")
    WORK.mkdir(parents=True, exist_ok=True)
    stem = ("local" if local else "population") + ("_pilot" if limit else "")
    path = WORK / f"{stem}_{fingerprint()}.jsonl"
    done, start, n = finished(path), time.time(), 0
    for c in CORPORA:
        utts = {u.sid: u for u in s.ctx["utts"][c]}
        wanted: dict[str, list[int]] = {}
        if local:
            for _, sid, *both in p3.sample_of(s, c)[0]:
                wanted[sid] = both
        else:
            wanted = {sid: sorted(u.phones) for sid, u in utts.items()}
        heads: dict = {}
        for sid, only in list(wanted.items())[:limit]:
            if f"{c}/{sid}" in done:
                continue
            u = utts[sid]
            fold = s.rd.fold_of(c, u.speaker)
            if fold not in heads:
                heads = {fold: heads_of(s, loaded, fold)}
            wav = u.wave()
            noises = x.noises(u, len(wav), pc.SEED)
            old = [-u.phones[i]["linear_l18"]["log_margin"] for i in only]
            row = {"key": f"{c}/{sid}", "corpus": c, "speaker": u.speaker, "only": only,
                   "phone": [u.segments[i].phone for i in only],
                   "label": [u.phones[i]["label"] for i in only], "published": old}  # fmt: skip
            two = {k: heads[fold][k] for k in KINDS}
            if local:
                row["scores"], row["local_snr"] = {}, {}
                for i in only:
                    near = gr.groups_of(u.segments, i, u.silences, len(wav) / SR)["near"]
                    waves, row["local_snr"][str(i)] = pc.local_conditions(wav, u, i, noises, near)
                    waves = {"clean": wav} | waves
                    got = predict(two, np.stack(list(waves.values())), u, [i])
                    row["scores"][str(i)] = pack(got, list(waves))
            else:
                waves = pc.utterance_conditions(wav, u, noises, x.noises(u, len(wav), pc.SEED + 1))
                got = predict(heads[fold], np.stack(list(waves.values())), u, only)
                row["scores"] = pack(got, list(waves))
                trunk = two["directmd"].trunk  # now the clean wave alone, without the cache
                trunk._cache.clear()
                trunk._cache_bytes = 0
                again = predict(two, wav[None], u, only)
                stats = (float(wav.mean()), float(wav.std()))
                frozen = predict(two, np.stack([waves[k] for k in FROZEN]), u, only, stats)
                for m in KINDS:
                    for k, v in pack({m: again[m]}, ["clean_again"])[m].items():
                        row["scores"][m][k] |= v
                    for k, v in pack({m: frozen[m]}, [f"{f}/frozen" for f in FROZEN])[m].items():
                        row["scores"][m][k] |= v
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            n += 1
            if n % 25 == 0:
                print(c, n, f"utterances, {(time.time() - start) / n:.2f} s each", flush=True)
                torch.cuda.empty_cache()
    print("done", path.name, f"{time.time() - start:.0f} s")


# ---- statistics ----------------------------------------------------------------------------------


def auc(score: np.ndarray, wrong: np.ndarray) -> float:
    n1, n0 = int(wrong.sum()), int((~wrong).sum())
    if not n1 or not n0:
        return st.NAN
    return float((rankdata(score)[wrong].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


class Table:
    """All phones of a corpus that the detector can score: one row per phone, one column per
    condition. 7c19bf8 has no score for a few phones that hold no frame centre (M4 skips them), in
    every condition alike and in the published results too."""

    def __init__(self, rows: list[dict], model: str):
        self.speaker = np.array([r["speaker"] for r in rows for _ in r["only"]])
        self.utterance = np.array([r["key"] for r in rows for _ in r["only"]])
        self.phone = np.array([p for r in rows for p in r["phone"]])
        self.label = np.array([x for r in rows for x in r["label"]])
        self.published = np.array([x for r in rows for x in r["published"]])
        self.wrong = self.label != "correct"
        have = rows[0]["scores"][model]
        self.get = {k: {n: np.array([v for r in rows for v in r["scores"][model][k][n]])
                        for n in have[k]} for k in have}  # fmt: skip
        ok = np.isfinite(self.get["logit"]["clean"])
        self.without_score = int((~ok).sum())
        for name in ("speaker", "utterance", "phone", "label", "published", "wrong"):
            setattr(self, name, getattr(self, name)[ok])
        self.get = {k: {n: v[ok] for n, v in x.items()} for k, x in self.get.items()}
        self.names = sorted(set(self.speaker))
        self.of = {s: np.flatnonzero(self.speaker == s) for s in self.names}

    def logit(self, name: str) -> np.ndarray:
        return self.get["logit"][name]

    def auc(self, name: str) -> np.ndarray:
        x = self.logit(name)
        return np.array([auc(x[k], self.wrong[k]) for k in self.of.values()])

    def rate(self, flags: np.ndarray, where: np.ndarray) -> np.ndarray:
        """Per speaker, the share of `flags` among `where`."""
        return np.array([flags[k][where[k]].mean() if where[k].any() else st.NAN
                         for k in self.of.values()])  # fmt: skip


def over_speakers(v: np.ndarray, test: bool = False) -> dict:
    ok = v[np.isfinite(v)]
    out: dict = {"n_speakers": len(ok), "mean": float(ok.mean()), "worst_and_best":
                 [float(ok.min()), float(ok.max())], "speakers": v.tolist()}  # fmt: skip
    if len(ok) > 1:
        half = student.ppf(0.975, len(ok) - 1) * ok.std(ddof=1) / np.sqrt(len(ok))
        out["t_ci95"] = [float(ok.mean() - half), float(ok.mean() + half)]
    if test:
        out["p"] = st.sign_flip_p(ok)
    return out


def bootstrap(t: Table, names: tuple[str, ...], reference: str) -> list[float]:
    """95% interval of the mean change of AUC over utterances drawn inside each speaker."""
    rng, draws = np.random.default_rng(pc.SEED), []
    ids = {s: [np.flatnonzero(t.utterance == u) for u in sorted(set(t.utterance[k]))]
           for s, k in t.of.items()}  # fmt: skip
    x = [t.logit(n) for n in names]
    base = t.logit(reference)
    for _ in range(BOOTSTRAP):
        change = []
        for s in t.names:
            pick = rng.integers(0, len(ids[s]), len(ids[s]))
            k = np.concatenate([ids[s][i] for i in pick])
            change.append(np.mean([auc(y[k], t.wrong[k]) for y in x]) - auc(base[k], t.wrong[k]))
        draws.append(np.nanmean(change))
    return [float(q) for q in np.quantile(draws, (0.025, 0.975))]


def of_condition(t: Table, name: str) -> dict:
    """Everything of one condition against the clean wave, averaged over speakers."""
    d = np.abs(t.logit(name) - t.logit("clean"))
    d = d[np.isfinite(d)]
    out: dict = {"auc": over_speakers(t.auc(name)),
                 "auc_change": over_speakers(t.auc(name) - t.auc("clean")),
                 "abs_logit_change": {"mean": float(d.mean()), "median": float(np.median(d)),
                                      "p95": float(np.quantile(d, 0.95))}}  # fmt: skip
    for op in ("op1", "op2"):
        now, was = t.get[op][name].astype(bool), t.get[op]["clean"].astype(bool)
        right = ~t.wrong
        out[op] = {
            "false_rejection": over_speakers(t.rate(now, right)),
            "error_recall": over_speakers(t.rate(now, t.wrong)),
            "false_rejection_change": over_speakers(t.rate(now, right) - t.rate(was, right)),
            "error_recall_change": over_speakers(t.rate(now, t.wrong) - t.rate(was, t.wrong)),
            "decisions_changed": over_speakers(t.rate(now != was, np.ones_like(was))),
            "accepted_to_flagged": float((now & ~was).mean()),
            "flagged_to_accepted": float((was & ~now).mean()),
        }
    return out


def breakdown(t: Table, name: str) -> dict:
    out = {}
    kind = np.array([group(p) for p in t.phone])
    d = t.logit(name) - t.logit("clean")
    now, was = t.get["op1"][name].astype(bool), t.get["op1"]["clean"].astype(bool)
    for title, k in [(g, kind == g) for g in GROUPS] + [
        (x, t.label == x) for x in ("correct", "substitution", "deletion")
    ]:
        k = k & np.isfinite(d)
        if k.any():
            out[title] = {"phones": int(k.sum()), "mean_logit_change": float(d[k].mean()),
                          "flagged_clean": float(was[k].mean()),
                          "flagged_now": float(now[k].mean()),
                          "decisions_changed": float((now != was)[k].mean())}  # fmt: skip
    return out


def of_model(rows: list[dict], kind: str, test: bool) -> dict:
    t = Table(rows, kind)
    names = [n for n in t.get["logit"] if n != "clean"]
    rerun = np.abs(t.logit("clean_again") - t.logit("clean"))
    primary = {}
    for title, conditions in PRIMARY.items():
        v = np.mean([t.auc(n) for n in conditions], 0) - t.auc("clean")
        primary[title] = over_speakers(v, test) | {
            "utterance_ci95": bootstrap(t, conditions, "clean")
        }
    return {
        "phones": len(t.wrong), "errors": int(t.wrong.sum()),
        "phones_without_a_score": t.without_score,
        "max_rerun_difference": float(np.nanmax(rerun)),
        "max_difference_from_published_logit":
            float(np.nanmax(np.abs(t.logit("clean") - t.published))) if kind == "linear_l18"
            else None,
        "clean": of_condition(t, "clean"),
        "primary": primary,
        "conditions": {n: of_condition(t, n) for n in names},
        "breakdown": {n: breakdown(t, n) for n in dict.fromkeys(sum(PRIMARY.values(), ()))},
    }  # fmt: skip


def seeds_of(rows: list[dict]) -> dict:
    """AUC change of five heads trained with other seeds (scores only, they have no thresholds)."""
    out: dict = {}
    for name in HEAD_SEEDS:
        t = Table(rows, name)
        out[name] = {"clean_auc": float(np.nanmean(t.auc("clean")))} | {
            k: float(np.nanmean(np.mean([t.auc(n) for n in v], 0) - t.auc("clean")))
            for k, v in PRIMARY.items()
        }
    return out


def of_local(rows: list[dict], kind: str) -> dict:
    """Noise in the target phone only or near it only, on the Phase 3 sample. Separation = score of
    the mispronounced phone minus score of the correct phone of the same utterance."""
    out: dict = {}
    names = [n for n in next(iter(rows[0]["scores"].values()))[kind]["logit"] if n != "clean"]
    for scope in ("target", "near"):
        for snr in pc.SNRS:
            some = [n for n in names if n.split("/")[1:] == [scope, str(snr)]]
            size, change, flip = [], [], []
            for r in rows:
                x = [r["scores"][str(i)][kind] for i in r["only"]]
                d = [[p["logit"][n][0] - p["logit"]["clean"][0] for n in some] for p in x]
                f = [[p["op1"][n][0] != p["op1"]["clean"][0] for n in some] for p in x]
                size.append((r["speaker"], float(np.mean(np.abs(d)))))
                change.append((r["speaker"], float(np.mean(d[0]) - np.mean(d[1]))))
                flip.append((r["speaker"], float(np.mean(f))))
            out[f"{scope}/{snr}"] = {"abs_logit_change": st.summary(size),
                                     "separation_change": st.summary(change),
                                     "decisions_changed": st.summary(flip)}  # fmt: skip
    return out


def read_rows(stem: str) -> list[dict]:
    path = WORK / f"{stem}_{fingerprint()}.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def with_corrected_reverb(rows: list[dict], corrected: list[dict]) -> list[dict]:
    """The records of phase4_reverb.py take the place of reverb/*; the first ones, with the
    low-frequency artefact, stay under artefact_reverb/*."""
    new = {r["key"]: r["scores"] for r in corrected}
    if len(new) != len(corrected) or sorted(new) != sorted(r["key"] for r in rows):
        raise SystemExit("The corrected reverberation is not complete")
    for r in rows:
        for model, columns in r["scores"].items():
            for name, x in columns.items():
                for k in [k for k in x if k.startswith("reverb/")]:
                    x[f"artefact_{k}"] = x[k]
                    x[k] = new[r["key"]][model][name][k]
    return rows


def aggregate(root: Path) -> None:
    from scripts.xai_v2 import phase4_reverb

    s = run.Session(root, "cpu")
    corrected = phase4_reverb.records().read_text(encoding="utf-8").splitlines()
    rows = with_corrected_reverb(read_rows("population"), [json.loads(x) for x in corrected])
    local = read_rows("local")
    out: dict = {"primary": {k: list(v) for k, v in PRIMARY.items()}, "corpora": {}}
    seeds: dict = {}
    for c in CORPORA:
        mine, near = ([r for r in x if r["corpus"] == c] for x in (rows, local))
        if sorted(r["key"] for r in mine) != sorted(f"{c}/{u.sid}" for u in s.ctx["utts"][c]):
            raise SystemExit(f"{c}: the records are not the whole test partition")
        if len(near) != len(p3.sample_of(s, c)[0]):
            raise SystemExit(f"{c}: the records of the local noise are not complete")
        snr = [v for r in near for d in r["local_snr"].values() for k, v in d.items()
               if k.endswith("/10")]  # fmt: skip
        out["corpora"][c] = {
            "utterances": len(mine),
            "snr_inside_the_target_at_10_db_quartiles":
                [float(q) for q in np.quantile(snr, (0.25, 0.5, 0.75))],
            "models": {k: of_model(mine, k, c == "epadb") for k in KINDS},
            "local_noise": {k: of_local(near, k) for k in KINDS},
        }  # fmt: skip
        seeds[c] = seeds_of(mine)
    m = out["corpora"]["epadb"]["models"]
    out["holm"] = st.holm({f"{h}_{k}": m[k]["primary"][h]["p"] for h in PRIMARY for k in KINDS})
    write_json(RESULTS / "robustness.json", out)
    write_json(RESULTS / "head_seeds.json", seeds)
    with (RESULTS / "per_condition.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["corpus", "model", "condition", "auc", "auc_change", "change_ci_low",
                    "change_ci_high", "frr_op1", "recall_op1", "frr_op2", "recall_op2",
                    "flips_op1", "median_abs_logit", "p95_abs_logit"])  # fmt: skip
        for c, d in out["corpora"].items():
            for k, v in d["models"].items():
                for n, r in ({"clean": v["clean"]} | v["conditions"]).items():
                    w.writerow([c, k, n] + [f"{x:.5f}" for x in (
                        r["auc"]["mean"], r["auc_change"]["mean"], *r["auc_change"]["t_ci95"],
                        r["op1"]["false_rejection"]["mean"], r["op1"]["error_recall"]["mean"],
                        r["op2"]["false_rejection"]["mean"], r["op2"]["error_recall"]["mean"],
                        r["op1"]["decisions_changed"]["mean"], r["abs_logit_change"]["median"],
                        r["abs_logit_change"]["p95"])])  # fmt: skip


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=("score", "local", "aggregate"))
    a.add_argument("--data-root", type=Path, required=True)
    a.add_argument("--limit", type=int, help="pilot: utterances per corpus")
    o = a.parse_args()
    if o.step == "aggregate":
        aggregate(o.data_root)
    else:
        score(o.data_root, o.limit, o.step == "local")


if __name__ == "__main__":
    main()

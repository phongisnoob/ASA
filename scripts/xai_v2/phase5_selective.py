"""Phase 5: does evidence from interventions help a detector to know when it is wrong?
An offline study on EpaDB; nothing here changes M4. Plan: phase_5_plan.md.

python -m scripts.xai_v2.phase5_selective score     --data-root D:/Project/ASA-platform [--limit N]
python -m scripts.xai_v2.phase5_selective aggregate --data-root D:/Project/ASA-platform
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.xai.adapters import SR
from scripts.xai_v2 import phase1_heads as ph
from scripts.xai_v2 import phase1_stats as st
from scripts.xai_v2 import phase3_groups as gr
from scripts.xai_v2 import phase4_conditions as pc
from scripts.xai_v2 import phase4_run as p4
from scripts.xai_v2.phase0_baseline import OUT, REPO, write_json

WORK, RESULTS = REPO / ".tmp/xai_v2/phase5", OUT / "phase_5"
KINDS, SEED = p4.KINDS, 20261231
BENIGN = ("pink/full/20", "babble/full/20", "room/full/20", "room/silence_only/20")
COVERAGE = (0.9, 0.8, 0.7)
POLICIES = {  # columns of `features`
    "margin": ("margin",),  # C: uncertainty only
    "mean_margin": ("mean_margin",),  # C2: uncertainty only, with the compute of `stability`
    "stability": ("margin", "spread", "flips"),
    "evidence": ("margin", "target", "context", "share"),
    "all": ("margin", "spread", "flips", "target", "context", "share"),  # B
}
CHOSEN, REFERENCES = "all", ("margin", "mean_margin")


def split_of(s, root: Path) -> dict[str, list]:
    """EpaDB calibration speakers (dev) and test speakers as v1's Utt."""
    import ablate_single_encoder as ab

    from scripts.xai.adapters import segments_from_m2, silence_intervals_from_m2

    ab.EPADB_M2 = root / ".tmp/multidataset/m2/json_merged"
    ab.MANIFEST = root / "data/manifests/multi_dataset/unified_manifest.csv"
    paths = {}
    with ab.MANIFEST.open(encoding="utf-8", newline="") as f:
        for r in p4.csv.DictReader(f):
            if r["dataset"] == "epadb":
                paths[r["utterance_id"]] = Path(r["audio_path"].replace("\\", "/"))
    dev = []
    for u in ab.load_epadb("m4_calibration_dev"):
        segments = segments_from_m2(u["m2"])
        at = {x.phone_index: i for i, x in enumerate(segments)}
        phones = {at[i]: {"label": label} for i, label in u["gold"] if i in at}
        if phones:
            dev.append(s.rd.Utt(u["sample_id"], "epadb", u["speaker"].split(":")[-1],
                                paths[u["sample_id"]], segments,
                                silence_intervals_from_m2(u["m2"]), set(), phones))  # fmt: skip
    test = s.ctx["utts"]["epadb"]
    if {u.speaker for u in dev} & {u.speaker for u in test}:
        raise SystemExit("A speaker is in dev and in test")
    return {"dev": dev, "test": test}


def models_of(s, root: Path) -> dict[str, dict]:
    """{speaker of dev, or "test": {kind: detector}}. A dev speaker is scored by a DirectMD head
    that never saw this speaker, with the folds and the seed that gave the published thresholds."""
    import ablate_single_encoder as ab
    import torch

    from scripts.xai.adapters import MDDExplainableModel

    loaded = s.rd.load_models(["epadb"], list(KINDS), "cuda")
    full = {k: loaded["epadb", k] for k in KINDS}
    torch.set_num_threads(ph.THREADS)
    dev = ph.load_examples(s.rd, root)["epadb_dev"]
    out = {"test": full}
    for fold in ab.speaker_folds(dev, 5):
        fit = [u for u in dev if u["speaker"] not in fold]
        head = ph.train_pooled(ph.pooled(fit), 42)
        m = MDDExplainableModel(
            full["directmd"].trunk, "directmd", head, thresholds=full["directmd"].thresholds
        )
        for speaker in fold:
            out[speaker.split(":")[-1]] = {"directmd": m, "linear_l18": full["linear_l18"]}
    return out


def threshold(m, phone: str) -> float:
    """Logit at which OP1 begins to flag this phone."""
    if m.kind == "directmd":
        return m.thresholds["OP1"]
    grid = np.linspace(-20, 20, 4001)
    flagged = [m.artifacts["OP1"].verdict(phone, float(-x)).verdict == "error" for x in grid]
    return float(grid[int(np.argmax(flagged))]) if any(flagged) else float(grid[-1])


def score(root: Path, limit: int | None) -> None:
    import torch

    x = p4.Inputs(root, "cuda")
    s = x.s
    models = models_of(s, root)  # before split_of: both move the paths of the same module
    parts = split_of(s, root)
    pools = {k: s.rd.make_donors(v, set()) for k, v in parts.items()}
    cut: dict = {}
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / ("pilot.jsonl" if limit else f"scores_{p4.fingerprint()}.jsonl")
    done, start, n = p4.finished(path), time.time(), 0
    for part, utts in parts.items():
        x.pools["epadb"] = pools[part]
        for u in utts[:limit]:
            if f"{part}/{u.sid}" in done:
                continue
            two = models["test" if part == "test" else u.speaker]
            wav, only = u.wave(), sorted(u.phones)
            noise = x.noises(u, len(wav), pc.SEED + 2)
            waves = [wav]
            for name in BENIGN:
                k, scope, snr = name.split("/")
                waves.append(pc.an.add_noise(wav, noise[k], u.segments, float(snr), scope))
            benign = p4.predict(two, np.stack(waves), u, only)
            fill = gr.background(noise["room"], wav, u.silences)
            stats = (float(wav.mean()), float(wav.std()))
            removed = []
            for i in only:
                g = gr.groups_of(u.segments, i, u.silences, len(wav) / SR)
                for gone in (gr.bits("target"), gr.CONTEXT):
                    removed.append(gr.keep(wav, g, gr.FULL & ~gone, fill))
            row: dict = {"key": f"{part}/{u.sid}", "part": part, "speaker": u.speaker,
                         "phone": [u.segments[i].phone for i in only],
                         "label": [u.phones[i]["label"] for i in only],
                         "seconds": [u.segments[i].t_end - u.segments[i].t_start for i in only],
                         "models": {}}  # fmt: skip
            for kind, m in two.items():
                for p in row["phone"]:
                    cut.setdefault((kind, p), threshold(m, p))
                row["models"][kind] = {
                    "threshold": [cut[kind, p] for p in row["phone"]],
                    "benign": benign[kind]["logit"].round(5).tolist(),
                    "op1": benign[kind]["op1"].astype(int).tolist(), "removed": []}  # fmt: skip
            for a in range(0, len(only), 4):  # two waves per phone, both detectors on one batch
                batch = np.stack(removed[2 * a : 2 * a + 8])
                phones = only[a : a + 4]
                for kind, m in two.items():
                    f = m.predict_all(batch, u.segments, stats, phones)["logit"]
                    row["models"][kind]["removed"] += [
                        [round(float(f[2 * j, j]), 5), round(float(f[2 * j + 1, j]), 5)]
                        for j in range(len(phones))
                    ]
            with path.open("a", encoding="utf-8") as f_:
                f_.write(json.dumps(row) + "\n")
            n += 1
            if n % 25 == 0:
                print(part, n, f"utterances, {(time.time() - start) / n:.2f} s each", flush=True)
                torch.cuda.empty_cache()
    print("done", path.name, f"{time.time() - start:.0f} s")


# ---- policies ------------------------------------------------------------------------------------


def features(rows: list[dict], kind: str) -> dict[str, np.ndarray]:
    """One value per phone. `towards`: +1 if the detector flags, -1 if it accepts, so every
    evidence value is positive when the audio in question supports the decision that was made."""
    cols: dict[str, list] = {k: [] for k in (
        "speaker", "utterance", "phone", "label", "flag", "margin", "mean_margin", "spread",
        "flips", "target", "context", "share")}  # fmt: skip
    for r in rows:
        m = r["models"][kind]
        logit, op = np.array(m["benign"], float), np.array(m["op1"], bool)
        cutoff, gone = np.array(m["threshold"]), np.array(m["removed"], float)
        towards = np.where(op[0], 1.0, -1.0)
        target, context = (towards * (logit[0] - gone[:, k]) for k in (0, 1))
        cols["speaker"] += [r["speaker"]] * len(cutoff)
        cols["utterance"] += [r["key"]] * len(cutoff)
        cols["phone"] += r["phone"]
        cols["label"] += r["label"]
        cols["flag"] += op[0].tolist()
        cols["margin"] += (towards * (logit[0] - cutoff)).tolist()
        cols["mean_margin"] += (towards * (logit.mean(0) - cutoff)).tolist()
        cols["spread"] += logit.std(0).tolist()
        cols["flips"] += (op[1:] != op[0]).mean(0).tolist()
        cols["target"] += target.tolist()
        cols["context"] += context.tolist()
        cols["share"] += (abs(target) / (abs(target) + abs(context) + 1e-9)).tolist()
    out = {k: np.array(v) for k, v in cols.items()}
    ok = np.isfinite(out["margin"]) & np.isfinite(out["target"]) & np.isfinite(out["context"])
    return {k: v[ok] for k, v in out.items()} | {"left_out": np.array([int((~ok).sum())])}


def design(f: dict, columns: tuple[str, ...], fit_on: dict) -> np.ndarray:
    """Scaled columns, once for accepted and once for flagged phones, and the decision itself."""
    x = np.stack([f[c] for c in columns], 1)
    ref = np.stack([fit_on[c] for c in columns], 1)
    z = np.clip((x - ref.mean(0)) / (ref.std(0) + 1e-9), -5, 5)
    flag = f["flag"].astype(float)[:, None]
    return np.hstack([z, z * flag, flag])


def wrong_decision(f: dict) -> np.ndarray:
    return f["flag"].astype(bool) != (f["label"] != "correct")


def risk_model(dev: dict, columns: tuple[str, ...]):
    """Logistic regression on dev: probability that the OP1 decision is wrong."""
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(max_iter=2000).fit(design(dev, columns, dev), wrong_decision(dev))
    return lambda f: m.predict_proba(design(f, columns, dev))[:, 1]


def curves(risk: np.ndarray, wrong: np.ndarray) -> dict[str, float]:
    """AURC and AUGRC (Traub et al. 2024) when phones are kept from the lowest risk on. Phones of
    equal risk share their mean number of errors."""
    order = np.argsort(risk, kind="stable")
    r, w = risk[order], wrong[order].astype(float)
    _, at, n = np.unique(r, return_index=True, return_counts=True)
    w = np.repeat(np.add.reduceat(w, at) / n, n)
    errors, k = np.cumsum(w), np.arange(1, len(w) + 1)
    return {"aurc": float(np.mean(errors / k)), "augrc": float(np.mean(errors / len(w)))}


def at_threshold(f: dict, keep: np.ndarray) -> dict[str, float]:
    """What a learner sees. Undefined shares are NaN."""

    def share(a, b) -> float:
        return float(a.sum() / b.sum()) if b.sum() else st.NAN

    flag, error = f["flag"].astype(bool), f["label"] != "correct"
    return {"coverage": float(keep.mean()), "selective_risk": share(keep & (flag != error), keep),
            "error_recall": share(keep & flag & error, error),
            "error_recall_among_answered": share(keep & flag & error, keep & error),
            "false_rejection": share(keep & flag & ~error, ~error),
            "false_rejection_among_answered": share(keep & flag & ~error, keep & ~error),
            "flags_per_100_phones": 100 * float((keep & flag).mean())}  # fmt: skip


def by_speaker(f: dict, value) -> np.ndarray:
    """value(mask of one speaker) for every speaker."""
    return np.array([value(f["speaker"] == s) for s in sorted(set(f["speaker"]))])


def of_model(rows: list[dict], kind: str) -> dict:
    dev, test = (features([r for r in rows if r["part"] == p], kind) for p in ("dev", "test"))
    for f in (dev, test):
        f.pop("left_out")
    wrong = wrong_decision(test)
    risk, cuts, area = {}, {}, {}
    for name, columns in POLICIES.items():
        model = risk_model(dev, columns)
        risk[name] = model(test)
        cuts[name] = np.quantile(model(dev), COVERAGE)
        area[name] = {k: by_speaker(test, lambda m, k=k, r=risk[name]: curves(r[m], wrong[m])[k])
                      for k in ("aurc", "augrc")}  # fmt: skip
    keep_all = np.ones(len(wrong), bool)
    out: dict = {
        "phones": {"dev": len(dev["flag"]), "test": len(wrong)},
        "wrong_decisions": {"dev": float(wrong_decision(dev).mean()), "test": float(wrong.mean())},
        "areas": {n: {k: p4.over_speakers(v) for k, v in a.items()} for n, a in area.items()},
        "augrc_change": {
            f"{n}_minus_{r}": p4.over_speakers(area[n]["augrc"] - area[r]["augrc"], n == CHOSEN)
            for n in POLICIES for r in REFERENCES if n not in REFERENCES},
        "policies": {},
    }  # fmt: skip

    def table(keep: np.ndarray) -> dict:
        names = at_threshold(test, keep_all)
        return {k: p4.over_speakers(by_speaker(test, lambda m, k=k: at_threshold(
            {c: v[m] for c, v in test.items()}, keep[m])[k])) for k in names}  # fmt: skip

    out["policies"]["no_abstention"] = table(keep_all)
    for name in POLICIES:
        for c, cut in zip(COVERAGE, cuts[name], strict=True):
            out["policies"][f"{name}@{c}"] = table(risk[name] <= cut)
    grid = np.linspace(0.05, 1, 20)
    out["curves"] = {"coverage": grid.tolist()} | {
        n: [float(np.mean(by_speaker(test, lambda m, c=c, r=r: wrong[m][
            np.argsort(r[m], kind="stable")[: max(1, round(c * m.sum()))]].mean()))) for c in grid]
        for n, r in risk.items()}  # fmt: skip
    label = {k: test["label"] == k for k in sorted(set(test["label"]))}
    out["answered_by_label_at_0.8"] = {
        n: {k: float((risk[n] <= cuts[n][1])[m].mean()) for k, m in label.items()}
        for n in (*REFERENCES, CHOSEN)
    }
    return out


def aggregate(root: Path) -> None:
    path = WORK / f"scores_{p4.fingerprint()}.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    s = p4.run.Session(root, "cpu")
    want = sorted(f"{k}/{u.sid}" for k, v in split_of(s, root).items() for u in v)
    if sorted(r["key"] for r in rows) != want:
        raise SystemExit("The records are not all of dev and test")
    out: dict = {"benign_changes": list(BENIGN), "policies": {k: list(v) for k, v in
                 POLICIES.items()}, "models": {k: of_model(rows, k) for k in KINDS}}  # fmt: skip
    out["holm"] = st.holm({f"{k}_{r}": out["models"][k]["augrc_change"][f"{CHOSEN}_minus_{r}"]["p"]
                           for k in KINDS for r in REFERENCES})  # fmt: skip
    write_json(RESULTS / "risk_coverage.json", out)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=("score", "aggregate"))
    a.add_argument("--data-root", type=Path, required=True)
    a.add_argument("--limit", type=int, help="pilot: utterances of dev and of test")
    o = a.parse_args()
    if o.step == "score":
        score(o.data_root, o.limit)
    else:
        aggregate(o.data_root)


if __name__ == "__main__":
    main()

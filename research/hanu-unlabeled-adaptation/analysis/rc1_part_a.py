"""RC-1 part A: error heads on a frozen public encoder, labelled data only. No HANU audio.

    python rc1_part_a.py features DIR             # DIR/pack -> DIR/feat (GPU, once)
    python rc1_part_a.py train DIR LAYER CENTRE   # 10 seeds: heads H0 and HL -> DIR/heads (reads train and val only)
    python rc1_part_a.py score DIR RAW OUT        # picks the layer on labelled_val, then scores each test set once

RAW = stored December outputs (metric check only). OUT receives rc1_part_a_results.json (aggregates only).
"""
import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata, t as tdist

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "modules/m3/src"))
from asa_m3 import raw_training as rt  # noqa: E402
from asa_m3.audio import load_canonical_audio  # noqa: E402
from asa_m3.cli import inventory  # noqa: E402
from asa_m3.single_encoder import DirectMDHead  # noqa: E402
from asa_m3.timing import frame_intervals  # noqa: E402

MODEL, REV = "facebook/wav2vec2-xlsr-53-espeak-cv-ft", "2c733782da5604684829819a5eb744c193fe9398"
LAYERS, SEEDS = (12, 15, 18, 21), range(101, 111)
TRAIN, VAL, TESTS = "labelled_train", "labelled_val", ("eval_600", "gmu", "l2arctic_6spk", "epadb_test")
P2I = inventory().phone_to_id
DEV = "cuda"


def load_pack(pack, sets):
    """set -> utterances, keeping phones that have times. y: 1 error, 0 correct, nan unlabelled."""
    rows = list(csv.DictReader(open(pack / "utterances.csv", encoding="utf8")))
    assert not any(r["set"].startswith("hanu") for r in rows)
    by = {}
    for p in csv.DictReader(open(pack / "phones.csv", encoding="utf8")):
        if p["start_s"] and p["end_s"]:
            by.setdefault(p["sample_id"], []).append(p)
    out = {s: [] for s in sets}
    for r in rows:
        if r["set"] not in sets:
            continue
        ps = sorted(by.get(r["sample_id"], []), key=lambda p: int(p["phone_index"]))
        if ps:
            out[r["set"]].append(SimpleNamespace(
                id=r["sample_id"], spk=(r["corpus"], r["speaker_id"]), sha=r["wav_sha256"], wav=str(pack / r["wav"]),
                seconds=float(r["duration_s"]), idx=np.array([int(p["phone_index"]) for p in ps]),
                ph=torch.tensor([P2I[p["phone"]] for p in ps]),
                start=np.array([float(p["start_s"]) for p in ps]), end=np.array([float(p["end_s"]) for p in ps]),
                y=np.array([{"": np.nan, "correct": 0.0}.get(p["label"], 1.0) for p in ps], np.float32)))
    return out


@torch.no_grad()
def features(d):
    from transformers import Wav2Vec2Model
    (d / "feat").mkdir(exist_ok=True)
    m = Wav2Vec2Model.from_pretrained(MODEL, revision=REV, local_files_only=True).eval().to(DEV)
    pool, t0 = DirectMDHead().to(DEV).pool, time.time()
    for s, us in load_pack(d / "pack", (TRAIN, VAL, *TESTS)).items():
        z = {k: [] for k in LAYERS}
        for u in us:
            x = torch.from_numpy(load_canonical_audio(Path(u.wav))[0])[None]
            hs = m(x.to(DEV), output_hidden_states=True).hidden_states
            n = hs[0].shape[1]
            a, b = frame_intervals(n, x.shape[1], 16000, m.config)[:2]
            c = (a + b) / 2
            i = np.minimum(np.searchsorted(c, u.start), n - 1)
            j = np.clip(np.searchsorted(c, u.end), i + 1, n)
            seg = torch.from_numpy(np.stack([i, j], 1)).to(DEV)
            for k in LAYERS:
                z[k].append(pool(hs[k][0], seg).half().cpu())
        for k in LAYERS:
            f = torch.cat(z[k])
            assert torch.isfinite(f).all()
            torch.save(f, d / f"feat/{s}_{k}.pt")
        print(s, len(us), "utterances", tuple(f.shape), f"{time.time() - t0:.0f} s", flush=True)
    print("peak VRAM MB", torch.cuda.max_memory_allocated() >> 20)


def attach(us, d, s, layer, centre):
    """Give each utterance its pooled features; centre = minus the mean over the speaker's other utterances."""
    f = torch.load(d / f"feat/{s}_{layer}.pt").float().to(DEV)
    for u, z in zip(us, f.split([len(u.ph) for u in us]), strict=True):
        u.z = z
    if centre:
        tot = {}
        for u in us:
            a, n = tot.get(u.spk, (0, 0))
            tot[u.spk] = (a + u.z.sum(0), n + len(u.z))
        new = []
        for u in us:
            a, n = tot[u.spk]
            assert n > len(u.z), "speaker with one utterance"
            new.append(u.z - (a - u.z.sum(0)) / (n - len(u.z)))
        for u, z in zip(us, new, strict=True):
            u.z = z
    return us


def logits(h, z, ph):
    return h.mlp(torch.cat([z, h.phone(ph)], -1)).squeeze(-1)


@torch.no_grad()
def score_set(h, us):
    h.eval()
    return logits(h, torch.cat([u.z for u in us]), torch.cat([u.ph for u in us]).to(DEV)).cpu().numpy()


def train(d, layer, centre):
    data = load_pack(d / "pack", (TRAIN, VAL))
    held = [u for s, us in load_pack(d / "pack", (VAL, *TESTS)).items() for u in us]
    assert not {u.spk for u in data[TRAIN]} & {u.spk for u in held}
    assert not {u.sha for u in data[TRAIN]} & {u.sha for u in held}
    tr, va = (attach(data[s], d, s, layer, centre) for s in (TRAIN, VAL))
    vy = np.concatenate([u.y for u in va])
    vm, vp = np.isfinite(vy), torch.cat([u.ph for u in va]).numpy()
    for u in tr:
        m = torch.from_numpy(np.isfinite(u.y))
        u.t = (u.z[m.to(DEV)], u.ph[m].to(DEV), torch.from_numpy(u.y)[m].to(DEV))
    tr = [u for u in tr if len(u.t[2])]
    y = torch.cat([u.t[2] for u in tr])
    pw = (y == 0).sum() / (y == 1).sum()
    (d / "heads").mkdir(exist_ok=True)
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed)
        h = DirectMDHead().to(DEV)
        rng, log = random.Random(seed), {"layer": layer, "centre": centre, "seed": seed, "pos_weight": float(pw)}

        def step(us):
            x, p, t = (torch.cat(v) for v in zip(*(u.t for u in us), strict=True))
            loss = F.binary_cross_entropy_with_logits(logits(h, x, p), t, pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            return loss.detach()

        def close(name, losses):
            tail = torch.stack(losses)
            assert torch.isfinite(tail).all(), "non-finite loss"
            torch.save(h.state_dict(), d / f"heads/{name}_{layer}_{int(centre)}_{seed}.pt")
            s = score_set(h, va)
            log[name] = {"steps": len(losses), "last_loss": float(tail[-50:].mean()),
                         "val_auc": auc(vy[vm] == 1, s[vm]), "val_within": within(vy[vm] == 1, s[vm], vp[vm])}

        opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=0.01)
        order, L = list(tr), []
        for _ in range(8):
            h.train()
            rng.shuffle(order)
            for u in order:
                L.append(step([u]))
                opt.step()
        close("H0", L)
        opt = torch.optim.AdamW(h.parameters(), lr=1e-4, weight_decay=0.01, betas=(0.9, 0.98), eps=1e-8)
        plan = [b for _ in range(5) for b in rt.bucket_batches(tr, 64.0, rng)]
        warm = max(1, round(len(plan) * 0.1))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                                  0.5 * (1 + math.cos(math.pi * (s - warm) / (len(plan) - warm))))
        L = []
        h.train()
        for b in plan:
            L.append(step(b))
            torch.nn.utils.clip_grad_norm_(h.parameters(), 1.0)
            opt.step()
            sched.step()
        close("HL", L)
        log["seconds"] = round(time.time() - t0, 1)
        (d / f"heads/log_{layer}_{int(centre)}_{seed}.json").write_text(json.dumps(log))
        print(json.dumps(log), flush=True)


# ---- metrics -----------------------------------------------------------------------------------


def auc(y, x):
    P, N = y.sum(), (~y).sum()
    return float((rankdata(x)[y].sum() - P * (P + 1) / 2) / (P * N))


def matrices(y, x, g, c=None):
    """Mann-Whitney wins and pair counts, speaker of the error x speaker of the correct phone, summed over phones c."""
    G = np.unique(g)
    U, D = np.zeros((2, len(G), len(G)))
    for k in np.unique(c) if c is not None else [None]:
        m = np.ones(len(y), bool) if c is None else c == k
        neg = [np.sort(x[m & ~y & (g == b)]) for b in G]
        for i, a in enumerate(G):
            p = x[m & y & (g == a)]
            for j, n in enumerate(neg):
                U[i, j] += (np.searchsorted(n, p, "left") + np.searchsorted(n, p, "right")).sum() / 2
                D[i, j] += len(p) * len(n)
    return U, D


def within(y, x, c):
    U, D = matrices(y, x, np.zeros(len(y)), c)
    return float(U.sum() / D.sum())


def pr_auc(y, x):
    o = np.argsort(-x, kind="stable")
    end = np.r_[np.diff(x[o]) != 0, True]
    tp, n = np.cumsum(y[o])[end], np.flatnonzero(end) + 1
    return float((np.diff(tp, prepend=0) * tp / n).sum() / y.sum())


def score(d, raw, out):
    import pandas as pd
    # 1. metric code must reproduce a stored December value
    dec = json.loads((out / "experiment_summary.json").read_text(encoding="utf8"))["eval_600"]["C"]
    s = pd.read_parquet(raw / "scores.parquet", filters=[("set", "==", "eval_600"), ("config", "==", "C"), ("seed", "==", 42)])
    p = pd.read_csv(raw / "phones.csv", usecols=["sample_id", "phone_index", "label"], low_memory=False).dropna()
    w = s.merge(p, on=["sample_id", "phone_index"])
    y = (w.label != "correct").values
    check = {"auc": auc(y, w.logit.values), "within": within(y, w.logit.values, w.phone.values)}
    assert all(abs(check[k] - dec[k][0]) < 1e-5 for k in check), (check, dec)
    # 2. layer choice on labelled_val
    logs = [json.loads(f.read_text()) for f in (d / "heads").glob("log_*.json")]
    assert len(logs) == len(SEEDS) * (len(LAYERS) + 1)
    val = {f"{a}_{k}_{int(c)}": {m: [l[a][m] for l in sorted(logs, key=lambda l: l["seed"]) if (l["layer"], l["centre"]) == (k, c)]
           for m in ("val_within", "val_auc")} for k, c in [*((k, False) for k in LAYERS), (18, True)] for a in ("H0", "HL")}
    best = max(LAYERS, key=lambda k: np.mean(val[f"HL_{k}_0"]["val_within"]))
    drop = np.mean(val["HL_18_0"]["val_auc"]) - np.mean(val["H0_18_0"]["val_auc"])
    assert drop > -0.01, "stop condition: HL below H0 on labelled_val"
    res = {"metric_check": check, "labelled_val_mean": {a: {m: float(np.mean(v)) for m, v in b.items()} for a, b in val.items()},
           "chosen_layer": best, "pos_weight": logs[0]["pos_weight"], "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "encoder": [MODEL, REV], "seeds": list(SEEDS), "sets": {}}
    # 3. score each test set once
    arms = {"H0": ("H0", 18, 0), "HL": ("HL", 18, 0), "HL-layer": ("HL", best, 0), "HL-centre": ("HL", 18, 1)}
    cut, rng = {}, np.random.default_rng(20270102)
    for name in TESTS:
        us = load_pack(d / "pack", (name,))[name]
        y = np.concatenate([u.y for u in us])
        m = np.isfinite(y)
        y, c = y[m] == 1, torch.cat([u.ph for u in us]).numpy()[m]
        g = np.concatenate([[u.spk[1]] * len(u.ph) for u in us])[m]
        X = {}
        for a, (stage, k, cen) in arms.items():
            attach(us, d, name, k, bool(cen))
            X[a] = []
            for seed in SEEDS:
                h = DirectMDHead().to(DEV)
                h.load_state_dict(torch.load(d / f"heads/{stage}_{k}_{cen}_{seed}.pt"))
                X[a].append(score_set(h, us)[m].astype(float))
        X["HL-ensemble"] = [np.mean([X["HL"][(i + j) % 10] for j in range(3)], 0) for i in range(10)]
        r = res["sets"][name] = {"phones": len(y), "errors": int(y.sum()), "speakers": len(np.unique(g)), "arms": {}, "contrasts": {}}
        W = rng.multinomial(r["speakers"], [1 / r["speakers"]] * r["speakers"], 20000).astype(float)
        boot, per = {}, {}
        for a, xs in X.items():
            if name == "eval_600":
                cut[a] = [np.quantile(x[~y], .95) for x in xs]
            M = {"within": [matrices(y, x, g, c) for x in xs], "auc": [matrices(y, x, g) for x in xs]}
            q = lambda A: np.einsum("bi,ij,bj->b", W, A, W)  # noqa: E731
            with np.errstate(invalid="ignore"):
                boot[a] = {k: np.mean([q(U) / q(D) for U, D in v], 0) for k, v in M.items()}
            per[a] = {k: np.array([U.sum() / D.sum() for U, D in v]) for k, v in M.items()}
            per[a] |= {"pr_auc": np.array([pr_auc(y, x) for x in xs]),
                       "recall_at_5pct_frr": np.array([(x[y] > np.quantile(x[~y], .95)).mean() for x in xs]),
                       "brier": np.array([((1 / (1 + np.exp(math.log(res["pos_weight"]) - x)) - y) ** 2).mean() for x in xs])}
            fr = np.mean([[(x[(g == b) & ~y] > t).mean() for b in np.unique(g)] for x, t in zip(xs, cut[a])], 0)
            r["arms"][a] = {k: [float(v.mean()), float(v.std(ddof=1))] for k, v in per[a].items()}
            r["arms"][a]["frr_at_eval600_cut"] = {"mean": float(fr.mean()), "min": float(fr.min()), "max": float(fr.max())}
        for a, b in (("HL", "H0"), ("HL-layer", "HL"), ("HL-centre", "HL"), ("HL-ensemble", "HL")):
            e = r["contrasts"][f"{a} - {b}"] = {}
            for k in per[a]:
                z = per[a][k] - per[b][k]
                half = tdist.ppf(.975, 9) * z.std(ddof=1) / 10 ** .5
                e[k] = {"mean": float(z.mean()), "seeds_up": int((z > 0).sum())}
                if a != "HL-ensemble":
                    e[k]["seed_ci"] = [float(z.mean() - half), float(z.mean() + half)]
                if k in ("within", "auc"):
                    e[k]["speaker_ci"] = np.nanquantile(boot[a][k] - boot[b][k], [.025, .975]).tolist()
    (out / "rc1_part_a_results.json").write_text(json.dumps(res, indent=1), encoding="utf8")


if __name__ == "__main__":
    cmd, d = sys.argv[1], Path(sys.argv[2])
    if cmd == "features":
        features(d)
    elif cmd == "train":
        train(d, int(sys.argv[3]), sys.argv[4] == "1")
    else:
        score(d, Path(sys.argv[3]), Path(sys.argv[4]))

"""RC-1 part B: does the teacher score of an individual HANU phone help? Local only; frozen encoder, layer 18.

    python rc1_part_b.py features DIR            # DIR/pack_hanu (HANU-Train only) -> DIR/feat/hanu_train_18.pt
    python rc1_part_b.py h0 DIR FIRST LAST       # stage 1 heads for these seeds, with part A's code
    python rc1_part_b.py train DIR RAW FIRST LAST  # stage 2: HL, HT, HS-shuffle, HS-own, HS
    python rc1_part_b.py score DIR OUT           # scores each test set once, applies the written rule

RAW = stored December outputs (teacher scores). OUT receives rc1_part_b_results.json (aggregates only).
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
import pandas as pd
import rc1_part_a as pa
import torch
import torch.nn.functional as F
from scipy.stats import t as tdist

SEEDS, ARMS, DEV, LAM = range(101, 121), ("HL", "HT", "HS-shuffle", "HS-own", "HS"), "cuda", 0.25


def load_hanu(d):
    rows = list(csv.DictReader(open(d / "pack_hanu/utterances.csv", encoding="utf8")))
    assert {r["set"] for r in rows} == {"hanu_train"}
    p = pd.read_csv(d / "pack_hanu/phones.csv", dtype={"label": str}).sort_values(["sample_id", "phone_index"])
    assert p.label.isna().all() and p.start_s.notna().all() and p.end_s.notna().all()
    p["pos"] = p.word.str.lower() + "|" + p.groupby(["sample_id", "word_index"]).cumcount().astype(str) + p.phone
    by = dict(tuple(p.groupby("sample_id", sort=False)))
    us = [SimpleNamespace(id=r["sample_id"], spk=r["speaker_id"], text=r["task_id"], sha=r["wav_sha256"], seconds=float(r["duration_s"]),
                          wav=str(d / "pack_hanu" / r["wav"]), start=by[r["sample_id"]].start_s.values, end=by[r["sample_id"]].end_s.values,
                          n=len(by[r["sample_id"]])) for r in rows if r["sample_id"] in by]
    return us, pd.concat([by[u.id] for u in us], ignore_index=True)


@torch.no_grad()
def features(d):
    from transformers import Wav2Vec2Model
    m = Wav2Vec2Model.from_pretrained(pa.MODEL, revision=pa.REV, local_files_only=True).eval()
    m.encoder.layers = m.encoder.layers[:19]  # hidden_states[18] needs no later layer
    m, pool = m.to(DEV), pa.DirectMDHead().to(DEV).pool

    def one(u):
        x = torch.from_numpy(pa.load_canonical_audio(Path(u.wav))[0])[None]
        h = m(x.to(DEV), output_hidden_states=True).hidden_states[18][0]
        a, b = pa.frame_intervals(len(h), x.shape[1], 16000, m.config)[:2]
        c = (a + b) / 2
        i = np.minimum(np.searchsorted(c, u.start), len(h) - 1)
        j = np.clip(np.searchsorted(c, u.end), i + 1, len(h))
        return pool(h, torch.from_numpy(np.stack([i, j], 1)).to(DEV)).half().cpu()

    ref = pa.load_pack(d / "pack", (pa.VAL,))[pa.VAL][:5]  # same features as part A?
    for u in ref:
        u.wav = u.wav.replace(str(d), str(d.parent / "rc1"))
    z = torch.cat([one(u) for u in ref])
    gap = (z.float() - torch.load(d / "feat/labelled_val_18.pt")[: len(z)].float()).abs().max()
    print("max gap to part A features", float(gap), flush=True)
    assert gap < 0.02
    us, p = load_hanu(d)
    out, k, t0 = torch.empty(len(p), 2048, dtype=torch.half), 0, time.time()
    for n, u in enumerate(us, 1):
        z = one(u)
        out[k: k + len(z)] = z
        k += len(z)
        if n % 2000 == 0:
            print(n, "/", len(us), f"{time.time() - t0:.0f} s", flush=True)
    assert k == len(p) and torch.isfinite(out).all()
    torch.save(out, d / "feat/hanu_train_18.pt")


def targets(p, raw, tr):
    """The four HANU targets, one value per phone."""
    t = pd.read_parquet(raw / "hanu_teacher_scores.parquet", columns=["sample_id", "phone_index", "phone", "p_directmd"],
                        filters=[("set", "==", "hanu_train")])
    q = p.merge(t, on=["sample_id", "phone_index", "phone"], how="left", validate="1:1")
    s = q.p_directmd.values
    assert np.isfinite(s).all()
    rng = np.random.default_rng(2027)

    def shuffle(key):
        g = pd.factorize(key)[0]
        src = np.lexsort((rng.random(len(g)), g))
        out = np.empty_like(s)
        out[np.argsort(g, kind="stable")] = s[src]
        return out

    y, c = np.concatenate([u.y for u in tr]), torch.cat([u.ph for u in tr]).numpy()
    m = np.isfinite(y)
    rate = {k: y[m & (c == k)].mean() for k in np.unique(c[m])}
    ids = p.phone.map(pa.P2I).values
    T = {"HT": np.array([rate.get(k, y[m].mean()) for k in ids]), "HS-shuffle": shuffle(p.pos),
         "HS-own": shuffle(p.speaker + "|" + p.phone), "HS": s}
    r2 = lambda a: float(np.corrcoef(a, s)[0, 1] ** 2)  # noqa: E731
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in T.items()}, ids, {
        k: {"mean": float(v.mean()), "r2_with_HS": r2(v)} for k, v in T.items()}


def draw(tree, budget, rng):
    """Speaker, then text, then an unused segment, until `budget` seconds."""
    pool = {s: {t: rng.sample(v, len(v)) for t, v in ts.items()} for s, ts in tree.items()}
    out = []
    while budget > 0:
        s = rng.choice(list(pool))
        t = rng.choice(list(pool[s]))
        u = pool[s][t].pop()
        if not pool[s][t]:
            del pool[s][t]
            if not pool[s]:
                del pool[s]
        out.append(u)
        budget -= u.seconds
    return out


def train(d, raw, seeds):
    lab = pa.load_pack(d / "pack", (pa.TRAIN, pa.VAL))
    held = [u for us in pa.load_pack(d / "pack", (pa.VAL, *pa.TESTS)).values() for u in us]
    hanu, p = load_hanu(d)
    assert not {u.sha for u in hanu} & {u.sha for u in held} and not {u.spk for u in hanu} & {u.spk[1] for u in held}
    p["speaker"] = np.repeat([u.spk for u in hanu], [u.n for u in hanu])
    T, ids, info = targets(p, raw, lab[pa.TRAIN])
    (d / "targets.json").write_text(json.dumps(info))
    print(json.dumps(info), flush=True)
    T, ids = {k: v.to(DEV) for k, v in T.items()}, torch.tensor(ids).to(DEV)
    Z = torch.load(d / "feat/hanu_train_18.pt").to(DEV)
    k, tree = 0, {}
    for u in hanu:
        u.rows = torch.arange(k, k + u.n, device=DEV)
        k += u.n
        tree.setdefault(u.spk, {}).setdefault(u.text, []).append(u)
    tr, va = (pa.attach(lab[s], d, s, 18, False) for s in (pa.TRAIN, pa.VAL))
    vy, vp = np.concatenate([u.y for u in va]), torch.cat([u.ph for u in va]).numpy()
    vm = np.isfinite(vy)
    for u in tr:
        m = torch.from_numpy(np.isfinite(u.y))
        u.t = (u.z[m.to(DEV)], u.ph[m].to(DEV), torch.from_numpy(u.y)[m].to(DEV))
    tr = [u for u in tr if len(u.t[2])]
    y = torch.cat([u.t[2] for u in tr])
    pw = (y == 0).sum() / (y == 1).sum()
    bce = lambda h, x, c, t: F.binary_cross_entropy_with_logits(pa.logits(h, x, c), t, pos_weight=pw)  # noqa: E731
    for seed in seeds:
        r1, r2, plan = random.Random(f"labelled{seed}"), random.Random(f"hanu{seed}"), []
        for _ in range(5):
            R = pa.rt.bucket_batches(tr, 64.0, r1)
            H = pa.rt.bucket_batches(draw(tree, sum(u.seconds for u in tr), r2), 64.0, r2)
            n = len(R)
            plan += [(R[i], [u for b in H[i * len(H) // n: (i + 1) * len(H) // n] for u in b]) for i in range(n)]
        warm = max(1, round(len(plan) * 0.1))
        for arm in ARMS:
            t0, h = time.time(), pa.DirectMDHead().to(DEV)
            h.load_state_dict(torch.load(d / f"heads/H0_18_0_{seed}.pt"))
            opt = torch.optim.AdamW(h.parameters(), lr=1e-4, weight_decay=0.01, betas=(0.9, 0.98), eps=1e-8)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                                      0.5 * (1 + math.cos(math.pi * (s - warm) / (len(plan) - warm))))
            h.train()
            L = []
            for i, (r, g) in enumerate(plan):
                torch.manual_seed(seed * 100000 + 2 * i)
                loss = bce(h, *(torch.cat(v) for v in zip(*(u.t for u in r), strict=True)))
                if arm != "HL" and g:
                    k = torch.cat([u.rows for u in g])
                    torch.manual_seed(seed * 100000 + 2 * i + 1)
                    loss = loss + LAM * bce(h, Z[k].float(), ids[k], T[arm][k])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(h.parameters(), 1.0)
                opt.step()
                sched.step()
                L.append(loss.detach())
            L = torch.stack(L)
            assert torch.isfinite(L).all(), "non-finite loss"
            torch.save(h.state_dict(), d / f"heads/B_{arm}_{seed}.pt")
            s = pa.score_set(h, va)
            log = {"arm": arm, "seed": seed, "steps": len(L), "last_loss": float(L[-50:].mean()),
                   "hanu_hours": sum(u.seconds for _, g in plan for u in g) / 3600, "hanu_speakers": len({u.spk for _, g in plan for u in g}),
                   "val_auc": pa.auc(vy[vm] == 1, s[vm]), "val_within": pa.within(vy[vm] == 1, s[vm], vp[vm]), "seconds": round(time.time() - t0, 1)}
            (d / f"heads/logB_{arm}_{seed}.json").write_text(json.dumps(log))
            print(json.dumps(log), flush=True)


def score(d, out):
    logs = [json.loads(f.read_text()) for f in (d / "heads").glob("logB_*.json")]
    assert len(logs) == len(SEEDS) * len(ARMS)
    h0 = [json.loads((d / f"heads/log_18_0_{s}.json").read_text())["H0"]["val_auc"] for s in SEEDS]
    val = {a: {k: float(np.mean([l[k] for l in logs if l["arm"] == a])) for k in ("val_auc", "val_within")} for a in ARMS}
    assert val["HL"]["val_auc"] - np.mean(h0) > -0.01, "stop condition"
    sha = {f: hashlib.sha256((Path(__file__).parent / f).read_bytes()).hexdigest() for f in ("rc1_part_a.py", "rc1_part_b.py")}
    res = {"seeds": list(SEEDS), "script_sha256": sha, "encoder": [pa.MODEL, pa.REV], "targets": json.loads((d / "targets.json").read_text()),
           "labelled_val_mean": val, "hanu_hours_per_run": float(np.mean([l["hanu_hours"] for l in logs])), "sets": {}}
    rng, cut = np.random.default_rng(20270103), {}
    pairs = [("HS", "HS-shuffle"), ("HS", "HL"), ("HS", "HS-own"), ("HT", "HL"), ("HS", "HT"), ("HS-shuffle", "HT"), ("HL", "H0")]
    for name in pa.TESTS:
        us = pa.attach(pa.load_pack(d / "pack", (name,))[name], d, name, 18, False)
        y = np.concatenate([u.y for u in us])
        m = np.isfinite(y)
        y, c = y[m] == 1, torch.cat([u.ph for u in us]).numpy()[m]
        g = np.concatenate([[u.spk[1]] * len(u.ph) for u in us])[m]
        S = len(np.unique(g))
        W = rng.multinomial(S, [1 / S] * S, 20000).astype(float)
        q = lambda A: np.einsum("bi,ij,bj->b", W, A, W)  # noqa: E731
        r = res["sets"][name] = {"phones": len(y), "errors": int(y.sum()), "speakers": S, "arms": {}, "contrasts": {}}
        per, boot = {}, {}
        for a in ("H0", *ARMS):
            xs = []
            for s in SEEDS:
                h = pa.DirectMDHead().to(DEV)
                h.load_state_dict(torch.load(d / ("heads/" + (f"H0_18_0_{s}.pt" if a == "H0" else f"B_{a}_{s}.pt"))))
                xs.append(pa.score_set(h, us)[m].astype(float))
            if name == "eval_600":
                cut[a] = [np.quantile(x[~y], .95) for x in xs]
            M = {"within": [pa.matrices(y, x, g, c) for x in xs], "auc": [pa.matrices(y, x, g) for x in xs]}
            boot[a] = {k: np.mean([q(U) / q(D) for U, D in v], 0) for k, v in M.items()}
            per[a] = {k: np.array([U.sum() / D.sum() for U, D in v]) for k, v in M.items()}
            per[a] |= {"pr_auc": np.array([pa.pr_auc(y, x) for x in xs]),
                       "recall_at_5pct_frr": np.array([(x[y] > np.quantile(x[~y], .95)).mean() for x in xs])}
            fr = np.mean([[(x[(g == b) & ~y] > t).mean() for b in np.unique(g)] for x, t in zip(xs, cut[a])], 0)
            r["arms"][a] = {k: [float(v.mean()), float(v.std(ddof=1))] for k, v in per[a].items()}
            r["arms"][a]["frr_at_eval600_cut"] = {"mean": float(fr.mean()), "min": float(fr.min()), "max": float(fr.max())}
        for a, b in pairs:
            e = r["contrasts"][f"{a} - {b}"] = {}
            for k in per[a]:
                z = per[a][k] - per[b][k]
                half = tdist.ppf(.975, len(z) - 1) * z.std(ddof=1) / len(z) ** .5
                e[k] = {"mean": float(z.mean()), "sd": float(z.std(ddof=1)), "seeds_up": int((z > 0).sum()),
                        "seed_ci": [float(z.mean() - half), float(z.mean() + half)]}
                if k in boot[a]:
                    e[k]["speaker_ci"] = np.quantile(boot[a][k] - boot[b][k], [.025, .975]).tolist()
    # written rule, in order
    E, G = ([res["sets"][s]["contrasts"][k] for k in ("HS - HS-shuffle", "HS - HL")] for s in ("eval_600", "gmu"))
    if any(e["within"]["seed_ci"][1] < .005 for e in E):
        res["decision"] = "CLOSE"
    elif (all(e["within"]["seed_ci"][0] > 0 and e["within"]["speaker_ci"][0] > 0 and e["recall_at_5pct_frr"]["mean"] >= 0 for e in E)
          and all(e["within"]["mean"] > 0 for e in G)):
        res["decision"] = "PASS"
    else:
        res["decision"] = "INCONCLUSIVE"
    (out / "rc1_part_b_results.json").write_text(json.dumps(res, indent=1), encoding="utf8")


if __name__ == "__main__":
    cmd, d, a = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    if cmd == "features":
        features(d)
    elif cmd == "h0":
        pa.SEEDS = range(int(a[0]), int(a[1]) + 1)
        pa.train(d, 18, False)
    elif cmd == "train":
        train(d, Path(a[0]), range(int(a[1]), int(a[2]) + 1))
    else:
        score(d, Path(a[0]))

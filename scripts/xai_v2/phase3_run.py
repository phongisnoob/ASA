"""Phase 3: what the target phone, its context and the silence contribute to a detector's score.
Plan: phase_3_plan.md.

python -m scripts.xai_v2.phase3_run plan      --data-root D:/Project/ASA-platform
python -m scripts.xai_v2.phase3_run score     --data-root D:/Project/ASA-platform [--limit N]
python -m scripts.xai_v2.phase3_run aggregate --data-root D:/Project/ASA-platform
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.xai.adapters import SR, normalise
from scripts.xai_v2 import phase1_run as run
from scripts.xai_v2 import phase1_sample as ps
from scripts.xai_v2 import phase1_stats as st
from scripts.xai_v2 import phase2_bands as pb
from scripts.xai_v2 import phase3_groups as gr
from scripts.xai_v2.additive_noise import seed_of
from scripts.xai_v2.phase0_baseline import OUT, REPO, write_json

WORK, RESULTS = REPO / ".tmp/xai_v2/phase3", OUT / "phase_3"
SEED = 20261228
PER_SPEAKER = 15
CORPORA, KINDS, BATCH = ("epadb", "l2arctic"), run.KINDS, 8
FILLS = ("donor0", "donor1", "donor2", "zero", "pink", "free_norm")
DONORS = FILLS[:3]
LAYERS = (0, 1, 4, 8, 12, 16, 18)  # 0: CNN features after projection, before position and attention
STATES = {"near": gr.bits("near"), "far": gr.bits("far"), "silence": gr.bits("silence"),
          "context": gr.bits("near", "far", "silence"), "target": gr.bits("target")}  # fmt: skip


def draw(utts, seen: set[str]) -> list[tuple[str, str, int, int]]:
    """(speaker, utterance, a mispronounced phone, a correct phone). `seen` is not left out."""
    pool = defaultdict(list)
    for u in sorted(utts, key=lambda u: u.sid):
        fine = [
            i for i, p in sorted(u.phones.items()) if np.isfinite(p["linear_l18"]["log_margin"])
        ]
        wrong = [i for i in fine if u.phones[i]["label"] != "correct"]
        right = [i for i in fine if u.phones[i]["label"] == "correct"]
        if wrong and right:
            pool[u.speaker].append((u.sid, wrong, right))
    out = []
    for k, speaker in enumerate(sorted(pool)):
        rng, mine = np.random.default_rng([SEED, k]), pool[speaker]
        # utterances that no earlier phase used come first
        order = sorted(rng.permutation(len(mine)), key=lambda j: mine[j][0] in seen)
        for j in order[:PER_SPEAKER]:
            sid, wrong, right = mine[j]
            out.append((speaker, sid, int(rng.choice(wrong)), int(rng.choice(right))))
    return out


def sample_of(s: run.Session, corpus: str) -> tuple[list, set[str]]:
    seen = ps.seen_utterances(s.ctx, corpus, ps.reference_rows())
    seen |= {r[1] for r in s.sample[corpus]} | {r[1] for r in pb.sample_of(s, corpus)}
    return draw(s.ctx["utts"][corpus], seen), seen


def plan(root: Path) -> None:
    s = run.Session(root, "cpu")
    out: dict = {"seed": SEED, "corpora": {}}
    for c in CORPORA:
        sample, seen = sample_of(s, c)
        utts = {u.sid: u for u in s.ctx["utts"][c]}
        size = defaultdict(list)
        for _, sid, *both in sample:
            u = utts[sid]
            wav = u.wave()
            power = np.concatenate([[0], np.cumsum(wav.astype(np.float64) ** 2)])
            for i in both:
                g = gr.groups_of(u.segments, i, u.silences, len(wav) / SR)
                for k, v in g.items():
                    edge = [(round(a * SR), min(len(wav), round(b * SR))) for a, b in v]
                    energy = sum(power[b] - power[a] for a, b in edge) / power[-1]
                    size[k].append((sum(b - a for a, b in v), energy))
        out["corpora"][c] = {
            "sample_sha256": ps.sample_hash(sample), "utterances": len(sample),
            "utterances_per_speaker": dict(Counter(r[0] for r in sample)),
            "utterances_used_in_earlier_phases": sum(r[1] in seen for r in sample),
            "labels": Counter(utts[r[1]].phones[r[2]]["label"] for r in sample),
            "groups": {k: {"median_seconds": float(np.median([x[0] for x in v])),
                           "median_share_of_energy": float(np.median([x[1] for x in v])),
                           "empty": sum(x[0] == 0 for x in v), "phones": len(v)}
                       for k, v in size.items()},
        }  # fmt: skip
    write_json(RESULTS / "plan.json", out)
    print(json.dumps(out, indent=1))


# ---- scoring -------------------------------------------------------------------------------------


def waves_of(wav: np.ndarray, u, idx: int, pool: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """{"frozen" | "free": {name: wave}}; frozen = normalised with the original's statistics."""
    g = gr.groups_of(u.segments, idx, u.silences, len(wav) / SR)
    fills = {}
    for d in DONORS:
        shift = seed_of(SEED, u.sid, d) % len(pool)
        fills[d] = gr.background(np.roll(pool, -shift), wav, u.silences)
    fills["zero"] = np.zeros_like(wav)
    fills["pink"] = gr.pt.baseline_wave(len(wav), "pink_noise", seed_of(SEED, u.sid) % 2**32)
    frozen = {"original": wav}
    for name, noise in fills.items():
        for kept in range(gr.FULL):
            frozen[f"{name}/{kept}"] = gr.keep(wav, g, kept, noise)
    noise = fills["donor0"]
    for k, ring in enumerate(gr.rings(u.segments, idx, u.silences, len(wav) / SR)):
        frozen[f"ring/{k}"] = gr.remove(wav, ring, noise)
    frozen["neighbours"] = gr.remove(wav, gr.neighbours(u.segments, idx), noise)
    s = u.segments[idx]
    at = float(np.random.default_rng([SEED, seed_of(u.sid, idx) % 2**32]).random())
    frozen["far_as_long_as_target"] = gr.remove(
        wav, gr.stretch_of(g["far"], s.t_end - s.t_start, at), noise
    )
    free = {f"free_norm/{k}": frozen[f"donor0/{k}"] for k in range(gr.FULL)}
    return {"frozen": frozen, "free": free}


def states(trunk, waves: np.ndarray, frames: np.ndarray, stats) -> np.ndarray:
    """[wave, layer, H]: mean over the target's frames of the representation at LAYERS."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        x = torch.from_numpy(normalise(waves, stats)).to(trunk.device)
        h = trunk.feature_projection(trunk.cnn(x))[0]
        out = [h[:, frames].mean(1)]
        h = h + trunk.pos_conv_embed(h)
        for n, layer in enumerate(trunk.layers, start=1):
            h = layer(h)[0]
            if n in LAYERS:
                out.append(h[:, frames].mean(1))
        return torch.stack(out, 1).float().cpu().numpy()


def score(root: Path, limit: int | None) -> None:
    import torch

    planned = json.loads((RESULTS / "plan.json").read_text(encoding="utf-8"))["corpora"]
    s = run.Session(root, "cuda")
    models = s.rd.load_models(list(CORPORA), list(KINDS), "cuda")
    WORK.mkdir(parents=True, exist_ok=True)
    kept_states: dict[str, np.ndarray] = {}
    start, done = time.time(), 0
    with (WORK / ("pilot.jsonl" if limit else "scores.jsonl")).open("w", encoding="utf-8") as f:
        for c in CORPORA:
            sample, _ = sample_of(s, c)
            if ps.sample_hash(sample) != planned[c]["sample_sha256"]:
                raise SystemExit(f"{c}: the sample differs from the planned one")
            utts = {u.sid: u for u in s.ctx["utts"][c]}
            donors = s.rd.make_donors(s.ctx["utts"][c], {r[1] for r in sample})
            for speaker, sid, *both in sample[:limit]:
                u = utts[sid]
                wav, pool = u.wave(), donors[speaker]["wav"]
                stats = (float(wav.mean()), float(wav.std()))
                for idx in both:
                    made = waves_of(wav, u, idx, pool)
                    row = {"corpus": c, "speaker": speaker, "sid": sid, "idx": idx,
                           "phone": u.segments[idx].phone, "label": u.phones[idx]["label"],
                           "logit": {}, "decision": {}}  # fmt: skip
                    for kind in KINDS:
                        m = models[s.rd.fold_of(c, speaker), kind]
                        row["logit"][kind], row["decision"][kind] = {}, {}
                        for how, waves in made.items():
                            x = np.stack(list(waves.values()))
                            ns = stats if how == "frozen" else None
                            got = [m.predict_batch(x[a : a + BATCH], u.segments, idx, ns)
                                   for a in range(0, len(x), BATCH)]  # fmt: skip
                            for key, name in (("logit", "logit"), ("decision", "decision_op1")):
                                v = np.concatenate([r[name] for r in got])
                                row[key][kind] |= dict(zip(waves, v.tolist(), strict=True))
                    old = -u.phones[idx]["linear_l18"]["log_margin"]
                    row["published_logit_difference"] = row["logit"]["linear_l18"]["original"] - old
                    f.write(json.dumps(row) + "\n")
                    # the frames the DirectMD head pools for this phone
                    trunk, n = m.trunk, (len(wav) - 400) // 320 + 1
                    a, b = m._md_spans([u.segments[idx]], n)[0].tolist()
                    x = np.stack([wav] + [made["frozen"][f"donor0/{gr.FULL & ~g}"]
                                          for g in STATES.values()])  # fmt: skip
                    for how, ns in (("frozen", stats), ("free", None)):
                        kept_states[f"{c}|{speaker}|{sid}|{idx}|{how}"] = states(
                            trunk, x, np.arange(a, b), ns
                        )
                    done += 1
                if done % 20 == 0:
                    pace = (time.time() - start) / done
                    print(c, done, f"phones, {pace:.2f} s each", flush=True)
                    torch.cuda.empty_cache()
    np.savez(WORK / ("pilot_states.npz" if limit else "states.npz"), **kept_states)  # type: ignore[arg-type]


# ---- statistics ----------------------------------------------------------------------------------


def coalitions(row: dict, kind: str, fill: str) -> np.ndarray:
    x = row["logit"][kind]
    return np.array([x[f"{fill}/{k}"] for k in range(gr.FULL)] + [x["original"]])


def donor_mean(row: dict, kind: str) -> np.ndarray:
    return np.mean([coalitions(row, kind, d) for d in DONORS], 0)


def pairs_of(rows: list[dict]) -> list[tuple[dict, dict]]:
    """(mispronounced phone, correct phone) of the same utterance, in sample order."""
    out = list(zip(rows[::2], rows[1::2], strict=True))
    assert all(a["sid"] == b["sid"] and a["label"] != "correct" == b["label"] for a, b in out)
    return out


def separation(pair: tuple[dict, dict], kind: str, fill: str | None = None) -> np.ndarray:
    """v(S) of the plan: score of the wrong phone minus score of the correct one, [16]."""
    wrong, right = ((coalitions(r, kind, fill) if fill else donor_mean(r, kind)) for r in pair)
    return wrong - right


T, C = gr.bits("target"), gr.CONTEXT


def h1(v: np.ndarray) -> float:
    return float(gr.interaction(v, T, C))


def h2(v: np.ndarray) -> float:
    return float(gr.loss(v, T) - gr.loss(v, C))


RETAINED = {
    "target_only": T,
    "context_only": gr.bits("near", "far", "silence"),
    "target_near": gr.bits("target", "near"),
    "target_far": gr.bits("target", "far"),
    "target_silence": gr.bits("target", "silence"),
    "nothing": 0,
    "all": gr.FULL,
}


def of_model(pairs: list, seen: set[str], kind: str, test: bool) -> dict:
    who = [p[0]["speaker"] for p in pairs]
    v = np.stack([separation(p, kind) for p in pairs])

    def s(values, test: bool = False, some=None) -> dict:
        rows = zip(who, map(float, values), strict=True)
        return st.summary([r for i, r in enumerate(rows) if some is None or some[i]], test)

    def tests(vv: np.ndarray, some=None) -> dict:
        return {"H1": s(map(h1, vv), some=some), "H2": s(map(h2, vv), some=some)}

    phi, pair = gr.shapley(v), gr.pair_index(v)
    single = {}
    for name, at in (("mispronounced", 0), ("correct", 1)):
        w = np.stack([donor_mean(p[at], kind) for p in pairs])
        f, flips = gr.shapley(w), {}
        for g in (*gr.GROUPS, "near+far"):
            k = gr.FULL & ~gr.bits(*g.split("+"))
            flips[g] = float(np.mean([p[at]["decision"][kind][f"{d}/{k}"]
                                      != p[at]["decision"][kind]["original"]
                                      for p in pairs for d in DONORS]))  # fmt: skip
        single[name] = {
            "loss_when_removed": {g: s(gr.loss(w, gr.bits(g))) for g in gr.GROUPS},
            "shapley": {g: s(f[:, k]) for k, g in enumerate(gr.GROUPS)},
            "abs_shapley": {g: s(abs(f[:, k])) for k, g in enumerate(gr.GROUPS)},
            "share_of_decisions_changed": flips,
        }
    ring = {}
    names = [f"ring/{k}" for k in range(len(gr.DISTANCES) - 1)] + [
        "neighbours",
        "far_as_long_as_target",
        f"donor0/{gr.FULL & ~T}",
    ]
    for name in names:
        d = [[abs(r["logit"][kind]["original"] - r["logit"][kind][name]) for r in p] for p in pairs]
        ring[name] = s(np.mean(d, 1))
    kinds_of_error = [p[0]["label"] for p in pairs]
    return {
        "H1": s(map(h1, v), test), "H2": s(map(h2, v), test),
        "separation_full": s(v[:, gr.FULL]),
        "loss_when_removed": {g: s(gr.loss(v, gr.bits(*g.split("+"))))
                              for g in (*gr.GROUPS, "near+far")},
        "separation_retained": {k: s(v[:, b]) for k, b in RETAINED.items()},
        "comprehensiveness_target": s(gr.loss(v, T)),
        "sufficiency_target": s(v[:, gr.FULL] - v[:, T]),
        "interactions": {f"{a}x{b}": s(gr.interaction(v, gr.bits(a), gr.bits(b)))
                         for j, a in enumerate(gr.GROUPS) for b in gr.GROUPS[j + 1:]},
        "shapley": {g: s(phi[:, k]) for k, g in enumerate(gr.GROUPS)},
        "shapley_pair_index": {f"{a}x{b}": s(pair[:, i, j]) for i, a in enumerate(gr.GROUPS)
                               for j, b in enumerate(gr.GROUPS) if i < j},
        "max_efficiency_error": float(np.max(abs(phi.sum(1) - v[:, gr.FULL] + v[:, 0]))),
        "by_fill": {f: tests(np.stack([separation(p, kind, f) for p in pairs])) for f in FILLS},
        "by_error_type": {k: tests(v, [x == k for x in kinds_of_error])
                          for k in sorted(set(kinds_of_error))},
        "only_new_utterances": tests(v, [p[0]["sid"] not in seen for p in pairs]),
        "phones": single, "abs_change_by_distance": ring,
    }  # fmt: skip


def layers_of(corpus: str, how: str) -> dict:
    """Movement of the target's representation. `l2`: distance over the mean distance between two
    phones of the sample at that layer; both after scaling every dimension by its SD there."""
    data = np.load(WORK / "states.npz")
    keys = [k for k in data.files if k.startswith(f"{corpus}|") and k.endswith(f"|{how}")]
    x = np.stack([data[k] for k in keys]).astype(np.float64)  # [phone, wave, layer, H]
    who = [tuple(k.split("|")[1:3]) for k in keys]
    rng, out = np.random.default_rng(SEED), {}
    i, j = rng.integers(0, len(x), (2, 5000))
    i, j = i[i != j], j[i != j]
    for n, layer in enumerate(LAYERS):
        z = (x[:, :, n] - x[:, 0, n].mean(0)) / (x[:, 0, n].std(0) + 1e-9)
        o = z[:, 0]
        unit = np.linalg.norm(o[i] - o[j], axis=1).mean()
        at: dict = {}
        for k, name in enumerate(STATES, start=1):
            moved = z[:, k]
            cos = 1 - (o * moved).sum(1) / np.linalg.norm(o, axis=1) / np.linalg.norm(moved, axis=1)
            l2 = np.linalg.norm(o - moved, axis=1) / unit
            at[name] = {"l2": by_phone(who, l2), "cosine_distance": by_phone(who, cos),
                        "cka": gr.debiased_cka(o, moved)}  # fmt: skip
        out[str(layer)] = at
    return out


def by_phone(who: list[tuple], values: np.ndarray) -> dict:
    found = defaultdict(list)
    for k, v in zip(who, values, strict=True):
        found[k].append(v)
    return st.summary([(speaker, float(np.mean(v))) for (speaker, _), v in found.items()])


def table(rows: list[dict]) -> None:
    with (RESULTS / "coalitions_per_phone.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["corpus", "sample_id", "position", "phone", "label", "model", "fill",
                    *(f"kept_{k}" for k in range(gr.FULL + 1))])  # fmt: skip
        for r in rows:
            for kind in KINDS:
                for fill in FILLS:
                    w.writerow([r["corpus"], r["sid"], r["idx"], r["phone"], r["label"], kind, fill,
                                *(f"{x:.5f}" for x in coalitions(r, kind, fill))])  # fmt: skip


def aggregate(root: Path) -> None:
    rows = [json.loads(x) for x in (WORK / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    planned = json.loads((RESULTS / "plan.json").read_text(encoding="utf-8"))["corpora"]
    s = run.Session(root, "cpu")
    out: dict = {"family": 4, "corpora": {}}
    for c in CORPORA:
        pairs = pairs_of([r for r in rows if r["corpus"] == c])
        sample = [(a["speaker"], a["sid"], a["idx"], b["idx"]) for a, b in pairs]
        if ps.sample_hash(sample) != planned[c]["sample_sha256"]:
            raise SystemExit(f"{c}: the records are not the planned sample")
        bad = [r["sid"] for p in pairs for r in p for k in KINDS
               if not np.isfinite(list(r["logit"][k].values())).all()]  # fmt: skip
        if bad:
            raise SystemExit(f"{c}: scores that are not finite: {bad[:3]}")
        seen = sample_of(s, c)[1]
        out["corpora"][c] = {
            "utterances": len(pairs), "phones": 2 * len(pairs),
            "error_types": Counter(p[0]["label"] for p in pairs),
            "max_difference_from_published_logit": max(
                abs(r["published_logit_difference"]) for p in pairs for r in p),
            "models": {k: of_model(pairs, seen, k, c == "epadb") for k in KINDS},
        }  # fmt: skip
    m = out["corpora"]["epadb"]["models"]
    out["holm"] = st.holm({f"{h}_{k}": m[k][h]["p"] for h in ("H1", "H2") for k in KINDS})
    write_json(RESULTS / "interactions.json", out)
    layers = {c: {how: layers_of(c, how) for how in ("frozen", "free")} for c in CORPORA}
    write_json(RESULTS / "layers.json", layers)
    table(rows)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=("plan", "score", "aggregate"))
    a.add_argument("--data-root", type=Path, required=True)
    a.add_argument("--limit", type=int, help="pilot: utterances per corpus")
    o = a.parse_args()
    if o.step == "score":
        score(o.data_root, o.limit)
    else:
        {"plan": plan, "aggregate": aggregate}[o.step](o.data_root)


if __name__ == "__main__":
    main()

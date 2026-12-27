"""P3: is a detector more sensitive to the characteristic band of a phone than to another band of
the same phone with the same energy? Plan: phase_2_plan.md, sections 5 and 10.

python -m scripts.xai_v2.phase2_bands design    --data-root D:/Project/ASA-platform
python -m scripts.xai_v2.phase2_bands score     --data-root D:/Project/ASA-platform
python -m scripts.xai_v2.phase2_bands aggregate --data-root D:/Project/ASA-platform
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

from scripts.xai_v2 import phase1_run as run
from scripts.xai_v2 import phase1_sample as ps
from scripts.xai_v2 import phase1_stats as st
from scripts.xai_v2 import phase2_audio as au
from scripts.xai_v2.phase0_baseline import OUT, REPO, write_json
from scripts.xai_v2.phase2_tokens import GROUPS, MIN_SECONDS, SEED, group, read

WORK, RESULTS = REPO / ".tmp/xai_v2/phase2", OUT / "phase_2"
CORPORA = ("epadb", "l2arctic")
N_BANDS = len(au.EDGES) - 1
WIDTH = 2  # bands in a characteristic region
PER_GROUP = 1000  # phones per corpus and group used to find the bands
CLOSE = 2.0  # regions whose energies differ by less than this factor
NEAR = 0.1
N_TESTS = 6  # P1 and P2 are blocked but still count in the Holm family of the plan
KINDS = run.KINDS
BATCH = 8


# ---- design: no detector is involved -------------------------------------------------------------


def characteristic(levels: dict[str, np.ndarray]) -> dict[str, tuple[int, int]]:
    """{group: [n, bands] dB} -> the WIDTH neighbouring bands in which the group exceeds the other
    groups most, as a difference of means over the pooled standard deviation."""
    out = {}
    for g, own in levels.items():
        rest = np.concatenate([v for k, v in levels.items() if k != g])
        d = (own.mean(0) - rest.mean(0)) / np.sqrt((own.var(0) + rest.var(0)) / 2 + 1e-9)
        score = [d[k : k + WIDTH].mean() for k in range(N_BANDS - WIDTH + 1)]
        k = int(np.argmax(score))
        out[g] = (k, k + WIDTH - 1)
    return out


def control(energy: dict[tuple[int, int], float], own: tuple[int, int]) -> tuple[int, int]:
    """The WIDTH neighbouring bands outside `own` whose energy is closest to that of `own`."""
    others = [r for r in energy if r[1] < own[0] or r[0] > own[1]]
    return min(others, key=lambda r: (abs(np.log((energy[r] + 1e-20) / (energy[own] + 1e-20))), r))


def draw(utts, seen: set[str]) -> list[tuple[str, str, int, int]]:
    """(speaker, utterance, a substituted phone, a correct phone), at most 10 utterances each."""
    pool = defaultdict(list)
    for u in sorted(utts, key=lambda u: u.sid):
        fine = [i for i, p in sorted(u.phones.items())
                if np.isfinite(p["linear_l18"]["log_margin"])
                and u.segments[i].t_end - u.segments[i].t_start >= MIN_SECONDS]  # fmt: skip
        wrong, right = ([i for i in fine if u.phones[i]["label"] == k]
                        for k in ("substitution", "correct"))  # fmt: skip
        if wrong and right and u.sid not in seen:
            pool[u.speaker].append((u.sid, wrong, right))
    out = []
    for k, speaker in enumerate(sorted(pool)):
        rng, mine = np.random.default_rng([SEED, 2, k]), pool[speaker]
        for j in rng.choice(len(mine), min(ps.PER_SPEAKER, len(mine)), replace=False):
            sid, wrong, right = mine[j]
            out.append((speaker, sid, int(rng.choice(wrong)), int(rng.choice(right))))
    return out


def sample_of(s: run.Session, corpus: str) -> list[tuple[str, str, int, int]]:
    seen = ps.seen_utterances(s.ctx, corpus, ps.reference_rows())
    return draw(s.ctx["utts"][corpus], seen)


def design(root: Path) -> None:
    from scripts.xai.adapters import load_raw_wave

    tokens = [t for t in read(root) if t.said == t.target]
    out: dict = {"band_edges_hz": au.EDGES.tolist(), "corpora": {}}
    s = run.Session(root, "cuda")
    for c in CORPORA:
        rng, levels = np.random.default_rng(SEED), {}
        for g in GROUPS:
            mine = [t for t in tokens if t.corpus == c and group(t.target) == g]
            pick = rng.choice(len(mine), min(PER_GROUP, len(mine)), replace=False)
            some = [mine[i] for i in pick]
            levels[g] = np.array(
                [au.band_levels(load_raw_wave(x.wav), (x.start, x.end)) for x in some]
            )
        sample = sample_of(s, c)
        out["corpora"][c] = {
            "phones_measured": {g: len(v) for g, v in levels.items()},
            "mean_level_db": {g: v.mean(0).tolist() for g, v in levels.items()},
            "characteristic_bands": characteristic(levels),
            "utterances_per_speaker": dict(Counter(r[0] for r in sample)),
            "sample_sha256": ps.sample_hash(sample),
        }  # fmt: skip
    write_json(RESULTS / "bands_design.json", out)
    print(json.dumps({c: {k: v for k, v in d.items() if k != "mean_level_db"}
                      for c, d in out["corpora"].items()}, indent=1))  # fmt: skip


# ---- scoring -------------------------------------------------------------------------------------


def edits(wav: np.ndarray, target: tuple[float, float], own: tuple[int, int]) -> dict:
    """Edited waves. `characteristic` and `control` take a component of the same energy out of the
    target; the two `whole_` edits take out all that the regions hold."""
    end = len(wav) / au.SR
    near = [(max(0.0, target[0] - NEAR), target[0]), (target[1], min(end, target[1] + NEAR))]
    far = [(0.0, near[0][0]), (near[1][1], end)]
    waves = {"original": wav}
    for name, where in (("target", [target]), ("near", near), ("far", far)):
        for k in range(N_BANDS):
            waves[f"{name}/{k}"] = au.attenuate(wav, au.band_part(wav, where, k, k))
    parts = {(k, k + WIDTH - 1): au.band_part(wav, [target], k, k + WIDTH - 1)
             for k in range(N_BANDS - WIDTH + 1)}  # fmt: skip
    energy = {r: float(np.sum(x**2)) for r, x in parts.items()}
    other = control(energy, own)
    least = min(energy[own], energy[other])
    for name, r in (("characteristic", own), ("control", other)):
        waves[name] = au.attenuate(wav, parts[r], least)
        waves[f"whole_{name}"] = au.attenuate(wav, parts[r])
    info = {"control_bands": other, "energy_of_control_over_characteristic":
            energy[other] / max(energy[own], 1e-20)}  # fmt: skip
    return {"waves": waves, "info": info}


def score(root: Path) -> None:
    import torch

    planned = json.loads((RESULTS / "bands_design.json").read_text(encoding="utf-8"))["corpora"]
    s = run.Session(root, "cuda")
    models = s.rd.load_models(list(CORPORA), list(KINDS), "cuda")
    with (WORK / "bands.jsonl").open("w", encoding="utf-8") as f:
        for c in CORPORA:
            sample, utts = sample_of(s, c), {u.sid: u for u in s.ctx["utts"][c]}
            if ps.sample_hash(sample) != planned[c]["sample_sha256"]:
                raise SystemExit(f"{c}: the sample differs from the planned one")
            for n, (speaker, sid, *both) in enumerate(sample):
                u = utts[sid]
                wav = u.wave()
                stats = (float(wav.mean()), float(wav.std()))
                for idx in both:
                    g = u.segments[idx]
                    kind_of = group(g.phone)
                    made = edits(wav, (g.t_start, g.t_end),
                                 tuple(planned[c]["characteristic_bands"][kind_of]))  # fmt: skip
                    names, waves = list(made["waves"]), np.stack(list(made["waves"].values()))
                    row = {"corpus": c, "speaker": speaker, "sid": sid, "idx": idx,
                           "phone": g.phone, "group": kind_of, "label": u.phones[idx]["label"],
                           "info": made["info"], "logit": {}, "decision": {}}  # fmt: skip
                    for kind in KINDS:
                        m = models[s.rd.fold_of(c, speaker), kind]
                        got = [m.predict_batch(waves[a : a + BATCH], u.segments, idx, stats)
                               for a in range(0, len(waves), BATCH)]  # fmt: skip
                        f_ = np.concatenate([x["logit"] for x in got])
                        d = np.concatenate([x["decision_op1"] for x in got])
                        row["logit"][kind] = dict(zip(names, map(float, f_), strict=True))
                        row["decision"][kind] = dict(zip(names, map(bool, d), strict=True))
                        if kind == "linear_l18":
                            old = -u.phones[idx][kind]["log_margin"]
                            row["published_logit_difference"] = float(f_[0] - old)
                    f.write(json.dumps(row) + "\n")
                if n % 10 == 0:
                    print(c, n, "of", len(sample), flush=True)
                    torch.cuda.empty_cache()


# ---- statistics ----------------------------------------------------------------------------------


def change(row: dict, kind: str, name: str) -> float:
    return row["logit"][kind][name] - row["logit"][kind]["original"]


def p3(row: dict, kind: str, prefix: str = "") -> float:
    """|change| for the characteristic region minus |change| for the control region."""
    a, b = (abs(change(row, kind, prefix + n)) for n in ("characteristic", "control"))
    return a - b


def is_close(row: dict) -> bool:
    return bool(abs(np.log(row["info"]["energy_of_control_over_characteristic"])) <= np.log(CLOSE))


def by_utterance(rows: list[dict], value: Callable[[dict], float]) -> list[tuple[str, float]]:
    """(speaker, mean over the phones of one utterance that have a value)"""
    found = defaultdict(list)
    for r in rows:
        found[r["speaker"], r["sid"]].append(value(r))
    return [(speaker, float(np.mean(ok)) if (ok := [x for x in v if np.isfinite(x)]) else st.NAN)
            for (speaker, _), v in found.items()]  # fmt: skip


def of_model(rows: list[dict], kind: str, test: bool) -> dict:
    def difference(some: list[dict], test: bool = False, prefix: str = "") -> dict:
        return st.summary(by_utterance(some, lambda r: p3(r, kind, prefix)), test)

    def size(part: str) -> dict:
        return st.summary(by_utterance(rows, lambda r: abs(change(r, kind, part))))

    def flipped(part: str) -> float:
        d = [r["decision"][kind] for r in rows]
        return float(np.mean([x[part] != x["original"] for x in d]))

    def profile(some: list[dict], where: str) -> list[float]:
        return [float(np.mean([abs(change(r, kind, f"{where}/{k}")) for r in some]))
                for k in range(N_BANDS)]  # fmt: skip

    parts = ("characteristic", "control", "whole_characteristic", "whole_control")
    groups = {g: [r for r in rows if g in ("all", r["group"])] for g in ("all", *GROUPS)}
    labels = {k: [r for r in rows if r["label"] == k] for k in ("correct", "substitution")}
    return {
        "P3": difference(rows, test),
        "whole_regions": difference(rows, prefix="whole_"),
        "P3_if_energies_are_close": difference([r for r in rows if is_close(r)]),
        "abs_change": {k: size(k) for k in parts},
        "share_of_decisions_changed": {k: flipped(k) for k in parts},
        "P3_by_group": {g: difference(v) for g, v in groups.items() if g != "all"},
        "P3_by_label": {k: difference(v) for k, v in labels.items()},
        "whole_regions_by_group": {
            g: difference(v, prefix="whole_") for g, v in groups.items() if g != "all"
        },
        "abs_change_whole_band": {
            g: {w: profile(v, w) for w in ("target", "near", "far")} for g, v in groups.items() if v
        },
    }


def per_phone(rows: list[dict]) -> None:
    """One line per phone and detector: the signed change of the logit after every edit."""
    edited = [k for k in rows[0]["logit"][KINDS[0]] if k != "original"]
    with (RESULTS / "bands_per_phone.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["corpus", "sample_id", "position", "phone", "group", "label", "model",
                    "original_logit", "control_bands", "control_over_characteristic_energy",
                    *edited])  # fmt: skip
        for r in rows:
            for kind in KINDS:
                w.writerow([r["corpus"], r["sid"], r["idx"], r["phone"], r["group"], r["label"],
                            kind, f"{r['logit'][kind]['original']:.6f}",
                            "-".join(map(str, r["info"]["control_bands"])),
                            f"{r['info']['energy_of_control_over_characteristic']:.6g}",
                            *(f"{change(r, kind, k):.6f}" for k in edited)])  # fmt: skip


def check_complete(rows: list[dict]) -> None:
    """The records must be exactly the planned sample: two phones per utterance, in its order."""
    planned = json.loads((RESULTS / "bands_design.json").read_text(encoding="utf-8"))["corpora"]
    for c in CORPORA:
        mine = [r for r in rows if r["corpus"] == c]
        sample = [(a["speaker"], a["sid"], a["idx"], b["idx"])
                  for a, b in zip(mine[::2], mine[1::2], strict=False)]  # fmt: skip
        if len(mine) % 2 or ps.sample_hash(sample) != planned[c]["sample_sha256"]:
            raise SystemExit(
                f"{c}: bands.jsonl is not the planned sample; run the score step again"
            )


def aggregate() -> None:
    rows = [json.loads(x) for x in (WORK / "bands.jsonl").read_text(encoding="utf-8").splitlines()]
    check_complete(rows)
    out: dict = {"family": N_TESTS, "corpora": {}}
    p = {f"{h}_{k}": st.NAN for h in ("P1", "P2", "P3") for k in KINDS}  # P1, P2: blocked
    assert len(p) == N_TESTS
    for c in CORPORA:
        mine = [r for r in rows if r["corpus"] == c]
        ratio = [r["info"]["energy_of_control_over_characteristic"] for r in mine]
        out["corpora"][c] = {
            "phones": len(mine), "phones_by_group": dict(Counter(r["group"] for r in mine)),
            "control_over_characteristic_energy_quartiles":
                [float(v) for v in np.quantile(ratio, (0.25, 0.5, 0.75))],
            "phones_with_close_energies": sum(map(is_close, mine)),
            "max_difference_from_published_logit": max(
                abs(r["published_logit_difference"]) for r in mine),
            "models": {k: of_model(mine, k, c == "epadb") for k in KINDS},
        }  # fmt: skip
        if c == "epadb":
            p |= {f"P3_{k}": m["P3"]["p"] for k, m in out["corpora"][c]["models"].items()}
    out["holm"] = {k: None if np.isnan(v) else v for k, v in st.holm(p).items()}
    write_json(RESULTS / "bands.json", out)
    per_phone(rows)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=("design", "score", "aggregate"))
    a.add_argument("--data-root", type=Path, required=True)
    o = a.parse_args()
    if o.step == "aggregate":
        aggregate()
    else:
        {"design": design, "score": score}[o.step](o.data_root)


if __name__ == "__main__":
    main()

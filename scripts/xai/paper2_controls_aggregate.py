"""Statistics of Paper 2 v4 (protocol section 9) -> docs/reports/xai_audit/results/paper2_v4.json

python scripts/xai/paper2_controls_aggregate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
from scripts.xai import paper2_aggregate as agg  # noqa: E402
from scripts.xai import paper2_audit as p2  # noqa: E402
from scripts.xai import paper2_controls as c4  # noqa: E402
from scripts.xai import run_xai_demo as v1  # noqa: E402

OUT = p2.OUT / "results/paper2_v4.json"
FAMILIES = {"public": ("public",),
            **{f: tuple(f"{f}_s{s}" for s in c4.SEEDS)
               for f in ("headonly", "fullft", "linear", *c4.ARMS)}}  # fmt: skip
NONINFERIOR = -0.01
MIN_SHIFT = 0.5  # logit: a far edit that moves the score less leaves nothing to localise


def load(stage: str, systems=c4.SYSTEMS) -> list[dict]:
    return [v1.Cache(c4.WORK / f"out/{stage}_{s}.jsonl", "v4").data for s in systems]


def auc_draws(y: np.ndarray, s: np.ndarray, w: np.ndarray, u: np.ndarray) -> np.ndarray:
    """ROC-AUC per bootstrap row, equal to paper2_aggregate.auc_draws: the wins of the errors of
    unit a over the correct phones of unit b are counted once, then weighted by w_a * w_b."""
    n = w.shape[1]
    pos, neg = y == 1, y == 0
    sp, up = s[pos], u[pos]
    wins = np.zeros((n, n))
    order = np.argsort(u[neg], kind="stable")
    values, units = s[neg][order], u[neg][order]
    for b, part in zip(np.unique(units), np.split(values, np.flatnonzero(np.diff(units)) + 1),
                       strict=True):  # fmt: skip
        part = np.sort(part)
        k = np.searchsorted(part, sp, "left") + np.searchsorted(part, sp, "right")
        wins[:, b] = np.bincount(up, k / 2, n)
    total = (w @ np.bincount(up, minlength=n)) * (w @ np.bincount(units, minlength=n))
    return ((w @ wins) * w).sum(1) / total


def decide(cells: dict, sign: int = 1, bound: float = 0.0) -> str:
    """Section 9.1: the same side of `bound` on both corpora, or unclear."""
    lo, hi = zip(*(sorted(sign * x for x in c["ci95"]) for c in cells.values()), strict=True)
    return "supported" if min(lo) > bound else "refuted" if max(hi) < bound else "unclear"


def all_of(*verdicts: str) -> str:
    if set(verdicts) == {"supported"}:
        return "supported"
    return "refuted" if "refuted" in verdicts else "unclear"


def speaker_t(values: np.ndarray, speakers: np.ndarray) -> dict:
    """Mean of the speaker means with a t interval over speakers."""
    from scipy.stats import t

    m = np.array([np.nanmean(values[speakers == s]) for s in np.unique(speakers)])
    return t_cell(m, t)


def t_cell(m: np.ndarray, t) -> dict:
    half = t.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m))
    return {"point": m.mean(), "ci95": [m.mean() - half, m.mean() + half], "n_speakers": len(m),
            "n_positive": int((m > 0).sum())}  # fmt: skip


# ---- population ----------------------------------------------------------------------------------


def population(utts: list, caches: list[dict]) -> dict:
    from scipy.stats import t

    keep = [(u, i) for u in utts for i in sorted(u.phones) if p2.has_frame(u, i)]
    boot = v1.Boot({u.sid: u.speaker for u in utts})
    unit = boot.units([u.sid for u, _ in keep])
    spk = np.array([u.speaker for u, _ in keep])
    y = np.array([float(u.phones[i]["label"] != "correct") for u, i in keep])
    keys = [k for c in caches for k in c[utts[0].sid]]
    where = {k: c for c in caches for k in c[utts[0].sid]}
    x = {k: np.array([[where[k][u.sid][k][n][i] for u, i in keep] for n in range(len(c4.CONDS))])
         for k in keys}  # fmt: skip
    assert all(np.isfinite(v).all() for v in x.values())

    auc = {k: np.stack([auc_draws(y, v, boot.w, unit) for v in x[k]]) for k in keys}
    speakers = np.unique(spk)
    one = np.ones((1, 1))
    by_spk = {k: np.array([[auc_draws(y[spk == s], v[spk == s], one,
                                      np.zeros((spk == s).sum(), int))[0]
                            for s in speakers] for v in x[k]]) for k in keys}  # fmt: skip
    flagged, rates = {}, {}
    for k in keys:
        thr = {s: np.quantile(x[k][0][(spk != s) & (y == 0)], 0.95) for s in speakers}
        flagged[k] = x[k] >= np.array([thr[s] for s in spk])
        rates[k] = {"frr": (flagged[k] & (y == 0)), "recall": (flagged[k] & (y == 1)),
                    "flip": flagged[k] != flagged[k][0]}  # fmt: skip

    def cell(draws: np.ndarray, per_speaker: np.ndarray) -> dict:
        return boot.cell(draws, len(keep), unit) | {"speaker_t": t_cell(per_speaker, t)}

    mean = {f: np.mean([auc[k] for k in ks], 0) for f, ks in FAMILIES.items()}
    mean_spk = {f: np.mean([by_spk[k] for k in ks], 0) for f, ks in FAMILIES.items()}
    out: dict = {"n": len(keep), "n_errors": int(y.sum()), "n_utterances": len(utts),
                 "n_speakers": len(speakers), "families": {}, "contrasts": {}}
    group = {"frr": y == 0, "recall": y == 1, "flip": np.ones(len(y), bool)}
    for f, ks in FAMILIES.items():
        out["families"][f] = {}
        for n, cond in enumerate(c4.CONDS):
            r = {"auc": cell(mean[f][n], mean_spk[f][n]),
                 "loss": cell(mean[f][0] - mean[f][n], mean_spk[f][0] - mean_spk[f][n]),
                 "auc_seeds": [auc[k][n][0] for k in ks],
                 "loss_seeds": [auc[k][0][0] - auc[k][n][0] for k in ks]}  # fmt: skip
            for name, g in group.items():
                v = np.mean([rates[k][name][n] for k in ks], 0)
                r[name] = boot.mean(v[g], unit[g])
            out["families"][f][cond] = r

    def loss_gap(a: str, b: str, n: int) -> dict:
        return cell((mean[a][0] - mean[a][n]) - (mean[b][0] - mean[b][n]),
                    (mean_spk[a][0] - mean_spk[a][n]) - (mean_spk[b][0] - mean_spk[b][n]))

    for n, cond in enumerate(c4.CONDS):
        for a, b in (("fullft", "headonly"), ("fullft", "public"), ("headonly", "public"),
                     ("fullft", "clean1"), ("fullft", "linear")):  # fmt: skip
            out["contrasts"].setdefault(f"loss_{a}_vs_{b}", {})[cond] = loss_gap(a, b, n)
            out["contrasts"].setdefault(f"auc_{a}_vs_{b}", {})[cond] = cell(
                mean[a][n] - mean[b][n], mean_spk[a][n] - mean_spk[b][n])  # fmt: skip
        for a in ("clean1", "pink", "babble", "multi"):
            out["contrasts"].setdefault(f"auc_{a}_vs_clean3", {})[cond] = cell(
                mean[a][n] - mean["clean3"][n], mean_spk[a][n] - mean_spk["clean3"][n])  # fmt: skip
            out["contrasts"].setdefault(f"recall_{a}_vs_clean3", {})[cond] = boot.mean(
                (np.mean([rates[k]["recall"][n] for k in FAMILIES[a]], 0)
                 - np.mean([rates[k]["recall"][n] for k in FAMILIES["clean3"]], 0))[y == 1],
                unit[y == 1])  # fmt: skip
            out["contrasts"].setdefault(f"frr_{a}_vs_clean3", {})[cond] = boot.mean(
                (np.mean([rates[k]["frr"][n] for k in FAMILIES[a]], 0)
                 - np.mean([rates[k]["frr"][n] for k in FAMILIES["clean3"]], 0))[y == 0],
                unit[y == 0])  # fmt: skip
    out["reproduction"] = reproduction(keep, x)
    return out


def reproduction(keep: list, x: dict) -> dict:
    """clean1 and the linear heads against the published rows of every seed."""
    import tier2_report as tr

    out = {}
    for key, model in (("clean1", "directmd"), ("linear", "linear_l18")):
        corpus = keep[0][0].corpus
        rows = {(int(r["seed"]), r["sample_id"], int(r["phone_index"])): float(r["log_margin"])
                for r in tr.read_csv(v1.PUBLISHED[corpus, model])
                if r["log_margin"] and r["op"] == "OP2"}  # fmt: skip
        for s in c4.SEEDS:
            ref = np.array([rows.get((s, u.sid, u.segments[i].phone_index), np.nan)
                            for u, i in keep])  # fmt: skip
            if np.isfinite(ref).any():
                out[f"{key}_s{s}"] = {"n": int(np.isfinite(ref).sum()), "max_abs_logit_diff":
                                      float(np.nanmax(np.abs(x[f"{key}_s{s}"][0] + ref)))}
    return out


# ---- fills ---------------------------------------------------------------------------------------


def fill_values(r: dict, key: str, fill: str) -> dict:
    """|delta logit| of the regions of one target (natural fills: mean of the draws)."""
    logit = np.array(r["logit"][key], float)
    d: dict = {}
    for (f, region, draw), v in zip(r["rows"], np.abs(logit - logit[0]), strict=True):
        if f == fill:
            d.setdefault(region, {})[draw] = v
    out = {k: float(np.mean(list(v.values()))) for k, v in d.items()}
    target = d["target"]
    # window k against the target masked by the same fill wave
    wins = [float(v > target.get(k, target[0])) for k, v in d.get("matched", {}).items()]
    return {"target": out["target"], "far": out.get("far_speech", np.nan),
            "far_wins": float(out["far_speech"] > out["target"]) if "far_speech" in out else np.nan,
            "r_tc": out["target"] / max(out["outside"], 1e-9),
            "matched": out.get("matched", np.nan),
            "matched_wins": float(np.mean(wins)) if wins else np.nan}  # fmt: skip


def fills(utts: list, caches: list[dict], corpus: str) -> dict:
    boot = v1.Boot({u.sid: u.speaker for u in utts})
    rows = {k: [r for r in c.values() if r["corpus"] == corpus]
            for c in caches for k in next(iter(c.values()))["logit"]}  # fmt: skip
    order = [(r["sid"], r["rows"]) for r in rows["public"]]
    out: dict = {"n": len(order), "families": {}, "contrasts": {}}
    unit = boot.units([sid for sid, _ in order])
    spk = np.array([r["speaker"] for r in rows["public"]])
    val: dict = {}
    for f, ks in FAMILIES.items():
        out["families"][f] = {}
        for fill in ("pink", "natural"):
            per_seed = []
            for k in ks:
                assert [(r["sid"], r["rows"]) for r in rows[k]] == order
                v = [fill_values(r, k, fill) for r in rows[k]]
                per_seed.append({m: np.array([z[m] for z in v]) for m in v[0]})
            avg = {m: np.mean([s[m] for s in per_seed], 0) for m in per_seed[0]}
            val[f, fill] = avg
            out["families"][f][fill] = {
                "far_wins": boot.mean(avg["far_wins"], unit) | {
                    "speaker_t": speaker_t(avg["far_wins"], spk)},
                "matched_wins": boot.mean(avg["matched_wins"], unit) | {
                    "speaker_t": speaker_t(avg["matched_wins"], spk)},
                "r_tc": agg.medians(boot, avg["r_tc"], unit),
                "matched_wins_seeds": [float(np.nanmean(s["matched_wins"])) for s in per_seed],
                "far_wins_seeds": [float(np.nanmean(s["far_wins"])) for s in per_seed],
            }  # fmt: skip
    for a, b in (("fullft", "headonly"), ("fullft", "public"), ("fullft", "clean1"),
                 ("multi", "clean3")):  # fmt: skip
        for fill in ("pink", "natural"):
            for m in ("far_wins", "matched_wins"):
                d = val[a, fill][m] - val[b, fill][m]
                out["contrasts"].setdefault(f"{a}_vs_{b}", {})[f"{fill}_{m}"] = (
                    boot.mean(d, unit) | {"speaker_t": speaker_t(d, spk)})  # fmt: skip
    return out


# ---- planted edits -------------------------------------------------------------------------------


def planted(utts: list, caches: list[dict], corpus: str) -> dict:
    boot = v1.Boot({u.sid: u.speaker for u in utts})
    out = {}
    for f, ks in FAMILIES.items():
        shift = []
        for k in ks:
            rows = [r for c in caches for r in c.values()
                    if r["corpus"] == corpus and k in r["logit"]]  # fmt: skip
            z = np.array([r["logit"][k] for r in rows], float)
            shift.append(z[:, 1:] - z[:, :1])
        unit = boot.units([r["sid"] for r in rows])
        kinds = [e["kind"] for e in rows[0]["edits"]]
        assert all([e["kind"] for e in r["edits"]] == kinds for r in rows)
        d = {kind: [s[:, [n for n, q in enumerate(kinds) if q == kind]] for s in shift]
             for kind in ("same@target", "diff@target", "diff@far")}  # fmt: skip
        signed = {kind: np.mean(v, 0).mean(1) for kind, v in d.items()}
        size = {kind: np.mean(np.abs(v), 0).mean(1) for kind, v in d.items()}
        y = np.r_[np.zeros(2 * len(rows)), np.ones(2 * len(rows))]
        uu = np.tile(unit, 4)
        draws = np.mean([auc_draws(y, np.concatenate(
            [a[:, 0], a[:, 1], b[:, 0], b[:, 1]]), boot.w, uu)
            for a, b in zip(d["same@target"], d["diff@target"], strict=True)], 0)  # fmt: skip
        out[f] = {"n": len(rows),
                  "shift": {k: boot.mean(v, unit) for k, v in signed.items()},
                  "size": {k: boot.mean(v, unit) for k, v in size.items()},
                  "diff_minus_same": boot.mean(signed["diff@target"] - signed["same@target"], unit),
                  "far_minus_target": boot.mean(size["diff@far"] - size["diff@target"], unit),
                  "auc_diff_vs_same": boot.cell(draws, len(y), uu)}  # fmt: skip
    return out


def localisation(utts: list, caches: list[dict], corpus: str) -> dict:
    boot = v1.Boot({u.sid: u.speaker for u in utts})
    out: dict = {}
    for c in caches:
        for r in c.values():
            if r["corpus"] == corpus:
                out.setdefault(r["key"], []).append(r)
    res: dict = {}
    for key, rows in out.items():
        unit = boot.units([r["sid"] for r in rows])
        res[key] = {"n": len(rows)}
        for kind in ("diff@target", "diff@far"):
            e = [r["edits"][kind] for r in rows]
            moved = np.array([kind == "diff@target" or abs(z["d_logit"]) >= MIN_SHIFT for z in e])
            res[key][kind] = {"n_moved": int(moved.sum())} | {
                a: boot.mean(np.where(moved, [np.nan if z[f"auc_{a}"] is None else z[f"auc_{a}"]
                                              for z in e], np.nan), unit)
                for a in ("ig", "occ")}  # fmt: skip
    return res


# ---- hypotheses ----------------------------------------------------------------------------------


def hypotheses(s: dict) -> dict:
    corpora = v1.CORPORA

    def con(name: str, cond: str) -> dict:
        return {c: s["population"][c]["contrasts"][name][cond] for c in corpora}

    def fam(stage: str, *path) -> dict:
        out = {}
        for c in corpora:
            x = s[stage][c]
            for p in path:
                x = x[p]
            out[c] = x
        return out

    transfer = (decide(con("auc_pink_vs_clean3", "babble_10")),
                decide(con("auc_babble_vs_clean3", "pink_10")))  # fmt: skip
    n1 = {f"{f}/{fill}": decide(fam("fills", "families", f, fill, "matched_wins"), -1, -0.5)
          for f in FAMILIES for fill in ("pink", "natural")}  # fmt: skip
    p3 = {f"{k}/{kind}/{a}": decide(fam("localisation", k, kind, a), 1, 0.5)
          if all(c["ci95"] for c in fam("localisation", k, kind, a).values()) else "unclear"
          for k in s["localisation"][corpora[0]]
          for kind in ("diff@target", "diff@far") for a in ("ig", "occ")}  # fmt: skip
    return {
        "C1": decide(con("loss_fullft_vs_headonly", "babble_10")),
        "C2": decide(fam("fills", "contrasts", "fullft_vs_headonly", "pink_far_wins")),
        "M1": decide(con("auc_multi_vs_clean3", "babble_10")),
        "M2": decide(con("auc_multi_vs_clean3", "clean"), 1, NONINFERIOR),
        "M3": all_of(*transfer),
        "N1": n1,
        "N2": decide(fam("fills", "contrasts", "fullft_vs_headonly", "natural_far_wins")),
        "P1": {f: decide(fam("planted", f, "diff_minus_same")) for f in FAMILIES},
        "P2": {f: decide(fam("planted", f, "far_minus_target"), -1) for f in FAMILIES},
        "P3": p3,
    }


def main() -> None:
    utts = {c: v1.load_utts(c) for c in v1.CORPORA}
    pop, fil, pla = load("population"), load("fills"), load("planted")
    loc = load("localise", ("l18", "espeak", "fullft42"))
    s: dict = {
        "population": {c: population(utts[c], pop) for c in v1.CORPORA},
        "fills": {c: fills(utts[c], fil, c) for c in v1.CORPORA},
        "planted": {c: planted(utts[c], pla, c) for c in v1.CORPORA},
        "localisation": {c: localisation(utts[c], loc, c) for c in v1.CORPORA},
        "headonly_training": {
            str(k): json.loads((c4.WORK / f"headonly/seed_{k}/summary.json").read_text(
                encoding="utf-8")) for k in c4.SEEDS
            if (c4.WORK / f"headonly/seed_{k}/summary.json").is_file()},
    }  # fmt: skip
    s["hypotheses"] = hypotheses(s)
    v1.dump(OUT, v1.clean(s))
    print(json.dumps(s["hypotheses"], indent=1))


if __name__ == "__main__":
    main()

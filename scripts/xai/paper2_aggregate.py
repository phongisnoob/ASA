"""Turns the caches of paper2_audit.py into results/paper2_v2_summary.json (protocol section 8).

Every confidence interval is an utterance bootstrap stratified by speaker (B = 1000, seed 42); all
metrics, conditions and models of a corpus share the draws, so differences are paired.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from itertools import combinations

import numpy as np

from scripts.xai import metrics as mt
from scripts.xai import paper2_audit as p2
from scripts.xai import run_xai_demo as v1

STRATA = ("all", *p2.LABELS, "s", "th_dh", "final_tdk", "near_silence")
MAIN = ("directmd_s42", "linear_s42", "zerovn_s42")
LINEAR = ("linear_s42", "linear_s52", "linear_s62")
AUC_MARGIN, RECALL_MARGIN, FRR_MARGIN = 0.02, 0.05, 0.025


# ---- statistics ----------------------------------------------------------------------------------


def auc_draws(y: np.ndarray, s: np.ndarray, w: np.ndarray, u: np.ndarray) -> tuple:
    """(ROC-AUC, average precision) of risk score s for every bootstrap row, ties as in
    tier2_metrics.weighted_auc."""
    order = np.argsort(-s, kind="stable")
    y, s, u = y[order], s[order], u[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    roc, ap = [], []
    for a in range(0, len(w), 100):
        x = w[a : a + 100][:, u]
        pos = np.add.reduceat(x * y, starts, axis=1)
        neg = np.add.reduceat(x * (1 - y), starts, axis=1)
        tp, fp = pos.cumsum(1), neg.cumsum(1)
        roc.append((pos * (fp[:, -1:] - fp + 0.5 * neg)).sum(1) / (tp[:, -1] * fp[:, -1]))
        seen = tp + fp
        prec = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
        ap.append((pos * prec).sum(1) / tp[:, -1])
    return np.concatenate(roc), np.concatenate(ap)


def median_draws(v: np.ndarray, u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted median per bootstrap row (mean of the two middle values when they tie at 1/2)."""
    order = np.argsort(v)
    v = v[order]
    c = np.cumsum(w[:, u[order]], 1)
    half = c[:, -1:] / 2
    lo, hi = (c < half).sum(1), (c <= half).sum(1)
    out = (v[np.minimum(lo, len(v) - 1)] + v[np.minimum(hi, len(v) - 1)]) / 2
    return np.where(c[:, -1] > 0, out, np.nan)


def medians(boot, values, u) -> dict:
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    if not ok.any():
        return {"point": None, "ci95": None, "n": 0, "n_utterances": 0}
    return boot.cell(median_draws(v[ok], u[ok], boot.w), ok.sum(), u[ok])


def excludes_zero(c: dict) -> str:
    if c["ci95"] is None:
        return "inconclusive"
    lo, hi = c["ci95"]
    return "positive" if lo > 0 else "negative" if hi < 0 else "inconclusive"


def over_seeds(cells: list[dict]) -> dict:
    v = np.array([c["point"] for c in cells], float)
    return {"mean": v.mean(), "std": v.std(ddof=1), "min": v.min(), "max": v.max(),
            "per_seed": dict(zip(map(str, p2.SEEDS), v.tolist(), strict=True))}  # fmt: skip


# ---- population ----------------------------------------------------------------------------------


def load_population(ctx: dict, caches: dict, corpus: str) -> dict:
    """Flat arrays over all gold phones: masks, unit of each phone, {key: {condition: arrays}}."""
    utts = ctx["utts"][corpus]
    label, near, groups, sid, position = [], [], [], [], []
    for u in utts:
        for i in sorted(u.phones):
            s = u.segments[i]
            gaps = [max(a - s.t_end, s.t_start - b, 0) for a, b in u.silences]
            label.append(u.phones[i]["label"])
            near.append(min(gaps, default=np.inf) < 0.1)
            groups.append(v1.groups_of(u, i))
            sid.append(u.sid)
            position.append(i)
    lab = np.array(label)
    masks = {"all": np.ones(len(lab), bool), "near_silence": np.array(near)}
    masks |= {a: lab == a for a in p2.LABELS}
    masks |= {g: np.array([g in x for x in groups]) for g in ("s", "th_dh", "final_tdk")}
    data: dict = {}
    for system, keys in p2.KEYS.items():
        scores = {u.sid: caches[system].data[u.sid]["scores"] for u in utts}
        for key in keys:
            data[key] = {c: {q: np.array([v1.num(scores[s][key][c][q][i])
                                          for s, i in zip(sid, position, strict=True)])
                             for q in ("logit", "p", "op2")} for c in p2.CONDITIONS}  # fmt: skip
    return {"sid": sid, "wrong": (lab != "correct").astype(float), "masks": masks, "data": data}


def population_cells(boot, unit, wrong, clean: dict, x: dict, mask) -> dict:
    """{metric: draws-based cell} of one model, condition and stratum."""
    u, y = unit[mask], wrong[mask]
    a, b = clean["op2"][mask], x["op2"][mask]
    out = {}

    def put(name, values, sel=None):
        sel = np.ones(len(u), bool) if sel is None else sel
        if sel.any():
            out[name] = boot.mean(values[sel], u[sel])

    put("flip", (a != b).astype(float))
    put("alert_disappearance", 1 - b, a == 1)
    put("new_false_alert", b, (a == 0) & (y == 0))
    put("recall_clean", a, y == 1)
    put("recall", b, y == 1)
    put("recall_change", b - a, y == 1)
    put("frr_clean", a, y == 0)
    put("frr", b, y == 0)
    put("frr_change", b - a, y == 0)
    return out


def noise_verdict(c: dict) -> str:
    """Section 8.3."""
    (alo, ahi), (rlo, rhi), (flo, fhi) = (
        c[k]["ci95"] for k in ("roc_auc_change", "recall_change", "frr_change")
    )
    if alo > -AUC_MARGIN and rlo > -RECALL_MARGIN and rhi < RECALL_MARGIN and fhi < FRR_MARGIN:
        return "robust"
    if ahi < -AUC_MARGIN or rhi < -RECALL_MARGIN or rlo > RECALL_MARGIN or flo > FRR_MARGIN:
        return "vulnerable"
    return "inconclusive"


def aggregate_population(ctx: dict, caches: dict, corpus: str) -> dict:
    pop = load_population(ctx, caches, corpus)
    boot = v1.Boot({u.sid: u.speaker for u in ctx["utts"][corpus]})
    unit, wrong = boot.units(pop["sid"]), pop["wrong"]
    res: dict = {}
    auc: dict = {}
    for key, cond in pop["data"].items():
        clean = cond["clean"]
        ok = np.isfinite(clean["logit"])
        auc[key] = {c: auc_draws(wrong[ok], x["logit"][ok], boot.w, unit[ok])
                    for c, x in cond.items()}  # fmt: skip
        res[key] = {}
        for c, x in cond.items():
            cells: dict = {g: population_cells(boot, unit, wrong, clean, x, m)
                     for g, m in pop["masks"].items()}  # fmt: skip
            for k, name in enumerate(("roc_auc", "pr_auc")):
                cells["all"][name] = boot.cell(auc[key][c][k], ok.sum(), unit[ok])
                cells["all"][f"{name}_change"] = boot.cell(
                    auc[key][c][k] - auc[key]["clean"][k], ok.sum(), unit[ok]
                )
            dp = np.abs(x["p"] - clean["p"])
            if np.isfinite(dp).any():
                cells["all"]["mean_abs_delta_p"] = boot.mean(dp, unit)
            res[key][c] = cells
            if c.startswith(p2.NOISES) and "only" not in c:
                cells["verdict"] = noise_verdict(cells["all"])
        for n in p2.NOISES:  # masking of the phones, or noisy silence?
            flips = [(cond[f"{n}_10_{s}"]["op2"] != clean["op2"]).astype(float)
                     for s in ("speech_only", "silence_only")]  # fmt: skip
            d = boot.mean(flips[0] - flips[1], unit)
            res[key][f"{n}_10_speech_minus_silence"] = {"flip": d, "direction": excludes_zero(d)}
        zero = cond["zero_edit"]
        res[key]["control"] = {
            "flip_rate": float((zero["op2"] != clean["op2"]).mean()),
            "max_abs_delta_logit": float(np.nanmax(np.abs(zero["logit"] - clean["logit"]))),
            "max_abs_delta_p": (float(np.nanmax(np.abs(zero["p"] - clean["p"])))
                                if np.isfinite(clean["p"]).any() else None),
        }  # fmt: skip
        assert res[key]["control"]["flip_rate"] == 0, key
        assert (res[key]["control"]["max_abs_delta_p"] or 0) < 1e-6, key
        print("population", corpus, key, flush=True)
    res["linear_over_seeds"] = {
        c: {g: {q: over_seeds([res[k][c][g][q] for k in LINEAR])
                for q in ("flip", "alert_disappearance", "new_false_alert", "recall_clean",
                          "recall_change", "frr_clean", "frr_change", "roc_auc_change")
                if q in res[LINEAR[0]][c][g]}
            for g in STRATA} for c in p2.CONDITIONS}  # fmt: skip
    a, b = pop["data"]["zerovn_s42"], pop["data"]["linear_s42"]
    paired: dict = {}
    for c in ("swap_same", "pink_10", "babble_10"):
        gone: dict = {}
        for name, x in (("zerovn", a), ("linear", b)):
            hit = x["clean"]["op2"] == 1
            gone[name] = boot.ratio_draws(1 - x[c]["op2"][hit], np.ones(hit.sum()), unit[hit])
        ft, frozen = (auc[k][c][0] - auc[k]["clean"][0] for k in ("zerovn_s42", "linear_s42"))
        cells = {
            "alert_disappearance": boot.cell(gone["zerovn"] - gone["linear"], len(unit), unit),
            "roc_auc_change": boot.cell(ft - frozen, len(unit), unit),
        }
        paired[c] = {q: x | {"direction": excludes_zero(x)} for q, x in cells.items()}
    res["zerovn_minus_linear"] = paired
    res["self_check"] = published_check(ctx, corpus, pop)
    res["repaired"] = {s: sum(caches[s].data[u.sid]["repaired"] for u in ctx["utts"][corpus])
                       for s in p2.KEYS}  # fmt: skip
    return res


def published_check(ctx: dict, corpus: str, pop: dict) -> dict:
    """Recomputed clean decisions vs. the rows of Paper 1; and the v1 silence swap reproduced."""
    phones = [u.phones[i] for u in ctx["utts"][corpus] for i in sorted(u.phones)]
    out: dict = {}
    for key, m in (("directmd_s42", "directmd"), ("linear_s42", "linear_l18")):
        x = pop["data"][key]["clean"]
        out[key] = {"op2_agreement": np.mean([p[m]["OP2"] == bool(v) for p, v in
                                              zip(phones, x["op2"], strict=True)]),
                    "max_abs_logit_diff": np.nanmax(np.abs(
                        x["logit"] + [p[m]["log_margin"] for p in phones]))}  # fmt: skip
    if corpus == "l2arctic":
        with p2.ZV_ROWS.open(encoding="utf-8") as s:
            ref = {(r["sample_id"], int(r["phone_index"])): r["decision"] in v1.FLAGGED
                   for r in csv.DictReader(s) if r["seed"] == "42" and r["op"] == "OP2"}
        mine = pop["data"]["zerovn_s42"]["clean"]["op2"]
        ids = [(u.sid, u.segments[i].phone_index) for u in ctx["utts"][corpus]
               for i in sorted(u.phones)]  # fmt: skip
        out["zerovn_s42"] = {"op2_agreement": np.mean([ref[k] == bool(v) for k, v in
                                                       zip(ids, mine, strict=True)])}
    old = json.loads((p2.OUT / "results/xai_audit_summary.json").read_text(encoding="utf-8"))
    for key, m in (("directmd_s42", "directmd"), ("linear_s42", "linear_l18")):
        x = pop["data"][key]
        cell = old["corpora"][corpus][m]["population_silence_swap"]["same_native"]["all"]
        out[key] |= {"v1_silence_swap_flip": cell["flip_rate_op2"]["point"],
                     "v2_silence_swap_flip": (x["swap_same"]["op2"] != x["clean"]["op2"]).mean()}
    return out


def directmd_seeds(corpus: str) -> dict:
    """Clean speech only: the published decisions of the three DirectMD seeds (no weights left for
    52 and 62), and how often two seeds disagree about the same phone."""
    import tier2_report as tr

    by: dict = {s: {} for s in p2.SEEDS}
    for r in tr.read_csv(v1.PUBLISHED[corpus, "directmd"]):
        if r["op"] == "OP2":
            by[int(r["seed"])][r["sample_id"], r["phone_index"]] = (
                r["decision"] in v1.FLAGGED, r["label"] != "correct")  # fmt: skip
    keys = sorted(by[42])
    flag = {s: np.array([by[s][k][0] for k in keys]) for s in p2.SEEDS}
    wrong = np.array([by[42][k][1] for k in keys])
    point = lambda v: {"point": float(v)}  # noqa: E731
    return {
        "recall": over_seeds([point(flag[s][wrong].mean()) for s in p2.SEEDS]),
        "frr": over_seeds([point(flag[s][~wrong].mean()) for s in p2.SEEDS]),
        "disagreement": {f"{a}_{b}": float((flag[a] != flag[b]).mean())
                         for a, b in combinations(p2.SEEDS, 2)},
        "perturbed_audio": {
            "status": "SKIPPED_NO_LOCAL_CKPT", "missing_seeds": [52, 62],
            "searched_paths": [".tmp/xai/directmd", ".tmp/tier2/ws4", ".tmp/tier2/ws4_oof",
                               ".tmp/tier2/ws4_oof_epadb",
                               "icisn2027-asa-drive/doan-tuan-phong/01..06"],
            "reason": "Paper 1 saved scores, not head weights; rebuilding them is training, "
                      "which the v2 protocol forbids."},
    }  # fmt: skip


# ---- deep sample ---------------------------------------------------------------------------------


def flat(r: dict) -> dict:
    f: dict = {}
    for name in ("ig", "occ", "occ_babble"):
        x = r[f"loc_{name}"]
        f |= {f"{k}_{name}": x[k] for k in ("mass40", "pointing40", "leakage")}
        f[f"mass40_lift_{name}"] = x["mass40"] / x["chance40"]
        f[f"leakage_lift_{name}"] = x["leakage"] / x["chance_sil"] if x["chance_sil"] else np.nan
    for k in ("mass40", "pointing40"):
        f[f"{k}_babble_change"] = f[f"{k}_occ_babble"] - f[f"{k}_occ"]
    f["chance40"], f["chance_sil"] = r["loc_ig"]["chance40"], r["loc_ig"]["chance_sil"]
    for k in ("comprehensiveness", "sufficiency"):
        f[k], f[f"{k}_random"] = r["faith"]["ig"][k], r["faith"]["random"][k]
        f[f"{k}_minus_random"] = f[k] - f[f"{k}_random"]
    for b, tag in (("pink_noise", ""), ("zero", "_zero")):
        d = {k: abs(v) for k, v in r["regions"][b].items()}
        for k in ("target", "near_speech", "far_speech", "all_speech", "silence", "outside"):
            f[f"abs_{k}{tag}"] = d.get(k, np.nan)
        for k in ("near_speech", "far_speech", "all_speech", "silence"):
            f[f"{k}_exceeds_target{tag}"] = float(d[k] > d["target"]) if k in d else np.nan
        f[f"r_tc{tag}"] = mt.target_to_context_ratio(d["target"], d["outside"])
        f[f"log_r_tc{tag}"] = float(np.log(f[f"r_tc{tag}"]))
        f[f"r_tc_above_1{tag}"] = (
            float(f[f"r_tc{tag}"] > 1) if np.isfinite(f[f"r_tc{tag}"]) else np.nan
        )
        far = mt.target_to_context_ratio(d["target"], d["far_speech"]) if "far_speech" in d else (
            np.nan)  # fmt: skip
        f[f"r_target_far{tag}"] = far
    f["far_seconds"] = r["regions"]["seconds"].get("far_speech", 0.0)
    f["ig_completeness_error"] = r["ig"]["completeness_error"]
    for x in r["reinit"] or []:
        for q in ("ig", "occ"):
            f[f"rho_{q}__{x['stage']}"] = abs(v1.num(x[f"rho_{q}"]))
            f[f"drop_{q}__{x['stage']}"] = 1 - abs(v1.num(x[f"rho_{q}"]))
    return f


def aggregate_deep(ctx: dict, caches: dict, corpus: str) -> tuple[dict, list[dict]]:
    targets = ctx["deep"][corpus]
    boot = v1.Boot({t["utt"].sid: t["utt"].speaker for t in targets})
    unit = boot.units(t["utt"].sid for t in targets)
    label = np.array([t["label"] for t in targets])
    group = np.array([t["group"] for t in targets])
    res: dict = {}
    rows, columns = [], {}
    for system, keys in p2.DEEP_KEYS.items():
        for key in keys:
            recs = [flat(caches[system].data[p2.deep_key(t, key)]) for t in targets]
            names = list(dict.fromkeys(k for r in recs for k in r))
            col = {k: np.array([r.get(k, np.nan) for r in recs], float) for k in names}
            columns[key] = col

            def table(sel, col=col):
                out = {k: boot.mean(v[sel], unit[sel]) for k, v in col.items()
                       if not k.startswith(("r_tc", "r_target")) or "above" in k}  # fmt: skip
                for k in ("r_tc", "r_tc_zero", "r_target_far"):
                    out[k] = medians(boot, col[k][sel], unit[sel])
                return out

            stages = [k.removeprefix("rho_ig__") for k in names if k.startswith("rho_ig__")]
            res[key] = {
                "all": table(np.ones(len(targets), bool)),
                "by_label": {a: table(label == a) for a in p2.LABELS},
                "by_group": {g: table(group == g) for g in p2.GROUPS},
                "reinit_stages": stages,
                "deletion_minus_substitution": {
                    k: contrast(boot, unit, col[k], label == "deletion", label == "substitution")
                    for k in ("log_r_tc", "far_speech_exceeds_target", "mass40_lift_ig",
                              "leakage_ig", "abs_target", "abs_far_speech", "abs_silence")},
            }  # fmt: skip
            for t, r in zip(targets, recs, strict=True):
                rows.append({"corpus": corpus, "model": key, "sample_id": t["utt"].sid,
                             "phone_index": t["utt"].segments[t["idx"]].phone_index,
                             "phone": t["utt"].segments[t["idx"]].phone, "label": t["label"],
                             "group": t["group"], **r})  # fmt: skip
        print("deep", corpus, system, flush=True)
    a, b = columns["zerovn_s42"], columns["linear_s42"]
    res["zerovn_minus_linear"] = {}
    for k in ("log_r_tc", "far_speech_exceeds_target", "all_speech_exceeds_target", "leakage_ig",
              "mass40_ig", "abs_target", "abs_far_speech"):  # fmt: skip
        c = boot.mean(a[k] - b[k], unit)
        res["zerovn_minus_linear"][k] = c | {"direction": excludes_zero(c)}
    return res, rows


def contrast(boot, unit, v, first, second) -> dict:
    """Mean of one group minus the mean of another, on shared draws."""
    ok = np.isfinite(v)
    d = [boot.ratio_draws(v[m & ok], np.ones((m & ok).sum()), unit[m & ok])
         for m in (first, second)]  # fmt: skip
    both = (first | second) & ok
    c = boot.cell(d[0] - d[1], both.sum(), unit[both])
    return c | {"direction": excludes_zero(c)}


def aggregate_s(ctx: dict, caches: dict) -> dict:
    """Section 8.7."""
    targets = ctx["s"]
    boot = v1.Boot({t["utt"].sid: t["utt"].speaker for t in targets})
    unit = boot.units(t["utt"].sid for t in targets)
    kind = np.array([t["kind"] for t in targets])
    masks = {"correct": kind == "C", "deletion": kind == "D",
             "substitution": np.char.startswith(kind, "S"), "S_voiced": kind == "S_voiced",
             "S_unvoiced": kind == "S_unvoiced"}  # fmt: skip
    out: dict = {"n": {k: int(m.sum()) for k, m in masks.items()},
                 "realized": Counter(t["realized"] or "(deleted)" for t in targets), "models": {}}
    for system, keys in p2.DEEP_KEYS.items():
        for key in keys:
            recs = [caches[system].data["sband:" + p2.deep_key(t, key)] for t in targets]
            bands = np.array([r["bands"] for r in recs], float)
            flagged = np.array([r["op2"] for r in recs], float)
            h3a = contrast(boot, unit, bands[:, 0], masks["S_voiced"] | masks["deletion"],
                           masks["S_unvoiced"])  # fmt: skip
            m = masks["S_unvoiced"]
            h3b = boot.mean((bands[:, 3] - bands[:, 0])[m], unit[m])
            read = {"positive": "supported", "negative": "refuted"}
            out["models"][key] = {
                "bands": {k: [boot.mean(bands[m, b], unit[m]) for b in range(4)]
                          for k, m in masks.items()},
                "flagged": {k: boot.mean(flagged[m], unit[m]) for k, m in masks.items()},
                "H3a": h3a | {"verdict": read.get(h3a["direction"], "inconclusive")},
                "H3b": h3b | {"verdict": read.get(excludes_zero(h3b), "inconclusive")},
                "voiced_minus_unvoiced_low": contrast(boot, unit, bands[:, 0], masks["S_voiced"],
                                                      masks["S_unvoiced"]),
                "deletion_minus_unvoiced_low": contrast(boot, unit, bands[:, 0], masks["deletion"],
                                                        masks["S_unvoiced"]),
            }  # fmt: skip
    return out


# ---- verdict -------------------------------------------------------------------------------------


def verdict(pop: dict, deep: dict) -> dict:
    """E1-E5 of section 5.6 with the v2 sample (section 8.9)."""

    def column(c, target, background) -> str:
        if c["ci95"] is None:
            return "none"
        return "target" if target(*c["ci95"]) else "background" if background(*c["ci95"]) else (
            "none")  # fmt: skip

    e1 = {c: column(pop[c]["all"]["flip"], lambda lo, hi: hi < 0.02, lambda lo, hi: lo > 0.05)
          for c in p2.SWAPS}  # fmt: skip
    e2 = {c: column(pop[c]["all"]["mean_abs_delta_p"], lambda lo, hi: hi < 0.02,
                    lambda lo, hi: lo > 0.05) for c in p2.SWAPS}  # fmt: skip
    d = deep["all"]
    last = deep["reinit_stages"][-1]
    g2 = d["comprehensiveness_minus_random"]["ci95"]
    gates = {"G1": d[f"rho_ig__{last}"]["point"] < 0.5, "G2": g2 is not None and g2[0] > 0}
    e3 = e4 = "gate_failed"
    if all(gates.values()):
        e3 = column(d["mass40_lift_ig"], lambda lo, hi: lo > 2, lambda lo, hi: hi < 1.2)
        e4 = column(d["leakage_lift_ig"], lambda lo, hi: hi < 0.5, lambda lo, hi: lo > 1)
    e5 = {t or "pink": column(d[f"r_tc_above_1{t}"], lambda lo, hi: lo > 0.5,
                              lambda lo, hi, t=t: hi < 0.5
                              and d[f"silence_exceeds_target{t}"]["point"] > 0.5)
          for t in ("", "_zero")}  # fmt: skip
    e5_all = e5["pink"] if len(set(e5.values())) == 1 else "none"
    main = "swap_same"
    clean = e1[main] == e2[main] == "target"
    leak = any(e[main] == "background" and list(e.values()).count("background") >= 2
               for e in (e1, e2))  # fmt: skip
    flags = (e1[main], e2[main], e3, e4, *e5.values())
    context = {k: all(d[f"{k}_exceeds_target{t}"]["point"] > 0.5 for t in ("", "_zero"))
               for k in ("all_speech", "far_speech")}  # fmt: skip
    verdicts = [
        *(["relies_on_target_segment"]
          if clean and "target" in (e3, e5_all) and "background" not in flags else []),
        *(["background_leakage"] if leak else []),
        *(["relies_on_speech_context"] if clean and context["all_speech"] else []),
        *(["relies_on_far_speech"] if clean and context["far_speech"] else []),
    ]  # fmt: skip
    return {"E1": e1, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "gates": gates,
            "context_exceeds_target_in_most_cases": context,
            "verdicts": verdicts or ["inconclusive"]}  # fmt: skip


def main() -> None:
    ctx = p2.make_context("l18")
    pop_cache = {s: v1.Cache(p2.CACHE / f"population_{s}.jsonl", "v2") for s in p2.KEYS}
    deep_cache = {s: v1.Cache(p2.CACHE / f"deep_{s}.jsonl", "v2") for s in p2.KEYS}
    summary: dict = {
        "meta": {
            "protocol": "02_method_design_on_asa.md, section 8", "seed": p2.SEED,
            "n_deep": p2.N_DEEP, "n_reinit": p2.N_REINIT, "deep_strata": ctx["deep_counts"],
            "code_sha256": ctx["code_sha256"], "bands_khz": p2.BANDS_KHZ,
            "noise": {
                "pink": "1/f spectrum, seed = SHA-256(42, utterance, 'pink')",
                "babble": "4 utterances of 4 different speakers of the corpus (L2-ARCTIC: 24 "
                          "speakers; EpaDB: 50), not the target speaker or prompt; ends trimmed "
                          "at -35 dB, RMS-normalised, looped, summed",
                "snr": "RMS over samples inside phone segments, speech and noise alike"},
            "recheck": {s: json.loads((p2.CACHE / f"recheck_{s}.json").read_text(encoding="utf-8"))
                        for s in p2.KEYS},
            "zerovn_checkpoint_sha256": v1.sha256(p2.ZV_CKPT)},
        "full_ft_comparison": {"status": "RUN", "checkpoint": v1.rel(p2.ZV_CKPT),
                               "note": "Zero-VN also differs in initialisation, depth, training "
                                       "data and temperature"},
        "population": {}, "deep": {}, "verdict": {},
        "directmd_seed_stability": {c: directmd_seeds(c) for c in v1.CORPORA},
    }  # fmt: skip
    snrs = [abs(v - int(k.split("_")[1])) for c in pop_cache.values() for r in c.data.values()
            for k, v in r["info"]["snr_db"].items()]  # fmt: skip
    summary["meta"]["max_abs_snr_error_db"] = max(snrs)
    rows = []
    for c in v1.CORPORA:
        summary["population"][c] = aggregate_population(ctx, pop_cache, c)
        summary["deep"][c], r = aggregate_deep(ctx, deep_cache, c)
        rows += r
        summary["verdict"][c] = {k: verdict(summary["population"][c][k], summary["deep"][c][k])
                                 for k in MAIN}  # fmt: skip
    summary["s_bands"] = aggregate_s(ctx, deep_cache)
    v1.dump(p2.OUT / "results/paper2_v2_summary.json", summary)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    v1.write_csv(p2.OUT / "results/paper2_v2_deep.csv", [{k: r.get(k) for k in fields}
                                                         for r in rows])  # fmt: skip
    print("wrote", p2.OUT / "results/paper2_v2_summary.json")

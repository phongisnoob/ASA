"""Numbers of the runs on edited audio (Phases 1 to 4).

python -m scripts.xai_v2_autonomous.results_edits --part test --runs RUN [RUN ...]

The kind of a run is the first word of its id: coalitions, attribution, planted, crossover or
corruption. Writes results/xai_faithfulness_v2_autonomous/<part>/<kind>.json.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

from scripts.xai_v2 import phase3_groups as gr
from scripts.xai_v2_autonomous import data as dt
from scripts.xai_v2_autonomous import evidence as ev
from scripts.xai_v2_autonomous import provenance as pv
from scripts.xai_v2_autonomous import stats as st
from scripts.xai_v2_autonomous import validity as va
from scripts.xai_v2_autonomous.coalitions import EDGES, FILLS, LOCAL
from scripts.xai_v2_autonomous.corruption import CONDITIONS
from scripts.xai_v2_autonomous.data import KINDS

CONTEXT = [gr.GROUPS.index(g) for g in ("near", "far")]
TARGET = gr.GROUPS.index("target")
LEAST_CELLS, LEAST_PAIRS = 3, 5  # of a speaker that enters K2 and K3


def per_speaker(rows: list[tuple[str, float]], least: int = 1) -> dict[str, float]:
    """Mean of every speaker with `least` finite values or more."""
    cells: dict[str, list[float]] = defaultdict(list)
    for s, v in rows:
        cells[s] += [v] if math.isfinite(v) else []
    return {s: float(np.mean(v)) if len(v) >= least else math.nan for s, v in cells.items()}


def number(x) -> float:
    return math.nan if x is None else float(x)


# ---- Phase 3 -------------------------------------------------------------------------------------


def values(row: dict, kind: str, fill: str) -> np.ndarray:
    v = row["logit"][kind]
    return np.array([number(v[f"{fill}/{s}"]) for s in range(gr.FULL)] + [number(v["full"])])


def coalitions(data: dict, prior: dict[str, float]) -> dict:
    """D = logit(error) - logit(correct) for the same phone and speaker. Its Shapley values say how
    much every region adds to telling the two apart. The phone cancels in D."""
    pairs: dict = defaultdict(dict)
    for r in data.values():
        pairs[r["pair"]][r["wrong"]] = r
    rows = [(p[True]["speaker"], p) for p in pairs.values()]
    text = [[prior[f"{p[w]['sid']}/{p[w]['at']}"] for w in (True, False)] for _, p in rows]
    gap = [a - b for a, b in text]
    out: dict = {"pairs": len(rows), "speakers": len({s for s, _ in rows}),
                 "phones": dict(Counter(p[True]["phone"] for _, p in rows).most_common()),
                 "detectors": {}}  # fmt: skip
    for kind in KINDS:
        one: dict = {"fills": {}}
        mean = []
        for fill in FILLS:
            d = np.stack([values(p[True], kind, fill) - values(p[False], kind, fill)
                          for _, p in rows])  # fmt: skip
            phi = gr.shapley(d)
            mean.append(phi)

            def stat(x, test=False):
                return st.summary(per_speaker([(s, v) for (s, _), v in
                                               zip(rows, x, strict=True)]), test)  # fmt: skip

            one["fills"][fill] = {
                "difference_full": stat(d[:, gr.FULL]), "difference_nothing_left": stat(d[:, 0]),
                "shapley": {g: stat(phi[:, k]) for k, g in enumerate(gr.GROUPS)},
                "target_alone": stat(d[:, gr.bits("target")]),
                "context_alone": stat(d[:, gr.CONTEXT]),
                "lost_without_target": stat(gr.loss(d, gr.bits("target"))),
                "lost_without_context": stat(gr.loss(d, gr.CONTEXT)),
                "interaction_target_context": stat(
                    gr.interaction(d, gr.bits("target"), gr.CONTEXT)),
                "pairs_in_the_right_order": {
                    "full": float(np.mean(d[:, gr.FULL] > 0)),
                    "target_alone": float(np.mean(d[:, gr.bits("target")] > 0)),
                    "context_alone": float(np.mean(d[:, gr.CONTEXT] > 0))},
            }  # fmt: skip
        share = mean[0][:, CONTEXT].sum(1)
        one["K3"] = st.summary(per_speaker([(s, v) for (s, _), v in zip(rows, share, strict=True)],
                                           LEAST_PAIRS), True)  # fmt: skip
        one["K3_at_equal_text"] = st.at_equal_text(
            [(s, v, g) for (s, _), v, g in zip(rows, share, gap, strict=True)], LEAST_PAIRS)
        one["K3_all_speakers"] = stat(share)
        one["K3_by_fill"] = {f: stat(m[:, CONTEXT].sum(1)) for f, m in
                             zip(FILLS, mean, strict=True)}  # fmt: skip
        full, kept = [np.array([number(p[w]["logit"][kind]["full"]) for _, p in rows])
                      for w in (True, False)], {}  # fmt: skip
        for name in ("inside", "outside"):
            for e in EDGES:
                gone = [np.array([number(p[w]["logit"][kind][f"{name}/{e}"]) for _, p in rows])
                        for w in (True, False)]  # fmt: skip
                kept[f"context {name} {round(1000 * e)} ms removed"] = {
                    "difference_lost": stat((full[0] - full[1]) - (gone[0] - gone[1])),
                    "logit_moved": stat((abs(full[0] - gone[0]) + abs(full[1] - gone[1])) / 2)}
        one["distance"] = kept
        one["noise_in_one_region"] = {
            f"{g}/{snr}": {
                "logit_moved": stat([np.mean([abs(number(p[w]["noise"][kind][f"{g}/{snr}"])
                                                  - number(p[w]["logit"][kind]["full"]))
                                              for w in (True, False)]) for _, p in rows]),
                "difference_lost": stat(full[0] - full[1] - np.array([
                    number(p[True]["noise"][kind][f"{g}/{snr}"])
                    - number(p[False]["noise"][kind][f"{g}/{snr}"]) for _, p in rows]))}
            for g in gr.GROUPS for snr in LOCAL}  # fmt: skip
        out["detectors"][kind] = one
    snr = [r["snr_in_target"][f"target/{LOCAL[0]}"] for r in data.values()]
    out["snr_in_target_when_the_recording_has_10_dB"] = {
        str(q): float(np.quantile(snr, q)) for q in (0.05, 0.5, 0.95)}
    return out


# ---- Phase 1 -------------------------------------------------------------------------------------


def alike(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Do two sets of region values [row, region] tell the same story?"""
    return {"largest_region_equal": float(np.mean(np.abs(a).argmax(1) == np.abs(b).argmax(1))),
            "sign_of_target_equal": float(np.mean(np.sign(a[:, TARGET]) == np.sign(b[:, TARGET]))),
            "median_difference_over_total": float(np.median(
                np.abs(a - b).sum(1) / np.maximum(np.abs(b).sum(1), 1e-9))),
            "correlation_of_target": float(np.corrcoef(a[:, TARGET], b[:, TARGET])[0, 1]),
            "correlation_of_context": float(np.corrcoef(a[:, CONTEXT].sum(1),
                                                        b[:, CONTEXT].sum(1))[0, 1])}  # fmt: skip


def region_sums(x: dict, which: int = 0) -> list[float]:
    return [x["regions"][g][which] for g in gr.GROUPS]


def attribution(data: dict, removal: dict) -> dict:
    out: dict = {"phones": len(data), "detectors": {}}
    for kind in KINDS:
        keys = [k for k, r in data.items() if all(
            r["ig"][kind][b]["status"] == "ok" for b in ("room_a", "zero"))
            and np.isfinite(values(removal[k], kind, "room_a")).all()]  # fmt: skip
        ig = {b: np.array([region_sums(data[k]["ig"][kind][b]) for k in keys])
              for b in ("room_a", "zero")}  # fmt: skip
        mass = {b: np.array([region_sums(data[k]["ig"][kind][b], 1) for k in keys]) for b in ig}
        shap = {b: gr.shapley(np.stack([values(removal[k], kind, b) for k in keys]))
                for b in FILLS}  # fmt: skip
        ends = np.array([data[k]["ig"][kind]["room_a"]["f_x"]
                         - data[k]["ig"][kind]["room_a"]["f_baseline"] for k in keys])
        out["detectors"][kind] = {
            "phones": len(keys), "left_out": len(data) - len(keys),
            "converged": {b: float(np.mean([data[k]["ig"][kind][b]["converged"] for k in keys]))
                          for b in ig},
            "largest_gap_between_the_two_totals": float(
                np.abs(ends - shap["room_a"].sum(1)).max()),
            "ig_against_removal": alike(ig["room_a"], shap["room_a"]),
            "ig_other_baseline": alike(ig["zero"], ig["room_a"]),
            "removal_other_noise": alike(shap["room_b"], shap["room_a"]),
            "removal_other_fill": alike(shap["zero"], shap["room_a"]),
            "removal_pink": alike(shap["pink"], shap["room_a"]),
            "absolute_ig_share_of_target": {b: float(np.mean(m[:, TARGET] / m.sum(1)))
                                            for b, m in mass.items()},
        }  # fmt: skip
    return out


def planted(data: dict) -> dict:
    out: dict = {"recordings": len(data), "chance": 1 / len(gr.GROUPS), "regions": {}}
    for k, region in enumerate(gr.GROUPS):
        rows = [r["regions"][region] for r in data.values()]
        who = [r["speaker"] for r in data.values()]
        on = np.array([number(r["logit"][region]) for r in rows])
        off = np.array([[number(r["logit"][c]) for c in ("clean", *gr.GROUPS) if c != region]
                        for r in rows])  # fmt: skip
        found = {
            "removal_shapley": np.abs(gr.shapley([r["coalitions"] for r in rows])),
            "remove_one_region": np.abs([[r["coalitions"][gr.FULL]
                                          - r["coalitions"][gr.FULL & ~(1 << g)]
                                          for g in range(gr.N)] for r in rows]),
            "ig_room_signed": np.abs([region_sums(r["ig_room"]) for r in rows]),
            "ig_room_absolute": np.array([region_sums(r["ig_room"], 1) for r in rows]),
            "ig_zero_absolute": np.array([region_sums(r["ig_zero"], 1) for r in rows]),
        }  # fmt: skip
        out["regions"][region] = {
            "learned_auc": st.auc(np.concatenate([on, off.ravel()]),
                                  np.arange(len(on) + off.size) < len(on)),
            "learned_auc_against_the_tone_elsewhere": st.auc(
                np.concatenate([on, off[:, 1:].ravel()]),
                np.arange(len(on) + off[:, 1:].size) < len(on)),
            "found": {n: st.summary(per_speaker(list(zip(who, (v.argmax(1) == k).astype(float),
                                                         strict=True)))) for n, v in found.items()},
            "share_of_the_right_region": {n: float(np.mean(v[:, k] / v.sum(1)))
                                          for n, v in found.items()},
        }  # fmt: skip
    return out


# ---- Phase 2 -------------------------------------------------------------------------------------

Accept = Callable[[dict], bool]


def donor_effect(cells: list[dict], kind: str, what: str, ok: Accept) -> list[tuple[str, float]]:
    """Per recipient: mean logit with an error as donor minus with a correct donor, then the mean
    of the recipients of a cell. Recipient, phone, speaker, length and level stay the same."""
    out = []
    for c in cells:
        got = []
        for r in c["recipients"]:
            v = {w: [number(x["logit"][kind]) for x in r["waves"]
                     if x["what"] == what and x["donor_wrong"] == w and ok(x)]
                 for w in (True, False)}  # fmt: skip
            if v[True] and v[False]:
                got.append(np.mean(v[True]) - np.mean(v[False]))
        if got:
            out.append((c["speaker"], float(np.nanmean(got))))
    return out


def donor_gap(cells: list[dict], kind: str, prior: dict[str, float]) -> list:
    """(speaker, donor effect, text score of the wrong donors minus the right ones) of a cell,
    averaged in the same way."""
    text = [c | {"recipients": [r | {"waves": [
        x | {"logit": {kind: prior[x["donor"]]}} for x in r["waves"] if x["what"] == "donor"]}
        for r in c["recipients"]]} for c in cells]  # fmt: skip
    return [(s, e, g) for (s, e), (_, g) in zip(
        donor_effect(cells, kind, "donor", lambda x: True),
        donor_effect(text, kind, "donor", lambda x: True), strict=True)]  # fmt: skip


def recipient_effect(cells: list[dict], kind: str, ok: Accept) -> list[tuple[str, float]]:
    """Per donor: mean logit in recipients read wrong minus in those read right."""
    out = []
    for c in cells:
        by: dict = defaultdict(lambda: {True: [], False: []})
        for r in c["recipients"]:
            for x in r["waves"]:
                if x["what"] == "donor" and ok(x):
                    by[x["donor"]][r["wrong"]].append(number(x["logit"][kind]))
        got = [np.mean(v[True]) - np.mean(v[False]) for v in by.values() if v[True] and v[False]]
        if got:
            out.append((c["speaker"], float(np.nanmean(got))))
    return out


def moved(cells: list[dict], kind: str, what: str, ok: Accept, size: bool,
          labels: tuple = (True, False)) -> list:  # fmt: skip
    """Change of the logit against the intact recording: with sign, or its size."""
    out = []
    for c in cells:
        d = [number(x["logit"][kind]) - number(r["waves"][0]["logit"][kind])
             for r in c["recipients"] for x in r["waves"]
             if r["wrong"] in labels and x["what"] == what and ok(x)
             and (what != "donor" or x["donor_wrong"] == r["wrong"])]  # fmt: skip
        if d:
            out.append((c["speaker"], float(np.nanmean(np.abs(d) if size else d))))
    return out


def into_correct(cells: list[dict], kind: str) -> list[tuple[str, float]]:
    """A correct reading that receives a real error of the same phone, against the intact one."""
    out = []
    for c in cells:
        d = [number(x["logit"][kind]) - number(r["waves"][0]["logit"][kind])
             for r in c["recipients"] if not r["wrong"] for x in r["waves"]
             if x["what"] == "donor" and x["donor_wrong"]]  # fmt: skip
        if d:
            out.append((c["speaker"], float(np.nanmean(d))))
    return out


def crossover(data: dict, rule: dict, prior: dict[str, float]) -> dict:
    cells = list(data.values())
    waves = [(x, r) for c in cells for r in c["recipients"] for x in r["waves"]]

    def valid(x: dict) -> bool:
        return va.passes(x["joints"], rule) if "joints" in x else True

    kinds: dict = {"all": lambda x: True, "valid_joints": valid,
                   "same_kind_of_neighbours": lambda x: x["same_neighbours"],
                   "stretch_below_1.2": lambda x: 1 / 1.2 <= x["stretch"] <= 1.2}  # fmt: skip
    out: dict = {
        "cells": len(cells), "speakers": len({c["speaker"] for c in cells}),
        "recipients": sum(len(c["recipients"]) for c in cells),
        "phones": dict(Counter(c["phone"] for c in cells).most_common()),
        "donor_swaps": sum(x["what"] == "donor" for x, _ in waves),
        "swaps_not_possible_by_length": 3 * sum(len(c["recipients"]) for c in cells)
        - sum(x["what"] == "donor" for x, _ in waves),
        "share_with_valid_joints": {w: float(np.mean([valid(x) for x, _ in waves
                                                      if x["what"] == w]))
                                    for w in ("intact", "own audio", "donor", "donor, hard cut",
                                              "other phone")},
        "valid_joints_by_donor": {
            f"donor {'wrong' if a else 'right'}, recipient {'wrong' if b else 'right'}":
            float(np.mean([valid(x) for x, r in waves if x["what"] == "donor"
                           and x["donor_wrong"] == a and r["wrong"] == b]))
            for a in (True, False) for b in (True, False)},
        "detectors": {},
    }  # fmt: skip
    for kind in KINDS:
        one: dict = {"K2": st.summary(per_speaker(donor_effect(cells, kind, "donor", kinds["all"]),
                                                  LEAST_CELLS), True)}  # fmt: skip
        one["K2_at_equal_text"] = st.at_equal_text(donor_gap(cells, kind, prior), LEAST_CELLS)
        one["donor_effect"] = {n: st.summary(per_speaker(donor_effect(cells, kind, "donor", ok)))
                               | {"cells": len(donor_effect(cells, kind, "donor", ok))}
                               for n, ok in kinds.items()}  # fmt: skip
        one["donor_effect"]["hard_cut"] = st.summary(per_speaker(
            donor_effect(cells, kind, "donor, hard cut", kinds["all"])))
        one["recipient_effect"] = {n: st.summary(per_speaker(recipient_effect(cells, kind, ok)))
                                   for n, ok in list(kinds.items())[:2]}  # fmt: skip
        intact = [(c["speaker"], float(np.mean([number(r["waves"][0]["logit"][kind]) for r in
                                                c["recipients"] if r["wrong"]])
                                       - np.mean([number(r["waves"][0]["logit"][kind]) for r in
                                                  c["recipients"] if not r["wrong"]])))
                  for c in cells]  # fmt: skip
        one["difference_of_intact_recordings"] = st.summary(per_speaker(intact))
        one["controls"] = {n: {"change": st.summary(per_speaker(moved(cells, kind, w, ok, False))),
                               "size": st.summary(per_speaker(moved(cells, kind, w, ok, True)))}
                           for n, w, ok in (("own audio", "own audio", kinds["all"]),
                                            ("same phone, same label", "donor", kinds["all"]),
                                            ("other phone", "other phone", kinds["all"]),
                                            ("elsewhere", "elsewhere", kinds["all"]))}
        one["another_phone_in_a_correct_reading"] = {
            n: st.summary(per_speaker(moved(cells, kind, "other phone", ok, False, (False,))))
            for n, ok in list(kinds.items())[:2]}  # fmt: skip
        one["error_put_in_a_correct_reading"] = st.summary(per_speaker(
            into_correct(cells, kind)))
        out["detectors"][kind] = one
    return out


# ---- Phase 4 -------------------------------------------------------------------------------------


def corruption(data: dict) -> dict:
    rows = list(data.values())
    who = np.array([r["speaker"] for r in rows for _ in r["only"]])
    names = [str(s) for s in np.unique(who)]
    phone = np.array([p for r in rows for p in r["phone"]])
    wrong = np.array([x for r in rows for x in r["wrong"]], bool)
    out: dict = {"phones": len(wrong), "utterances": len(rows), "speakers": len(names),
                 "detectors": {}}  # fmt: skip
    out["measured_snr"] = {c: float(np.median([r["snr_in_speech"][c] for r in rows]))
                           for c in rows[0]["snr_in_speech"]}  # fmt: skip
    for kind in KINDS:
        z = {c: np.array([number(v) for r in rows for v in r["logit"][kind][c]])
             for c in CONDITIONS}  # fmt: skip
        flag = {c: np.array([v for r in rows for v in r["OP1"][kind][c]], bool)
                for c in CONDITIONS}  # fmt: skip

        def table(c: str, kind=kind, z=z, flag=flag) -> dict[str, dict[str, float]]:
            got: dict = defaultdict(dict)
            for s in names:
                k = (who == s) & np.isfinite(z["clean"]) & np.isfinite(z[c])
                got["auc"][s] = st.auc(z[c][k], wrong[k])
                got["within_phone"][s] = st.within_phone(z[c][k], wrong[k], phone[k])[0]
                got["errors_missed"][s] = float(np.mean(~flag[c][k & wrong]))
                got["correct_flagged"][s] = float(np.mean(flag[c][k & ~wrong]))
                got["mean_logit"][s] = float(np.mean(z[c][k]))
                got["decisions_changed"][s] = float(np.mean(flag[c][k] != flag["clean"][k]))
            return got

        clean = table("clean")
        out["detectors"][kind] = {"clean": {m: st.summary(v) for m, v in clean.items()}}
        for c in CONDITIONS[1:]:
            new = table(c)
            out["detectors"][kind][c] = {m: st.summary({s: v[s] - clean[m][s] for s in names})
                                         for m, v in new.items()}  # fmt: skip
    return out


def text_prior(data_root: Path, part: str, dev: str, run: str) -> dict[str, float]:
    """{recording/position: log-odds of an error by the text table of dev}."""
    d = dt.Data(data_root, ("dev", part))
    a, _ = ev.table(d, pv.open_run(dev), "dev")
    b, _ = ev.table(d, pv.open_run(run), part)
    names = [f"{s}/{i}" for s, i in zip(b["sid"], b["at"], strict=True)]
    return dict(zip(names, ev.text_scores(a, b)[:, 1].tolist(), strict=True))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("test", "fresh"), required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--population", nargs=2, metavar=("DEV", "PART"), required=True,
                   help="ids of the finished population runs on dev and on the part")
    p.add_argument("--data-root", type=Path, required=True)
    o = p.parse_args()
    code = pv.analysis_code(Path(__file__), o.part)
    runs = {r.split("-")[0]: pv.open_run(r) for r in o.runs}
    prior = {}
    if {"coalitions", "crossover"} & set(runs):
        prior = text_prior(o.data_root, o.part, *o.population)
    for kind, run in runs.items():
        if run.content["config"]["part"] != o.part:
            raise SystemExit(f"{run.id} is not of part {o.part}")
        source: dict = {"run": run.id, "part": o.part, "analysis_code": code}
        if kind == "attribution":
            source["removal_run"] = runs["coalitions"].id
            got = attribution(run.data, runs["coalitions"].data)
        elif kind == "crossover":
            path = pv.RESULTS / "validity_thresholds.json"
            got = crossover(run.data, json.loads(path.read_text(encoding="utf-8")), prior)
        elif kind == "coalitions":
            got = coalitions(run.data, prior)
        else:
            got = {"planted": planted, "corruption": corruption}[kind](
                run.data)
        pv.write_once(pv.RESULTS / o.part / f"{kind}.json", source | got)


if __name__ == "__main__":
    main()

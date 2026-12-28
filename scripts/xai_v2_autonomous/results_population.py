"""Numbers of a population run: text against audio (Phase 3) and abstention (Phase 5).

python -m scripts.xai_v2_autonomous.results_population --part test --dev RUN --run RUN \
    --data-root D:/Project/ASA-platform --v2-work D:/Project/ASA-xai-faithfulness-v2/.tmp/xai_v2

Everything that is fitted is fitted on dev. DirectMD scores its own training speakers (dev) with
heads that did not see them.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.xai_v2.phase5_selective import curves
from scripts.xai_v2_autonomous import data as dt
from scripts.xai_v2_autonomous import evidence as ev
from scripts.xai_v2_autonomous import provenance as pv
from scripts.xai_v2_autonomous import stats as st
from scripts.xai_v2_autonomous.population import BENIGN, CONDITIONS

AT = {c: i for i, c in enumerate(CONDITIONS)}
LEAST = 20  # errors and correct cases of a phone that is reported on its own
COVERAGE = (0.9, 0.8, 0.7)
BASE = ("margin", "mean_margin", "text")
REMOVAL = ("target", "context", "share")
POLICIES = {
    "margin": ("margin",), "mean_margin": ("mean_margin",), "text": ("margin", "text"),
    "seeds": ("margin", "seeds"), "stability": ("margin", "spread", "flips"), "base": BASE,
    "margins": BASE[:2], "removal_only": ("margin", *REMOVAL), "base+removal": (*BASE, *REMOVAL),
    "all": (*BASE, *REMOVAL, "spread", "flips", "seeds"),
}  # fmt: skip


# ---- scores --------------------------------------------------------------------------------------


def seeds_on_dev(t: ev.Table, x: np.ndarray) -> np.ndarray:
    """[row, seed]: DirectMD heads of five seeds on dev speakers that they did not see."""
    return np.stack([ev.dev_directmd(t, x[:, :1], s)[:, 0] for s in dt.SEEDS], 1)


def seeds_on(t: ev.Table, x: np.ndarray, d: dt.Data, v2_work: Path) -> np.ndarray:
    return np.stack([ev.apply_head(h, t, x[:, 0]) for h in dt.seed_heads(d, v2_work).values()], 1)


def cutoffs(d: dt.Data, phones: list[str]) -> dict[str, dict[str, float]]:
    """{kind: {phone: logit at which OP1 begins to flag}}."""
    import torch

    from asa_m4.schemas.calibration import CalibrationArtifact

    saved = torch.load(dt.head_files(d.rd, Path())["directmd"], weights_only=True,
                       map_location="cpu")["thresholds"]["OP1"]  # fmt: skip
    art = CalibrationArtifact.from_dict(
        json.loads(d.rd.op_artifact(dt.FOLD, "OP1").read_text(encoding="utf-8")))
    grid, line = np.linspace(-20, 20, 4001), {}
    for p in phones:
        bad = [art.verdict(p, float(-x)).verdict == "error" for x in grid]
        line[p] = float(grid[int(np.argmax(bad))]) if any(bad) else 20.0
    return {"directmd": dict.fromkeys(phones, saved), "linear_l18": line}


# ---- text against audio --------------------------------------------------------------------------


def place_columns(t: ev.Table) -> np.ndarray:
    return np.stack([t["word_start"], t["word_end"], t["stress"] > 0, t["relative"],
                     t["relative"] ** 2], 1).astype(float)  # fmt: skip


def all_scores(dev: ev.Table, dx: np.ndarray, t: ev.Table, x: np.ndarray) -> dict[str, np.ndarray]:
    """{name: score of every row of t}. Suffix +X: text and X in one logistic regression."""
    text_dev = ev.held_out(dev, dev["speaker"], ev.text_scores)
    text = ev.text_scores(dev, t)
    out = {"phone": text[:, 0]}
    out["text"], _ = ev.added(dev, text_dev, dev["seconds"], text, t["seconds"])
    more = {
        "place": (place_columns(dev), place_columns(t)),
        "duration": (np.log(dev["seconds"]), np.log(t["seconds"])),
        "directmd": (dev["oof/clean"], t["directmd/clean"]),
        "linear_l18": (dev["linear_l18/clean"], t["linear_l18/clean"]),
        "both": (np.stack([dev["oof/clean"], dev["linear_l18/clean"]], 1),
                 np.stack([t["directmd/clean"], t["linear_l18/clean"]], 1)),
    }  # fmt: skip
    for k in ("directmd", "linear_l18"):
        for c in ("clean", "no_target", "no_context", "silence", "nothing"):
            out[k if c == "clean" else f"{k}/{c}"] = t[f"{k}/{c}"]
    # heads trained again, so that a drop is a loss of information and not of a familiar input
    for name, c in ev.HEARS.items():
        def fitted(a, b, c=c):
            return ev.apply_head(ev.train_head(a[0], a[1][:, AT[c]], 42), b[0], b[1][:, AT[c]])

        mine = np.full(len(dev["wrong"]), np.nan)
        for fold in ev.speaker_folds(dev["speaker"]):
            q = np.isin(dev["speaker"], list(fold))
            mine[q] = fitted((ev.take(dev, ~q), dx[~q]), (ev.take(dev, q), dx[q]))
        out[f"retrained/{name}"] = fitted((dev, dx), (t, x))
        more[f"retrained/{name}"] = (mine, out[f"retrained/{name}"])
    blind = ev.train_head(dev, dx[:, 0], 42, phone=False)
    out["retrained/everything, phone hidden"] = ev.apply_head(blind, t, x[:, 0])
    mixed = ev.train_head(dev, dx[:, [AT["clean"], AT["no_target"], AT["no_context"]]], 42)
    for c in ("clean", "no_target", "no_context", "nothing"):
        out[f"trained_with_gaps/{c}"] = ev.apply_head(mixed, t, x[:, AT[c]])
    for name, (a, b) in more.items():
        _, out[f"text+{name}"] = ev.added(dev, text_dev, a, text, b)
    return out


def eligible(t: ev.Table) -> list[str]:
    """Speakers with 10 utterances and 100 pairs of the same phone or more."""
    out = []
    for s in np.unique(t["speaker"]):
        k = t["speaker"] == s
        _, pairs = st.within_phone(np.zeros(k.sum()), t["wrong"][k], t["phone"][k])
        if len(set(t["sid"][k])) >= st.MIN_UTTERANCES and pairs >= st.MIN_PAIRS:
            out.append(str(s))
    return out


def by_speaker(t: ev.Table, score: np.ndarray, who, how: str) -> dict[str, float]:
    out = {}
    for s in who:
        k = (t["speaker"] == s) & np.isfinite(score)
        out[s] = (st.auc(score[k], t["wrong"][k]) if how == "auc" else
                  st.within_phone(score[k], t["wrong"][k], t["phone"][k])[0])  # fmt: skip
    return out


def gain(t, a: np.ndarray, b: np.ndarray, who, test=False, boot=False) -> dict:
    """Within-phone AUC of a minus that of b, per speaker."""
    a, b = (np.where(np.isfinite(a) & np.isfinite(b), v, np.nan) for v in (a, b))  # same phones
    x, y = by_speaker(t, a, who, "within"), by_speaker(t, b, who, "within")
    out = st.summary({s: x[s] - y[s] for s in who}, test)
    if boot:
        ok = np.isin(t["speaker"], who) & np.isfinite(a) & np.isfinite(b)
        a, b, w, p = a[ok], b[ok], t["wrong"][ok], t["phone"][ok]
        out["ci95_speakers_and_sentences"] = st.crossed_bootstrap(
            lambda k: st.within_phone(a[k], w[k], p[k])[0] - st.within_phone(b[k], w[k], p[k])[0],
            t["speaker"][ok], t["text"][ok])  # fmt: skip
    return out


def standard(t, score: np.ndarray) -> np.ndarray:
    """Score without the level and spread of the speaker."""
    out = score.copy()
    for s in np.unique(t["speaker"]):
        k = t["speaker"] == s
        out[k] = (score[k] - np.nanmean(score[k])) / (np.nanstd(score[k]) + 1e-9)
    return out


def text_and_audio(dev, dx, t, x, seen_texts: set[str]) -> dict:
    who, everyone = eligible(t), [str(s) for s in np.unique(t["speaker"])]
    s = all_scores(dev, dx, t, x)
    out: dict = {
        "phones": len(t["wrong"]), "errors": int(t["wrong"].sum()),
        "utterances": len(set(t["sid"])), "speakers": len(everyone), "eligible_speakers": who,
        "not_eligible": sorted(set(everyone) - set(who)),
        "no_score_by_linear_l18": int((~np.isfinite(t["linear_l18/clean"])).sum()),
    }  # fmt: skip
    out["scores"] = {k: {"auc": st.summary(by_speaker(t, v, who, "auc")),
                         "within_phone": st.summary(by_speaker(t, v, who, "within"))}
                     for k, v in s.items()}  # fmt: skip
    keep = {"all": np.ones(len(t["wrong"]), bool), "without_AH": t["phone"] != "AH",
            "usual_canonical_sequence": t["modal"].astype(bool),
            "sentences_not_in_dev": ~np.isin(t["text"], sorted(seen_texts)),
            "no_deletions": t["label"] != "deletion"}  # fmt: skip
    out["K1"], out["audio_beyond_text"] = {}, {}
    for kind in dt.KINDS:
        a = s[f"text+{kind}"]
        out["K1"][kind] = gain(t, a, s["text"], who, True, True)
        out["audio_beyond_text"][kind] = {}
        for name, k in keep.items():
            if not k.any():
                continue
            sub = ev.take(t, k)
            of = {q: sub["speaker"] == q for q in everyone}
            pairs = {q: st.within_phone(a[k][m], sub["wrong"][m], sub["phone"][m])[1]
                     for q, m in of.items()}  # fmt: skip
            use = everyone if name == "sentences_not_in_dev" else who
            out["audio_beyond_text"][kind][name] = gain(sub, a[k], s["text"][k], use) | {
                "phones": int(k.sum()), "same_phone_pairs": sum(pairs[q] for q in use)}
        out["audio_beyond_text"][kind]["all_speakers"] = gain(t, a, s["text"], everyone)
        level = standard(t, s[kind])
        ok = np.isfinite(level)
        value, n = st.same_place_auc(level[ok], t["wrong"][ok], t["place"][ok], t["speaker"][ok])
        out["audio_beyond_text"][kind]["same_place_auc"] = {"auc": value, "pairs": n}
    out["other_gains"] = {
        f"{a} minus {b}": gain(t, s[a], s[b], who) for a, b in (
            ("text", "phone"), ("text+place", "text"), ("text+duration", "text"),
            ("text+both", "text+directmd"), ("directmd", "text"), ("linear_l18", "text"),
            ("retrained/everything", "retrained/target_audio"),
            ("retrained/target_audio", "retrained/background"),
            ("retrained/context_audio", "retrained/background"),
            ("retrained/background", "phone"),
            ("text+retrained/everything", "text+retrained/target_audio"),
            ("text+retrained/target_audio", "text"),
            ("text+retrained/context_audio", "text"),
            ("directmd", "directmd/no_context"), ("directmd", "directmd/no_target"),
            ("linear_l18", "linear_l18/no_context"), ("linear_l18", "linear_l18/no_target"),
        )}  # fmt: skip
    k = np.isin(t["speaker"], who)
    out["by_phone"] = {n: st.phone_auc(s[n][k], t["wrong"][k], t["phone"][k], t["speaker"][k],
                                       LEAST) for n in ("text", "directmd")}  # fmt: skip
    ok = k & np.isfinite(s["linear_l18"])
    out["by_phone"]["linear_l18"] = st.phone_auc(s["linear_l18"][ok], t["wrong"][ok],
                                                 t["phone"][ok], t["speaker"][ok], LEAST)
    weight = {p: v["pairs"] for p, v in out["by_phone"]["directmd"].items()}
    top = max(weight, key=lambda p: weight[p])
    out["largest_share_of_the_pairs"] = {top: weight[top] / sum(weight.values())}
    return out


# ---- abstention ----------------------------------------------------------------------------------


def policy_table(t: ev.Table, kind: str, prefix: str, cut: dict, text: np.ndarray,
                 seeds: np.ndarray) -> dict[str, np.ndarray]:  # fmt: skip
    """The columns of POLICIES. Evidence is positive when that audio supports the decision."""
    v = {c: t[f"{prefix}/{c}"] for c in CONDITIONS}
    line = np.array([cut[p] for p in t["phone"]])
    if prefix == "oof":  # the head of the other speakers decides by the published threshold
        flags = np.stack([v[c] >= line for c in ("clean", *BENIGN)])
    else:
        flags = np.stack([t[f"{kind}/OP1/{c}"] for c in ("clean", *BENIGN)])
    towards = np.where(flags[0], 1.0, -1.0)
    mild = np.stack([v[c] for c in ("clean", *BENIGN)])
    target, context = (towards * (v["clean"] - v[c]) for c in ("no_target", "no_context"))
    f = {"flag": flags[0], "margin": towards * (v["clean"] - line),
         "mean_margin": towards * (mild.mean(0) - line), "spread": mild.std(0),
         "flips": (flags[1:] != flags[0]).mean(0), "target": target, "context": context,
         "share": abs(target) / (abs(target) + abs(context) + 1e-9), "text": towards * text,
         "seeds": seeds.std(1)}  # fmt: skip
    f["wrong"] = flags[0] != t["wrong"]
    f |= {k: t[k] for k in ("speaker", "sid", "phone", "label")} | {"text_id": t["text"]}
    ok = np.all([np.isfinite(f[c].astype(float)) for c in ("margin", *REMOVAL, "spread")], axis=0)
    return {k: x[ok] for k, x in f.items()}


def risk(fit: dict, ask: dict, columns: tuple[str, ...]) -> np.ndarray:
    """P(the OP1 decision is wrong), logistic regression as in V2."""
    from sklearn.linear_model import LogisticRegression

    ref = np.stack([fit[c] for c in columns], 1).astype(float)

    def design(f):
        z = np.stack([f[c] for c in columns], 1).astype(float)
        z = np.clip((z - ref.mean(0)) / (ref.std(0) + 1e-9), -5, 5)
        flag = f["flag"].astype(float)[:, None]
        return np.hstack([z, z * flag, flag])

    model = LogisticRegression(max_iter=3000).fit(design(fit), fit["wrong"])
    return model.predict_proba(design(ask))[:, 1]


def augrc(r: np.ndarray, wrong: np.ndarray) -> float:
    return curves(r, wrong)["augrc"]


def learner(f: dict, keep: np.ndarray, k: np.ndarray) -> dict[str, float]:
    """What the learners of the rows k see when only `keep` is answered."""
    flag, error = f["flag"][k], f["label"][k] != "correct"
    keep = keep[k]

    def share(a, b):
        return float(a.sum() / b.sum()) if b.sum() else math.nan

    return {"coverage": float(keep.mean()), "wrong_among_answered": share(keep & (flag != error),
                                                                          keep),
            "errors_flagged": share(keep & flag & error, error),
            "correct_flagged": share(keep & flag & ~error, ~error)}  # fmt: skip


def abstention(dev: dict, f: dict, who: list[str]) -> dict:
    """Risk models fitted on dev, and again inside the part with whole speakers left out."""
    names = [str(s) for s in np.unique(f["speaker"])]
    r = {p: risk(dev, f, c) for p, c in POLICIES.items()}
    group = np.array([names.index(s) % 5 for s in f["speaker"]])
    inside = {}
    for p in ("base", "base+removal", "margins"):
        inside[p] = np.empty(len(group))
        for g in range(5):
            k = group == g
            inside[p][k] = risk({c: v[~k] for c, v in f.items()}, {c: v[k] for c, v in f.items()},
                                POLICIES[p])  # fmt: skip

    def area(score, speakers=who):
        return {s: augrc(score[f["speaker"] == s], f["wrong"][f["speaker"] == s])
                for s in speakers}  # fmt: skip

    def change(a, b, source=r, speakers=who, test=False):
        x, y = area(source[a], speakers), area(source[b], speakers)
        return st.summary({s: x[s] - y[s] for s in speakers}, test)

    base_rate = {s: float(f["wrong"][f["speaker"] == s].mean()) for s in who}
    out: dict = {
        "phones": len(group), "wrong_decisions": float(f["wrong"].mean()),
        "augrc": {p: st.summary(area(r[p])) for p in POLICIES},
        "augrc_of_a_perfect_ranking": st.summary({s: e * e / 2 for s, e in base_rate.items()}),
        "augrc_of_a_random_ranking": st.summary({s: e / 2 for s, e in base_rate.items()}),
        "K4": change("base", "margins", test=True),
        "removal_beyond_text": change("base+removal", "base"),
        "changes": {f"{a} minus {b}": change(a, b) for a, b in (
            ("mean_margin", "margin"), ("text", "margin"), ("seeds", "margin"),
            ("stability", "margin"), ("removal_only", "margin"), ("all", "mean_margin"),
            ("all", "base"))},
        "K4_all_speakers": change("base", "margins", speakers=names),
        "removal_beyond_text_all_speakers": change("base+removal", "base", speakers=names),
        "fitted_inside_the_part": {"K4": change("base", "margins", inside),
                                   "removal_beyond_text": change("base+removal", "base", inside)},
    }  # fmt: skip
    ok = np.isin(f["speaker"], who)
    for key, one, other in (("K4", "base", "margins"),
                            ("removal_beyond_text", "base+removal", "base")):  # fmt: skip
        a, b, w = r[one][ok], r[other][ok], f["wrong"][ok]

        def value(k, a=a, b=b, w=w):
            return augrc(a[k], w[k]) - augrc(b[k], w[k])

        out[key]["ci95_speakers_and_sentences"] = st.crossed_bootstrap(
            value, f["speaker"][ok], f["text_id"][ok])  # fmt: skip
    cut = {p: np.quantile(risk(dev, dev, POLICIES[p]), COVERAGE) for p in POLICIES}
    out["learner"] = {"answer_everything": {}}
    rules = {"answer_everything": np.ones(len(group), bool)} | {
        f"{p}@{c}": r[p] <= cut[p][i] for p in ("margin", "base", "base+removal")
        for i, c in enumerate(COVERAGE)}  # fmt: skip
    for name, keep in rules.items():
        got = {s: learner(f, keep, f["speaker"] == s) for s in who}
        out["learner"][name] = {m: st.summary({s: got[s][m] for s in who})
                                for m in next(iter(got.values()))}  # fmt: skip
        out["learner"][name]["answered_by_label"] = {
            str(q): float(keep[f["label"] == q].mean()) for q in np.unique(f["label"])}
        shares = {str(q): float(keep[f["phone"] == q].mean()) for q in np.unique(f["phone"])
                  if (f["phone"] == q).sum() >= 50}  # fmt: skip
        out["learner"][name]["least_answered_phones"] = dict(
            sorted(shares.items(), key=lambda x: x[1])[:5])
    grid = np.linspace(0.05, 1, 20)
    out["curves"] = {"coverage": grid.tolist()} | {p: [float(np.mean([
        f["wrong"][f["speaker"] == s][np.argsort(r[p][f["speaker"] == s], kind="stable")][
            : max(1, round(c * (f["speaker"] == s).sum()))].mean() for s in who])) for c in grid]
        for p in ("margin", "mean_margin", "base", "base+removal", "all")}  # fmt: skip
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("test", "fresh"), required=True)
    p.add_argument("--dev", required=True, help="id of the finished population run on dev")
    p.add_argument("--run", required=True, help="id of the finished population run on the part")
    p.add_argument("--only", choices=("text_and_audio", "abstention"), required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--v2-work", type=Path, required=True)
    o = p.parse_args()
    import torch

    torch.set_num_threads(4)
    code = pv.analysis_code(Path(__file__), o.part)
    d = dt.Data(o.data_root, ("dev", o.part))
    for run, part in ((o.dev, "dev"), (o.run, o.part)):
        if not run.startswith(f"population-{part}-"):
            raise SystemExit(f"{run} is not a population run of part {part}")
    dev, dx = ev.table(d, pv.open_run(o.dev), "dev")
    t, x = ev.table(d, pv.open_run(o.run), o.part)
    oof = ev.dev_directmd(dev, dx)
    dev |= {f"oof/{c}": oof[:, i] for i, c in enumerate(CONDITIONS)}
    source = {"runs": {"dev": o.dev, o.part: o.run}, "part": o.part, "analysis_code": code}
    if o.only == "text_and_audio":
        pv.write_once(pv.RESULTS / o.part / "text_and_audio.json",
                      source | text_and_audio(dev, dx, t, x, set(dev["text"])))  # fmt: skip
        return
    cut = cutoffs(d, sorted(set(dev["phone"]) | set(t["phone"])))
    text = [ev.held_out(dev, dev["speaker"], ev.text_scores)[:, 1], ev.text_scores(dev, t)[:, 1]]
    seeds = [seeds_on_dev(dev, dx), seeds_on(t, x, d, o.v2_work)]
    out = {}
    for kind in dt.KINDS:
        a = policy_table(dev, kind, "oof" if kind == "directmd" else kind, cut[kind], text[0],
                         seeds[0])  # fmt: skip
        b = policy_table(t, kind, kind, cut[kind], text[1], seeds[1])
        out[kind] = abstention(a, b, eligible(t))
    pv.write_once(pv.RESULTS / o.part / "abstention.json", source | {"detectors": out})


if __name__ == "__main__":
    main()

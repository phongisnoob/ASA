"""The summaries on invented records whose answer is known. No encoder, no audio."""

import numpy as np
import pytest

from scripts.xai_v2 import phase3_groups as gr
from scripts.xai_v2_autonomous import results_edits as re
from scripts.xai_v2_autonomous import results_population as rp
from scripts.xai_v2_autonomous.coalitions import EDGES, FILLS, LOCAL


def coalition_row(pair: int, speaker: str, wrong: bool, f) -> dict:
    """f(target, near, far, silence) -> logit."""
    v = {s: f(*(s >> k & 1 for k in range(4))) for s in range(16)}
    logit = {f"{k}/{s}": v[s] for k in FILLS for s in range(15)} | {"full": v[15]}
    logit |= {f"{w}/{e}": v[15] for w in ("inside", "outside") for e in EDGES}
    noise = {f"{g}/{s}": v[15] for g in gr.GROUPS for s in LOCAL}
    both = ("directmd", "linear_l18")
    return {"pair": pair, "speaker": speaker, "phone": "AA", "wrong": wrong,
            "logit": dict.fromkeys(both, logit), "noise": dict.fromkeys(both, noise),
            "snr_in_target": {f"target/{LOCAL[0]}": 10.0}}  # fmt: skip


def test_regions_get_what_they_add_and_the_phone_cancels():
    phone = 7.0  # the same for both members of a pair, because the phone is the same
    data = {}
    for n in range(15):
        s = "abc"[n % 3]
        data[f"{n}w"] = coalition_row(n, s, True, lambda t, c, f, q: phone + 2 * t + c + t * f)
        data[f"{n}r"] = coalition_row(n, s, False, lambda t, c, f, q: phone)
    data = {k: r | {"sid": k, "at": 0} for k, r in data.items()}
    prior = {f"{k}/0": 1.0 * r["wrong"] for k, r in data.items()}
    got = re.coalitions(data, prior)["detectors"]["directmd"]
    fill = got["fills"]["room_a"]
    assert [round(fill["shapley"][g]["mean"], 6) for g in gr.GROUPS] == [2.5, 1.0, 0.5, 0.0]
    assert fill["difference_nothing_left"]["mean"] == 0 and fill["difference_full"]["mean"] == 4
    assert fill["interaction_target_context"]["mean"] == pytest.approx(1)
    assert got["K3"]["mean"] == pytest.approx(1.5) and got["K3"]["n_speakers"] == 3


def cell(donor: float, recipient: float, joint: float) -> dict:
    """logit = donor * (donor is an error) + recipient * (recipient is an error)."""

    def logit(d, r):
        v = donor * d + recipient * r
        return {"directmd": v, "linear_l18": v}

    rows = []
    ids = [("a", True), ("b", True), ("c", False), ("d", False)]
    for i, w in ids:
        waves = [{"what": "intact", "logit": logit(w, w), "joints": []},
                 {"what": "own audio", "logit": logit(w, w), "joints": []},
                 {"what": "other phone", "logit": logit(1, w), "joints": []},
                 {"what": "elsewhere", "logit": logit(w, w)}]  # fmt: skip
        for j, x in ids:
            if j != i:
                about = {"donor": j, "donor_wrong": x, "same_neighbours": j in "ac", "stretch": 1.0,
                         "logit": logit(x, w), "joints": [{"level": joint}]}  # fmt: skip
                waves += [{"what": "donor"} | about, {"what": "donor, hard cut"} | about]
        rows.append({"recipient": i, "wrong": w, "waves": waves})
    return {"speaker": "s", "phone": "AA", "recipients": rows}


def test_donor_and_recipient_effects_are_told_apart(monkeypatch):
    monkeypatch.setattr(re.va, "passes", lambda js, rule: all(j["level"] < 1 for j in js))
    text = dict.fromkeys("abcd", 0.5)
    a, b = cell(3, 1, 0.0), cell(3, 1, 2.0) | {"speaker": "t"}
    got = re.crossover({f"{n}{c['speaker']}": c for c in (a, b) for n in range(3)}, {}, text)
    one = got["detectors"]["directmd"]
    assert one["K2"]["mean"] == pytest.approx(3) and one["K2"]["n_speakers"] == 2
    assert one["recipient_effect"]["all"]["mean"] == pytest.approx(1)
    assert one["difference_of_intact_recordings"]["mean"] == pytest.approx(4)
    assert re.crossover({"1": a, "2": b}, {}, text)["detectors"]["directmd"]["K2"]["mean"] is None
    assert one["donor_effect"]["valid_joints"]["n_speakers"] == 1
    assert got["share_with_valid_joints"]["donor"] == 0.5 and got["donor_swaps"] == 72
    assert one["controls"]["same phone, same label"]["size"]["mean"] == 0


def test_agreement_of_region_values():
    a = np.array([[3.0, 1, 0, 0], [-2, 0, 5, 0], [1, 0, 0, 0]])
    same = re.alike(a, a)
    assert same["largest_region_equal"] == 1 and same["median_difference_over_total"] == 0
    assert re.alike(-a, a)["sign_of_target_equal"] == 0


def test_abstention_prefers_the_column_that_knows():
    rng, n = np.random.default_rng(0), 3000
    wrong = rng.random(n) < 0.2
    f = {c: rng.normal(size=n) for c in ("margin", "mean_margin", "text", "target", "context",
                                         "share", "spread", "flips", "seeds")}  # fmt: skip
    f |= {"wrong": wrong, "flag": rng.random(n) < 0.3, "speaker": np.array(list("abcde") * 600),
          "phone": np.array(["AA"] * n), "label": np.where(wrong, "substitution", "correct"),
          "text_id": rng.integers(0, 20, n).astype(str)}  # fmt: skip
    f["target"] = f["target"] - 3 * wrong  # weak support where the decision is wrong
    got = rp.abstention(f, f, list("abcde"))
    assert got["removal_beyond_text"]["mean"] < -0.02 and got["removal_beyond_text"]["max"] < 0
    assert abs(got["K4"]["mean"]) < 0.01  # the text knows nothing here
    low, high = got["augrc_of_a_perfect_ranking"]["mean"], got["augrc_of_a_random_ranking"]["mean"]
    assert low < got["augrc"]["base+removal"]["mean"] < got["augrc"]["base"]["mean"] < high * 1.1
    assert got["learner"]["answer_everything"]["coverage"]["mean"] == 1
    f["target"] = rng.normal(size=n)
    assert abs(rp.abstention(f, f, list("abcde"))["removal_beyond_text"]["mean"]) < 0.005


def test_the_eight_tests_share_one_correction():
    from scripts.xai_v2_autonomous import confirm as co

    tests = {f"{k}/{d}": {"mean": 1.0, "p": 0.001 * n} for n, (k, d) in enumerate(
        ((k, d) for k in ("K1", "K2", "K3", "K4") for d in ("directmd", "linear_l18")), start=1)}
    got = co.decide(tests)
    assert got["K1/directmd"]["p_holm"] == pytest.approx(0.008)
    assert got["K2/directmd"]["p_holm"] == pytest.approx(0.018)
    assert got["K1/directmd"]["verdict"] == "supported"
    assert got["K4/directmd"]["verdict"] == "contradicted"  # knowing the text made it worse
    assert got["K3/directmd"]["verdict"] == "supported, context helps"
    tests["K1/directmd"]["p"] = 0.3
    assert co.decide(tests)["K1/directmd"]["verdict"] == "inconclusive"
    tests["K1/directmd"]["p"] = None
    got = co.decide(tests)
    assert got["K1/directmd"]["verdict"] == "not computable"
    assert got["K1/linear_l18"]["p_holm"] == pytest.approx(0.016)  # still one of eight
    assert co.beyond("K3", {"mean": -1, "ci95": [-2, -0.5]})
    assert not co.beyond("K2", {"mean": -1, "ci95": [-2, -0.5]})
    assert co.negligible({"ci95": [-0.0005, 0.0009]})
    assert not co.negligible({"ci95": [-0.0005, 0.0011]})

"""Phase 5: abstention policies on synthetic records."""

import numpy as np
import pytest

pytest.importorskip("torch")

from scripts.xai_v2 import phase5_policy as policy
from scripts.xai_v2 import phase5_selective as p5


def test_areas_by_hand():
    wrong = np.array([0, 0, 1], bool)
    best = p5.curves(np.array([0.1, 0.2, 0.9]), wrong)
    assert best["aurc"] == pytest.approx(1 / 9) and best["augrc"] == pytest.approx(1 / 9)
    worst = p5.curves(np.array([0.9, 0.8, 0.1]), wrong)
    assert worst["aurc"] == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)
    assert worst["augrc"] == pytest.approx(1 / 3)


def test_ties_do_not_depend_on_the_order_of_the_phones():
    wrong = np.array([1, 0, 0, 1], bool)
    a, b = (p5.curves(np.ones(4), w) for w in (wrong, wrong[::-1]))
    assert a == b and a["aurc"] == pytest.approx(0.5)


def test_what_a_learner_sees_by_hand():
    label = np.array(["substitution", "correct", "deletion", "correct", "correct"])
    f = {"flag": np.array([1, 1, 0, 0, 1], bool), "label": label}
    r = p5.at_threshold(f, np.array([1, 1, 1, 0, 0], bool))
    assert r["coverage"] == 0.6 and r["selective_risk"] == pytest.approx(2 / 3)
    assert r["error_recall"] == 0.5 and r["error_recall_among_answered"] == 0.5
    assert r["false_rejection"] == pytest.approx(1 / 3)
    assert r["false_rejection_among_answered"] == 1
    assert r["flags_per_100_phones"] == pytest.approx(40)


def record(part, speaker, k, rng, helps):
    """Margins carry no information. If `helps`, wrong decisions do not lean on the target."""
    n = 30
    wrong = rng.random(n) < 0.3
    flag = rng.random(n) < 0.5
    logit = np.where(flag, 1.0, -1.0) + rng.normal(0, 0.1, n)
    support = np.where(wrong & helps, 0.0, 2.0) + rng.normal(0, 0.2, n)
    gone = np.stack([logit - np.where(flag, 1, -1) * support, logit], 1)
    m = {"threshold": [0.0] * n, "benign": [logit.tolist()] * 5,
         "op1": [(logit > 0).astype(int).tolist()] * 5, "removed": gone.tolist()}  # fmt: skip
    return {"key": f"{part}/{speaker}/{k}", "part": part, "speaker": speaker, "phone": ["S"] * n,
            "label": np.where(flag ^ wrong, "substitution", "correct").tolist(),
            "models": {"directmd": m}}  # fmt: skip


@pytest.mark.parametrize("helps", [True, False])
def test_evidence_helps_only_when_it_is_informative(helps):
    rng = np.random.default_rng(0)
    rows = [record(p, f"{p}{s}", k, rng, helps) for p in ("dev", "test") for s in range(4)
            for k in range(5)]  # fmt: skip
    r = p5.of_model(rows, "directmd")["augrc_change"]["all_minus_margin"]
    if helps:
        assert r["t_ci95"][1] < -0.03
    else:
        assert abs(r["mean"]) < 0.02


def test_evidence_is_positive_when_it_supports_the_decision():
    row = {"key": "k", "part": "dev", "speaker": "s", "phone": ["S", "S"], "label": ["correct"] * 2,
           "models": {"directmd": {"threshold": [0.0, 0.0], "benign": [[2.0, -2.0], [2.0, 1.0]],
                                   "op1": [[1, 0], [1, 1]],
                                   "removed": [[0.5, 2.0], [-0.5, -3.0]]}}}  # fmt: skip
    f = p5.features([row], "directmd")
    assert f["target"].tolist() == [1.5, 1.5] and f["context"].tolist() == [0, -1]
    assert f["margin"].tolist() == [2, 2] and f["mean_margin"].tolist() == [2, 0.5]
    assert f["flips"].tolist() == [0, 1]


def test_a_policy_never_changes_a_decision():
    f = {"flag": np.array([1, 0], bool), "label": np.array(["correct", "substitution"])}
    before = f["flag"].copy()
    p5.at_threshold(f, np.array([True, False]))
    assert np.array_equal(f["flag"], before)


# ---- the reference policy ----

P = policy.Policy("ckpt", "cal", 0.3)
STATES = ("error", "correct", "uncertain", "not_evaluated")


def ask(state="error", risk: float | None = 0.1, **changed):
    given = {"checkpoint": "ckpt", "calibration": "cal", "aligned": True} | changed
    return policy.decide(P, "TH", state, risk=risk, **given)


@pytest.mark.parametrize("m4", STATES)
def test_the_policy_answers_like_m4_or_withholds(m4):
    states = {ask(m4, r, **c)["state"] for r in (None, 0.0, 0.3, 0.9, float("nan"))
              for c in ({}, {"aligned": False}, {"calibration": "x"})}  # fmt: skip
    assert states <= {m4, "uncertain", "not_evaluated"}
    assert ask(m4)["state"] == ask(m4, 0.3)["state"] == m4


def test_the_doubt_of_m4_never_becomes_a_verdict():
    for m4 in ("uncertain", "not_evaluated"):
        for risk in (None, 0.0, 0.9):
            r = ask(m4, risk)
            assert (r["state"], r["reason"]) == (m4, "m4_gave_no_verdict")


@pytest.mark.parametrize("m4", ["error", "correct"])
def test_a_risky_verdict_is_withheld(m4):
    assert ask(m4, 0.31)["state"] == "uncertain"


@pytest.mark.parametrize("changed", [{"checkpoint": "other"}, {"calibration": "other"}])
def test_a_calibration_of_another_model_gives_no_verdict(changed):
    r = ask(**changed)
    assert (r["state"], r["reason"]) == ("uncertain", "calibration_does_not_match")
    assert ask(risk=None, **changed)["state"] == "uncertain"


def test_a_failed_alignment_is_not_judged():
    assert ask(aligned=False)["state"] == "not_evaluated"


@pytest.mark.parametrize("risk", [None, float("nan"), float("inf"), -1, 1.2])
def test_without_evidence_the_verdict_of_m4_stands_and_says_so(risk):
    r = ask(risk=risk)
    assert (r["state"], r["reason"]) == ("error", "m4_only_no_evidence")
    assert r["estimated_risk"] is None  # valid JSON


def test_wrong_inputs_are_refused():
    for bad in (float("nan"), -0.1, 1.1):
        with pytest.raises(ValueError):
            policy.Policy("ckpt", "cal", bad)
    with pytest.raises(ValueError):
        ask("wrong")
    with pytest.raises(ValueError):
        policy.decide(P, "", "error", checkpoint="ckpt", calibration="cal", aligned=True, risk=0.1)


def test_the_id_changes_with_everything_a_verdict_depends_on():
    others = [policy.Policy("x", "cal", 0.3), policy.Policy("ckpt", "x", 0.3),
              policy.Policy("ckpt", "cal", 0.2), policy.Policy(*"ab", 0.3, "x")]  # fmt: skip
    assert len({P.id, *(q.id for q in others)}) == 5 and ask()["policy"] == P.id


def test_feedback_names_only_the_phone_and_admits_doubt():
    # no articulation, cause, probability or context in what a learner reads
    banned = ("lưỡi", "môi", "răng", "miệng", "vì ", "do ", "%", "xác suất", "ngữ cảnh")
    assert set(policy.TEXT) == set(STATES)
    for text in (*policy.TEXT.values(), policy.AGAIN):
        assert not any(b in text.lower() for b in banned)
    assert all("{phone}" in x and x.startswith("Hệ thống") for x in policy.TEXT.values())
    assert "chưa đủ chắc chắn" in ask(risk=0.9)["feedback"]


def test_one_note_for_an_utterance():
    assert policy.note([ask(), ask("correct")]) is None
    assert policy.note([ask(), ask(risk=0.9), ask(risk=0.9)]) == policy.AGAIN


# ---- the study: dev decides, test is only measured ----


def population(shift=0.0, turned=False):
    """Decisions near the threshold are wrong more often; in test the other way if `turned`."""
    rng, rows = np.random.default_rng(1), []
    for part in ("dev", "test"):
        for s in range(4):
            for k in range(4):
                n = 40
                logit = rng.normal(0, 2, n) + (shift if part == "test" else 0)
                near = np.abs(logit) < 1
                if turned and part == "test":
                    near = ~near
                wrong = rng.random(n) < np.where(near, 0.6, 0.05)
                flag = logit > 0
                m = {"threshold": [0.0] * n, "op1": [flag.astype(int).tolist()] * 5,
                     "benign": [(logit + d).tolist() for d in (0, 0.1, -0.1, 0.2, -0.2)],
                     "removed": np.stack([logit * 0.5, logit * 0.8], 1).tolist()}  # fmt: skip
                rows.append({"key": f"{part}/{s}/{k}", "part": part, "speaker": f"{part}{s}",
                             "phone": ["S"] * n,
                             "label": np.where(flag ^ wrong, "deletion", "correct").tolist(),
                             "models": {"directmd": m}})  # fmt: skip
    return rows


def test_the_policy_is_fitted_on_dev_and_only_measured_on_test():
    good = p5.of_model(population(), "directmd")
    bad = p5.of_model(population(turned=True), "directmd")
    for name in ("margin", "all"):  # a policy that saw the turned test would do well there too
        assert good["areas"][name]["augrc"]["mean"] < 0.09  # about 0.13 for a random order
        risky = bad["policies"][f"{name}@0.7"]["selective_risk"]["mean"]
        assert risky > bad["wrong_decisions"]["test"] + 0.05


def test_cutoffs_come_from_dev():
    r = p5.of_model(population(), "directmd")["policies"]
    for c in p5.COVERAGE:
        assert r[f"margin@{c}"]["coverage"]["mean"] == pytest.approx(c, abs=0.07)
    # 62% of the phones are far (5% wrong), so 70% answered holds few near ones (60% wrong)
    assert r["margin@0.7"]["selective_risk"]["mean"] < 0.17
    away = p5.of_model(population(shift=6), "directmd")["policies"]
    assert away["margin@0.7"]["coverage"]["mean"] > 0.9  # all of test is far from the threshold


def test_deletions_are_errors_and_the_threshold_counts():
    f = {"flag": np.array([False]), "label": np.array(["deletion"])}
    assert p5.wrong_decision(f).tolist() == [True]
    row = {"key": "k", "part": "dev", "speaker": "s", "phone": ["S"], "label": ["correct"],
           "models": {"directmd": {"threshold": [1.5], "benign": [[2.0], [4.0]], "op1": [[1], [1]],
                                   "removed": [[0.0, 0.0]]}}}  # fmt: skip
    got = p5.features([row], "directmd")
    assert (got["margin"][0], got["mean_margin"][0], got["spread"][0]) == (0.5, 1.5, 1.0)


def test_test_phones_are_scaled_like_dev_and_recall_counts_every_error():
    dev = {"flag": np.array([0, 1]), "margin": np.array([0.0, 2.0])}
    test = {"flag": np.array([1]), "margin": np.array([3.0])}
    assert p5.design(test, ("margin",), dev).tolist() == [[pytest.approx(2)] * 2 + [1]]
    f = {"flag": np.ones(4, bool), "label": np.array(["deletion"] * 4)}
    seen = p5.at_threshold(f, np.array([1, 0, 0, 0], bool))
    assert (seen["error_recall"], seen["error_recall_among_answered"]) == (0.25, 1)

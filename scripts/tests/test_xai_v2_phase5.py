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


def ask(flagged=True, risk: float | None = 0.1, **changed):
    given = {"checkpoint": "ckpt", "calibration": "cal", "aligned": True} | changed
    return policy.decide(P, "TH", flagged, risk=risk, **given)


def test_the_policy_answers_or_withholds_but_never_changes_a_verdict():
    for flagged, verdict in ((True, "error"), (False, "correct")):
        assert ask(flagged)["state"] == verdict
        assert ask(flagged, 0.31)["state"] == "uncertain"
        states = {ask(flagged, r, **c)["state"] for r in (None, 0.0, 0.3, 0.9, float("nan"))
                  for c in ({}, {"aligned": False}, {"calibration": "x"})}  # fmt: skip
        assert states == {verdict, "uncertain", "not_evaluated"}


@pytest.mark.parametrize("changed", [{"checkpoint": "other"}, {"calibration": "other"}])
def test_a_calibration_of_another_model_gives_no_verdict(changed):
    r = ask(**changed)
    assert (r["state"], r["reason"]) == ("uncertain", "calibration_does_not_match")
    assert ask(risk=None, **changed)["state"] == "uncertain"


def test_a_failed_alignment_is_not_judged():
    assert ask(aligned=False)["state"] == "not_evaluated"


@pytest.mark.parametrize("risk", [None, float("nan"), float("inf")])
def test_without_evidence_the_verdict_of_m4_stands_and_says_so(risk):
    r = ask(risk=risk)
    assert (r["state"], r["reason"]) == ("error", "m4_only_no_evidence")


def test_the_id_changes_with_everything_a_verdict_depends_on():
    others = [policy.Policy("x", "cal", 0.3), policy.Policy("ckpt", "x", 0.3),
              policy.Policy("ckpt", "cal", 0.2), policy.Policy(*"ab", 0.3, "x")]  # fmt: skip
    assert len({P.id, *(q.id for q in others)}) == 5 and ask()["policy"] == P.id


def test_feedback_names_only_the_phone_and_admits_doubt():
    # no articulation, cause, probability or context in what a learner reads
    banned = ("lưỡi", "môi", "răng", "miệng", "vì ", "do ", "%", "xác suất", "ngữ cảnh")
    for text in policy.TEXT.values():
        assert "{phone}" in text and not any(b in text.lower() for b in banned)
        assert text.startswith("Hệ thống")
    assert "chưa đủ chắc chắn" in ask(risk=0.9)["feedback"]

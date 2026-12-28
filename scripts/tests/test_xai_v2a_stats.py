"""Statistics and the text baseline on cases with a known answer."""

import math

import numpy as np
import pytest

from scripts.xai_v2_autonomous import evidence as ev
from scripts.xai_v2_autonomous import stats as st


def test_a_score_that_knows_only_the_phone_gets_one_half_within_phones():
    phone = np.array(list("aaaabbbb"))
    wrong = np.array([1, 0, 0, 0, 1, 1, 1, 0], bool)
    score = np.where(phone == "b", 1.0, 0.0)
    assert st.auc(score, wrong) > 0.7
    assert st.within_phone(score, wrong, phone) == (0.5, 6)
    assert st.within_phone(wrong.astype(float), wrong, phone) == (1.0, 6)
    assert math.isnan(st.within_phone(score[:1], wrong[:1], phone[:1])[0])


def test_rare_phones_are_marked_and_kept():
    phone = np.array(["a"] * 6 + ["b"] * 2)
    wrong = np.array([1, 1, 0, 0, 1, 0, 1, 0], bool)
    speaker = np.array(["s"] * 4 + ["t"] * 2 + ["s", "t"])
    got = st.phone_auc(wrong.astype(float), wrong, phone, speaker, 3)
    assert got["a"]["stable"] and got["a"]["pairs"] == 5 and got["a"]["auc"] == 1
    assert not got["b"]["stable"] and got["b"]["auc"] is None  # no pair inside a speaker


def test_same_place_pairs_come_from_two_speakers():
    place, speaker = np.array(list("xxxy")), np.array(["s", "t", "s", "t"])
    wrong, score = np.array([1, 0, 0, 1], bool), np.array([2.0, 1.0, 9.0, 0.0])
    assert st.same_place_auc(score, wrong, place, speaker) == (1.0, 1)


def test_sign_flips_exact_and_sampled():
    assert st.flip_p([1.0] * 10) == pytest.approx(2 / 2**10)
    v = np.random.default_rng(0).normal(0.4, 1, 16)
    exact = st.flip_p(v)
    old, st.EXACT = st.EXACT, 4
    try:
        assert st.flip_p(v) == pytest.approx(exact, abs=0.005)
    finally:
        st.EXACT = old
    assert st.flip_p([1.0] * 30) == 1 / (st.FLIPS + 1)


def test_summary_names_speakers_without_a_value():
    s = st.summary({"a": 1.0, "b": 3.0, "c": math.nan}, test=True)
    assert s["mean"] == 2 and s["n_speakers"] == 2 and s["without_value"] == ["c"] and s["p"] == 0.5
    assert st.summary({"a": math.nan})["mean"] is None


def test_crossed_bootstrap_is_wider_than_speakers_alone():
    rng = np.random.default_rng(1)
    s, t = np.repeat(np.arange(12), 12), np.tile(np.arange(12), 12)
    x = rng.normal(0, 1, 12)[t] + rng.normal(0, 0.1, 144)  # varies between sentences only
    lo, hi = st.crossed_bootstrap(lambda k: x[k].mean(), s, t, 200)
    means = [x[s == k].mean() for k in range(12)]
    assert hi - lo > 5 * np.std(means) and lo < x.mean() < hi


def rows(**c) -> dict:
    n = len(next(iter(c.values())))
    base = {"before": ["#"] * n, "after": ["#"] * n}
    return {k: np.array(v) for k, v in (base | c).items()}


def test_text_scores_are_smoothed_rates_of_other_rows():
    fit = rows(phone=["a"] * 4 + ["b"] * 4, wrong=[True, True, True, False] + [False] * 4)
    got = ev.text_scores(fit, rows(phone=["a", "b", "never"], wrong=[False] * 3))
    base = 3 / 8
    want = (3 + 5 * base) / 9
    assert got[0, 0] == pytest.approx(np.log(want / (1 - want)))
    assert got[2, 0] == pytest.approx(np.log(base / (1 - base)))
    assert got[0, 1] > got[2, 1] > got[1, 1]


def test_held_out_scores_never_see_their_own_group():
    t = rows(phone=["a"] * 4, wrong=[True, True, False, False], who=["s", "s", "t", "t"])
    seen = []

    def score(fit, ask):
        seen.append((set(fit["who"]), set(ask["who"])))
        return np.zeros(len(ask["who"]))

    ev.held_out(t, t["who"], score)
    assert seen == [({"t"}, {"s"}), ({"s"}, {"t"})]


def test_audio_adds_to_text_only_if_it_carries_information():
    rng, n = np.random.default_rng(2), 4000
    phone = rng.integers(0, 3, n)
    wrong = rng.random(n) < np.array([0.1, 0.3, 0.6])[phone]
    text = np.log(np.array([0.1, 0.3, 0.6]) / np.array([0.9, 0.7, 0.4]))[phone][:, None]
    fit, ask = np.arange(n) < n // 2, np.arange(n) >= n // 2
    for signal, low, high in ((0.0, -0.03, 0.03), (1.5, 0.2, 0.5)):
        x = signal * wrong + rng.normal(0, 1, n)
        alone, both = ev.added({"wrong": wrong[fit]}, text[fit], x[fit], text[ask], x[ask])
        gain = [st.within_phone(s, wrong[ask], phone[ask])[0] for s in (alone, both)]
        assert gain[0] == pytest.approx(0.5) and low < gain[1] - gain[0] < high


def test_an_effect_that_is_only_text_disappears_at_equal_text():
    rng = np.random.default_rng(1)
    gap = [(f"s{n % 20}", g) for n, g in enumerate(rng.normal(1, 1, 200))]
    text = st.at_equal_text([(s, 2 * g + e, g) for (s, g), e in
                             zip(gap, rng.normal(0, 0.3, 200), strict=True)])  # fmt: skip
    assert abs(text["mean"]) < 0.15 and text["ci95"][0] < 0 < text["ci95"][1]
    both = st.at_equal_text([(s, 2 * g + 1, g) for s, g in gap])
    assert abs(both["mean"] - 1) < 1e-9 and abs(both["slope"] - 2) < 1e-9
    assert st.at_equal_text([("a", 1.0, 0.0)])["mean"] is None

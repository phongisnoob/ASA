"""Synthetic data only."""

import identical_learners as same
import learner_rules as rules
import numpy as np
import pytest


def test_exact_rate_matches_the_speaker_rule_on_simulated_identical_learners():
    rng = np.random.default_rng(0)
    m, d = 344, same.separation(0.79)
    score = rng.normal(size=(6000, m))
    none = np.zeros(score.shape, bool)
    cut = rules.speaker_cut(rules.own_cuts(score, none, 0.05), 0.8)
    rate = (score > cut).mean()
    assert rate == pytest.approx(same.rate_kept_by(m), abs=0.0006)
    wrong = rng.normal(d, 1, 400_000)
    pooled = rules.pooled_cut(score, none, 0.05)
    cost = (wrong > cut).mean() - (wrong > pooled).mean()
    exact = same.recall_at(same.rate_kept_by(m), d) - same.recall_at(0.05, d)
    assert cost == pytest.approx(exact, abs=0.004)
    assert cost < -0.02  # identical learners, yet the rule still "costs" recall


def test_cost_vanishes_with_long_recordings():
    assert same.rate_kept_by(100_000) == pytest.approx(0.05, abs=0.001)

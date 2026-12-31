"""Synthetic checks of the reference-effect measure."""

import numpy as np
import pytest
import reference_effect as ref


def corpus(learners=60, words=80, phones=4, seed=0):
    rng = np.random.default_rng(seed)
    n = learners * words * phones
    who = np.repeat(np.arange(learners), words * phones)
    return who, np.repeat(np.arange(learners * words), phones), rng, n


def test_reference_unrelated_to_alarms_moves_little_and_same_reference_not_at_all():
    who, _, rng, n = corpus()
    alarm = rng.random(n) < 0.05
    a = ref.per_learner_fpr(alarm, np.ones(n, bool), who)
    b = ref.per_learner_fpr(alarm, rng.random(n) > 0.1, who)
    assert ref.compare(a, a)["sd_of_shift_points"] == 0
    assert abs(ref.compare(a, b)["mean_shift_points"]) < 0.2
    assert ref.compare(a, b)["rank_corr"] > 0.9


def test_recording_noise_matches_the_binomial():
    who, block, rng, n = corpus(learners=400)
    alarm = rng.random(n) < 0.05
    got = ref.recording_noise(alarm, np.ones(n, bool), who, block, rng)
    assert got["sd_of_shift_points"] == pytest.approx(100 * np.sqrt(2 * 0.05 * 0.95 / 320), rel=0.1)


def test_a_reference_that_targets_alarms_is_seen():
    who, _, rng, n = corpus()
    alarm = rng.random(n) < 0.08
    strict = ~(alarm & (who % 2 == 0) & (rng.random(n) < 0.8))
    a = ref.per_learner_fpr(alarm, np.ones(n, bool), who)
    b = ref.per_learner_fpr(alarm, strict, who)
    assert ref.compare(a, b)["learners_changing_side"] > 0.3

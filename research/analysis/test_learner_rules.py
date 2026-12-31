"""python -m pytest research/analysis -q     (synthetic data only)"""

import learner_rules as rules
import numpy as np
import protocol_simulation as sim
import pytest


def group(people: int = 24, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return sim.draw(rng, people, 20, *sim.world(rng))


def test_rank_and_speakers_needed():
    assert rules.rank_for(3, 0.8) is None and rules.rank_for(4, 0.8) == 4
    assert [rules.speakers_needed(p, None) for p in (0.8, 0.9, 0.95)] == [4, 9, 19]
    assert [rules.speakers_needed(p, 0.95) for p in (0.8, 0.9, 0.95)] == [14, 29, 59]
    assert rules.speaker_cut(np.arange(3.0), 0.8) == np.inf


def test_own_cut_is_the_loosest_cut_within_budget():
    score = np.arange(40.0)[None]
    wrong = np.zeros((1, 40), bool)
    cut = rules.own_cuts(score, wrong, 0.05)[0]
    assert rules.rates(score, wrong, cut)[0][0] == 0.05
    assert rules.rates(score, wrong, cut - 1)[0][0] > 0.05
    # 19 correct phones: not even one alarm fits into 5%
    assert rules.own_cuts(score[:, :19], wrong[:, :19], 0.05)[0] == 18


def test_wrong_phones_do_not_move_the_cut_and_missing_errors_give_nan():
    score, wrong = np.arange(41.0)[None], np.zeros((1, 41), bool)
    wrong[0, 40] = True
    assert rules.own_cuts(score, wrong, 0.05)[0] == 37
    assert np.isnan(rules.rates(score[:, :40], wrong[:, :40], 1.0)[1][0])


def test_missing_scores_are_refused():
    s, w = np.array([[0.1, np.nan, 0.3]]), np.array([[False, False, True]])
    with pytest.raises(ValueError):
        rules.own_cuts(s, w, 0.05)
    with pytest.raises(ValueError):
        rules.rates(s, w, 0.2)


def test_violation_pvalue_matches_simulated_ranks():
    n_cal, k, n_test = 15, 13, 11
    rng = np.random.default_rng(1)
    u = rng.random((40_000, n_cal + n_test))
    cut = np.sort(u[:, :n_cal], axis=1)[:, [k - 1]]
    over = (u[:, n_cal:] > cut).sum(1)
    assert rules.violations_pvalue(n_cal, k, n_test, 4) == pytest.approx(
        (over >= 4).mean(), abs=0.01
    )


def test_transfer_power_is_the_error_rate_at_the_promise():
    assert rules.transfer_power(125, 0.8, 24, 0.8) < 0.05
    assert rules.transfer_power(125, 0.8, 24, 0.5) > rules.transfer_power(125, 0.8, 24, 0.6) > 0.3


def test_speakers_with_few_errors_set_thresholds_but_not_recall():
    g = group(12)
    few = g["wrong"].sum(1).argmin()
    limit = int(g["wrong"].sum(1)[few]) + 1
    s = sim.as_speakers(g["score"], g["wrong"], limit)
    assert np.isnan(s.recall[few]).all() and np.isfinite(s.own).all()
    assert np.isfinite(s.leave_one_out(0.8, np.ones((1, 12), int))).all()


def test_leave_one_out_protects_a_fixed_number_of_speakers():
    """So leave-one-out inside one corpus can never test the protection promise."""
    for seed in range(5):
        g = group(24, seed)
        own = rules.own_cuts(g["score"], g["wrong"], 0.05)
        inside = [own[i] <= rules.speaker_cut(np.delete(own, i), 0.8) for i in range(24)]
        assert sum(inside) == rules.rank_for(23, 0.8) == 20


def test_fast_leave_one_out_equals_the_direct_computation():
    g = group(12, 3)
    fast = sim.as_speakers(g["score"], g["wrong"])
    copies = np.random.default_rng(0).multinomial(12, np.full(12, 1 / 12), size=20)
    copies = np.vstack([np.ones(12, int), copies])
    for row, got in zip(copies, fast.leave_one_out(0.8, copies), strict=True):
        ids = np.repeat(np.arange(12), row)
        recall = []
        for i in ids:
            cut = rules.speaker_cut(fast.own[ids[ids != i]], 0.8)
            recall.append(rules.rates(g["score"][[i]], g["wrong"][[i]], cut)[1][0])
        assert got == pytest.approx(np.mean(recall))


def test_every_single_threshold_rule_lies_on_one_frontier():
    """Pooled and speaker rules on the same score differ only in t: stricter means lower recall."""
    g = group()
    cuts = np.sort(rules.own_cuts(g["score"], g["wrong"], 0.05))
    pairs = [rules.rates(g["score"], g["wrong"], c) for c in cuts]
    assert np.all(np.diff([(f <= 0.05).mean() for f, _ in pairs]) >= 0)
    assert np.all(np.diff([r.mean() for _, r in pairs]) <= 0)


def test_abstaining_near_the_threshold_equals_a_stricter_threshold():
    g = group()
    low, high = 1.0, 1.8
    alarm = (g["score"] > low) & ~((g["score"] > low) & (g["score"] <= high))
    assert np.array_equal(alarm, g["score"] > high)


def test_centring_ignores_a_speaker_offset():
    g = group()
    offset = np.random.default_rng(5).normal(0, 3, (24, 1))
    a, b = ({**g, "score": g["score"] + x} for x in (0, offset))
    tables = np.zeros(sim.KINDS), np.zeros(sim.KINDS)
    key = "centred_unlabelled"
    assert np.allclose(sim.transforms(a, *tables)[key], sim.transforms(b, *tables)[key])


def test_equal_scores_have_no_difference():
    s = sim.as_speakers(group()["score"], group()["wrong"])
    got = rules.recalibrated_bootstrap([(1, s), (-1, s)], 0.8, 50, np.random.default_rng(0))
    assert got == {"difference": 0.0, "se": 0.0, "low": 0.0, "high": 0.0, "p": 1.0}


def test_seed_average_shares_the_resampled_speakers():
    g = [group(seed=s) for s in range(3)]
    raw = [sim.as_speakers(x["score"], x["wrong"]) for x in g]
    centred = [
        sim.as_speakers(x["score"] - np.median(x["score"], 1, keepdims=True), x["wrong"]) for x in g
    ]

    def run(terms: list) -> dict:
        return rules.recalibrated_bootstrap(terms, 0.8, 400, np.random.default_rng(0))

    each = [run([(1, a), (-1, b)]) for a, b in zip(centred, raw, strict=True)]
    mean = run([(1 / 3, a) for a in centred] + [(-1 / 3, b) for b in raw])
    assert mean["difference"] == pytest.approx(np.mean([e["difference"] for e in each]))
    # The same seed three times must not look more precise than one seed.
    same = run([(1 / 3, centred[0]), (-1 / 3, raw[0])] * 3)
    assert same["se"] == pytest.approx(each[0]["se"])
    assert mean["low"] < mean["difference"] < mean["high"]


def test_split_cost_blames_noise_for_identical_learners():
    got = {}
    for sd in (0.0, 0.6):
        rng = np.random.default_rng(1)
        parts = []
        for _ in range(12):
            g = sim.draw(rng, 250, 20, *sim.world(rng), sd_speaker=sd, phones=18)
            parts.append(
                list(rules.split_cost(g["score"], g["wrong"], 18, 0.05, 0.8, 10, rng).values())
            )
        got[sd] = np.mean(parts, axis=0)
    total, noise, learners = got[0.0]
    assert noise < -0.02 and abs(learners) < 0.01  # a real cost, none of it due to the learners
    assert got[0.6][2] < -0.02  # learners that differ do cost recall
    assert got[0.6][0] == pytest.approx(got[0.6][1] + got[0.6][2])


def test_offset_error_correlation():
    rng = np.random.default_rng(0)
    g = sim.draw(rng, 3000, 5, *sim.world(rng), concentration=5, skill_corr=0.5)
    skill = np.argsort(np.argsort(g["wrong"].mean(1)))
    assert np.corrcoef(skill, g["a"][:, 0])[0, 1] == pytest.approx(0.47, abs=0.06)
    assert g["a"].std() == pytest.approx(sim.SD_SPEAKER, rel=0.05)


def test_kappa_sample_size_gives_the_requested_interval():
    n = rules.kappa_phones(0.5, 0.2, 0.05, 1)
    rng = np.random.default_rng(2)
    # Raters agree by a shared draw with probability kappa, otherwise label independently.
    shared = rng.random((4000, n)) < 0.5
    first, other = rng.random((2, 4000, n)) < 0.2
    second = np.where(shared, first, other)
    p1, p2 = first.mean(1), second.mean(1)
    chance = p1 * p2 + (1 - p1) * (1 - p2)
    kappa = ((first == second).mean(1) - chance) / (1 - chance)
    assert 1.96 * kappa.std() == pytest.approx(0.05, rel=0.2)

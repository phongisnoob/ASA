"""Synthetic data only."""

import label_reference_audit as audit
import numpy as np


def test_notation():
    assert audit.scores_of("K {AO0} (L) [AH0]") == [2, 1, 0]


def test_a_strict_column_breaks_the_budget_and_the_others_do_not():
    rng = np.random.default_rng(0)
    score = np.full((40 * 300, 5), 2)
    who = np.repeat(np.arange(40), 300)
    score[rng.random(len(score)) < 0.10, 1] = 1  # column 1 alone is strict on 10% of the phones
    got = [audit.column_against_others(score < 2, who, c) for c in range(5)]
    assert got[1]["share_over_budget"] > 0.9
    assert all(got[c]["share_over_budget"] == 0 for c in (0, 2, 3, 4))
    assert abs(got[1]["pooled_fpr"] - 0.10) < 0.01


def test_exactly_the_budget_is_not_over_and_ties_are_left_out():
    flag = np.zeros((40, 5), bool)
    flag[:2, 0] = True  # 2 of 40 = 5%
    who = np.zeros(40, int)
    assert audit.column_against_others(flag, who, 0)["learners_over_budget"] == 0
    flag[5:8, 1:3] = True
    assert audit.column_against_others(flag, who, 0)["ties_left_out"] == 3

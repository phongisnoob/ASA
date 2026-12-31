"""Exact checks against the textbook formulas."""

import audit_checks as checks
import pytest


def test_zero_violations_bound_and_targets():
    assert checks.lower_bound(14, 14) == pytest.approx(0.05 ** (1 / 14))
    assert checks.lower_bound(13, 13) < 0.8 <= checks.lower_bound(14, 14)
    assert checks.targets_needed(0.8, 0.8) is None
    assert checks.targets_needed(0.9, 0.8) == 94


def test_rank_for_confidence():
    assert checks.rank_for_confidence(13, 0.8, 0.95) is None
    assert checks.rank_for_confidence(14, 0.8, 0.95) == 14
    assert checks.rank_for_confidence(125, 0.8, 0.95) == 108


def test_equivalence_is_impossible_with_a_wide_interval():
    assert checks.decision(0, 1.6)["equivalent"] == 0

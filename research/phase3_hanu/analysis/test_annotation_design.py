"""Checks for annotation_design.py: python -m pytest test_annotation_design.py"""

from __future__ import annotations

import annotation_design as ad
import numpy as np
import pytest


def counts_of(a: list[int], b: list[int]) -> np.ndarray:
    return np.bincount(np.array(a) + 2 * np.array(b), minlength=16)


def test_kappa_by_hand() -> None:
    # 20 both, 5 only A, 10 only B, 15 neither: exact .70, chance .50, kappa .40
    counts = counts_of([1] * 25 + [0] * 25, [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15)
    assert ad.cohen(ad.table(counts, 0, 1)) == pytest.approx(0.4)


def test_kappa_from_corr_limits() -> None:
    assert ad.kappa_from_corr(0.0, 0.2) == pytest.approx(0, abs=1e-9)
    assert ad.kappa_from_corr(0.999999, 0.2) == pytest.approx(1, abs=0.01)


@pytest.mark.parametrize("prevalence,kappa", [(0.24, 0.45), (0.10, 0.60)])
def test_simulation_hits_target(prevalence: float, kappa: float) -> None:
    sc = ad.Scenario(prevalence=prevalence, kappa=kappa)
    rng = np.random.default_rng(1)
    tables = [ad.table(ad.simulate(rng, sc, 1, 100, 100).sum((0, 1, 2)), 0, 1) for _ in range(10)]
    assert np.mean([ad.cohen(t) for t in tables]) == pytest.approx(kappa, abs=0.01)
    # Each rater has the target prevalence; the two-of-three label is rarer.
    assert np.mean([t[0] + t[1] for t in tables]) == pytest.approx(prevalence, abs=0.01)


def test_variance_matches_independent_phones() -> None:
    sc = ad.Scenario(sd_speaker=0, sd_slot=0, sd_reading=0, sd_rater_speaker=0)
    x = ad.metrics(ad.simulate(np.random.default_rng(2), sc, 4000, 1, 60).sum((1, 2)))["kappa"]
    expected = ad.kappa_unit_variance(sc.kappa, sc.prevalence) / (60 * sc.phones)
    assert x.var() == pytest.approx(expected, rel=0.08)


def test_masking_removes_phones() -> None:
    sc = ad.Scenario(masked=0.1)
    total = ad.simulate(np.random.default_rng(3), sc, 1, 20, 10).sum()
    assert total == pytest.approx(0.9 * 6600, abs=2)


def test_n08_table_reproduces_reported_overall_error() -> None:
    assert ad.reannotation_n08()["check_overall_error_reported_0.1747"] == pytest.approx(
        0.1747, abs=0.001
    )


def test_same_seed_same_result() -> None:
    one, two = (ad.simulate(np.random.default_rng(4), ad.Scenario(), 2, 5, 5) for _ in "ab")
    assert np.array_equal(one, two)

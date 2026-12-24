"""Paper 1 step 1: the deterministic DirectMD OP2 fallback rule (no data needed)."""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset/paper1_step1")]
from ws4_directmd_fallback import cp_upper, op2_rule  # noqa: E402


def data(n_ok, n_err=200, seed=0):
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(n_ok), np.ones(n_err)]
    return np.r_[rng.normal(-2, 1, n_ok), rng.normal(1, 1, n_err)].astype(np.float32), y


def test_converged_cell_keeps_m4():
    assert op2_rule(True, *data(1000)) == {"branch": "m4", "fallback_used": False}


def test_clopper_pearson_is_the_lowest_valid_threshold():
    lg, y = data(1000)
    r = op2_rule(False, lg, y)
    k, n = r["oof_false_rejections"], 1000
    assert r["branch"] == "oof_clopper_pearson" and r["oof_correct_phones"] == n
    assert cp_upper(k, n) <= 0.05 < cp_upper(k + 1, n)  # one more false rejection breaks the bound
    assert (lg[y == 0] >= np.float32(r["threshold_logit"])).sum() == k
    assert r["threshold_logit"] > np.quantile(lg[y == 0], 0.95)  # stricter than plain OOF


def test_ties_never_exceed_the_bound():
    lg, y = data(1000)
    lg = np.round(lg)
    r = op2_rule(False, lg, y)
    assert r["oof_frr_cp_upper95"] <= 0.05


def test_too_few_phones_falls_back_to_plain_oof():
    lg, y = data(40)  # even 0/40 has an upper bound of 7.2%
    r = op2_rule(False, lg, y)
    assert r["branch"] == "oof_plain" and r["fallback_used"]
    assert r["threshold_logit"] == float(np.quantile(lg[y == 0], 0.95))

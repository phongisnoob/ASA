# ruff: noqa
# Written by the independent statistics reviewer from a verbal description of the method.
import sys, warnings

sys.path.insert(0, "../../analysis")
sys.dont_write_bytecode = True
import numpy as np, learner_rules as L
from core import *
from scipy import stats

rng = np.random.default_rng(11)
# rank rule
print(
    "rank mismatches",
    sum(
        (L.rank_for(n, p) or 0)
        != (lambda k: k if k <= n else 0)(rank_k(n, Fraction(int(p * 20), 20)))
        for n in range(1, 3000)
        for p in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
    ),
)
mode = {
    "continuous": None,
    "round1": 1,
    "round0(heavy ties)": 0,
    "binary": "b",
    "tiny counts": "t",
    "n=5..8": "n",
}
for nm, md in mode.items():
    mx = 0
    c = 0
    ass = 0
    for r in range(400):
        n = rng.integers(5, 9) if md == "n" else rng.integers(12, 40)
        P = rng.integers(3, 9) if md == "t" else rng.integers(30, 90)
        S = rng.normal(size=(n, P))
        y = (rng.random((n, P)) < 0.25).astype(int)
        y[:, 0] = 0
        if md == "b":
            S = (S > 1) * 1.0
        elif md in (0, 1):
            S = np.round(S, md)
        a = Prep(S, y, 3)
        if not a.elig.any():
            continue
        W = rng.multinomial(n, np.ones(n) / n, 50)
        W = W[((W > 0).sum(1) > 5) & ((W * a.elig).sum(1) > 0)] if n > 6 else np.ones((1, n), int)
        s = L.Speakers(list(S), list(y == 1), 0.05, 3)
        try:
            g = s.leave_one_out(0.8, np.vstack([np.ones((1, n), int), W]))
        except AssertionError:
            ass += 1
            continue
        m = a.macro(np.vstack([np.ones((1, n), int), W]))
        mx = max(mx, np.abs(g - m).max())
        c += len(m)
    print(nm, "comparisons", c, "max abs diff", mx, "asserts", ass)
# NaN handling
S = rng.normal(size=(20, 100))
y = (rng.random((20, 100)) < 0.2).astype(int)
Sm = S.copy()
Sm[rng.random(S.shape) < 0.1] = np.nan
a = Prep(Sm, y, 3)
s = L.Speakers(list(Sm), list(y == 1), 0.05, 3)
print(
    "NaN 10%: cuts equal",
    np.mean(a.q == s.own),
    "recall mine",
    a.point(),
    "theirs",
    s.leave_one_out(0.8, np.ones((1, 20), int)),
    "theirs after dropping NaN",
    L.Speakers(
        [x[~np.isnan(x)] for x in Sm], [(z == 1)[~np.isnan(x)] for x, z in zip(Sm, y)], 0.05, 3
    ).leave_one_out(0.8, np.ones((1, 20), int)),
)
c = np.array([L.rates(Sm[[i]], y[[i]] == 1, s.own[i])[0][0] for i in range(20)])
print(
    " FPR reported at own cut (NaN in denominator)",
    c.mean(),
    "true among scored",
    np.mean([(Sm[i][(y[i] == 0) & ~np.isnan(Sm[i])] > s.own[i]).mean() for i in range(20)]),
)
z = Sm[:1].copy()
z[0, y[0] == 0] = np.where(np.arange((y[0] == 0).sum()) < 2, 1.0, np.nan)
print(" nearly all NaN speaker: cut", L.own_cuts(z, y[:1] == 1, 0.05))
try:
    print(" zero correct:", L.own_cuts(np.ones((1, 5)), np.ones((1, 5), bool), 0.05))
except Exception as e:
    print(" zero correct error", e)


# se==0 with nonzero difference
class F:
    def __init__(s, v):
        s.own = np.arange(20.0)
        s.v = v

    def leave_one_out(s, p, c):
        return np.full(len(c), s.v)


r = L.recalibrated_bootstrap([(1, F(0.5)), (-1, F(0.4))], 0.8, 50, rng)
print("constant difference .1 (degenerate): p=", r["p"], r)
# betabinomial
for n, m in ((125, 10), (125, 20), (125, 43), (250, 20)):
    k = rank_k(n)
    h = 200000
    U = rng.beta(k, n + 1 - k, h)
    v = rng.binomial(m, 1 - U)
    mx = max(abs(L.violations_pvalue(n, k, m, o) - (v >= o).mean()) for o in range(m + 1))
    print(
        "betabinom",
        n,
        m,
        "max err",
        round(mx, 4),
        "crit",
        next(o for o in range(m + 2) if L.violations_pvalue(n, k, m, o) <= 0.05),
        "size",
        round(
            L.violations_pvalue(
                n, k, m, next(o for o in range(m + 2) if L.violations_pvalue(n, k, m, o) <= 0.05)
            ),
            4,
        ),
    )

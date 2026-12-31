# ruff: noqa
# Written by the independent statistics reviewer from a verbal description of the method.
import numpy as np
from math import *
from scipy import stats
from core import rank_k

N = stats.norm
rng = np.random.default_rng(33)


def pv(n, k, m, o):
    return stats.betabinom(m, n + 1 - k, k).sf(o - 1)


def crit(n, m, a):
    k = rank_k(n)
    return next(o for o in range(m + 2) if pv(n, k, m, o) <= a)


print(
    "PAC: P(realised share>=.80)",
    {
        n: round(stats.beta.sf(0.8, rank_k(n), n + 1 - rank_k(n)), 3)
        for n in (10, 20, 40, 125, 249, 250)
    },
    "and 5% lower",
    {n: round(stats.beta.ppf(0.05, rank_k(n), n + 1 - rank_k(n)), 3) for n in (125, 250)},
)


def paccut(n):  # smallest k with P(Beta(k,n+1-k)>=.8)>=.95
    return next(k for k in range(1, n + 1) if stats.beta.sf(0.8, k, n + 1 - k) >= 0.95)


print("k for 95% PAC", {n: (paccut(n), round(paccut(n) / n, 3)) for n in (20, 40, 125, 250)})


# simulate: speaker offset sd a, phone residual normal; exceed count is binomial given the speaker; exact q via order statistics of normals (uniform trick)
def q_of(m, a, sh=0, sc=1.0, size=None, rngs=rng, grid=0, rho=0):
    m = np.broadcast_to(m, size).astype(int)
    r = m // 20  # q=(r+1)-th largest of m normals
    u = rngs.beta(m - r, r + 1)
    if rho:  # clustered phones: inflate variability through a utterance-like random shift
        sh = sh + rngs.normal(0, rho, size)
    x = sh + a * rngs.standard_normal(size) + sc * N.ppf(u)
    return np.round(x / grid) * grid if grid else x


def run(lbl, m_src, m_tgt, T, a=0.3, ncal=125, h=20000, **kw):
    k = rank_k(ncal)
    g = kw.get("grid", 0)
    s = q_of(m_src((h, ncal)) if callable(m_src) else m_src, a, size=(h, ncal), grid=g)
    t = np.sort(s, 1)[:, k - 1]
    q = q_of(m_tgt((h, T)) if callable(m_tgt) else m_tgt, a, size=(h, T), **kw)
    v = (q > t[:, None]).sum(1)
    print(
        f"{lbl:58s} T={T:3d} protected={1 - v.mean() / T:.3f} reject@5%={np.mean(v >= crit(ncal, T, 0.05)):.4f} @1.25%={np.mean(v >= crit(ncal, T, 0.0125)):.4f}"
    )


for T in (10, 20, 43):
    run("exchangeable, 340 correct phones each", 340, 340, T)
    run(
        "exchangeable incl. random length (both lognormal)",
        lambda z: np.clip(np.exp(rng.normal(5.8, 0.5, z)), 160, 3000),
        lambda z: np.clip(np.exp(rng.normal(5.8, 0.5, z)), 160, 3000),
        T,
    )
    run("ties: grid .5", 340, 340, T, grid=0.5)
    run("ties: grid 1", 340, 340, T, grid=1.0)
    for m in (30, 100, 1000, 4300):
        run(f"same people, target {m} correct phones", 340, m, T)
    run("target shift +.2 SD, equal length", 340, 340, T, sh=0.2)
    run("target shift +.2 SD, target 4300 phones", 340, 4300, T, sh=0.2)
    run("target shift +.4 SD, equal length", 340, 340, T, sh=0.4)
    run("target shift +.4 SD, target 4300 phones", 340, 4300, T, sh=0.4)
    run("target scale x1.2, 4300 phones", 340, 4300, T, sc=1.2)
print("non-significance: P(no rejection | realised share), cal 125")
for T in (10, 20, 24, 43, 50):
    print(
        T,
        "crit",
        crit(125, T, 0.05),
        crit(125, T, 0.0125),
        {
            p: (
                round(1 - stats.binom.sf(crit(125, T, 0.05) - 1, T, 1 - p), 2),
                round(1 - stats.binom.sf(crit(125, T, 0.0125) - 1, T, 1 - p), 2),
            )
            for p in (0.8, 0.7, 0.6, 0.5)
        },
    )
print(
    "Positive evidence: exact one-sided Clopper-Pearson lower bound for share at the frozen threshold"
)


def lcb(x, n, a=0.05):
    return 0 if x == 0 else stats.beta.ppf(a, x, n - x + 1)


from functools import lru_cache


@lru_cache(None)
def need(n, p0, a=0.05):  # lcb(x)>=p0 iff P(X>=x|p0)<=a
    x = int(stats.binom.isf(a, n, p0)) + 1
    while x > 0 and stats.binom.sf(x - 2, n, p0) <= a:
        x -= 1
    return x if x <= n else None


for p0 in (0.7, 0.8):
    for a in (0.05, 0.0125):
        print(
            "claim share>=",
            p0,
            "alpha",
            a,
            "min n with zero violations",
            next(n for n in range(1, 400) if need(n, p0, a) is not None),
            {
                n: (
                    need(n, p0, a),
                    {
                        p: round(
                            stats.binom.sf(
                                (need(n, p0, a) if need(n, p0, a) is not None else n + 1) - 1, n, p
                            ),
                            2,
                        )
                        for p in (0.8, 0.85, 0.9)
                    },
                )
                for n in (10, 20, 24, 43, 50, 100)
            },
        )
        for p in (0.8, 0.85, 0.9, 0.95):
            if p <= p0 + 1e-9:
                continue
            pw = [
                stats.binom.sf((need(n, p0, a) if need(n, p0, a) is not None else n + 1) - 1, n, p)
                for n in range(5, 1200)
            ]
            last = [i for i, x in enumerate(pw) if x < 0.8][-1] + 1
            print("   true share", p, "n for 80% power (and all larger n):", last + 5)
    if p0 == 0.7:
        # marginal: true share is itself random Beta(101,25) even under perfect exchangeability
        for n in (10, 20, 43, 50, 100, 150, 200):
            x = need(n, p0)
            print(
                "   exchangeable targets, n",
                n,
                "P(show>=.70)=",
                round(stats.betabinom(n, 101, 25).sf(x - 1), 3),
            )
print(
    "PAC-strict threshold (125 cal, k for 95%): mean true share",
    paccut(125) / 126,
    "; targets needed for LCB>=.8 at that share",
)
p = paccut(125) / 126
pw = [
    stats.binom.sf((need(n, 0.8) if need(n, 0.8) is not None else n + 1) - 1, n, p)
    for n in range(5, 1200)
]
print([i for i, x in enumerate(pw) if x < 0.8][-1] + 6)
print("--- decision table, by SE and true difference (single detector; z approx with t249)")
c = stats.t.ppf(0.975, 249)
c9 = stats.t.ppf(0.95, 249)


def cls(d, se, hp=1):
    big = N.sf((3 + c * se - d) / se) + N.cdf((-3 - c * se - d) / se)
    w = max(3 - c * se, 0)
    eq = N.cdf((w - d) / se) - N.cdf((-w - d) / se)
    w9 = max(3 - c9 * se, 0)
    eq9 = N.cdf((w9 - d) / se) - N.cdf((-w9 - d) / se)
    ca = stats.t.ppf(1 - 0.0125, 249)
    sig5 = N.sf(c - d / se) + N.cdf(-c - d / se)
    sigH = N.sf(ca - d / se) + N.cdf(-ca - d / se)
    return dict(
        meaningful=round(big, 3),
        equiv95=round(eq, 3),
        equiv90=round(eq9, 3),
        reject_5=round(sig5, 3),
        reject_Bonf=round(sigH, 3),
        undecided=round(1 - big - eq - (sig5 - big if se > 0.76 else 0), 3),
    )


for se in (1.0, 1.15, 1.3, 1.6):
    for d in (0, 1, 2, 3, 4, 5, 6):
        print(se, d, cls(d, se))
print(
    'true diff for 80% power of "meaningful"',
    {s: round(3 + (c + 0.8416) * s, 1) for s in (1, 1.15, 1.3)},
    "SE for 80% power of equivalence at 0: 95%CI",
    round(3 / (c + 1.2816), 2),
    "90%CI",
    round(3 / (c9 + 1.2816), 2),
)


# two detectors with the SAME true difference: how often classes differ / general conclusion
def two(d, se, r, h=400000):
    e = d + se * rng.multivariate_normal([0, 0], [[1, r], [r, 1]], h)
    p = 2 * stats.t.sf(abs(e / se), 249)
    lo = np.sort(p, 1)
    f = np.argsort(p, 1)
    adj = np.empty_like(p)
    a1 = np.minimum(2 * lo[:, 0], 1)
    a2 = np.maximum(a1, lo[:, 1])
    R = np.arange(h)
    adj[R, f[:, 0]] = a1
    adj[R, f[:, 1]] = a2
    lo_, hi_ = e - c * se, e + c * se
    big = ((lo_ > 3) | (hi_ < -3)) & (adj <= 0.05)
    eq = (lo_ >= -3) & (hi_ <= 3) & ~big
    sg = (adj <= 0.05) & ~big & ~eq
    C = np.where(big, 3, np.where(eq, 2, np.where(sg, 1, 0)))
    same = (C[:, 0] == C[:, 1]) & (
        (C[:, 0] != 3) & (C[:, 0] != 1) | (np.sign(e[:, 0]) == np.sign(e[:, 1]))
    )
    dse = se * sqrt(2 - 2 * r)
    dd = abs(e[:, 0] - e[:, 1]) > c * dse
    return dict(
        both_equiv=round(((C == 2).all(1)).mean(), 3),
        both_same=round(same.mean(), 3),
        both_undecided=round((C == 0).all(1).mean(), 3),
        eq_and_sig=round(((adj <= 0.05) & eq).any(1).mean(), 3),
        any_reject=round((adj <= 0.05).any(1).mean(), 4),
    )


for d in (0, 3, 5):
    for se in (1.0, 1.3):
        print("two detectors r=.3 true", d, "SE", se, two(d, se, 0.3))
print(
    "min detectable detector gap (80%) SE1.15",
    {r: round(2.81 * 1.15 * sqrt(2 - 2 * r), 1) for r in (0, 0.3, 0.6)},
)
print(
    "training-run randomness: coverage of the mean over future runs if SD between runs tau, 3 runs, SE 1.15",
    {t: round(2 * N.cdf(c * 1.15 / sqrt(1.15**2 + t * t / 3)) - 1, 3) for t in (0.3, 0.5, 1, 2)},
)

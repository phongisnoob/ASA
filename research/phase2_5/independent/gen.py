# ruff: noqa
# Written by the independent statistics reviewer from a verbal description of the method.
import numpy as np
from core import *

P0 = 360
# quantile function of speaker error intensity (per 360 phones): median~4, P(>=3)~.70, P(>=5)~.47, mean ~18, max 162
QU = np.array([0, 0.1, 0.25, 0.6, 0.75, 0.9, 0.97, 1])
QV = np.log([0.3, 0.8, 2.6, 5.0, 14, 55, 115, 162])


def lam(u):
    return np.exp(np.interp(u, QU, QV))


SC = {
    "equal_iid": dict(
        kind="AB", bsd=0.3
    ),  # two methods, same distribution, independent method noise
    "mech_null": dict(bsd=0.3, c=None),  # centring acts, expected difference tuned to 0
    "offset0": dict(bsd=0.0),  # no offsets
    "offset": dict(bsd=0.5),
    "offset_prof": dict(bsd=0.5, rho=0.6),
    "prof_null": dict(
        bsd=0.5, rho=0.7
    ),  # centring acts AND offset tied to error rate; rho tuned to zero difference
    "heavy": dict(bsd=0.5, df=3),
    "prev": dict(bsd=0.5, mult=3.0),
    "length": dict(bsd=0.5, length=True),
    "corr_counts": dict(bsd=0.5, thin=True),
    "clustered": dict(bsd=0.5, utt=0.6),
    "ties": dict(bsd=0.5, grid=0.5),
    "ties_p1": dict(bsd=0.5, grid=0.1),
    "ties_p25": dict(bsd=0.5, grid=0.25),
    "ties_coarse": dict(bsd=0.5, grid=1.0),
    "missing": dict(bsd=0.5, miss=(0.03, 0.2)),
}
C_NULL = None


def gen(rng, N, name, seeds=3, c=None):
    p = dict(SC[name])
    if c is not None:
        p["rho" if name == "prof_null" else "c"] = c
    zu = rng.standard_normal(N)
    from_u = rng.random(N) if "rho" not in p else None
    if "rho" in p:
        from scipy.special import ndtr

        from_u = ndtr(zu)
        bz = p["rho"] * zu + np.sqrt(1 - p["rho"] ** 2) * rng.standard_normal(N)
    else:
        bz = zu
    L = np.full(N, P0)
    if p.get("length"):
        L = np.clip(np.rint(np.exp(rng.normal(np.log(280), 0.7, N)) / 18) * 18, 54, 900).astype(int)
    P = L.max()
    pr = np.minimum(lam(from_u) / P0 * p.get("mult", 1), 0.45)
    pres = np.arange(P)[None, :] < L[:, None]
    pm = pr[:, None]
    if p.get("utt"):  # errors and scores cluster in utterances of 18
        nu = -(-P // 18)
        g = rng.gamma(2.0, 0.5, (N, nu))
        pm = np.minimum(pm * np.repeat(g, 18, 1)[:, :P], 0.9)
    y = np.where(rng.random((N, P)) < pm, 1, 0).astype(np.int8)
    if p.get("thin"):  # correct-phone counts from ~10 to 360, unrelated to errors
        keep = np.exp(rng.uniform(np.log(0.03), 0, N))
        y[(y == 0) & (rng.random((N, P)) > keep[:, None])] = -1
    y[~pres] = -1
    sig = np.exp(rng.normal(0, 0.2, N) - 0.02)
    if "df" in p:
        e = rng.standard_t(p["df"], (N, P)) / np.sqrt(p["df"] / (p["df"] - 2))
        b = p["bsd"] * np.clip(rng.standard_t(p["df"], N) / np.sqrt(3), -8, 8)
    else:
        e = rng.standard_normal((N, P))
        b = p["bsd"] * bz
    if p.get("c"):
        b = b - p["c"] * 1.645 * (sig - 1)
    if p.get("utt"):
        e = (
            np.sqrt(1 - p["utt"] ** 2) * e
            + p["utt"] * np.repeat(rng.standard_normal((N, nu)), 18, 1)[:, :P]
        )
    d = np.maximum(rng.normal(1.8, 0.5, N), 0.2)
    base = sig[:, None] * e + d[:, None] * (y == 1) + b[:, None]
    if "miss" in p:
        r = np.exp(rng.normal(0, 0.7, N))[:, None]
        base[
            rng.random((N, P)) < np.minimum(np.where(y == 1, p["miss"][1], p["miss"][0]) * r, 0.9)
        ] = np.nan
    base[y == -1] = np.nan
    out = []
    for s in range(seeds):
        A = base + 0.35 * rng.standard_normal((N, P))
        if p.get("grid"):
            A = np.round(A / p["grid"]) * p["grid"]
        if p.get("kind") == "AB":
            B = base + 0.35 * rng.standard_normal((N, P))
        else:
            with np.errstate(all="ignore"):
                B = A - np.nanmedian(A, axis=1)[:, None]
        out.append((A, B))
    return y, out


def truth(name, N, seed, c=None, ncal=(249, 124, 24), chunk=2000, curves=False):
    """theta_ncal = E over ncal calibration speakers and one new eligible speaker, exact order-statistic integration"""
    from scipy.stats import beta

    rng = np.random.default_rng(seed)
    Q = [[], []]
    WS = [[], []]
    WW = [[], []]
    ne = 0
    cnt = []
    for _ in range(N // chunk):
        y, o = gen(rng, chunk, name, 1, c)
        for m in (0, 1):
            S = o[0][m]
            q, _ = cuts(S, y)
            Q[m].append(q)
            w = (y == 1) & ~np.isnan(S)
            W = w.sum(1)
            el = W >= 3
            i, j = np.nonzero(w & el[:, None])
            WS[m].append(S[i, j])
            WW[m].append(1 / W[i])
        ne += el.sum()
        cnt.append(W)
    res = {}
    M = []
    for m in (0, 1):
        q = np.sort(np.concatenate(Q[m]))
        s = np.concatenate(WS[m])
        w = np.concatenate(WW[m])
        o = np.argsort(s)
        s = s[o]
        cw = np.r_[np.cumsum(w[o][::-1])[::-1], 0] / ne
        M.append((q, s, cw))

    def rec(m, u):
        q, s, cw = M[m]
        t = q[np.minimum((u * len(q)).astype(int), len(q) - 1)]
        return cw[np.searchsorted(s, t, side="right")]

    for nc in ncal:
        k = rank_k(nc)
        u = beta.ppf((np.arange(400) + 0.5) / 400, k, nc + 1 - k)
        a = rec(0, u).mean()
        b = rec(1, u).mean()
        res[nc] = (a, b, b - a)
    a, b = rec(0, np.array([0.8]))[0], rec(1, np.array([0.8]))[0]
    res["inf"] = (a, b, b - a)
    if curves:
        res["curve"] = []
        for q, s_, cw in M:
            g = np.linspace(np.quantile(q, 0.55), np.quantile(q, 0.97), 1500)
            res["curve"].append((g.tolist(), cw[np.searchsorted(s_, g, side="right")].tolist()))
    W = np.concatenate(cnt)
    res["counts"] = dict(
        median=float(np.median(W)),
        ge3=float((W >= 3).mean()),
        ge5=float((W >= 5).mean()),
        mean=float(W.mean()),
        mx=int(W.max()),
    )
    return res

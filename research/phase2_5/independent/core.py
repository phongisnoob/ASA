# ruff: noqa
# Written by the independent statistics reviewer from a verbal description of the method.
"""Independent implementation written from the verbal description only."""

import numpy as np
from fractions import Fraction
from math import ceil


def rank_k(n, cov=Fraction(4, 5)):
    x = (n + 1) * cov
    return -(-x.numerator // x.denominator)  # exact ceil; may exceed n -> threshold +inf


def cuts(S, y):
    """S (N,P) scores, NaN=missing; y 0 correct 1 wrong -1 absent. q_i=(floor(m/20)+1)-th largest correct score."""
    X = np.where((y == 0) & ~np.isnan(S), S, -np.inf)
    X = -np.sort(-X, axis=1)
    m = np.isfinite(X).sum(1)
    return X[np.arange(len(X)), m // 20], m  # m=0 -> -inf (vacuously protected)


class Prep:
    """Everything needed to evaluate any weighted resample for one method/seed."""

    def __init__(s, S, y, minw=3):
        n = len(S)
        s.n = n
        q, s.m = cuts(S, y)
        s.q = q
        s.order = np.argsort(q, kind="stable")
        s.rank = np.empty(n, int)
        s.rank[s.order] = np.arange(n)
        s.qs = q[s.order]
        i, j = np.nonzero((y == 1) & ~np.isnan(S))
        pos = np.searchsorted(s.qs, S[i, j], side="left")  # number of q strictly below the score
        C = np.zeros((n, n + 1))
        np.add.at(C, (i, pos), 1)
        A = C[:, ::-1].cumsum(1)[:, ::-1]  # A[i,r]= # wrong with pos>=r
        s.W = A[:, 0]
        s.elig = s.W >= minw
        s.R = np.zeros((n, n + 1))
        s.R[:, :n] = A[:, 1:] / np.maximum(s.W, 1)[:, None]  # recall at t=qs[r]; col n = +inf ->0

    def loo_idx(s, Wt, drop="all"):
        """Wt (B,n) integer weights. index of threshold for each speaker. drop: all copies / one copy / none"""
        B, n = Wt.shape
        C = Wt[:, s.order].cumsum(1)
        tot = C[:, -1]
        off = np.arange(B) * (int(tot.max()) * 3 + 10)
        F = (C + off[:, None]).ravel()
        vm = int(Wt.max()) + 1

        def ss(K):  # K (B,vm) targets -> first idx with C>=K
            K = np.minimum(K, tot[:, None] + 1)
            r = (
                np.searchsorted(F, (K + off[:, None]).ravel(), side="left").reshape(K.shape)
                - (np.arange(B) * n)[:, None]
            )
            return np.minimum(r, n)

        v = np.arange(vm)[None, :]
        d = {"all": v, "one": np.minimum(v, 1), "none": 0 * v}[drop] * np.ones((B, 1), int)
        nn = tot[:, None] - d
        K = -(-(nn + 1) * 4 // 5)
        inf = K > nn
        j1 = ss(np.where(inf, 10**6, K))
        j2 = ss(np.where(inf, 10**6, K + d))
        r = np.arange(B)[:, None]
        a = j1[r, Wt]
        b = j2[r, Wt]
        return np.where(s.rank[None, :] > a, a, b)

    def macro(s, Wt, drop="all"):
        ix = s.loo_idx(Wt, drop)
        e = s.elig
        w = Wt[:, e]
        return (w * s.R[np.nonzero(e)[0][None, :], ix[:, e]]).sum(1) / w.sum(1)

    def point(s):
        return s.macro(np.ones((1, s.n), int))[0]

    def fixed_idx(s):
        return s.loo_idx(np.ones((1, s.n), int))[0]


def slow_macro(S, y, minw=3):
    """brute force for checking"""
    n = len(S)
    q = []
    for i in range(n):
        c = [S[i, j] for j in range(S.shape[1]) if y[i, j] == 0 and S[i, j] == S[i, j]]
        cand = [-np.inf] + sorted(c)
        q.append(next(t for t in cand if 20 * sum(x > t for x in c) <= len(c)))
    out = []
    for i in range(n):
        w = [S[i, j] for j in range(S.shape[1]) if y[i, j] == 1 and S[i, j] == S[i, j]]
        if len(w) < minw:
            continue
        o = sorted(q[:i] + q[i + 1 :])
        k = rank_k(len(o))
        t = o[k - 1] if k <= len(o) else np.inf
        out.append(np.mean([x > t for x in w]))
    return np.mean(out) if out else np.nan

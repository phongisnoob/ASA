# ruff: noqa
# Written by the independent statistics reviewer from a verbal description of the method.
import numpy as np
from core import *

rng = np.random.default_rng(1)
bad = 0
for r in range(400):
    n = rng.integers(5, 40)
    P = rng.integers(5, 70)
    S = np.round(rng.normal(size=(n, P)), rng.integers(0, 3))
    y = rng.choice([0, 1, -1], p=[0.7, 0.2, 0.1], size=(n, P))
    S[rng.random((n, P)) < 0.05] = np.nan
    a = Prep(S, y)
    if a.elig.sum() == 0:
        continue
    bad += abs(a.point() - slow_macro(S, y)) > 1e-12
    # weighted: drop=all vs explicit duplication with all copies removed
    idx = rng.integers(0, n, n)
    w = np.bincount(idx, minlength=n)
    if (w * a.elig).sum() == 0:
        continue
    out = []
    for i in range(n):
        if w[i] and a.elig[i]:
            o = np.sort(np.concatenate([np.repeat(a.q[j], w[j]) for j in range(n) if j != i]))
            k = rank_k(len(o))
            t = o[k - 1] if k <= len(o) else np.inf
            x = S[i][(y[i] == 1) & ~np.isnan(S[i])]
            out += [np.mean(x > t)] * w[i]
    bad += abs(np.mean(out) - a.macro(w[None])[0]) > 1e-12
print("mismatches", bad)
print(
    "float ceil hazards",
    [n for n in range(1, 3000) if int(np.ceil((n + 1) * 0.8)) != rank_k(n)][:10],
    [m for m in range(1, 3000) if int(np.floor(0.05 * m)) != m // 20][:10],
)

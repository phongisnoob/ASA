# ruff: noqa
# Written by the independent statistics reviewer from a verbal description of the method.
import numpy as np, json, os
from scipy import stats
from gen import SC

T = json.load(open("truth.json"))
c = stats.t.ppf(0.975, 249)
print(
    f"{'scenario':12s} reps truth(mc)      n_el | bias  SDest | mean SE: boot  gjk   IF   half naive | coverage: boot  pct   gjk   IF   half naive split| rej0: boot pct gjk naive split | bootmean-est  SEsd"
)
for n in SC:
    f = f"sim_{n}.npy"
    if not os.path.exists(f):
        continue
    X = np.load(f) * 1.0
    h = len(X)
    tv = [r["249"][2] for r in T[n]]
    t = np.mean(tv)
    e = X[:, 0]
    cov = lambda s: np.mean(abs(e - t) <= c * s)
    rj = lambda s: np.mean(abs(e) > c * s)
    cs = stats.t.ppf(0.975, X[:, 14] - 1)
    pct = np.mean((X[:, 3] <= t) & (X[:, 4] >= t))
    rp = np.mean((X[:, 3] > 0) | (X[:, 4] < 0))
    # half-sampling (delete n/2): SE of theta_n = sd * sqrt(m/(n-m)) =sd
    S = [X[:, 2], X[:, 5], X[:, 8], X[:, 6], X[:, 9]]
    print(
        f"{n:12s} {h} {100 * t:6.2f}({100 * np.std(tv, ddof=1) / 2:.2f}) {X[:, 13].mean():5.0f} | {100 * (e.mean() - t):+.2f} {100 * e.std():5.2f} | "
        + " ".join(f"{100 * s.mean():5.2f}" for s in S)
        + " | "
        + " ".join(
            f"{100 * v:5.1f}"
            for v in [
                cov(S[0]),
                pct,
                cov(S[1]),
                cov(S[2]),
                cov(S[3]),
                cov(S[4]),
                np.mean(abs(X[:, 10] - t) <= cs * X[:, 11]),
            ]
        )
        + " | "
        + " ".join(
            f"{100 * v:5.1f}"
            for v in [rj(S[0]), rp, rj(S[1]), rj(S[4]), np.mean(abs(X[:, 10]) > cs * X[:, 11])]
        )
        + f" | {100 * (X[:, 1] - e).mean():+.2f} {100 * X[:, 2].std():.2f}"
        + (
            f" | split SD {100 * X[:, 10].std():.2f} SE {100 * X[:, 11].mean():.2f} cond-cover {100 * np.mean(abs(X[:, 10] - X[:, 12]) <= cs * X[:, 11]):.1f} marg.sd of theta(t) {100 * X[:, 12].std():.2f}"
            if "ties" not in n
            else ""
        )
    )
    if X[0, 16] > 0:
        Y = X[:1000]
        Y = Y[Y[:, 16] > 0]
        print(
            "    first 1000: copies out all/one/none  boot mean-est",
            *[f"{100 * (Y[:, j] - Y[:, 0]).mean():+.2f}" for j in (1, 15, 17)],
            " SE",
            *[f"{100 * Y[:, j].mean():.2f}" for j in (2, 16, 18)],
            " cover",
            *[f"{100 * np.mean(abs(Y[:, 0] - t) <= c * Y[:, j]):.1f}" for j in (2, 16, 18)],
        )

# ruff: noqa
# Written by the independent statistics reviewer from a verbal description of the method.
import sys, json, os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from gen import *
from multiprocessing import Pool

B = 500
N = 250


def one(name, seed, c, extra, curve=None):
    rng = np.random.default_rng([seed, SEEDID[name]])
    y, o = gen(rng, N, name, 3, c)
    Wb = rng.multinomial(N, np.ones(N) / N, B)
    perm = rng.permutation(N)
    G = 25
    Wj = np.ones((G, N), int)
    Wj[np.arange(N) % G, perm] = 0
    Ws = np.zeros((300, N), int)
    for r in range(300):
        Ws[r, rng.permutation(N)[: N // 2]] = 1  # half-samples
    cal = np.zeros(N, int)
    cal[perm[: N // 2]] = 1
    est = 0
    bt = 0
    b1 = 0
    b0 = 0
    jk = 0
    sb = 0
    IF = 0
    fx = 0
    sp = 0
    ct = 0
    R = []
    for s in range(3):
        for m, sg in ((0, -1), (1, 1)):
            a = Prep(o[s][m], y)
            e = a.elig
            f = sg / 3
            est += f * a.point()
            bt = bt + f * a.macro(Wb)
            jk = jk + f * a.macro(Wj)
            sb = sb + f * a.macro(Ws)
            if extra:
                b1 = b1 + f * a.macro(Wb, "one")
                b0 = b0 + f * a.macro(Wb, "none")
            ix = a.fixed_idx()
            ri = a.R[np.arange(N), ix]
            fx = fx + f * ri
            # influence function with finite-difference slope in rank
            k = int(ix.min())
            h = 15
            pe = e.mean()
            mr = ri[e].mean()
            sl = (
                (a.R[e, min(k + h, N - 1)].mean() - a.R[e, k - h].mean())
                / (min(k + h, N - 1) - k + h)
                * N
            )
            IF = IF + f * (e * (ri - mr) / pe + sl * (0.8 - (a.q <= a.qs[k])))
            # split sample
            cq = np.sort(a.q[cal == 1])
            t = cq[rank_k(len(cq)) - 1]
            r = np.searchsorted(a.qs, t, side="left")
            sp = sp + f * a.R[:, r]
            if curve:
                ct += f * np.interp(t, curve[m][0], curve[m][1])
            if m == 0 and s == 0:
                ee = e
    ev = ee & (cal == 0)
    x = sp[ev]
    q = np.quantile(bt, [0.025, 0.975])
    ne = ee.sum()
    return [
        est,
        bt.mean(),
        bt.std(ddof=1),
        q[0],
        q[1],
        np.sqrt((G - 1) / G * ((jk - jk.mean()) ** 2).sum()),
        sb.std(ddof=1),
        sb.mean(),
        np.sqrt((IF**2).sum()) / N,
        fx[ee].std(ddof=1) / np.sqrt(ne),
        x.mean(),
        x.std(ddof=1) / np.sqrt(len(x)),
        ct,
        ne,
        len(x),
        np.mean(b1),
        np.std(b1),
        np.mean(b0),
        np.std(b0),
    ]


SEEDID = {n: sum(map(ord, n)) for n in SC}


def job(a):
    name, lo, hi, c, extra, curve = a
    return name, lo, [one(name, s, c, extra and s < 1000, curve) for s in range(lo, hi)]


if __name__ == "__main__":
    T = json.load(open("truth.json"))
    names = sys.argv[1].split(",")
    n = int(sys.argv[2])
    J = [
        (
            nm,
            l,
            l + 50,
            T.get({"mech_null": "c", "prof_null": "rho"}.get(nm)),
            nm in ("mech_null", "prof_null", "offset", "ties"),
            None if "ties" in nm else T[nm][0]["curve"],
        )
        for nm in names
        for l in range(0, n, 50)
    ]
    acc = {}
    with Pool(4) as p:
        for nm, lo, r in p.imap_unordered(job, J):
            acc.setdefault(nm, {})[lo] = r
            if len(acc[nm]) == n // 50:
                np.save(f"sim_{nm}.npy", np.array([x for l in sorted(acc[nm]) for x in acc[nm][l]]))
                print("done", nm, flush=True)

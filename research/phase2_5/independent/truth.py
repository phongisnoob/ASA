# ruff: noqa
# Written by the independent statistics reviewer from a verbal description of the method.
import sys, json
from gen import *
from multiprocessing import Pool


def f(a):
    nm, seed, N, c = a
    r = truth(nm, N, seed, c, curves=(seed == 101))
    return nm, seed, c, {str(k): v for k, v in r.items()}


if __name__ == "__main__":
    # tune c for the mechanism null (common random numbers), then fresh seeds
    with Pool(5) as p:
        cs = [0, 0.25, 0.5, 0.75, 1.0]
        R = p.map(f, [("mech_null", 5, 60000, c) for c in cs])
        d = [r[3]["249"][2] for r in R]
        print(list(zip(cs, d)), flush=True)
        c = float(np.interp(0, -np.array(d), cs)) if d[0] > 0 else None
        cs = [c - 0.06, c - 0.03, c, c + 0.03, c + 0.06]
        R = p.map(f, [("mech_null", 7, 400000, x) for x in cs])
        d = [r[3]["249"][2] for r in R]
        print(list(zip(cs, d)), flush=True)
        A = np.polyfit(cs, d, 1)
        c = float(-A[1] / A[0])
        print("c", c, flush=True)
        jobs = [
            (n, s, 100000, c if n == "mech_null" else None)
            for n in SC
            for s in (101, 102, 103, 104)
        ]
        out = {"c": c}
        for nm, s, _, r in p.imap(f, jobs):
            out.setdefault(nm, []).append(r)
            print(
                nm,
                s,
                "c",
                [round(100 * x, 2) for x in r["249"]],
                [round(100 * r[k][2], 2) for k in ("249", "124", "inf")],
                r["counts"],
                flush=True,
            )
    json.dump(out, open("truth.json", "w"))

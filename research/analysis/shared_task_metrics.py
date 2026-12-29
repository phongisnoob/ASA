"""Official shared-task formulas on tiny MADE-UP counts, plus checks against published tables.
Standard library only; exit code 1 if a check fails.
Run: python -I research/analysis/shared_task_metrics.py
Sources: G01-G04 (CALL), G05/G06 (IQRA), G08 (NOCASA) in research/literature/LITERATURE_MATRIX.md.
"""

import random
from math import inf, nan, sqrt


def ratio(a, b):
    """a/b with 0/0 = nan (undefined) and x/0 = inf. The CALL papers give no code convention."""
    return a / b if b else (nan if a == 0 else inf)


def call(CA, FR, CR, PFA, GFA=0, k=3):
    """Spoken CALL: FA = PFA + k*GFA; D = RCR/RFR; DA = RCA/RFA; Dfull = sqrt(D*DA)."""
    FA = PFA + k * GFA
    Z = CA + CR + FA + FR
    P, R = ratio(CA, CA + FA), ratio(CA, CA + FR)
    RCR, RFR = ratio(CR, CR + FA), ratio(FR, FR + CA)
    RCA, RFA = ratio(CA, FR + CA), ratio(FA, CR + FA)
    return dict(
        P=P,
        R=R,
        F=ratio(2 * P * R, P + R),
        SA=(CA + CR) / Z,
        RCR=RCR,
        RFR=RFR,
        D=ratio(RCR, RFR),
        DA=ratio(RCA, RFA),
        Dfull=sqrt(ratio(CA * CR, FA * FR)),
        raw_reject_incorrect=ratio(CR, CR + PFA + GFA),
        raw_accept_correct=RCA,
    )


def mdd(TA, FR, FA, CD, ED):
    """Hierarchical MDD; TR = CD + ED. Undefined P or F1 is set to 0, as in the IQRA scorer code."""
    TR = CD + ED
    P = TR / (TR + FR) if TR + FR else 0.0
    R = TR / (TR + FA) if TR + FA else 0.0
    return dict(
        FRR=ratio(FR, TA + FR),
        FAR=ratio(FA, FA + TR),
        DER=ratio(ED, CD + ED),
        P=P,
        R=R,
        F1=2 * P * R / (P + R) if P + R else 0.0,
        DetAcc=(TA + TR) / (TA + FR + FA + TR),
    )


def uar(conf):
    """conf[i][j] = items of true class i predicted as j. Returns (UAR, accuracy)."""
    rec = [row[i] / sum(row) for i, row in enumerate(conf)]
    return sum(rec) / len(rec), sum(row[i] for i, row in enumerate(conf)) / sum(map(sum, conf))


def show(name, d):
    print(f"  {name:<34}" + "  ".join(f"{k}={v:.4f}" for k, v in d.items()))


FAILED = []


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    if not ok:
        FAILED.append(name)
    print(f"  [{'ok' if ok else 'FAIL'}] {name}: got {got:.4f}, expected {want}")


print("1. CALL, made-up counts: 40 correct, 20 incorrect (k=3)")
toy = call(CA=36, FR=4, CR=12, PFA=6, GFA=2)
show("toy system", toy)
for key, want in dict(RCR=0.5, RFR=0.1, D=5, RCA_over_RFA=1.8, Dfull=3).items():
    check("hand " + key, toy["DA" if key == "RCA_over_RFA" else key], want, 1e-9)
show("accept all", call(40, 0, 0, 14, 6))
show("reject all", call(0, 40, 20, 0, 0))
show("reject 1 sure error only", call(40, 0, 1, 13, 6))
print("  random rejection with probability p (expected counts; 14 plain + 6 gross errors):")
for p in (0.5, 0.25, 0.001):
    show(
        f"  p={p}, k=1",
        {
            x: call(40 * (1 - p), 40 * p, 20 * p, 14 * (1 - p), 6 * (1 - p), 1)[x]
            for x in ("D", "Dfull")
        },
    )
    show(
        f"  p={p}, k=3",
        {
            x: call(40 * (1 - p), 40 * p, 20 * p, 14 * (1 - p), 6 * (1 - p), 3)[x]
            for x in ("D", "Dfull")
        },
    )

print("\n2. Published worked example: LREC 2016 Table 2 (percentages, k not used)")
for name, CA, CR, FA, FR, SA, _, _, F, D in [
    ("CGN-test", 40.3, 41.2, 8.5, 9.8, 81.7, 82.5, 80.4, 81.5, 4.24),
    ("Dutch-CAPT", 49.7, 31.8, 10.4, 8.1, 81.5, 82.7, 86.0, 84.3, 5.38),
    ("Dutch-CAPT (optimised)", 51.6, 36.0, 6.3, 6.2, 87.6, 89.2, 89.4, 89.3, 7.93),
    ("Plain", 65.7, 14.6, 10.1, 9.6, 80.3, 86.7, 87.2, 87.5, 4.66),
    ("Minimal training", 67.3, 13.7, 11.0, 8.0, 81.0, 86.0, 89.4, 87.7, 5.24),
    ("Full training", 67.7, 14.0, 10.7, 7.6, 81.7, 86.3, 89.9, 88.1, 5.59),
]:
    m = call(CA, FR, CR, FA, k=1)
    print(
        f"  {name:<24} D={m['D']:.3f} (printed {D})  "
        f"F={100 * m['F']:.1f} (printed {F})  SA={100 * m['SA']:.1f} (printed {SA})"
    )
    check(name + " D", m["D"], D, 0.06)  # inputs are rounded to 0.1 point

print("\n3. Integer counts recovered from the printed rates of three real entries")


def recover(nc, ni, **printed):
    """All integer confusion tables whose metrics round to every printed 3-decimal value."""
    hits = []
    for FR in range(nc + 1):
        if abs(FR / nc - printed["RFR"]) > 0.00051:
            continue
        for CR in range(ni + 1):
            for G in range(ni - CR + 1):
                if abs(CR / (ni + 2 * G) - printed["RCR"]) > 0.00051:
                    continue
                m = call(nc - FR, FR, CR, ni - CR - G, G)
                if all(abs(m[x] - v) <= 0.00051 for x, v in printed.items()):
                    hits.append((nc - FR, FR, CR, ni - CR - G, G))
    return hits


for name, nc, ni, pr in [
    (
        "2018 LLL (top D)",
        750,
        250,
        dict(RCR=0.305, RFR=0.016, P=0.742, SA=0.760, D=19.088, DA=1.417, Dfull=5.200),
    ),
    (
        "2018 DDD (top F)",
        750,
        250,
        dict(RCR=0.700, RFR=0.065, P=0.896, SA=0.873, D=10.714, DA=3.116, Dfull=5.778),
    ),
    (
        "2019 GGG (top Dfull)",
        740,
        260,
        dict(RCR=0.736, RFR=0.065, P=0.901, SA=0.879, D=11.348, DA=3.544, Dfull=6.342),
    ),
]:
    hits = recover(nc, ni, **pr)
    print(f"  {name}: {len(hits)} solution(s) (CA, FR, CR, PFA, GFA) = {hits[:3]}")
    if not hits:
        FAILED.append(name)
        continue
    CA, FR, CR, PFA, GFA = hits[0]
    show("  recomputed", call(*hits[0]))
    rng = random.Random(0)
    sims: dict[str, list[float]] = {"D": [], "Dfull": []}
    for _ in range(2000):  # item bootstrap within the correct and incorrect sets; ignores speakers
        fr = sum(rng.random() < FR / nc for _ in range(nc))
        inc = rng.choices("rpg", (CR, PFA, GFA), k=ni)
        m = call(nc - fr, fr, inc.count("r"), inc.count("p"), inc.count("g"))
        for x in sims:
            sims[x].append(m[x])
    for x, v in sims.items():
        v.sort()
        print(f"    95% item-bootstrap interval for {x}: {v[50]:.2f} to {v[1949]:.2f}")

print("\n4. MDD, made-up counts: 100 phones, 90 correct, 10 mispronounced")
t = mdd(TA=81, FR=9, FA=4, CD=3, ED=3)
show("toy system", t)
for key, want in dict(FRR=0.1, FAR=0.4, DER=0.5, P=0.4, R=0.6, F1=0.48, DetAcc=0.87).items():
    check("hand " + key, t[key], want, 1e-9)
show("accept all", mdd(90, 0, 10, 0, 0))
show("reject all (no right diagnosis)", mdd(0, 90, 0, 0, 10))

print("\n5. IQRA 2026 Table 2: is the 'PER' column 1 - detection accuracy?")
worst = 0.0
prevs = []
for team, P, R, TA, FR, PER in [
    ("whu-iasp", 0.7416, 0.6998, 0.9825, 0.0175, 0.0365),
    ("UTokyo", 0.7325, 0.7020, 0.9816, 0.0184, 0.0372),
    ("RAM", 0.6769, 0.7593, 0.9739, 0.0261, 0.0405),
    ("UAR (team)", 0.6553, 0.5292, 0.9800, 0.0200, 0.0502),
    ("Baseline", 0.3039, 0.7707, 0.8763, 0.1237, 0.1308),
    ("frenchfries", 0.1228, 0.8651, 0.5556, 0.4444, 0.4236),
]:
    e_per_c = (P / (1 - P)) * FR / R  # mispronounced phones per correct phone
    prev = e_per_c / (1 + e_per_c)
    pred = 1 - (TA + R * e_per_c) / (1 + e_per_c)
    prevs.append(prev)
    worst = max(worst, abs(pred - PER))
    print(
        f"  {team:<12} implied error prevalence {prev:.4f}; 1-DetAcc {pred:.4f}; printed PER {PER}"
    )
check("largest gap", worst, 0, 0.0015)
p = sum(prevs) / len(prevs)
print(
    f"  mean prevalence {p:.4f}: accept-all F1=0, '1-DetAcc'={p:.4f}; "
    f"reject-all F1={2 * p / (1 + p):.4f}"
)
print(
    f"  baseline F1 from printed P and R: "
    f"{2 * 0.3039 * 0.7707 / (0.3039 + 0.7707):.4f} (printed 0.4414)"
)

print("\n6. UAR, made-up 3-class confusion")
u, a = uar([[1, 2, 1], [1, 3, 2], [0, 1, 9]])
check("hand UAR", u, 0.55, 1e-9)
check("hand accuracy", a, 0.65, 1e-9)
u, a = uar([[0, 0, 4], [0, 0, 6], [0, 0, 10]])
print(f"  always majority class: UAR={u:.4f} accuracy={a:.4f} (five classes: UAR=0.2)")

print("\n7. NOT an official metric: the section 4 system abstains on 10 phones (3 TA, 5 FR, 2 FA)")
show("abstentions dropped (cov. 0.90)", mdd(78, 4, 2, 3, 3))
show("abstention counted as accept", mdd(86, 4, 4, 3, 3))
show("abstention counted as an error", mdd(78, 9, 4, 3, 3))
show("answers 1 sure error (cov. 0.01)", mdd(0, 0, 0, 1, 0))

print("\n8. Constant-prediction RMSE for a Speak & Improve-like grade distribution")
w = [2.1, 5.7, 18.3, 25.3, 25.1, 18.3, 5.0, 0.2]  # Dev, Table 2; grades assumed 0.5 apart
mu = sum(i * 0.5 * x for i, x in enumerate(w)) / sum(w)
print(f"  approx. {sqrt(sum(x * (i * 0.5 - mu) ** 2 for i, x in enumerate(w)) / sum(w)):.3f}")

print("\nFAILED: " + ", ".join(FAILED) if FAILED else "\nAll checks passed.")
raise SystemExit(bool(FAILED))

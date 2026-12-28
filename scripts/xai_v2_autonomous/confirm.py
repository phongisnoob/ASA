"""The eight tests of experimental_protocol.md with Holm's correction, from the result files.

python -m scripts.xai_v2_autonomous.confirm --part fresh
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scripts.xai_v2_autonomous import provenance as pv
from scripts.xai_v2_autonomous.data import KINDS
from scripts.xai_v2_autonomous.stats import holm

WANTED = {"K1": 1, "K2": 1, "K3": 0, "K4": -1}  # sign that supports the statement; 0 = either
ALPHA, SMALL = 0.05, 0.001  # AUGRC below which evidence from removal is called negligible


def collect(files: dict[str, dict]) -> dict[str, dict]:
    out: dict = {}
    for kind in KINDS:
        out |= {f"K1/{kind}": files["text_and_audio"]["K1"][kind],
                f"K2/{kind}": files["crossover"]["detectors"][kind]["K2"],
                f"K3/{kind}": files["coalitions"]["detectors"][kind]["K3"],
                f"K4/{kind}": files["abstention"]["detectors"][kind]["K4"]}  # fmt: skip
    return out


def verdict(name: str, r: dict, p: float) -> str:
    if not math.isfinite(p):
        return "not computable"
    if p >= ALPHA:
        return "inconclusive"
    sign = WANTED[name[:2]]
    if sign == 0:
        return "supported, context helps" if r["mean"] > 0 else "supported, context hurts"
    return "supported" if r["mean"] * sign > 0 else "contradicted"


def decide(tests: dict[str, dict]) -> dict[str, dict]:
    """A test without a value counts in the eight and is never rejected."""
    p = holm({k: math.nan if r.get("p") is None else r["p"] for k, r in tests.items()})
    return {k: r | {"p_holm": p[k] if math.isfinite(p[k]) else None,
                     "verdict": verdict(k, r, p[k])} for k, r in tests.items()}  # fmt: skip


def beyond(name: str, r: dict) -> bool:
    """Does the effect at equal text exclude 0 (K2: on the positive side)?"""
    if r["mean"] is None:
        return False
    return r["ci95"][0] > 0 or (WANTED[name] == 0 and r["ci95"][1] < 0)


def negligible(r: dict) -> bool:
    return -SMALL < r["ci95"][0] and r["ci95"][1] < SMALL


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--part", choices=("test", "fresh"), required=True)
    o = a.parse_args()
    folder = pv.RESULTS / o.part
    files = {n: json.loads((folder / f"{n}.json").read_text(encoding="utf-8"))
             for n in ("text_and_audio", "crossover", "coalitions", "abstention")}  # fmt: skip
    removal = {k: files["abstention"]["detectors"][k]["removal_beyond_text"] for k in KINDS}
    pv.write_once(folder / "tests.json", {
        "part": o.part, "status": "confirmatory" if o.part == "fresh" else "exploratory",
        "analysis_code": pv.analysis_code(Path(__file__), o.part),
        "tests": decide(collect(files)),
        "at_equal_text": {
            f"{t}/{k}": r | {"beyond_the_text": beyond(t, r)}
            for t, f in (("K2", "crossover"), ("K3", "coalitions")) for k in KINDS
            for r in [files[f]["detectors"][k][f"{t}_at_equal_text"]]},
        "removal_beyond_text": {k: r | {"negligible": negligible(r)} for k, r in removal.items()},
    })  # fmt: skip


if __name__ == "__main__":
    main()

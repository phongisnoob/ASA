"""One command line for the experiments that score edited audio: manifest first, then records."""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

from scripts.xai_v2_autonomous import audio as au
from scripts.xai_v2_autonomous import data as dt
from scripts.xai_v2_autonomous import provenance as pv

RECHECK = 40  # every so many tasks are scored a second time


def numbers(x) -> list:
    if isinstance(x, dict):
        return [v for k in sorted(x) for v in numbers(x[k])]
    if isinstance(x, (list, tuple)):
        return [v for y in x for v in numbers(y)]
    return [x] if isinstance(x, (int, float)) or x is None else []


def difference(a: dict, b: dict) -> float:
    x, y = numbers(a), numbers(b)
    if [v is None for v in x] != [v is None for v in y]:
        return float("inf")
    return max((abs(v - w) for v, w in zip(x, y, strict=True) if v is not None), default=0.0)


def experiment(name: str, entry: Path, plan: Callable, work: Callable, config: dict,
               seed: int, prepare: Callable | None = None, also: tuple = ()) -> None:  # fmt: skip
    """plan(d, utts) -> {key: task}, fixed before anything is scored; work(e, d, task, pools,
    extra) -> record. `prepare(e, d)` makes `extra`, for example heads trained on the parts
    `also`, which enter the manifest too."""
    a = argparse.ArgumentParser()
    a.add_argument("--part", choices=tuple(dt.ROLES), required=True)
    a.add_argument("--data-root", type=Path, required=True)
    a.add_argument("--v2-work", type=Path, required=True)
    a.add_argument("--device", default="cuda")
    pv.add_arguments(a)
    o = a.parse_args()
    d = dt.Data(o.data_root, tuple(dict.fromkeys((o.part, *also))))
    utts = d.utts[o.part]
    pools, tasks = au.silence_pools(utts, seed), plan(d, utts)
    content = dt.manifest(d, entry=[entry], config=config | {"part": o.part}, seeds=[seed],
                          device=o.device, donors=pools, samples=list(tasks),
                          v2_work=o.v2_work)  # fmt: skip
    run = pv.start(pv.Run(f"{name}-{o.part}", content), o, len(tasks))
    if run is None:
        return
    from scripts.xai_v2_autonomous.engine import Engine

    e, start, worst = Engine(d, o.device), time.time(), 0.0
    extra = prepare(e, d) if prepare else None
    for n, (key, task) in enumerate(tasks.items(), start=1):
        if key in run.data:
            continue
        row = work(e, d, task, pools, extra)
        if n % RECHECK == 0:
            worst = max(worst, difference(row, work(e, d, task, pools, extra)))
        run.add(key, row)
        if n % 50 == 0:
            print(name, o.part, n, "of", len(tasks), f"{time.time() - start:.0f} s", flush=True)
    run.seal(list(tasks), {}, e.close() | {"seconds": round(time.time() - start),
                                           "largest_difference_when_scored_twice": worst})
    print("finished", run.id)

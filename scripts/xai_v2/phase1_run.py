"""Phase 1 runner. Plan: docs/reports/xai_faithfulness_v2/phase_1_plan.md.

python -m scripts.xai_v2.phase1_run heads     --data-root D:/Project/ASA-platform
python -m scripts.xai_v2.phase1_run pilot     --data-root D:/Project/ASA-platform
python -m scripts.xai_v2.phase1_run maps      --data-root D:/Project/ASA-platform
python -m scripts.xai_v2.phase1_run faith     --data-root D:/Project/ASA-platform
python -m scripts.xai_v2.phase1_run recheck   --data-root D:/Project/ASA-platform
python -m scripts.xai_v2.phase1_run aggregate --data-root D:/Project/ASA-platform

heads      true-label and permuted-label DirectMD heads (always on the CPU)
pilot      every kind of map on 10 of v1's deep targets, outside the sample: time and errors
maps       all IG maps of the plan, the four primary hypotheses first
faith      comprehensiveness and sufficiency of IG, occlusion and shifted IG (secondary)
recheck    recompute 5% of the maps in a new process and compare
aggregate  statistics -> results/xai_faithfulness_v2/phase_1/

Records go to .tmp/xai_v2/phase1 and are resumed. On the GPU a step runs in a child process that
is restarted after a GPU fault. Do not run two steps at the same time.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.xai_v2 import phase1_heads as ph
from scripts.xai_v2 import phase1_sample as ps
from scripts.xai_v2.phase0_baseline import OUT, REPO, context, frozen_runner, write_json

WORK = REPO / ".tmp/xai_v2/phase1"
RESULTS = OUT / "phase_1"
KINDS = ("directmd", "linear_l18")
SUBSET_UTTERANCES = 5  # first drawn, per EpaDB speaker
CHILD, GPU_FAULT = "XAI_V2_CHILD", 75  # see supervise()
MAX_STUCK = 5
RECHECK_SHARE = 0.05
EDITS = ("noise_30db", "silence_swap", "shift_100ms")
TRANSFORMER = ("top_layers", "low_layers", "position")


@dataclass(frozen=True)
class Variant:
    """One state of the model and the maps to make with it."""

    name: str
    parts: tuple[str, ...] = ()  # re-initialised parts
    seed: int = 0
    subset: bool = False
    maps: tuple[str, ...] = ("zero",)
    subset_maps: tuple[str, ...] = ()  # more maps, only for the targets of the subset
    trained_head: str = ""  # a head of phase1_heads; DirectMD only
    init: str = "torch"  # initialisation of the layers, see phase1_maps.fresh


TRAINED = Variant(
    "trained",
    maps=("zero", "pink", *EDITS, "pink_free", "matched", "context", "input_x_gradient"),
)  # fmt: skip
VARIANTS = (
    TRAINED,
    # the subset maps give H1 and H2 of a model that has learned nothing
    Variant("random_s1", ("head", *TRANSFORMER), 1, subset_maps=("pink", *EDITS)),
    Variant("random_s2", ("head", *TRANSFORMER), 2),
    Variant("random_s3", ("head", *TRANSFORMER), 3),
    *(Variant(name, trained_head=name) for name in ph.MAPPED_HEADS),
    *(Variant(name, trained_head=name, subset=True) for name in ph.AGAIN_HEADS),
    Variant("random_hf", ("head", *TRANSFORMER), 1, subset=True, init="transformers"),
    Variant("cascade_head", ("head",), 1, subset=True),
    Variant("cascade_top", ("head", "top_layers"), 1, subset=True),
    Variant("cascade_cnn", ("head", *TRANSFORMER, "cnn"), 1, subset=True),
    Variant("only_top", ("top_layers",), 1, subset=True),
    Variant("only_low", ("low_layers",), 1, subset=True),
    Variant("only_position", ("position",), 1, subset=True),
    Variant("only_cnn", ("cnn",), 1, subset=True),
)


@dataclass(frozen=True)
class Target:
    utt: object
    idx: int
    subset: bool

    @property
    def key(self) -> str:
        return f"{self.utt.corpus}/{self.utt.sid}/{self.idx}"  # type: ignore[attr-defined]


def map_key(t: Target, kind: str, variant: str, name: str) -> str:
    return f"{t.key}/{kind}/{variant}/{name}"


class Session:
    """Inputs of a run. `context` also checks that the v1 code and records are the frozen ones."""

    def __init__(self, root: Path, device: str, pilot: bool = False):
        self.root, self.device = root, device
        self.rd = frozen_runner(root, WORK)
        self.ctx, _ = context(self.rd, root, WORK)
        reference = ps.reference_rows()
        planned = json.loads((RESULTS / "planning.json").read_text(encoding="utf-8"))
        self.targets: list[Target] = []  # of this run
        self.planned: list[Target] = []  # of the plan
        self.sample: dict[str, list[tuple]] = {}
        # EpaDB first: it carries the confirmatory tests
        for corpus in ("epadb", "l2arctic"):
            utts = {u.sid: u for u in self.ctx["utts"][corpus]}
            sample = ps.draw_sample(
                utts.values(), ps.seen_utterances(self.ctx, corpus, reference))  # fmt: skip
            if ps.sample_hash(sample) != planned["corpora"][corpus]["sample_sha256"]:
                raise SystemExit(f"{corpus}: the sample differs from the planned one")
            self.sample[corpus] = sample
            if pilot:
                self.targets += [Target(t["utt"], t["idx"], corpus == "epadb")
                                 for t in self.ctx["targets"][corpus][:5]]  # fmt: skip
            drawn: Counter = Counter()
            for speaker, sid, wrong, right in sample:
                subset = corpus == "epadb" and drawn[speaker] < SUBSET_UTTERANCES
                drawn[speaker] += 1
                self.planned += [Target(utts[sid], i, subset) for i in (wrong, right)]
        if not pilot:
            self.targets = self.planned
        self.donors = {c: self.rd.make_donors(self.ctx["utts"][c], {r[1] for r in s})
                       for c, s in self.sample.items()}  # fmt: skip
        self.ctx["donors"] = self.donors  # v1's donor_for reads them from here

    def signal(self, t: Target):
        from scripts.xai_v2.phase1_maps import Signal

        u = t.utt
        return Signal(u.wave(), u.segments, u.silences)  # type: ignore[attr-defined]

    def donor(self, t: Target) -> np.ndarray:
        return self.rd.donor_for(self.ctx, t.utt, "same")

    def fold(self, t: Target) -> str:
        return self.rd.fold_of(t.utt.corpus, t.utt.speaker)  # type: ignore[attr-defined]

    def open_cache(self, name: str):
        from scripts.xai_v2 import cache as c

        rd = self.rd
        folds = (*rd.VN, "epadb")
        heads = {f"{f}/{h}": WORK / f"heads/{f}_{h}.pt"
                 for f in folds for h in (*ph.HEADS, *ph.AGAIN_HEADS)}  # fmt: skip
        if missing := [p.name for p in heads.values() if not p.is_file()]:
            raise SystemExit(f"Run the heads step first; missing: {missing[:3]} ...")
        utts = [u for corpus in rd.CORPORA for u in self.ctx["utts"][corpus]]
        inputs = c.run_inputs(
            encoder=rd.XLSR,
            detectors={**heads, "platt": rd.HEADS / "platt.json",
                       **{f"{f}/directmd": rd.HEADS / f"{f}.pt" for f in folds},
                       **{f"{f}/linear_l18": rd.linear_checkpoint(f) for f in folds}},
            operating_points={f"{f}/{op}": rd.op_artifact(f, op)
                              for f in folds for op in ("OP1", "OP2")},
            alignments=[(rd.VN_M2 if u.corpus == "l2arctic" else rd.EPADB_M2) / f"{u.sid}.json"
                        for u in utts],
            audio=[u.wav_path for u in utts],
            donors={f"{c_}/{k}": p["wav"] for c_, d in self.donors.items() for k, p in d.items()},
            code=[Path(__file__).with_name(f"{n}.py").resolve()
                  for n in ("phase1_maps", "additive_noise", "cache")],
            device=self.device,
            settings={"variants": [repr(v) for v in VARIANTS], "runner": runner_code()},
        )  # fmt: skip
        fp = c.fingerprint(inputs)
        write_json(WORK / f"inputs_{fp[:12]}.json", inputs)
        path = WORK / f"{name}.jsonl"
        if path.is_file() and not path.read_bytes().endswith(b"\n"):
            with path.open("a", encoding="utf-8") as f:  # an interrupted write: keep the next one
                f.write("\n")
        return self.rd.Cache(path, fp)


def runner_code() -> dict[str, str]:
    """Hashes of the functions of this file that decide what a record contains. The whole file is
    not used, so that a fix to a later step does not throw away a day of maps."""
    parts = (Session.signal, Session.donor, Session.fold, make_map, finite_map, variant_models,
             load_base, faith_record)  # fmt: skip
    return {f.__name__: hashlib.sha256(inspect.getsource(f).encode()).hexdigest() for f in parts}


def jobs(targets: list[Target], variant: Variant) -> list[tuple[Target, str, str]]:
    """(target, kind, map) of everything the plan asks of one variant."""
    kinds = KINDS[:1] if variant.trained_head else KINDS
    return [(t, k, m) for t in targets if t.subset or not variant.subset for k in kinds
            for m in variant.maps + (variant.subset_maps if t.subset else ())]  # fmt: skip


def is_finite(record) -> bool:
    try:
        json.dumps(record, allow_nan=False)
    except ValueError:
        return False
    return True


def make_map(session: Session, model, t: Target, name: str) -> dict:
    """One record: an IG map on the frames of the original signal and what is needed to judge it."""
    from scripts.xai_v2 import phase1_maps as pm

    sig, donor = session.signal(t), session.donor(t)
    if name in pm.EDITS:
        sig = pm.edit(sig, name, t.utt.sid, donor)  # type: ignore[attr-defined]
        r = pm.ig_record(model, sig, t.idx, np.zeros(len(sig.wav), np.float32))
        r["attr"] = pm.original_frames(np.array(r["attr"]), name).tolist()
        if r["status"] != "non_finite":
            r["status"] = pm.status_of(np.array(r["attr"]))
    else:
        waves, source = pm.baseline_waves(sig, t.idx, donor)
        if name == "input_x_gradient":
            return pm.input_x_gradient(model, sig, t.idx, waves["zero"])
        r = pm.ig_record(model, sig, t.idx, waves[name.removesuffix("_free")],
                         free=name.endswith("_free"))  # fmt: skip
        if name in ("matched", "context"):
            r["noise_source"] = source
    if name in (*pm.EDITS, "zero"):
        out = model.predict_batch(sig.wav, sig.segments, t.idx)
        r["op2"], r["logit"] = bool(out["decision_op2"][0]), float(out["logit"][0])
        if not np.isfinite(r["logit"]):  # then the decision means nothing either
            r["op2"], r["status"] = None, "non_finite"
    return r


def finite_map(session: Session, model, t: Target, name: str) -> dict:
    """This GPU has returned NaN for single rows: such a map is made once more before it counts."""
    r = make_map(session, model, t, name)
    return r if r["status"] != "non_finite" else make_map(session, model, t, name)


def variant_models(session: Session, base, variant: Variant):
    """{(fold, kind): Detector} on one trunk that lives on the session's device."""
    import torch

    from scripts.xai_v2 import phase1_maps as pm

    folds = dict.fromkeys(
        session.fold(t) for t in session.targets if t.subset or not variant.subset
    )
    kinds = KINDS[:1] if variant.trained_head else KINDS
    trunk, out = None, {}
    for fold in folds:
        for kind in kinds:
            model = pm.load_detector(session.rd, fold, kind, base)
            if variant.trained_head:
                saved = torch.load(WORK / f"heads/{fold}_{variant.trained_head}.pt",
                                   weights_only=True, map_location="cpu")  # fmt: skip
                model.head.load_state_dict(saved["state_dict"])
            head = model.head
            if trunk is None:  # the encoder is shared by all folds and kinds
                changed = (
                    pm.randomised(model, variant.parts, variant.seed, variant.init)
                    if variant.parts
                    else model
                )
                trunk, head = pm.clone_trunk(changed.trunk, session.device), changed.head
            elif "head" in variant.parts:
                head = pm.randomised_head(model, variant.seed)
            out[fold, kind] = pm.with_parts(model, trunk, head)
    return out


def load_base(session: Session):
    """The original encoder. It stays on the CPU and is only ever copied."""
    from scripts.xai_v2.cache import Trunk

    return Trunk.load(session.rd.XLSR, device="cpu")


def run_maps(session: Session, cache, variants=VARIANTS) -> None:
    from scripts.xai_v2.cache import weights_digest

    base = load_base(session)
    original = weights_digest(base)
    for variant in variants:
        todo = [(t, k, m, key) for t, k, m in jobs(session.targets, variant)
                if (key := map_key(t, k, variant.name, m)) not in cache.data]  # fmt: skip
        if not todo:
            continue
        models = variant_models(session, base, variant)
        trunk = next(iter(models.values())).trunk
        used = weights_digest(trunk)
        heads = {fk: weights_digest(m.head) for fk, m in models.items()}
        weights = {"original": original, "used": used,
                   "heads": {"/".join(fk): d for fk, d in heads.items()}}  # fmt: skip
        name = f"weights/{variant.name}"
        if name not in cache.data:  # only once: supervise() takes a growing file for progress
            cache.add(name, weights)
        elif cache.data[name] != weights:
            raise SystemExit(f"{variant.name}: other weights than before the interruption")
        for n, (t, kind, m, key) in enumerate(todo, start=1):
            t0, fk = time.time(), (session.fold(t), kind)
            r = finite_map(session, models[fk], t, m)
            r["seconds"] = time.time() - t0
            # before the map is stored: a stored map is never made again
            head = models[fk].head
            if weights_digest(trunk, used) != used or weights_digest(head, heads[fk]) != heads[fk]:
                raise SystemExit(f"{variant.name}: the weights changed during the run")
            cache.add(key, r)
            if n % 20 == 0 or n == len(todo):
                print(variant.name, n, "of", len(todo), flush=True)
        if weights_digest(base, original) != original:
            raise SystemExit(f"{variant.name}: the original weights changed")
        del models, trunk


def faith_record(session: Session, model, t: Target, record: dict) -> dict:
    """Comprehensiveness and sufficiency of IG, occlusion and the shifted IG maps for one phone."""
    from scripts.xai import perturbations as pt
    from scripts.xai_v2 import phase1_maps as pm

    sig, ig = session.signal(t), np.array(record["attr"])
    occ = pt.temporal_sliding_occlusion(model, sig.wav, sig.segments, t.idx)["attr_logit"]
    sign = 1 if record["op2"] else -1
    return {
        "ig": pm.faithfulness(model, sig, t.idx, ig, sign),
        "occlusion": pm.faithfulness(model, sig, t.idx, occ, sign),
        "shifted": [pm.faithfulness(model, sig, t.idx, a, sign) for a in pm.shifted(ig, t.key)],
        "occlusion_attr": occ.tolist(),
    }


def run_faith(session: Session, maps, cache) -> None:
    models = variant_models(session, load_base(session), TRAINED)
    for n, t in enumerate(session.targets, start=1):
        for kind in KINDS:
            key = f"{t.key}/{kind}"
            record = maps.data.get(map_key(t, kind, "trained", "zero"))
            if key in cache.data:
                continue
            if record is None:
                raise SystemExit("Run the maps step first")
            if record["status"] != "ok":
                continue
            t0, model = time.time(), models[session.fold(t), kind]
            r = faith_record(session, model, t, record)
            if not is_finite(r):
                r = faith_record(session, model, t, record)
            ok = is_finite(r)
            cache.add(key, {**(r if ok else {}), "status": "ok" if ok else "non_finite",
                            "seconds": time.time() - t0})  # fmt: skip
        print("faith", n, "of", len(session.targets), flush=True)


def run_recheck(session: Session, maps, cache) -> None:
    """Run it after `maps`, in a new process: 5% of the maps must come out the same."""
    todo = {map_key(t, k, v.name, m): (v, t, k, m)
            for v in VARIANTS for t, k, m in jobs(session.targets, v)}  # fmt: skip
    if missing := [k for k in todo if k not in maps.data]:
        raise SystemExit(f"{len(missing)} maps missing, e.g. {missing[0]}: finish the maps step")
    n = max(1, round(RECHECK_SHARE * len(todo)))
    chosen = np.random.default_rng(ps.SEED).choice(sorted(todo), n, replace=False).tolist()
    base = load_base(session)
    for variant in VARIANTS:
        keys = [k for k in chosen if todo[k][0] == variant and k not in cache.data]
        if not keys:
            continue
        models = variant_models(session, base, variant)
        for key in keys:
            _, t, kind, name = todo[key]
            old, new = maps.data[key], finite_map(session, models[session.fold(t), kind], t, name)
            r: dict = {"status": [old["status"], new["status"]], "cosine": None}
            if r["status"] == ["ok", "ok"]:
                a, b = np.array(old["attr"], float), np.array(new["attr"], float)
                r["cosine"] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
            cache.add(key, r)
        del models
    rows = {k: cache.data[k] for k in chosen}
    cosines = [r["cosine"] for r in rows.values() if r["cosine"] is not None]
    bad = [k for k, r in rows.items() if r["status"][0] != r["status"][1]
           or (r["cosine"] is not None and not r["cosine"] >= 0.999)]  # fmt: skip
    write_json(RESULTS / "recheck.json", {
        "n": n, "n_of": len(todo), "device": session.device, "maps_fingerprint": maps.fp,
        "min_cosine": min(cosines, default=None), "n_unusable_both_times": n - len(cosines) - sum(
            r["status"][0] != r["status"][1] for r in rows.values()),
        "n_bad": len(bad), "bad": bad})  # fmt: skip
    if bad:
        raise SystemExit(f"{len(bad)} maps differ, e.g. {bad[:3]}. Do not aggregate.")


def run_pilot(session: Session, maps, faith) -> None:
    """Hours for the plan = seconds per second of audio, by kind of map and corpus, times the audio
    of the planned targets (the pilot utterances are longer than those of the sample)."""
    from scripts.xai_v2.cache import weights_digest

    run_maps(session, maps)
    run_faith(session, maps, faith)

    def audio(t: Target) -> float:
        return len(session.signal(t).wav) / 16000

    def hours(measured: list[tuple], planned: list[tuple]) -> float:
        """Rows (what, target[, seconds]); the same `what` costs the same per second of audio."""
        spent: dict[tuple, float] = defaultdict(float)
        heard: dict[tuple, float] = defaultdict(float)
        for what, t, s in measured:
            spent[what] += s
            heard[what] += audio(t)
        return sum(spent[what] / heard[what] * audio(t) for what, t in planned) / 3600

    def what(t: Target, *rest) -> tuple:
        return (t.utt.corpus, *rest)  # type: ignore[attr-defined]

    rows = {}
    for v in VARIANTS:
        done = [(what(t, k, m), t, maps.data[map_key(t, k, v.name, m)]["seconds"])
                for t, k, m in jobs(session.targets, v)]  # fmt: skip
        plan = [(what(t, k, m), t) for t, k, m in jobs(session.planned, v)]
        rows[v.name] = {"planned_maps": len(plan), "hours": hours(done, plan),
                        "seconds_per_map": sum(d[2] for d in done) / len(done)}  # fmt: skip
    model = next(iter(variant_models(session, load_base(session), TRAINED).values()))
    known, t0 = weights_digest(model.trunk), time.time()
    for _ in range(3):
        weights_digest(model.trunk, known)
    digest = (time.time() - t0) / 3
    done = [(what(t, k), t, faith.data[f"{t.key}/{k}"]["seconds"]) for t in session.targets
            for k in KINDS if f"{t.key}/{k}" in faith.data]  # fmt: skip
    plan = [(what(t, k), t) for t in session.planned for k in KINDS]
    write_json(RESULTS / f"pilot_{session.device}.json", {
        "device": session.device, "targets": len(session.targets), "variants": rows,
        "expected_hours_of_maps": sum(r["hours"] for r in rows.values()),
        "expected_hours_of_faith": hours(done, plan),
        "status": Counter(r["status"] for r in maps.data.values() if "status" in r),
        "weights_digest_seconds": digest})  # fmt: skip


def supervise(args: list[str]) -> None:
    """Run the command in a child process and restart it after a GPU fault, as v1 does: only a new
    process can use the GPU again. Stops after MAX_STUCK faults in a row without a new record."""
    size = lambda: sum(f.stat().st_size for f in WORK.glob("*.jsonl"))  # noqa: E731
    faults = stuck = 0
    while True:
        before = size()
        code = subprocess.run([sys.executable, "-u", "-m", "scripts.xai_v2.phase1_run", *args],
                              env=os.environ | {CHILD: "1"}, cwd=REPO,
                              check=False).returncode  # fmt: skip
        if code != GPU_FAULT:
            raise SystemExit(code)
        faults += 1
        stuck = stuck + 1 if size() == before else 0
        if stuck >= MAX_STUCK:
            raise SystemExit(f"{stuck} GPU faults in a row without progress")
        print(f"restarting after GPU fault {faults}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("step", choices=("heads", "pilot", "maps", "faith", "recheck", "aggregate"))
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    a = p.parse_args()
    root = a.data_root.resolve()
    if a.step == "heads":
        rd = frozen_runner(root, WORK)
        ph.run_heads(rd, root, WORK / "heads", ("epadb", *rd.VN))
        return
    if a.device == "cuda" and a.step != "aggregate" and CHILD not in os.environ:
        supervise(["--data-root", str(root), a.step])
    import torch

    if a.device == "cuda" and a.step != "aggregate":
        if not torch.cuda.is_available():
            raise SystemExit("No CUDA device")
        torch.cuda.set_per_process_memory_fraction(0.65)  # as v1: more spills into shared memory
    session = Session(root, a.device, pilot=a.step == "pilot")
    try:
        if a.step == "pilot":
            run_pilot(session, session.open_cache("pilot"), session.open_cache("pilot_faith"))
        elif a.step == "maps":
            run_maps(session, session.open_cache("maps"))
        elif a.step == "faith":
            run_faith(session, session.open_cache("maps"), session.open_cache("faith"))
        elif a.step == "recheck":
            run_recheck(session, session.open_cache("maps"), session.open_cache("recheck"))
        else:
            from scripts.xai_v2 import phase1_stats as st

            st.aggregate(session, session.open_cache("maps"), session.open_cache("faith"),
                         WORK / "heads", RESULTS)  # fmt: skip
    except (torch.AcceleratorError, torch.OutOfMemoryError) as exc:
        print("GPU fault:", str(exc).splitlines()[0], flush=True)
        os._exit(GPU_FAULT)  # the CUDA context is dead: no clean-up


if __name__ == "__main__":
    main()

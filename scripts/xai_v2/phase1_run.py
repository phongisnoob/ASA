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

Records go to .tmp/xai_v2/phase1 and are resumed. Exit code 75 = GPU fault: run it again.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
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
GPU_FAULT = 75
TRANSFORMER = ("top_layers", "low_layers", "position")


@dataclass(frozen=True)
class Variant:
    """One state of the model and the maps to make with it."""

    name: str
    parts: tuple[str, ...] = ()  # re-initialised parts
    seed: int = 0
    subset: bool = False
    maps: tuple[str, ...] = ("zero",)
    trained_head: str = ""  # a head of phase1_heads; DirectMD only


TRAINED = Variant(
    "trained",
    maps=("zero", "pink", "noise_30db", "silence_swap", "shift_100ms", "pink_free", "matched",
          "context", "input_x_gradient"),
)  # fmt: skip
VARIANTS = (
    TRAINED,
    *(Variant(f"random_s{s}", ("head", *TRANSFORMER), s) for s in (1, 2, 3)),
    *(Variant(name, trained_head=name) for name in ph.MAPPED_HEADS),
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
        self.targets: list[Target] = []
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
                continue
            drawn: Counter = Counter()
            for speaker, sid, wrong, right in sample:
                subset = corpus == "epadb" and drawn[speaker] < SUBSET_UTTERANCES
                drawn[speaker] += 1
                self.targets += [Target(utts[sid], i, subset) for i in (wrong, right)]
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
        heads = {f"{f}/{h}": WORK / f"heads/{f}_{h}.pt" for f in folds for h in ph.MAPPED_HEADS}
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
            code=[Path(__file__).with_name(f"{n}.py").resolve() for n in
                  ("phase1_maps", "phase1_run", "phase1_heads", "additive_noise", "cache")],
            device=self.device,
            settings={"variants": [repr(v) for v in VARIANTS]},
        )  # fmt: skip
        fp = c.fingerprint(inputs)
        write_json(WORK / f"inputs_{fp[:12]}.json", inputs)
        return self.rd.Cache(WORK / f"{name}.jsonl", fp)


def make_map(session: Session, model, t: Target, name: str) -> dict:
    """One record: an IG map on the frames of the original signal and what is needed to judge it."""
    from scripts.xai_v2 import phase1_maps as pm

    sig, donor = session.signal(t), session.donor(t)
    if name in pm.EDITS:
        sig = pm.edit(sig, name, t.utt.sid, donor)  # type: ignore[attr-defined]
        r = pm.ig_record(model, sig, t.idx, np.zeros(len(sig.wav), np.float32))
        r["attr"] = pm.original_frames(np.array(r["attr"]), name).tolist()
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
                    pm.randomised(model, variant.parts, variant.seed) if variant.parts else model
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


def run_maps(session: Session, cache, variants=VARIANTS) -> dict[str, list[float]]:
    from scripts.xai_v2.cache import weights_digest

    base = load_base(session)
    seconds: dict[str, list[float]] = {}
    original = weights_digest(base)
    for variant in variants:
        todo = [(t, k, m) for t in session.targets if t.subset or not variant.subset
                for k in (KINDS[:1] if variant.trained_head else KINDS) for m in variant.maps
                if map_key(t, k, variant.name, m) not in cache.data]  # fmt: skip
        if not todo:
            continue
        models = variant_models(session, base, variant)
        first = next(iter(models.values()))
        used = weights_digest(first.trunk)
        for n, (t, kind, name) in enumerate(todo, start=1):
            t0 = time.time()
            r = finite_map(session, models[session.fold(t), kind], t, name)
            seconds.setdefault(variant.name, []).append(time.time() - t0)
            cache.add(map_key(t, kind, variant.name, name), r)
            if n % 20 == 0 or n == len(todo):
                print(variant.name, n, "of", len(todo), flush=True)
        if weights_digest(first.trunk) != used or weights_digest(base) != original:
            raise SystemExit(f"{variant.name}: the weights changed during the run")
        cache.add(f"weights/{variant.name}", {"original": original, "used": used})
        del models, first
    return seconds


def run_faith(session: Session, maps, cache) -> None:
    from scripts.xai import perturbations as pt
    from scripts.xai_v2 import phase1_maps as pm

    base = load_base(session)
    models = variant_models(session, base, TRAINED)
    for n, t in enumerate(session.targets, start=1):
        sig = session.signal(t)
        for kind in KINDS:
            key = f"{t.key}/{kind}"
            record = maps.data.get(map_key(t, kind, "trained", "zero"))
            if key in cache.data:
                continue
            if record is None:
                raise SystemExit("Run the maps step first")
            if record["status"] != "ok":
                continue
            model = models[session.fold(t), kind]
            occ = pt.temporal_sliding_occlusion(model, sig.wav, sig.segments, t.idx)["attr_logit"]
            ig = np.array(record["attr"])
            sign = 1 if record["op2"] else -1
            cache.add(key, {
                "ig": pm.faithfulness(model, sig, t.idx, ig, sign),
                "occlusion": pm.faithfulness(model, sig, t.idx, occ, sign),
                "shifted": [pm.faithfulness(model, sig, t.idx, a, sign)
                            for a in pm.shifted(ig, t.key)],
                "occlusion_attr": occ.tolist(),
            })  # fmt: skip
        print("faith", n, "of", len(session.targets), flush=True)


def run_recheck(session: Session, cache) -> None:
    """Run it in a new process after `maps`: 5% of the maps must come out the same."""
    keys = sorted(k for k in cache.data if not k.startswith("weights/"))
    rng = np.random.default_rng(ps.SEED)
    chosen = set(rng.choice(keys, max(1, round(0.05 * len(keys))), replace=False).tolist())
    base = load_base(session)
    cosines: dict[str, float] = {}
    for variant in VARIANTS:
        todo = [(t, k, m, key) for t in session.targets for k in KINDS for m in variant.maps
                if (key := map_key(t, k, variant.name, m)) in chosen]  # fmt: skip
        if not todo:
            continue
        models = variant_models(session, base, variant)
        for t, kind, name, key in todo:
            a = np.array(cache.data[key]["attr"], float)
            b = np.array(make_map(session, models[session.fold(t), kind], t, name)["attr"], float)
            norm = float(np.linalg.norm(a) * np.linalg.norm(b))
            cosines[key] = float(a @ b) / norm if norm else float(np.array_equal(a, b))
        del models
    bad = [k for k, v in cosines.items() if not v >= 0.999]
    write_json(RESULTS / "recheck.json", {
        "n": len(cosines), "n_of": len(keys), "device": session.device,
        "min_cosine": min(cosines.values()), "n_below_0.999": len(bad)})  # fmt: skip
    if bad:
        raise SystemExit(f"{len(bad)} maps differ, e.g. {bad[:3]}. Do not aggregate.")


def run_pilot(session: Session, cache) -> None:
    from scripts.xai_v2.cache import weights_digest

    seconds = run_maps(session, cache)
    if not seconds:
        raise SystemExit("All pilot maps exist already; delete pilot.jsonl to time them again")
    n_all = sum(2 * len(s) for s in session.sample.values())
    per_speaker = Counter(r[0] for r in session.sample["epadb"])
    n_subset = sum(2 * min(SUBSET_UTTERANCES, n) for n in per_speaker.values())
    rows, hours = {}, 0.0
    for v in VARIANTS:
        n = (n_subset if v.subset else n_all) * len(v.maps) * (1 if v.trained_head else 2)
        mean = float(np.mean(seconds[v.name]))
        rows[v.name] = {"seconds_per_map": mean, "planned_maps": n, "hours": n * mean / 3600}
        hours += n * mean / 3600
    model = next(iter(variant_models(session, load_base(session), TRAINED).values()))
    t0 = time.time()
    for _ in range(3):
        weights_digest(model.trunk)
    status = Counter(r["status"] for k, r in cache.data.items() if not k.startswith("weights/"))
    write_json(RESULTS / f"pilot_{session.device}.json", {
        "device": session.device, "targets": len(session.targets), "variants": rows,
        "expected_hours_of_maps": hours, "status": status,
        "weights_digest_seconds": (time.time() - t0) / 3})  # fmt: skip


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
        import torch

        torch.set_num_threads(4)
        ph.run_heads(rd, root, WORK / "heads", ("epadb", *rd.VN))
        return
    import torch

    if a.device == "cuda" and a.step != "aggregate":
        if not torch.cuda.is_available():
            raise SystemExit("No CUDA device")
        torch.cuda.set_per_process_memory_fraction(0.65)  # as v1: more spills into shared memory
    session = Session(root, a.device, pilot=a.step == "pilot")
    try:
        if a.step == "pilot":
            run_pilot(session, session.open_cache("pilot"))
        elif a.step == "maps":
            run_maps(session, session.open_cache("maps"))
        elif a.step == "faith":
            run_faith(session, session.open_cache("maps"), session.open_cache("faith"))
        elif a.step == "recheck":
            run_recheck(session, session.open_cache("maps"))
        else:
            from scripts.xai_v2 import phase1_stats as st

            st.aggregate(session, session.open_cache("maps"), session.open_cache("faith"),
                         WORK / "heads", RESULTS)  # fmt: skip
    except torch.AcceleratorError as exc:
        print("GPU fault:", str(exc).splitlines()[0], flush=True)
        sys.exit(GPU_FAULT)


if __name__ == "__main__":
    main()

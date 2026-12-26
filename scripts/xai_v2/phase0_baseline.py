"""Phase 0: check the frozen v1 audit without changing it. Old artifacts are only read.

python scripts/xai_v2/phase0_baseline.py aggregate --data-root D:/Project/ASA-platform
python scripts/xai_v2/phase0_baseline.py cpu       --data-root D:/Project/ASA-platform
python scripts/xai_v2/phase0_baseline.py veto      --data-root D:/Project/ASA-platform
python scripts/xai_v2/phase0_baseline.py manifest  --data-root D:/Project/ASA-platform

aggregate  recompute the published summary and CSVs from the cached per-target records and compare
cpu        rerun a small, fixed set of utterances and IG maps on the CPU, compare with the cache
veto       find the cause of the few 7c19bf8 decisions that differ from the published ones
manifest   hashes, versions, inputs and test results -> phase_0_manifest.json

--data-root is the checkout that holds the untracked .tmp/, data/ and local-models/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
BASELINE = "dfc58afaba237b0982ab458fc38588a75854335e"
V1_RESULTS = "docs/reports/xai_audit/results"
V1_CACHE = ".tmp/xai/cache/c4c9a9fc91"
OUT = REPO / "results/xai_faithfulness_v2"


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                          check=True, encoding="utf-8").stdout  # fmt: skip


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    print("wrote", path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as s:
        while chunk := s.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def frozen_runner(root: Path, scratch: Path):
    """The v1 module with its inputs taken from `root` and its outputs sent to `scratch`."""
    from scripts.xai import run_xai_demo as rd

    changed = git("diff", "--name-only", BASELINE, "--", "scripts/xai", V1_RESULTS)
    if changed.strip():
        raise SystemExit(f"The v1 audit was edited in this checkout:\n{changed}")
    old = rd.REPO

    def move(p: Path) -> Path:
        return root / p.relative_to(old) if p.is_relative_to(old) else p

    for name in ("HEADS", "TIER2", "EPADB_CAL", "XLSR", "VN_M2", "VN_WAV", "EPADB_M2", "MANIFEST",
                 "LOSO"):  # fmt: skip
        setattr(rd, name, move(getattr(rd, name)))
    rd.PUBLISHED = {k: move(p) for k, p in rd.PUBLISHED.items()}
    rd.CACHE = scratch
    rd.rel = lambda p: p.relative_to(root).as_posix() if p.is_relative_to(root) else p.as_posix()
    return rd


def as_in_the_published_run(path: Path, data: bytes) -> bytes:
    """v1 hashes the raw bytes of its code. In the checkout of the published run perturbations.py
    had CRLF line ends and the other hashed files LF."""
    data = data.replace(b"\r\n", b"\n")
    return data.replace(b"\n", b"\r\n") if path.name == "perturbations.py" else data


def context(rd, root: Path, scratch: Path) -> tuple[dict, dict]:
    """v1's context with v1's cached records. Stops unless this code, the DirectMD heads, Platt
    parameters and donor audio give a fingerprint that the cache was labelled with."""
    args = argparse.Namespace(corpus=list(rd.CORPORA), models=list(rd.MODELS), max_samples=60,
                              device="cpu", out=scratch / "out", limit_utts=None)  # fmt: skip
    read, code = Path.read_bytes, REPO / "scripts/xai"
    Path.read_bytes = lambda p: (  # type: ignore[assignment, method-assign]
        as_in_the_published_run(p, read(p)) if p.parent == code else read(p)
    )
    try:
        ctx = rd.make_context(args)
    finally:
        Path.read_bytes = read  # type: ignore[method-assign]
    cache = root / V1_CACHE
    info: dict = {"fingerprint": ctx["deep"].fp}
    for key, name in (("deep", "deep"), ("pop", "population")):
        by_fp: dict = {}
        for line in (cache / f"{name}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            by_fp.setdefault(r["fp"], {})[r["key"]] = r["value"]
        if ctx[key].fp not in by_fp:
            raise SystemExit(f"{name}: no record with fingerprint {ctx[key].fp}: {sorted(by_fp)}")
        ctx[key].data = by_fp[ctx[key].fp]
        info[name] = {
            "n": len(ctx[key].data), "fingerprints": sorted(by_fp),
            "same_values_under_every_fingerprint": all(v == ctx[key].data for v in by_fp.values()),
        }  # fmt: skip
    ctx["check_file"] = cache / f"self_check_{info['fingerprint'][:10]}_60.json"
    return ctx, info


def differences(a, b, path: str = "") -> list[tuple[str, float]]:
    """(path, absolute difference) of every unequal leaf; inf = different type, text or shape."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [(f"{path}.{k}", math.inf) for k in a.keys() ^ b.keys()]
        return out + [
            d for k in a.keys() & b.keys() for d in differences(a[k], b[k], f"{path}.{k}")
        ]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        pairs = enumerate(zip(a, b, strict=True))
        return [d for i, (x, y) in pairs for d in differences(x, y, f"{path}[{i}]")]
    if a == b:
        return []
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b)):
        return [(path, abs(a - b))]
    return [(path, math.inf)]


def run_aggregate(root: Path, scratch: Path) -> None:
    rd = frozen_runner(root, scratch)
    ctx, info = context(rd, root, scratch)
    print(info, flush=True)
    rd.aggregate(ctx)
    new = scratch / "out/results"
    old = json.loads(git("show", f"{BASELINE}:{V1_RESULTS}/xai_audit_summary.json"))
    got = json.loads((new / "xai_audit_summary.json").read_text(encoding="utf-8"))
    report: dict = {"cache": info, "sections": {}, "csv": {}}
    for k in sorted(old.keys() | got.keys()):
        d = differences(old.get(k), got.get(k))
        report["sections"][k] = {
            "n_different": len(d), "examples": [p for p, _ in d[:8]],
            "max_abs_difference": max((v for _, v in d if math.isfinite(v)), default=0.0),
            "n_not_comparable": sum(math.isinf(v) for _, v in d)}  # fmt: skip
    for name in ("per_phoneme_audit.csv", "population_silence_swap.csv"):
        a = list(csv.reader(io.StringIO(git("show", f"{BASELINE}:{V1_RESULTS}/{name}"))))
        b = list(csv.reader((new / name).open(encoding="utf-8", newline="")))
        report["csv"][name] = {"rows": len(a), "identical": a == b}
    write_json(OUT / "phase_0/aggregate_check.json", report)
    print(json.dumps({k: v["n_different"] for k, v in report["sections"].items()}), report["csv"])


def cpu_trunk(path: Path):
    """v1's XLSRTrunk on the CPU with 18 layers only, weights mapped from disk to save RAM."""
    import torch
    from transformers import AutoConfig, Wav2Vec2Model

    from scripts.xai.adapters import XLSRTrunk

    config = AutoConfig.from_pretrained(str(path), local_files_only=True)
    config.num_hidden_layers = 18
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        encoder = Wav2Vec2Model(config)
    state = torch.load(path / "pytorch_model.bin", mmap=True, weights_only=True, map_location="cpu")
    state = {k.removeprefix("wav2vec2."): v for k, v in state.items()}
    # old names of the weight-normalised positional convolution
    for old, new in (("weight_g", "parametrizations.weight.original0"),
                     ("weight_v", "parametrizations.weight.original1")):  # fmt: skip
        key = f"encoder.pos_conv_embed.conv.{old}"
        if key in state:
            state[f"encoder.pos_conv_embed.conv.{new}"] = state.pop(key)
    missing, _ = encoder.load_state_dict(state, strict=False, assign=True)
    if set(missing) - {"masked_spec_embed"}:
        raise SystemExit(f"Weights missing from the encoder file: {missing[:5]}")
    if any(p.is_meta for n, p in encoder.named_parameters() if n != "masked_spec_embed"):
        raise SystemExit("Some encoder weights were not loaded")
    encoder.masked_spec_embed = None
    return XLSRTrunk(encoder, device="cpu")


def run_cpu(root: Path, scratch: Path, n_utts: int, n_ig: int) -> None:
    """Per corpus: `n_utts` utterances spread evenly (clean and same_native scores of every gold
    phone) and the IG maps of the `n_ig` shortest deep targets. Not a random sample."""
    import numpy as np
    import torch

    from scripts.xai import attributions as at
    from scripts.xai.adapters import XLSRTrunk
    from scripts.xai.perturbations import silence_swap_waves

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    rd = frozen_runner(root, scratch)
    ctx, info = context(rd, root, scratch)
    trunk = cpu_trunk(rd.XLSR)
    XLSRTrunk.load = classmethod(lambda cls, path, device="cpu": trunk)  # type: ignore[assignment]
    models = rd.load_models(list(rd.CORPORA), list(rd.MODELS), "cpu")
    res: dict = {"cache": info, "device": "cpu", "torch": torch.__version__, "scores": {}, "ig": []}
    for corpus in rd.CORPORA:
        rows: dict = {(m, c): [] for m in rd.MODELS for c in ("orig", "same_native")}
        utts = rd.spread(ctx["utts"][corpus], n_utts)
        for u in utts:
            wav = u.wave()
            swap = silence_swap_waves(wav, u.segments, u.silences, rd.donor_for(ctx, u, "same"))
            for m in rd.MODELS:
                out = models[rd.fold_of(corpus, u.speaker), m].predict_all(
                    np.stack([wav, swap]), u.segments)  # fmt: skip
                for j, c in enumerate(("orig", "same_native")):
                    old = ctx["pop"].data[u.sid][m][c]
                    rows[m, c] += [
                        (abs(out["logit"][j, i] - rd.num(old["logit"][i])),
                         bool(out["decision_op1"][j, i]) == bool(old["op1"][i]),
                         bool(out["decision_op2"][j, i]) == bool(old["op2"][i]))
                        for i in sorted(u.phones)]  # fmt: skip
            print(corpus, "utterance done", flush=True)
        for (m, c), v in rows.items():
            d = np.array([x[0] for x in v], float)
            res["scores"][f"{corpus}/{m}/{c}"] = {
                "n_utterances": len(utts), "n_phones": len(v),
                "n_scored": int(np.isfinite(d).sum()),
                "max_abs_logit_diff": float(np.nanmax(d)),
                "median_abs_logit_diff": float(np.nanmedian(d)),
                "decision_agreement_op1": float(np.mean([x[1] for x in v])),
                "decision_agreement_op2": float(np.mean([x[2] for x in v]))}  # fmt: skip
        targets = sorted(ctx["targets"][corpus], key=lambda t: t["utt"].wav_path.stat().st_size)
        for t in targets[:n_ig]:
            u, i = t["utt"], t["idx"]
            for m in rd.MODELS:
                old = ctx["deep"].data[f"{rd.target_key(t)}:{m}"]
                new = at.integrated_gradients_frames(
                    models[rd.fold_of(corpus, u.speaker), m], u.wave(), u.segments, i
                )
                a, b = np.array(old["attr"]["ig_zero"]), new["attr"]
                res["ig"].append({
                    "corpus": corpus, "model": m, "frames": len(a),
                    "cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
                    "max_abs_diff_over_max_abs": float(np.abs(a - b).max() / np.abs(a).max()),
                    "completeness_error": [old["ig_info"]["zero"]["completeness_error"],
                                           new["completeness_error"]],
                    "steps_used": [old["ig_info"]["zero"]["steps_used"], new["steps_used"]],
                })  # fmt: skip
                print("ig", res["ig"][-1], flush=True)
    write_json(OUT / "phase_0/cpu_parity.json", res)


def run_veto(root: Path, scratch: Path) -> None:
    """L2-ARCTIC decisions of 7c19bf8 from the stored layer-18 features. v1 gives the decoded
    tokens centre-only times; M3 exports them with the frames' full receptive field."""
    import numpy as np
    import torch

    rd = frozen_runner(root, scratch)  # also puts the M3 and M4 sources on sys.path
    import ablate_single_encoder as ab

    from asa_m4.schemas.calibration import CalibrationArtifact
    from scripts.xai import adapters as ad

    dirs = [root / d.relative_to(ab.REPO) for d in ab.VN_FEATS]
    file_of = {f.stem: f for d in reversed(dirs) for f in d.rglob("*.npz")}
    timing, systems = ad.FrameTiming, {}
    n, n_veto = 0, 0
    differ = {f"{k}_{op}": 0 for k in ("centres", "receptive_field") for op in ("OP1", "OP2")}
    for fold in rd.VN:
        head = ad.load_linear_head(rd.linear_checkpoint(fold))
        arts = {op: CalibrationArtifact.from_dict(json.loads(rd.op_artifact(fold, op).read_text(
            encoding="utf-8"))) for op in ("OP1", "OP2")}  # fmt: skip
        systems[fold] = head, arts
    for u in rd.load_utts("l2arctic"):
        head, arts = systems[u.speaker]
        with np.load(file_of[u.sid]) as z:
            h = torch.from_numpy(np.asarray(z["features"], np.float32))
            starts = np.asarray(z["frame_start_seconds"], float)
            ends = np.asarray(z["frame_end_seconds"], float)
        with torch.no_grad():
            p = torch.softmax(head.classify_hidden_states(h[None]), -1)[0].numpy().astype(float)
        margin = ad.MDDExplainableModel._margins(p[None], u.segments)[0]
        veto = {"centres": ad.MDDExplainableModel._matched(p, u.segments)}
        ad.FrameTiming = lambda *a, s=starts, e=ends: timing("intervals", s, e, (s + e) / 2)
        try:
            veto["receptive_field"] = ad.MDDExplainableModel._matched(p, u.segments)
        finally:
            ad.FrameTiming = timing
        n_veto += int((veto["centres"] != veto["receptive_field"]).sum())
        for i, ph in u.phones.items():
            n += 1
            for op, art in arts.items():
                error = bool(np.isfinite(margin[i])) and art.verdict(
                    u.segments[i].phone, float(margin[i])).verdict == "error"  # fmt: skip
                for k, v in veto.items():
                    differ[f"{k}_{op}"] += (error and not v[i]) != ph["linear_l18"][op]
    write_json(OUT / "phase_0/veto_timing.json", {
        "corpus": "l2arctic", "model": "7c19bf8", "n_phones": n, "n_veto_changed": n_veto,
        "decisions_different_from_published": differ})  # fmt: skip


def junit(path: Path) -> dict:
    suite = next(ET.parse(path).getroot().iter("testsuite"))  # noqa: S314 - own pytest output
    n = {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    bad = [f"{c.get('classname')}::{c.get('name')}" for c in suite.iter("testcase")
           if c.find("failure") is not None or c.find("error") is not None]  # fmt: skip
    reasons: dict = {}
    for s in suite.iter("skipped"):
        reasons[s.get("message", "")] = reasons.get(s.get("message", ""), 0) + 1
    passed = n["tests"] - n["failures"] - n["errors"] - n["skipped"]
    return {"passed": passed, **n, "seconds": float(suite.get("time", 0)), "not_passing": bad,
            "skip_reasons": reasons}  # fmt: skip


def run_manifest(root: Path, tests: Path | None) -> None:
    v1 = json.loads(git("show", f"{BASELINE}:{V1_RESULTS}/xai_audit_summary.json"))["meta"]
    ckpt = {}
    for fold, items in v1["checkpoints"].items():
        for kind, e in items.items():
            p = Path(e["path"]) if Path(e["path"]).is_absolute() else root / e["path"]
            now = sha256(p) if p.is_file() else None
            ckpt[f"{fold}/{kind}"] = {"path": e["path"], "sha256": now,
                                      "matches_v1": now == e["sha256"]}  # fmt: skip

    def tree(rel: str, pattern: str) -> dict:
        """One hash over the sorted (name, content hash) list; no file names are published."""
        files = sorted((root / rel).glob(pattern))
        lines = "".join(f"{f.name} {sha256(f)}\n" for f in files)
        return {"path": rel, "files": len(files), "bytes": sum(f.stat().st_size for f in files),
                "sha256_of_listing": hashlib.sha256(lines.encode()).hexdigest()}  # fmt: skip

    single = ("local-models/m3/models/xls-r-300m/pytorch_model.bin",
              "local-models/m3/models/xls-r-300m/config.json",
              "data/manifests/multi_dataset/unified_manifest.csv", ".tmp/xai/directmd/platt.json",
              f"{V1_CACHE}/deep.jsonl", f"{V1_CACHE}/population.jsonl")  # fmt: skip
    packages = ("torch", "transformers", "numpy", "scipy", "captum", "librosa", "soundfile",
                "matplotlib", "pytest")  # fmt: skip
    tracked = git("ls-tree", "-r", BASELINE, "--", "scripts/xai", "docs/reports/xai_audit")
    write_json(OUT / "phase_0_manifest.json", {
        "phase": 0,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "baseline_branch": "feat/xai-faithfulness-audit",
        "baseline_commit": BASELINE,
        "audit_branch_now": git("rev-parse", "origin/feat/xai-faithfulness-audit").strip(),
        "development_branch": git("branch", "--show-current").strip(),
        "code_commit": git("rev-parse", "HEAD").strip(),
        "uncommitted_files": git("status", "--porcelain").splitlines(),
        "v1_run_recorded_commit": v1["git_commit"],
        "seed": v1["seed"],
        "environment": {"python": platform.python_version(), "os": platform.platform(),
                        **{p: metadata.version(p) for p in packages}},
        "v1_environment": v1["versions"],
        "checkpoints": ckpt,
        "inputs": {
            "files": {f: {"sha256": sha256(root / f), "bytes": (root / f).stat().st_size}
                      for f in single},
            "trees": [tree(".tmp/v3/vn600/m2_json600", "*.json"),
                      tree(".tmp/v3/vn600/canonical", "*.wav"),
                      tree(".tmp/multidataset/m2/json_merged", "*.json")]},
        "v1_snapshot": {line.split("\t")[1]: line.split()[2] for line in tracked.splitlines()},
        "tests": {p.stem: junit(p) for p in sorted(tests.glob("*.xml"))} if tests else None,
        "commands": __doc__.splitlines()[2:6] if __doc__ else [],
    })  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("step", choices=("aggregate", "cpu", "veto", "manifest"))
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--scratch", type=Path, default=REPO / ".tmp/xai_v2/phase0")
    p.add_argument("--utterances", type=int, default=8, help="cpu: per corpus")
    p.add_argument("--ig-targets", type=int, default=2, help="cpu: per corpus")
    p.add_argument("--tests", type=Path, default=None, help="manifest: folder of junit XML files")
    a = p.parse_args()
    root, scratch = a.data_root.resolve(), a.scratch.resolve()
    if a.step == "aggregate":
        run_aggregate(root, scratch)
    elif a.step == "cpu":
        run_cpu(root, scratch, a.utterances, a.ig_targets)
    elif a.step == "veto":
        run_veto(root, scratch)
    else:
        run_manifest(root, a.tests)


if __name__ == "__main__":
    main()

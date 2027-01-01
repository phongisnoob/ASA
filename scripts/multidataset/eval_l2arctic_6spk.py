"""Standard 6-speaker L2-ARCTIC test (NJS, TLV, TNI, TXHC, YKWK, ZHAA) for Paper 1 (WS1).

    python scripts/multidataset/eval_l2arctic_6spk.py split
    python scripts/multidataset/eval_l2arctic_6spk.py score OUT/7c19bf8_fold4 --preset 7c19bf8_fold4
    python scripts/multidataset/eval_l2arctic_6spk.py score OUT/<name> \\
        --checkpoint seed42=RUN/seed_42/best.pt --artifacts seed42=ART/seed_42 ...
    python scripts/multidataset/eval_l2arctic_6spk.py report OUT/report --system NAME=OUT/<name> ...

split   Writes data/splits/l2arctic_6spk_standard.json. Test = the 6 speakers used by Peng et al.
        (2021) and later L2-ARCTIC MDD work. The other 18 speakers: M3 validation = LXC, YDCK (as
        joint_full); M4 calibration = one speaker per L1, the lowest sha256("asa-paper1-l2arctic-
        6spk-v1:<speaker>") among that L1's remaining speakers; M3 train = the other 10. Profile
        `m3_train_epadb_cal` (M3 train = the 16 non-validation speakers, M4 calibrated on EpaDB dev)
        is listed for runs that want every L2-ARCTIC speaker in M3 training. audit_leakage.py
        --split-json checks the roles.
score   M3 posteriors -> M4 (each head's own OP1/OP2 artifacts) on the test utterances, written in
        the rescore format (tier2_produce.py). Every checkpoint's train/validation speakers are
        read from the checkpoint and the run is refused if any test speaker is among them.
        Test utterances: the verified rows (manual L2-ARCTIC annotation, no `*`/err label) of the
        6 speakers in training/joint_full_split.csv that have an M2 alignment (662 of the
        standard 900: the label audit drops 233 utterances whole and M2 skips 5 for OOV words;
        l2arctic_6spk_standard_inventory.py lists each one). --standard-900 DIR adds those 238
        (l2arctic_6spk_masked.py prepare DIR) with uncertain phones left unscored.
        Preset `7c19bf8_fold4`: the 3 LOSO checkpoints that held TLV out (trained on HQTV, PNV,
        THV only), each with its saved VN-dev artifacts. No other existing checkpoint is leak-free
        here: every Stage-1, joint, Zero-VN, VN-Adapted and l2arctic_all run trained on the 5
        non-VN test speakers, and 7c19bf8 folds 1-3 trained on TLV.
fit-linear  Trains the 7c19bf8 architecture (parameter-free LayerNorm + linear CTC head on frozen
        XLS-R layer-18 features) on the split's M3 train speakers, picks the epoch with the best
        validation PER (LXC, YDCK), then fits OP1/OP2 `auto` calibration on the M4-calibration
        speakers (fit_disjoint_calibration refuses training or test speakers). Writes
        OUT/seed_<s>/{best.pt, OP1_auto.json, OP2_auto.json}; score with --checkpoint/--artifacts.
training-split  For the Colab fine-tuned runs: stage1_split.csv without the test and M4-calibration
        speakers (EpaDB / Buckeye rows kept), and export_sets.csv rows for those speakers.
select-npz  Pre-registered checkpoint choice for those runs (score_finetuned_m4.pick_checkpoint:
        EpaDB dev PER within +0.5 of the best, then highest dev ROC-AUC, then T on EpaDB dev);
        writes OUT/selection.json and prints the --run specs for score-npz.
score-npz  A fine-tuned run's exported log-probs (<run>/export/epoch_XX/l2arctic_6spk.npz) at
        temperature T: calibration fitted on the M4-calibration speakers, then scored as above.
report  Canonical-only MDD (Leung et al., 2019: precision, recall, F1, FRR, FAR), PER (greedy CTC,
        silences stripped as Yang et al., 2022), selective F1 / coverage / FRR at OP1 and OP2, ECE,
        gap-level insertion (ROC-AUC, PR-AUC, forced and exact F1) when gaps.csv is present, for
        all speakers and per speaker / L1. 95% CIs: utterance bootstrap stratified by speaker
        (B = 1000, paired across systems); `--mode cluster` resamples the 6 speakers instead.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m3/src"),
                str(REPO / "modules/m4/src")]  # fmt: skip
import tier2_metrics as tm  # noqa: E402
import tier2_report as tr  # noqa: E402

SPLIT = REPO / "data/splits/l2arctic_6spk_standard.json"
TEST = {"NJS": "Spanish", "TLV": "Vietnamese", "TNI": "Hindi", "TXHC": "Mandarin",
        "YKWK": "Korean", "ZHAA": "Arabic"}  # fmt: skip
VALIDATION = ("LXC", "YDCK")
SALT = "asa-paper1-l2arctic-6spk-v1"
JOINT = REPO / "data/manifests/multi_dataset/training/joint_full_split.csv"
M2_DIRS = (REPO / ".tmp/external_l2arctic/m2_alignment/json", REPO / ".tmp/v3/vn600/m2_json600")
LOSO_RUNS = REPO / ".tmp/m3_loso_layernorm_20261210/runs"
LOSO_ARTIFACTS = REPO / ".tmp/m4_loso_layernorm_results/artifacts"


def l1_of_speakers(manifest: Path) -> dict[str, str]:
    with manifest.open(encoding="utf-8") as s:
        return {r["speaker_id"]: r["l1"] for r in csv.DictReader(s) if r["dataset"] == "l2arctic"}


def make_split(l1: dict[str, str]) -> dict:
    assert set(TEST) <= set(l1) and len(l1) == 24, sorted(l1)
    rest = sorted(set(l1) - set(TEST))
    pool: dict[str, list[str]] = {}
    for s in rest:
        if s not in VALIDATION:
            pool.setdefault(l1[s], []).append(s)
    cal = sorted(min(v, key=lambda s: hashlib.sha256(f"{SALT}:{s}".encode()).hexdigest())
                 for v in pool.values())  # fmt: skip
    train = sorted(set(rest) - set(cal) - set(VALIDATION))
    return {
        "name": "l2arctic_6spk_standard",
        "version": 1,
        "rule": f"test fixed; M4 calibration = per L1 min sha256('{SALT}:<speaker>') outside "
        "LXC/YDCK; M3 validation = LXC, YDCK; M3 train = rest",
        "test": TEST,
        "m3_train": train,
        "m3_validation": list(VALIDATION),
        "m4_calibration": cal,
        "profiles": {
            "default": {"m3_train": train, "m3_validation": list(VALIDATION),
                        "m4_calibration": cal},
            "m3_train_epadb_cal": {"m3_train": sorted(train + cal),
                                   "m3_validation": list(VALIDATION),
                                   "m4_calibration": ["epadb:m4_calibration_dev"]},
        },  # fmt: skip
        "l1": {s: l1[s] for s in sorted(l1)},
        "standard_test_utterances": 900,
        "leak_free_existing_checkpoints": ["7c19bf8 fold_4 (held out TLV), seeds 42/52/62"],
    }


MASK = "<unk>"  # an annotation label the audit rejects (l2arctic_6spk_masked.py)


def test_utterances(standard_900: Path | None = None) -> tuple[list, dict]:
    """The scored test set; with `standard_900` (l2arctic_6spk_masked.py prepare OUT) also the
    238 utterances it completes, read from OUT's M2 alignments and layer-18 features."""
    import tier2_produce as tp

    from asa_m4.adapters.m2_adapter import load_m2

    with JOINT.open(encoding="utf-8") as s:
        rows = [r for r in csv.DictReader(s) if r["speaker_id"] in TEST]
    utts: list = []
    skipped: Counter[str] = Counter()
    for r in rows:
        sid = r["sample_id"]
        path = next((d / f"{sid}.json" for d in M2_DIRS if (d / f"{sid}.json").is_file()), None)
        if path is None:
            skipped["no_m2_alignment"] += 1
            continue
        m2 = load_m2(path)
        if m2.audio_sha256 != r["audio_sha256"]:
            skipped["m2_audio_sha_mismatch"] += 1
            continue
        utts.append(tp.Utterance(sid, r["speaker_id"], TEST[r["speaker_id"]], m2,
                                 json.loads(r["phone_labels"]), r["audio_path"],
                                 r["audio_sha256"],
                                 REPO / r["feature_cache_dir"] / f"{sid}.npz"))  # fmt: skip
    info = {"verified_rows": len(rows), "scored": len(utts), "skipped": dict(skipped)}
    if standard_900 is None:
        return utts, info
    known = {u.sample_id for u in utts}
    with (standard_900 / "masked_manifest.csv").open(encoding="utf-8") as s:
        extra = [r for r in csv.DictReader(s) if r["sample_id"] not in known]
    for r in extra:
        sid = r["sample_id"]
        m2 = load_m2(standard_900 / "m2_alignment" / "json" / f"{sid}.json")
        if m2.audio_sha256 != r["audio_sha256"]:
            raise SystemExit(f"{sid}: M2 alignment is not of the prepared canonical audio")
        utts.append(tp.Utterance(sid, r["speaker_id"], TEST[r["speaker_id"]], m2,
                                 json.loads(r["phone_labels"]), r["audio_path"],
                                 r["audio_sha256"],
                                 standard_900 / "features_layer_18" / f"{sid}.npz"))  # fmt: skip
    info.update(standard_900_added=len(extra), scored=len(utts),
                with_masked_phones=sum(MASK in u.phones for u in utts))
    return utts, info


def drop_masked(rows: dict[str, list[dict]], utts: list) -> dict:
    """Leave `<unk>` phones unscored: their MDD rows and insertion gaps, and PER of utterances
    that contain one (their reference phone sequence is incomplete)."""
    masked = {u.sample_id for u in utts if MASK in u.phones}
    before = {k: len(v) for k, v in rows.items()}
    rows["phones"] = [r for r in rows["phones"] if r.get("realized_phone") != MASK]
    rows["gaps"] = [r for r in rows["gaps"] if MASK not in r.get("realized", "").split("|")]
    rows["per_counts"] = [r for r in rows["per_counts"] if r["sample_id"] not in masked]
    return {"rows_dropped": {k: before[k] - len(rows[k]) for k in rows},
            "utterances_without_per": len(masked)}


def load_heads(specs: list[str], art_specs: list[str], preset: str | None,
               test_speakers: set[str] | None = None) -> list[dict]:
    """Refuses a checkpoint or calibration that saw `test_speakers` (default: the 6 test)."""
    import tier2_produce as tp

    from asa_m3.audio_dataset import sha256_file
    from asa_m3.checkpoint_io import load_checkpoint_safely
    from asa_m4.evaluation.loso_runner import CHECKPOINT_SHA256
    from asa_m4.schemas.calibration import CalibrationArtifact

    if preset == "7c19bf8_fold4":
        specs = [f"{sd}={LOSO_RUNS / 'fold_4' / f'seed_{sd}' / 'best.pt'}" for sd in (42, 52, 62)]
        art_specs = [f"{sd}={LOSO_ARTIFACTS / 'TLV' / f'seed_{sd}'}" for sd in (42, 52, 62)]
    arts = dict(a.split("=", 1) for a in art_specs)
    heads = []
    for spec in specs:
        key, path = spec.split("=", 1)
        seed = int("".join(c for c in key if c.isdigit()))
        ckpt = Path(path)
        sha = sha256_file(ckpt)
        if preset == "7c19bf8_fold4":
            assert sha == CHECKPOINT_SHA256[("TLV", seed)], ckpt
        state = load_checkpoint_safely(ckpt)
        seen = tp.training_speakers(state)
        test = set(TEST) if test_speakers is None else test_speakers
        leak = sorted(seen & test)
        if leak:
            raise SystemExit(f"{ckpt}: trained on test speakers {leak}; refused")
        artifacts = {op: CalibrationArtifact.load(Path(arts[key]) / f"{op}_auto.json")
                     for op in ("OP1", "OP2")}  # fmt: skip
        for a in artifacts.values():
            assert a.development_data["m3_checkpoint_sha256"] == sha, (ckpt, "artifact mismatch")
            assert not set(a.development_data.get("speaker_ids", [])) & test, "cal leak"
        prov: dict[str, int | str] = {"checkpoint_seed": seed}
        if preset == "7c19bf8_fold4":
            prov.update(checkpoint_fold=4, held_out_speaker="TLV")
        heads.append({"name": key, "seed": seed, "sha": sha, "state": state,
                      "artifacts": artifacts, "provenance": prov,
                      "training_speakers": sorted(seen)})  # fmt: skip
    return heads


def split_roles() -> dict:
    return json.loads(SPLIT.read_text(encoding="utf-8"))


def speaker_utterances(speakers: set[str]) -> list:
    """Verified rows of `speakers` with an M2 alignment, as tier2_produce Utterances."""
    import tier2_produce as tp

    from asa_m4.adapters.m2_adapter import load_m2

    l1 = split_roles()["l1"]
    with JOINT.open(encoding="utf-8") as s:
        rows = [r for r in csv.DictReader(s) if r["speaker_id"] in speakers]
    out = []
    for r in rows:
        sid = r["sample_id"]
        path = next((d / f"{sid}.json" for d in M2_DIRS if (d / f"{sid}.json").is_file()), None)
        if path is None:
            continue
        m2 = load_m2(path)
        if m2.audio_sha256 == r["audio_sha256"]:
            out.append(tp.Utterance(sid, r["speaker_id"], l1[r["speaker_id"]], m2,
                                    json.loads(r["phone_labels"]), r["audio_path"],
                                    r["audio_sha256"],
                                    REPO / r["feature_cache_dir"] / f"{sid}.npz"))  # fmt: skip
    return out


def calibrate(head: dict, cal: list, train_speakers: set[str], out: Path, probs_of=None) -> dict:
    """OP1/OP2 `auto` artifacts of one head, fitted on the M4-calibration speakers."""
    from collections import Counter

    import run_m4_benchmarks as bench
    import tier2_produce as tp

    from asa_m3.export import export_m4
    from asa_m4.adapters.m3_adapter import load_m3
    from asa_m4.evaluation.disjoint_calibration import fit_disjoint_calibration

    rows, raw = [], {}
    for u in cal:
        probs, starts, ends = (probs_of(head, u) if probs_of
                               else tp.linear_head_probs(head["state"], u.features))  # fmt: skip
        paths = export_m4(u.sample_id, u.speaker, Path(u.audio_path), 16000, probs, starts, ends,
                          bench.M3_INVENTORY, out / "m3_cal", "asa-m3", tp.REVISION,
                          {"canonical_audio_sha256": u.audio_sha256,
                           "canonical_audio_path": u.audio_path, "m2_sample_id": u.sample_id,
                           "frame_centers_seconds": ((starts + ends) / 2).tolist()},
                          {"checkpoint_sha256": head["sha"], **head.get("provenance", {}),
                           "resolved_model_revision": tp.REVISION})  # fmt: skip
        m3 = load_m3(paths[0], paths[1], bench.CFG, bench.INVENTORY)
        raw[u.sample_id] = bench.analyze_loaded(u.m2, m3, bench.CFG, bench.INVENTORY)
        rows += bench.perceived_gold(u.sample_id, u.speaker, u.m2, u.phones, Counter())
    failures: dict[str, str] = {}
    arts = fit_disjoint_calibration(
        rows, raw, m3_training_speakers=train_speakers, test_speakers=set(TEST),
        inventory_info=bench.INVENTORY.describe(), seed=head["seed"], artifact_dir=out,
        dev_info={"m3_checkpoint_sha256": head["sha"],
                  **({"m3_temperature": head["temperature"]} if "temperature" in head else {}),
                  "speaker_ids": sorted({u.speaker for u in cal}),
                  "calibration_profile": "l2arctic_6spk_m4_calibration"},
        failures=failures)  # fmt: skip
    if failures:
        print("calibration failures", failures, flush=True)
    return arts


def fit_linear(out: Path, seeds: list[int], epochs: int) -> None:
    import torch
    import torch.nn.functional as F

    from asa_m3.audio_dataset import sha256_file
    from asa_m3.ctc import greedy_decode

    roles = split_roles()
    with JOINT.open(encoding="utf-8") as s:
        rows = list(csv.DictReader(s))
    data = {}
    for part, spk in (("train", roles["m3_train"]), ("validation", roles["m3_validation"])):
        items = []
        for r in rows:
            if r["dataset"] == "l2arctic" and r["speaker_id"] in spk:
                with np.load(REPO / r["feature_cache_dir"] / f"{r['sample_id']}.npz") as v:
                    x = torch.from_numpy(np.asarray(v["features"], np.float32))
                items.append((r["sample_id"], F.layer_norm(x, x.shape[-1:]),
                              torch.tensor(json.loads(r["phone_ids"]))))  # fmt: skip
        data[part] = items
    cal = speaker_utterances(set(roles["m4_calibration"]))
    for seed in seeds:
        torch.manual_seed(seed)
        head = torch.nn.Linear(data["train"][0][1].shape[1], 40)
        opt = torch.optim.Adam(head.parameters(), lr=1e-3)
        rng = np.random.default_rng(seed)
        best: tuple[float, int, dict | None] = (float("inf"), 0, None)
        for epoch in range(1, epochs + 1):
            for i in rng.permutation(len(data["train"])):
                _, x, y = data["train"][i]
                lp = F.log_softmax(head(x), -1)
                loss = F.ctc_loss(lp[:, None], y[None], torch.tensor([len(x)]),
                                  torch.tensor([len(y)]), blank=0, zero_infinity=True)  # fmt: skip
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.inference_mode():
                c = np.zeros(4)
                for _, x, y in data["validation"]:
                    hyp = greedy_decode(F.log_softmax(head(x), -1).numpy(), 0)[0]
                    c += (*tm.edit_counts(y.tolist(), hyp), len(y))
            per = float(100 * c[:3].sum() / c[3])
            print(f"seed {seed} epoch {epoch} val PER {per:.2f}", flush=True)
            if per < best[0]:
                best = (per, epoch, {k: v.clone() for k, v in head.state_dict().items()})
        d = out / f"seed_{seed}"
        d.mkdir(parents=True, exist_ok=True)
        state = {"config": {"model": {"normalize_hidden_states": True, "hidden_state_layer": 18}},
                 "head": best[2], "train_sample_ids": [i[0] for i in data["train"]],
                 "validation_sample_ids": [i[0] for i in data["validation"]],
                 "best_epoch": best[1], "validation_per": float(best[0]), "seed": seed,
                 "resolved_model_revision": "1a640f32ac3e39899438a2931f9924c02f080a54",
                 "split": "l2arctic_6spk_standard/default"}  # fmt: skip
        torch.save(state, d / "best.pt")
        head_spec = {"seed": seed, "sha": sha256_file(d / "best.pt"), "state": state,
                     "provenance": {"checkpoint_seed": seed}}  # fmt: skip
        train_spk = set(roles["m3_train"]) | set(roles["m3_validation"])
        calibrate(head_spec, cal, train_spk, d)
        print(json.dumps({"seed": seed, "best_epoch": best[1], "val_per": best[0]}), flush=True)


def training_split(stage1: Path, export_sets: Path, out: Path) -> None:
    roles = split_roles()
    drop = set(roles["test"]) | set(roles["m4_calibration"])
    with stage1.open(encoding="utf-8") as s:
        rows = list(csv.DictReader(s))
    keep = [r for r in rows if not (r.get("dataset") == "l2arctic" and r["speaker_id"] in drop)]
    tr.write_csv(out / "stage1_6spk_split.csv", keep)
    with JOINT.open(encoding="utf-8") as s:
        wanted = [r for r in csv.DictReader(s) if r["speaker_id"] in drop]
    exp = [{"set": "l2arctic_6spk", "sample_id": r["sample_id"], "speaker_id": r["speaker_id"],
            "wav": Path(r["audio_path"].replace("\\", "/")).name} for r in wanted]  # fmt: skip
    with export_sets.open(encoding="utf-8") as s:
        exp += [r for r in csv.DictReader(s) if r["set"] in ("epadb_dev", "epadb_test")]
    tr.write_csv(out / "export_sets_6spk.csv", exp)
    print(json.dumps({"rows_kept": len(keep), "rows_dropped": len(rows) - len(keep),
                      "export_rows": len(exp)}))  # fmt: skip


def npz_probs(head: dict, u) -> tuple:
    from asa_m4.acoustic.posterior_processor import apply_temperature

    lp = head["npz"][u.sample_id].astype(np.float64)
    probs = np.exp(apply_temperature(lp, head["temperature"]))
    starts = 0.02 * np.arange(len(probs))
    return probs, starts, starts + 0.025


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("split")
    sp.add_argument("--manifest", type=Path,
                    default=REPO / "data/manifests/multi_dataset/unified_manifest.csv")
    sp.add_argument("--out", type=Path, default=SPLIT)
    sc = sub.add_parser("score")
    sc.add_argument("out", type=Path)
    sc.add_argument("--preset", choices=("7c19bf8_fold4",))
    sc.add_argument("--checkpoint", action="append", default=[], metavar="seedN=BEST.pt")
    sc.add_argument("--artifacts", action="append", default=[], metavar="seedN=DIR")
    sc.add_argument("--standard-900", type=Path, metavar="DIR",
                    help="also score the utterances l2arctic_6spk_masked.py prepared in DIR")
    fl = sub.add_parser("fit-linear")
    fl.add_argument("out", type=Path)
    fl.add_argument("--seeds", default="42,52,62")
    fl.add_argument("--epochs", type=int, default=30)
    ts = sub.add_parser("training-split")
    ts.add_argument("stage1", type=Path)
    ts.add_argument("export_sets", type=Path)
    ts.add_argument("out", type=Path)
    se = sub.add_parser("select-npz")
    se.add_argument("runs_dir", type=Path)
    se.add_argument("out", type=Path)
    se.add_argument("--run", action="append", required=True, metavar="SEED=RUN_NAME")
    sn = sub.add_parser("score-npz")
    sn.add_argument("out", type=Path)
    sn.add_argument("--run", action="append", required=True,
                    metavar="SEED=RUN_DIR:EPOCH:T", help="e.g. 42=runs/espeak6_s42:12:1.5")
    sn.add_argument("--train-split", type=Path, required=True,
                    help="the run's training split (stage1_6spk_split.csv), for the leak check")
    sn.add_argument("--standard-900", type=Path, metavar="DIR",
                    help="also score the utterances l2arctic_6spk_masked.py prepared in DIR")
    rp = sub.add_parser("report")
    rp.add_argument("out", type=Path)
    rp.add_argument("--system", action="append", required=True, metavar="NAME=DIR")
    rp.add_argument("--mode", choices=("stratified", "cluster"), default="stratified")
    rp.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args()
    if a.cmd == "split":
        split = make_split(l1_of_speakers(a.manifest))
        a.out.write_text(json.dumps(split, indent=1) + "\n", encoding="utf-8")
        print(a.out, json.dumps({k: split[k] for k in ("m3_train", "m4_calibration")}))
    elif a.cmd == "score":
        import tier2_produce as tp

        if not a.preset and not a.checkpoint:
            p.error("give --preset or --checkpoint/--artifacts")
        heads = load_heads(a.checkpoint, a.artifacts, a.preset)
        utts, info = test_utterances(a.standard_900)
        rows = tp.score_heads(utts, heads, a.out / "work")
        if a.standard_900:
            info["masking"] = drop_masked(rows, utts)
        for name, r in rows.items():
            tr.write_csv(a.out / f"{name}.csv", r)
        info["heads"] = [{k: h[k] for k in ("name", "seed", "sha", "training_speakers")}
                         for h in heads]  # fmt: skip
        tr.dump(a.out / "meta.json", info)
        print(json.dumps(info))
    elif a.cmd == "fit-linear":
        fit_linear(a.out, [int(x) for x in a.seeds.split(",")], a.epochs)
    elif a.cmd == "training-split":
        training_split(a.stage1, a.export_sets, a.out)
    elif a.cmd == "select-npz":
        import os

        os.environ["ASA_V3_RUNS"] = str(a.runs_dir.resolve())
        import score_finetuned_m4 as sf

        src, picked = sf.Sources(), []
        for spec in a.run:
            seed, run = spec.split("=", 1)
            cands, pick, grid, fit = sf.pick_checkpoint(src, [run], a.out / "work")
            picked.append({"seed": int(seed), "run": run, "candidates": cands,
                           "picked": pick, "temperature_grid": grid,
                           "temperature": fit["temperature"]})  # fmt: skip
            print(f"--run {seed}={a.runs_dir / run}:{pick['epoch']}:{fit['temperature']}")
        tr.dump(a.out / "selection.json", {"runs": picked})
    elif a.cmd == "score-npz":
        import tier2_produce as tp

        with a.train_split.open(encoding="utf-8") as stream:
            seen = {r["speaker_id"] for r in csv.DictReader(stream)
                    if r["split"] in ("train", "validation")}  # fmt: skip
        if seen & (set(TEST) | set(split_roles()["m4_calibration"])):
            raise SystemExit(f"training split has held-out speakers: {sorted(seen & set(TEST))}")
        roles = split_roles()
        cal = speaker_utterances(set(roles["m4_calibration"]))
        utts, info = test_utterances(a.standard_900)
        heads = []
        for spec in a.run:
            seed, rest = spec.split("=", 1)
            run, epoch, temp = rest.rsplit(":", 2)
            folder = Path(run) / "export" / f"epoch_{int(epoch):02d}"
            sha = json.loads((Path(run) / "checkpoints_sha256.json").read_text())[
                f"epoch_{int(epoch):02d}.pt"]
            npz = dict(np.load(folder / "l2arctic_6spk.npz"))
            if a.standard_900:  # export_finetuned_local.py --sets l2arctic_6spk_std900
                extra = folder / "l2arctic_6spk_std900.npz"
                if not extra.is_file():
                    raise SystemExit(f"{extra} is missing: export the 238 utterances first")
                npz.update(np.load(extra))
            head = {"name": f"s{seed}", "seed": int(seed), "sha": sha, "temperature": float(temp),
                    "npz": npz,
                    "provenance": {"run": run, "epoch": int(epoch),
                                   "temperature": float(temp)}}  # fmt: skip
            head["artifacts"] = calibrate(head, cal, seen, a.out / f"cal_s{seed}", npz_probs)
            heads.append(head)
        rows = tp.score_heads(utts, heads, a.out / "work", probs_of=npz_probs)
        if a.standard_900:
            info["masking"] = drop_masked(rows, utts)
        for name, r in rows.items():
            tr.write_csv(a.out / f"{name}.csv", r)
        tr.dump(a.out / "meta.json", info)
    else:
        speaker = lambda s: s.split("_")[0]  # noqa: E731
        groups = {"speaker": speaker, "l1": lambda s: TEST.get(speaker(s), "?")}
        res = {}
        for spec in a.system:
            name, folder = spec.split("=", 1)
            res[name] = tr.evaluate_folder(Path(folder), speaker, groups, a.n_boot, mode=a.mode)
        tr.dump(a.out / "l2arctic_6spk.json", res)
        md = ("# L2-ARCTIC 6-speaker test (canonical-only MDD, Leung et al. 2019)\n\n"
              "Forced = uncertain counted as accepted; PER with silences stripped.\n\n"
              + tr.markdown(res))  # fmt: skip
        (a.out / "l2arctic_6spk.md").write_text(md, encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()

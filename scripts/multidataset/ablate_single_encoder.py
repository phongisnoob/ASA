"""Single-encoder ablation of Dual-Path for Paper 1 (WS4).

    python scripts/multidataset/ablate_single_encoder.py compute OUT --xlsr XLSR_DIR [--device cuda]
    python scripts/multidataset/ablate_single_encoder.py direct-md OUT
    python scripts/multidataset/ablate_single_encoder.py train-trunk OUT --pkg PKG --wav WAV \\
        --xlsr XLSR_DIR --seed 42           (GPU; notebooks/paper1_tier2_colab.ipynb)
    python scripts/multidataset/ablate_single_encoder.py report OUT --system NAME=RESCORE_DIR ...
    python scripts/multidataset/ablate_single_encoder.py --synthetic-smoke-test OUT

Systems compared on eval_600 (4-fold VN LOSO) and EpaDB test:
  7c19bf8              frozen XLS-R 300M, linear CTC head on layer 18 (1 backbone)
  Dual-Path            7c19bf8 detection + fine-tuned XLS-R (espeak init) diagnosis (2 backbones)
  SharedTrunkSplitTop  one XLS-R 300M: frozen CNN + layers 1-18 shared, the 7c19bf8 head on layer
                       18 (detection), layers 19-24 + a new head trained with entropy-regularised
                       CTC + L2-SP to the pretrained top (diagnosis); same Stage-1 split and
                       Zero-VN protocol as Dual-Path's diagnosis branch (asa_m3.single_encoder)
  DirectMDHead         binary per-phone classifier on frozen layer-18 features (Vidal et al.,
                       SLaTE 2023 style): mean+max pooled M2 segment + canonical-phone embedding
compute      parameters (total / trainable), peak memory (CUDA max allocated, or CPU RSS growth)
             and mean inference latency (ms/utterance) for 3 s and 10 s inputs, batch 1.
direct-md    LOSO on eval_600: for each held-out VN speaker and seed, train on the other three
             (BCE, positive weight = negatives/positives); EpaDB test: trained on EpaDB dev
             (M3-unseen). Three ways to set the operating points, all on training speakers only:
               direct_md            OP1 = F1-optimal, OP2 = FRR <= 5%, chosen in-sample on the
                                    head's own training data (optimistic; forced = selective)
               direct_md_oof        the same rules on speaker-grouped out-of-fold logits
                                    (leave-one-speaker-out over the 3 VN training speakers;
                                    5 speaker-grouped folds of EpaDB dev)
               direct_md_oof_m4cal  M4's own `auto` OP1/OP2 calibration (fit_calibration, LOSO
                                    protocol settings: grouped CV, tuned uncertain band) fitted
                                    on those out-of-fold logits: uncertain band, p_error, ECE
             The scored head is always the one trained on all training speakers. Rows in the
             rescore format; `log_margin` is minus the logit so ranking metrics read the same
             way as M4's.
train-trunk  Trains SharedTrunkSplitTop's diagnosis branch and exports [frames, 40] log-probs
             of export_sets.csv per epoch in colab_finetune_encoder.py's layout, so
             score_finetuned_m4.py select/score + build_dual_path.py (detection =
             baseline_7c19bf8) score it exactly like Dual-Path.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m3/src"),
                str(REPO / "modules/m4/src")]  # fmt: skip
import tier2_metrics as tm  # noqa: E402
import tier2_report as tr  # noqa: E402

VN = ("HQTV", "PNV", "THV", "TLV")
SEEDS = (42, 52, 62)
VN_FEATS = (REPO / ".tmp/paper1_per_diagnosis_20261207/features_by_layer/layer_18",
            REPO / ".tmp/v3/vn600/features_l18_134")  # fmt: skip
VN_M2 = REPO / ".tmp/v3/vn600/m2_json600"
VN_GOLD = REPO / ".tmp/v3/rescore/gold_with_insertions.csv"
EPADB_FEATS = REPO / ".tmp/multidataset/features/epadb_gmu"
EPADB_M2 = REPO / ".tmp/multidataset/m2/json_merged"
MANIFEST = REPO / "data/manifests/multi_dataset/unified_manifest.csv"


# ---- compute & efficiency ----------------------------------------------------------------------


def systems(xlsr: Path | None, tiny: bool) -> dict:
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC, Wav2Vec2Model

    from asa_m3.single_encoder import DirectMDHead, SharedTrunkSplitTop

    def encoder():
        if tiny:
            cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=6, num_attention_heads=2,
                                 intermediate_size=64, conv_dim=(16, 16), conv_kernel=(10, 3),
                                 conv_stride=(5, 2), num_conv_pos_embeddings=16,
                                 num_conv_pos_embedding_groups=2, do_stable_layer_norm=True,
                                 feat_extract_norm="layer")  # fmt: skip
            return Wav2Vec2Model(cfg)
        return Wav2Vec2Model.from_pretrained(str(xlsr), local_files_only=True)

    split = 4 if tiny else 18

    def truncated(enc):  # layers above the split are never run: drop their weights
        enc.encoder.layers = enc.encoder.layers[:split]
        return enc

    class Frozen18(torch.nn.Module):  # 7c19bf8: frozen encoder up to layer 18 + linear head
        def __init__(self):
            super().__init__()
            self.trunk = SharedTrunkSplitTop(encoder(), split_layer=split)
            truncated(self.trunk.encoder)

        def forward(self, x):
            h = self.trunk.trunk(x)
            return self.trunk.detection_head(torch.nn.functional.layer_norm(h, h.shape[-1:]))

    class Dual(torch.nn.Module):  # 7c19bf8 + a full fine-tuned wav2vec2 CTC model
        def __init__(self):
            super().__init__()
            self.detection = Frozen18()
            enc = encoder()
            self.diagnosis = Wav2Vec2ForCTC(enc.config)
            self.diagnosis.wav2vec2 = enc

        def forward(self, x):
            return self.detection(x), self.diagnosis(x).logits

    class Direct(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = SharedTrunkSplitTop(encoder(), split_layer=split)
            truncated(self.trunk.encoder)
            self.head = DirectMDHead(hidden=self.trunk.encoder.config.hidden_size)

        def forward(self, x):
            h = self.trunk.trunk(x)[0]
            n = h.shape[0]
            seg = torch.stack([torch.arange(0, n, 5), torch.arange(5, n + 5, 5)], 1).to(h.device)
            return self.head(h, seg, torch.zeros(len(seg), dtype=torch.long, device=h.device))

    def freeze_all_but(model, trainable_prefixes):
        for n, p in model.named_parameters():
            p.requires_grad_(any(n.startswith(t) for t in trainable_prefixes))
        return model

    def dual_trainable(model):  # Zero-VN fine-tuning: everything but the CNN feature encoder
        model.diagnosis.freeze_feature_encoder()
        return model

    return {
        "7c19bf8 (1x)": lambda: freeze_all_but(Frozen18(), ("trunk.detection_head",)),
        "Dual-Path (2x)": lambda: dual_trainable(freeze_all_but(Dual(), ("diagnosis.",))),
        "SharedTrunkSplitTop": lambda: SharedTrunkSplitTop(encoder(), split_layer=split),
        "DirectMDHead": lambda: freeze_all_but(Direct(), ("head.",)),
    }


def compute(out: Path, xlsr: Path | None, device: str, tiny: bool, repeats: int) -> list[dict]:
    import torch

    try:
        import psutil

        rss = psutil.Process().memory_info
    except ImportError:  # CPU memory then = parameter + buffer bytes (labelled in the table)
        rss = None

    from asa_m3.single_encoder import count_parameters

    rows = []
    for name, build in systems(xlsr, tiny).items():
        rss0 = rss().rss if rss else 0
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model = build().to(device).eval()
        row = {"system": name, "params_total": count_parameters(model),
               "params_trainable": count_parameters(model, trainable_only=True)}  # fmt: skip
        for sec in (3, 10):
            x = torch.randn(1, 16000 * sec, device=device)
            with torch.inference_mode():
                model(x)  # warm-up
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(repeats):
                    model(x)
                if device == "cuda":
                    torch.cuda.synchronize()
            row[f"latency_ms_{sec}s"] = 1000 * (time.perf_counter() - t0) / repeats
        if device == "cuda":
            row["peak_memory_mb"], how = torch.cuda.max_memory_allocated() / 2**20, "cuda_peak"
        elif rss:
            row["peak_memory_mb"], how = (rss().rss - rss0) / 2**20, "cpu_rss_growth"
        else:
            row["peak_memory_mb"] = sum(t.numel() * t.element_size() for t in
                                        [*model.parameters(), *model.buffers()]) / 2**20
            how = "weights_only"
        row["memory_measure"] = how
        row["device"] = device
        rows.append(row)
        print(json.dumps(row), flush=True)
        del model
    tr.write_csv(out / "compute.csv", rows)
    lines = ["| System | Params total | Trainable | Peak mem (MB) | ms/utt 3 s | ms/utt 10 s |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r['system']} | {r['params_total'] / 1e6:.1f} M | "
              f"{r['params_trainable'] / 1e6:.2f} M | {r['peak_memory_mb']:.0f} | "
              f"{r['latency_ms_3s']:.0f} | {r['latency_ms_10s']:.0f} |" for r in rows]  # fmt: skip
    (out / "compute.md").write_text("\n".join(lines) + f"\n\nDevice: {device}, batch 1, "
                                    f"{repeats} runs after warm-up; memory = "
                                    f"{rows[-1]['memory_measure']}.\n", encoding="utf-8")
    return rows


# ---- DirectMDHead (local, frozen features) -----------------------------------------------------


def _features(dirs, sid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    for d in dirs:
        hits = list(Path(d).rglob(f"{sid}.npz"))
        if hits:
            with np.load(hits[0]) as v:
                return (np.asarray(v["features"], np.float32), np.asarray(v["frame_start_seconds"]),
                        np.asarray(v["frame_end_seconds"]))  # fmt: skip
    raise FileNotFoundError(sid)


def segments(m2, starts: np.ndarray, ends: np.ndarray) -> dict[int, tuple[int, int, str]]:
    centres = (starts + ends) / 2
    out = {}
    for iv in m2.phone_intervals:
        if iv.phone_index is None or iv.start_time is None or iv.canonical_target_phone is None:
            continue
        a = int(np.searchsorted(centres, iv.start_time))
        b = max(a + 1, int(np.searchsorted(centres, iv.end_time)))
        out[iv.phone_index] = (a, min(b, len(centres)), iv.canonical_target_phone)
    return out


def md_examples(utts: list[dict]) -> list[dict]:
    """utts: {sample_id, speaker, m2, gold [(phone_index, label, target)], feat_dirs}."""
    from asa_m3.cli import inventory

    p2i = inventory().phone_to_id
    out = []
    for u in utts:
        x, s, e = _features(u["feat_dirs"], u["sample_id"])
        seg = segments(u["m2"], s, e)
        rows = [(pi, lab) for pi, lab in u["gold"] if pi in seg]
        if not rows:
            continue
        out.append({"sample_id": u["sample_id"], "speaker": u["speaker"], "x": x,
                    "seg": np.array([seg[pi][:2] for pi, _ in rows]),
                    "phone": np.array([p2i.get(seg[pi][2], 0) for pi, _ in rows]),
                    "phone_name": [seg[pi][2] for pi, _ in rows],
                    "y": np.array([lab != "correct" for _, lab in rows], np.float32),
                    "rows": rows})  # fmt: skip
    return out


def train_md(train: list[dict], seed: int, epochs: int = 8):
    import torch

    from asa_m3.single_encoder import DirectMDHead, bce_loss

    torch.manual_seed(seed)
    rng = random.Random(seed)
    head = DirectMDHead(hidden=train[0]["x"].shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    ys = np.concatenate([u["y"] for u in train])
    pw = float((len(ys) - ys.sum()) / max(ys.sum(), 1))
    for _ in range(epochs):
        order = list(range(len(train)))
        rng.shuffle(order)
        head.train()
        for i in order:
            u = train[i]
            logit = head(torch.from_numpy(u["x"]), torch.from_numpy(u["seg"]),
                         torch.from_numpy(u["phone"]))  # fmt: skip
            loss = bce_loss(logit, torch.from_numpy(u["y"]), pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
    head.eval()
    return head


def md_logits(head, utts: list[dict]) -> list[np.ndarray]:
    import torch

    with torch.inference_mode():
        return [head(torch.from_numpy(u["x"]), torch.from_numpy(u["seg"]),
                     torch.from_numpy(u["phone"])).numpy() for u in utts]  # fmt: skip


def f1_threshold(logits: np.ndarray, y: np.ndarray) -> float:
    best, thr = -1.0, 0.0
    for t in np.quantile(logits, np.linspace(0.02, 0.98, 97)):
        f = y.astype(bool)
        p = logits >= t
        tp, fp, fn = (p & f).sum(), (p & ~f).sum(), (~p & f).sum()
        score = 2 * tp / max(2 * tp + fp + fn, 1)
        if score > best:
            best, thr = score, float(t)
    return thr


def frr_threshold(logits: np.ndarray, y: np.ndarray, max_frr: float = 0.05) -> float:
    """Lowest threshold whose false-rejection rate on correct phones stays <= max_frr."""
    return float(np.quantile(logits[~y.astype(bool)], 1 - max_frr))


def thresholds(head, train: list[dict]) -> dict[str, float]:
    """OP1 = F1-optimal, OP2 = FRR <= 5%, both chosen on the training speakers only."""
    lg = np.concatenate(md_logits(head, train))
    y = np.concatenate([u["y"] for u in train])
    return {"OP1": f1_threshold(lg, y), "OP2": frr_threshold(lg, y)}


def speaker_folds(utts: list[dict], k: int) -> list[set[str]]:
    """k speaker-disjoint folds (one per speaker when there are at most k), in a fixed order."""
    speakers = sorted({u["speaker"] for u in utts},
                      key=lambda s: hashlib.sha256(f"asa-directmd-oof:{s}".encode()).hexdigest())
    k = min(k, len(speakers))
    return [set(speakers[i::k]) for i in range(k)]  # fmt: skip


def oof_logits(train: list[dict], folds: list[set[str]], seed: int, epochs: int) -> list:
    """Logits of every training utterance from a head that never saw its speaker."""
    out: dict[str, np.ndarray] = {}
    for fold in folds:
        fit = [u for u in train if u["speaker"] not in fold]
        held = [u for u in train if u["speaker"] in fold]
        head = train_md(fit, seed, epochs)
        out.update(zip((u["sample_id"] for u in held), md_logits(head, held), strict=True))
    return [out[u["sample_id"]] for u in train]


def logit_thresholds(logits: list[np.ndarray], train: list[dict]) -> dict[str, float]:
    lg = np.concatenate(logits)
    y = np.concatenate([u["y"] for u in train])
    return {"OP1": f1_threshold(lg, y), "OP2": frr_threshold(lg, y)}


def m4_calibration(logits: list[np.ndarray], train: list[dict], seed: int,
                   failures: dict[str, str]) -> dict:  # fmt: skip
    """M4's OP1/OP2 `auto` artifacts on DirectMD scores (score = -logit, higher = correct)."""
    from dataclasses import replace

    import run_m4_benchmarks as bench

    from asa_m4.calibration.calibrator import CalibrationExamples, fit_calibration
    from asa_m4.evaluation.loso_runner import OPERATING_POINTS, _calibration_settings
    from asa_m4.exceptions import CalibrationError

    ex = CalibrationExamples(
        [u["speaker"] for u in train for _ in u["rows"]],
        [ph for u in train for ph in u["phone_name"]],
        -np.concatenate(logits).astype(np.float64),
        np.concatenate([u["y"] for u in train]).astype(int),
    )
    settings = _calibration_settings({}, smoke=False)
    arts = {}
    for op, (objective, _) in OPERATING_POINTS.items():
        try:
            arts[op] = fit_calibration(
                ex, replace(settings, method="auto", objective=objective, seed=seed),
                inventory_info=bench.INVENTORY.describe(),
                dev_info={"speaker_ids": sorted(set(ex.speaker_ids)),
                          "score": "minus DirectMDHead logit, speaker-grouped out-of-fold"})
        except CalibrationError as exc:
            failures[f"seed{seed}:{op}"] = str(exc)
    return arts  # fmt: skip


def md_rows_calibrated(head, arts: dict, utts: list[dict], seed: int) -> list[dict]:
    rows = []
    for u, lg in zip(utts, md_logits(head, utts), strict=True):
        for (pi, lab), ph, v in zip(u["rows"], u["phone_name"], lg, strict=True):
            for op, art in arts.items():
                verdict = art.verdict(ph, -float(v))
                decision = {"error": "substitution"}.get(verdict.verdict, verdict.verdict)
                p_error = "" if verdict.p_error is None else verdict.p_error
                rows.append({"speaker_id": u["speaker"], "seed": seed, "op": op,
                             "sample_id": u["sample_id"], "phone_index": pi, "label": lab,
                             "log_margin": -float(v), "decision": decision,
                             "p_error": p_error})  # fmt: skip
    return rows


def md_rows(head, thr: dict[str, float], utts: list[dict], seed: int) -> list[dict]:
    rows = []
    for u, lg in zip(utts, md_logits(head, utts), strict=True):
        for (pi, lab), v in zip(u["rows"], lg, strict=True):
            for op, t in thr.items():
                rows.append({"speaker_id": u["speaker"], "seed": seed, "op": op,
                             "sample_id": u["sample_id"], "phone_index": pi, "label": lab,
                             "log_margin": -float(v),
                             "decision": "substitution" if v >= t else "correct"})  # fmt: skip
    return rows


def load_vn() -> list[dict]:
    from asa_m4.adapters.m2_adapter import load_m2

    gold: dict[str, list] = {}
    spk = {}
    for r in tr.read_csv(VN_GOLD):
        if r["label"] != "insertion":
            gold.setdefault(r["sample_id"], []).append((int(r["phone_index"]), r["label"]))
            spk[r["sample_id"]] = r["speaker_id"]
    return [{"sample_id": s, "speaker": spk[s], "m2": load_m2(VN_M2 / f"{s}.json"), "gold": g,
             "feat_dirs": VN_FEATS} for s, g in sorted(gold.items())]  # fmt: skip


def load_epadb(role: str) -> list[dict]:
    from collections import Counter

    import run_m4_benchmarks as bench

    from asa_m4.adapters.m2_adapter import load_m2

    out = []
    for r in tr.read_csv(MANIFEST):
        if r["dataset"] != "epadb" or r["split_role"] != role:
            continue
        if not (EPADB_M2 / f"{r['utterance_id']}.json").is_file():
            continue
        sid = r["utterance_id"]
        m2 = load_m2(EPADB_M2 / f"{sid}.json")
        g = bench.perceived_gold(sid, r["speaker_id"], m2, json.loads(r["actual_phones"]),
                                 Counter())  # fmt: skip
        out.append({"sample_id": sid, "speaker": f"epadb:{r['speaker_id']}", "m2": m2,
                    "gold": [(x.phone_index, x.label) for x in g],
                    "feat_dirs": (EPADB_FEATS,)})  # fmt: skip
    return out


def direct_md(out: Path, epochs: int, skip_vn: bool = False, oof: bool = True) -> None:
    """In-sample, out-of-fold and out-of-fold + M4-calibrated DirectMD rows (see the docstring)."""
    names = ("direct_md", "direct_md_oof", "direct_md_oof_m4cal") if oof else ("direct_md",)
    failures: dict[str, str] = {}

    def run(train: list[dict], test: list[dict], folds: list[set[str]], seed: int,
            rows: dict[str, list[dict]], tag: str) -> None:  # fmt: skip
        assert not {u["speaker"] for u in train} & {u["speaker"] for u in test}
        head = train_md(train, seed, epochs)
        rows["direct_md"] += md_rows(head, thresholds(head, train), test, seed)
        if not oof:
            return
        lg = oof_logits(train, folds, seed, epochs)
        rows["direct_md_oof"] += md_rows(head, logit_thresholds(lg, train), test, seed)
        fails: dict[str, str] = {}
        arts = m4_calibration(lg, train, seed, fails)
        failures.update({f"{tag}:{k}": v for k, v in fails.items()})
        rows["direct_md_oof_m4cal"] += md_rows_calibrated(head, arts, test, seed)

    vn = [] if skip_vn else md_examples(load_vn())
    rows: dict[str, list[dict]] = {n: [] for n in names}
    for spk in VN if vn else ():
        train = [u for u in vn if u["speaker"] != spk]
        test = [u for u in vn if u["speaker"] == spk]
        for seed in SEEDS:
            run(train, test, speaker_folds(train, len(VN)), seed, rows, f"vn:{spk}")
            print(f"direct-md held out {spk} seed {seed}", flush=True)
    for name, r in rows.items():
        if r:
            tr.write_csv(out / f"{name}__vn_loso" / "phones.csv", r)
    dev, test = md_examples(load_epadb("m4_calibration_dev")), md_examples(load_epadb("test_epadb"))
    rows = {n: [] for n in names}
    for seed in SEEDS:
        run(dev, test, speaker_folds(dev, 5), seed, rows, "epadb")
        print(f"direct-md EpaDB seed {seed}", flush=True)
    for name, r in rows.items():
        tr.write_csv(out / f"{name}__epadb_test" / "phones.csv", r)
    if oof:
        tr.dump(out / "direct_md_oof_calibration_failures.json", failures)
        print("calibration failures:", json.dumps(failures, indent=1), flush=True)


def baseline_epadb(out: Path) -> None:
    """7c19bf8 fold-4 heads (VN-trained) on EpaDB test, OP1/OP2 fitted on EpaDB dev."""
    from dataclasses import replace

    import confirm_insertions_multil1 as ci
    import eval_l2arctic_6spk as six
    import tier2_produce as tp

    from asa_m3.audio_dataset import sha256_file
    from asa_m3.checkpoint_io import load_checkpoint_safely

    utts = [replace(u, speaker=u.m2.speaker_id) for u in ci.utterances()
            if u.l1 in ("EpaDB-dev", "EpaDB-test")]  # fmt: skip
    dev = [u for u in utts if u.l1 == "EpaDB-dev"]
    test = [u for u in utts if u.l1 == "EpaDB-test"]
    assert not {u.speaker for u in dev} & {u.speaker for u in test}
    heads = []
    for sd in SEEDS:
        ckpt = six.LOSO_RUNS / "fold_4" / f"seed_{sd}" / "best.pt"
        state = load_checkpoint_safely(ckpt)
        seen = tp.training_speakers(state)
        assert not seen & {u.speaker for u in utts}, "leak"
        head = {"name": f"seed{sd}", "seed": sd, "sha": sha256_file(ckpt), "state": state,
                "provenance": {"checkpoint_seed": sd, "checkpoint_fold": 4}}  # fmt: skip
        head["artifacts"] = six.calibrate(head, dev, seen, out / f"cal_s{sd}")
        heads.append(head)
    for name, rows in tp.score_heads(test, heads, out / "work").items():
        tr.write_csv(out / f"{name}.csv", rows)


# ---- SharedTrunkSplitTop training (GPU) --------------------------------------------------------


def train_trunk(args) -> None:
    """Zero-VN's recipe (raw_training.train) on SharedTrunkSplitTop's trainable top: same split,
    batches, fp16 autocast + GradScaler, padding mask, grad accumulation, warmup schedule,
    entropy-regularised CTC and top-k-by-dev-PER checkpoints, plus L2-SP to the pretrained top.
    Only the trainable tensors are saved; the kept epochs are exported as Zero-VN's are.

    Zero-VN starts from a CTC head warm-started from espeak; XLS-R has no such head, and a linear
    CTC head on XLS-R's pretrained layer 24 barely learns (EpaDB-free probe on 800 L2-ARCTIC
    utterances: 97% dev PER after 10 epochs, against 24% on layer 18). So by default
    (--top-init identity) the top layers start as the identity (SharedTrunkSplitTop.identity_top:
    the diagnosis branch then sees the 7c19bf8 features), the diagnosis head is warm-started on
    its own (--head-warmup-epochs, top frozen, Adam at --warmup-head-lr as the 7c19bf8 linear
    head; no VN data), and then the recipe above runs, with the L2-SP anchor at that start.
    Warm-up epochs are not checkpoint candidates."""
    import math
    import time

    import torch
    from transformers import Wav2Vec2Model

    from asa_m3 import raw_training as rt
    from asa_m3.checkpoint_io import load_checkpoint_safely
    from asa_m3.ctc import greedy_decode
    from asa_m3.single_encoder import SharedTrunkSplitTop, count_parameters

    cfg = rt.RawTrainingConfig(seed=args.seed, epochs=args.epochs, top_lr=args.top_lr,
                               head_lr=args.head_lr, buckeye_share=args.buckeye_share,
                               max_batch_seconds=args.max_batch_seconds)  # fmt: skip
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = cfg.fp16 and device == "cuda"
    enc = Wav2Vec2Model.from_pretrained(str(args.xlsr), local_files_only=True)
    model = SharedTrunkSplitTop(enc, split_layer=18)
    if args.top_init == "identity":
        model.identity_top()
    if args.detection_head:
        st = load_checkpoint_safely(args.detection_head)
        model.load_detection_head(st["head"]["weight"].float(), st["head"]["bias"].float())
    model.to(device)
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    anchor = {n: p.detach().clone() for n, p in model.named_parameters()
              if n in trainable_names and n.startswith("encoder.")}  # fmt: skip
    split = args.pkg / args.split_csv
    train = rt.read_split(split, "train", args.wav)[: args.smoke or None]
    val = rt.read_split(split, "validation", args.wav)[: args.smoke or None]
    with (args.pkg / args.export_csv).open(encoding="utf-8") as s:
        export_rows = list(csv.DictReader(s))[: args.smoke or None]
    params = [p for n, p in model.named_parameters() if n in trainable_names]
    opt = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters()
                    if n in trainable_names and n.startswith("encoder.")], "lr": cfg.top_lr},
        {"params": list(model.diagnosis_head.parameters()), "lr": cfg.head_lr}],
        betas=(0.9, 0.98), eps=1e-8, weight_decay=cfg.weight_decay)  # fmt: skip
    probe = rt.bucket_batches(rt.epoch_items(train, cfg.buckeye_share, random.Random(0)),
                              cfg.max_batch_seconds, random.Random(0))  # fmt: skip
    total = cfg.epochs * math.ceil(len(probe) / cfg.grad_accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, rt.lr_lambda(total, cfg.warmup_ratio))
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    run = args.out / f"trunk_seed_{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    frames = enc._get_feat_extract_output_lengths

    def forward(batch):
        x, n = rt.collate(batch)
        mask = (torch.arange(x.shape[1])[None, :] < n[:, None]).long().to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            return model(x.to(device), attention_mask=mask)[1], n

    def log_probs(item) -> np.ndarray:
        logits, n = forward([item])
        lp = torch.log_softmax(logits[0].float(), -1)[: int(frames(n)[0])]
        return lp.cpu().numpy()

    def dev_per() -> float:
        model.eval()
        c = np.zeros(4)
        with torch.inference_mode():
            for item in val:
                hyp = greedy_decode(log_probs(item), 0)[0]
                c += (*tm.edit_counts(item.phone_ids, hyp), len(item.phone_ids))
        return float(100 * c[:3].sum() / max(c[3], 1))

    warmup: list[dict] = []
    top = [p for n, p in model.named_parameters()
           if n in trainable_names and n.startswith("encoder.")]  # fmt: skip
    head_opt = torch.optim.Adam(model.diagnosis_head.parameters(), lr=args.warmup_head_lr)
    for p in top:
        p.requires_grad_(False)
    for epoch in range(1, args.head_warmup_epochs + 1):
        model.train()
        t0 = time.time()
        for batch in rt.bucket_batches(rt.epoch_items(train, cfg.buckeye_share, rng),
                                       cfg.max_batch_seconds, rng):  # fmt: skip
            logits, n = forward(batch)
            loss, _ = rt.ctc_loss_with_entropy(logits, frames(n).long().to(device),
                                               [i.phone_ids for i in batch],
                                               cfg.entropy_beta)  # fmt: skip
            head_opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(head_opt)
            scaler.update()
        warmup.append({"head_warmup_epoch": epoch, "dev_per": dev_per(),
                       "train_wall_seconds": time.time() - t0})  # fmt: skip
        print(json.dumps(warmup[-1]), flush=True)
    for p in top:
        p.requires_grad_(True)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)

    history: list[dict] = []
    kept: list[tuple[float, int]] = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.time()
        batches = rt.bucket_batches(rt.epoch_items(train, cfg.buckeye_share, rng),
                                    cfg.max_batch_seconds, rng)  # fmt: skip
        ctc_sum = 0.0
        opt.zero_grad(set_to_none=True)
        for b, batch in enumerate(batches, 1):
            logits, n = forward(batch)
            loss, parts = rt.ctc_loss_with_entropy(logits, frames(n).long().to(device),
                                                   [i.phone_ids for i in batch],
                                                   cfg.entropy_beta)  # fmt: skip
            if args.l2sp:
                loss = loss + args.l2sp * rt.l2sp_penalty(model, anchor)
            scaler.scale(loss / cfg.grad_accum).backward()
            ctc_sum += parts["ctc"]
            if b % cfg.grad_accum == 0 or b == len(batches):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg.clip_norm)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
        row = {"epoch": epoch, "dev_per": dev_per(),
               "train_ctc": ctc_sum / max(len(batches), 1),
               "train_wall_seconds": time.time() - t0}  # fmt: skip
        history.append(row)
        print(json.dumps(row), flush=True)
        kept = sorted([*kept, (row["dev_per"], epoch)])
        if (row["dev_per"], epoch) in kept[: cfg.top_k]:
            torch.save({k: v.half() for k, v in model.state_dict().items()
                        if k in trainable_names}, run / f"epoch_{epoch:02d}.pt")  # fmt: skip
        for _, old in kept[cfg.top_k:]:
            (run / f"epoch_{old:02d}.pt").unlink(missing_ok=True)
        kept = kept[: cfg.top_k]
    for _, epoch in kept:  # export the kept epochs, as colab_finetune_encoder.py does
        state = load_checkpoint_safely(run / f"epoch_{epoch:02d}.pt")
        model.load_state_dict({k: v.float().to(device) for k, v in state.items()}, strict=False)
        model.eval()
        out = run / "export" / f"epoch_{epoch:02d}"
        out.mkdir(parents=True, exist_ok=True)
        by_set: dict[str, dict] = {}
        with torch.inference_mode():
            for r in export_rows:
                item = rt.Item(r["sample_id"], r["set"], r["speaker_id"],
                               str(args.wav / r["wav"]), [], 0.0)  # fmt: skip
                by_set.setdefault(r["set"], {})[r["sample_id"]] = log_probs(item).astype(
                    np.float16)
        for name, arrays in by_set.items():
            np.savez_compressed(out / f"{name}.npz", **arrays)
        print(f"exported epoch {epoch}", flush=True)
    (run / "checkpoints_sha256.json").write_text(json.dumps(
        {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
         for f in sorted(run.glob("epoch_*.pt"))}, indent=1), encoding="utf-8")  # fmt: skip
    (run / "summary.json").write_text(json.dumps({
        "top_init": args.top_init, "head_warmup": warmup, "warmup_head_lr": args.warmup_head_lr,
        "history": history, "l2sp": args.l2sp, "split_layer": 18,
        "params_total": count_parameters(model),
        "params_trainable": count_parameters(model, trainable_only=True),
        "top_k_by_dev_per": [{"epoch": e, "dev_per": p} for p, e in kept]}, indent=1),
        encoding="utf-8")  # fmt: skip
    (run / "RUN_DONE").write_text("ok", encoding="utf-8")


def smoke(out: Path) -> None:
    rows = compute(out / "compute", None, "cpu", tiny=True, repeats=2)
    by = {r["system"]: r for r in rows}
    assert by["SharedTrunkSplitTop"]["params_total"] < by["Dual-Path (2x)"]["params_total"]
    assert by["7c19bf8 (1x)"]["params_trainable"] < by["SharedTrunkSplitTop"]["params_trainable"]
    rng = np.random.default_rng(0)
    utts = []
    for spk in VN:
        for k in range(6):
            y = (rng.random(12) < 0.3).astype(np.float32)
            x = rng.normal(size=(60, 8)).astype(np.float32)
            seg = np.array([[5 * j, 5 * j + 5] for j in range(12)])
            for j in range(12):
                x[5 * j: 5 * j + 5, 0] += 3 * y[j]
            utts.append({"sample_id": f"{spk}_arctic_{k:04d}", "speaker": spk, "x": x, "seg": seg,
                         "phone": np.arange(12) % 40, "y": y,
                         "phone_name": [("AA", "IY", "T", "S")[j % 4] for j in range(12)],
                         "rows": [(j, "substitution" if y[j] else "correct")
                                  for j in range(12)]})  # fmt: skip
    head = train_md([u for u in utts if u["speaker"] != "TLV"], 42, epochs=15)
    test = [u for u in utts if u["speaker"] == "TLV"]
    lg = np.concatenate(md_logits(head, test))
    auc = tm.weighted_auc(np.concatenate([u["y"] for u in test]), lg)[0]
    assert auc > 0.9, auc
    # out-of-fold operating points: every training speaker scored by a head that never saw it
    train = [u for u in utts if u["speaker"] != "TLV"]
    folds = speaker_folds(train, len(VN))
    assert sorted(len(f) for f in folds) == [1, 1, 1]
    oof = oof_logits(train, folds, 42, epochs=15)
    thr = logit_thresholds(oof, train)
    failures: dict[str, str] = {}
    arts = m4_calibration(oof, train, 42, failures)
    assert set(arts) | {k.split(":")[1] for k in failures} == {"OP1", "OP2"}, failures
    rows = md_rows(head, thr, test, 42) + md_rows_calibrated(head, arts, test, 42)
    assert {r["decision"] for r in rows} <= {"correct", "substitution", "uncertain"}
    print("synthetic smoke test passed: DirectMD AUC", round(auc, 3),
          "OOF calibration", sorted(arts), failures or "")  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synthetic-smoke-test", type=Path, metavar="OUT")
    sub = p.add_subparsers(dest="cmd")
    c = sub.add_parser("compute")
    c.add_argument("out", type=Path)
    c.add_argument("--xlsr", type=Path, required=True)
    c.add_argument("--device", default="cpu")
    c.add_argument("--repeats", type=int, default=5)
    d = sub.add_parser("direct-md")
    d.add_argument("out", type=Path)
    d.add_argument("--epochs", type=int, default=8)
    d.add_argument("--skip-vn", action="store_true", help="only the EpaDB part")
    d.add_argument("--in-sample-only", action="store_true",
                   help="only the in-sample thresholds (the pre-OOF table)")
    b = sub.add_parser("baseline-epadb", help="7c19bf8 fold-4 on EpaDB test (dev-calibrated)")
    b.add_argument("out", type=Path)
    t = sub.add_parser("train-trunk")
    t.add_argument("out", type=Path)
    t.add_argument("--pkg", type=Path, required=True, help="stage1_split.csv + export_sets.csv")
    t.add_argument("--wav", type=Path, required=True)
    t.add_argument("--xlsr", type=Path, required=True)
    t.add_argument("--detection-head", type=Path, help="a 7c19bf8 best.pt (frozen head)")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--top-lr", type=float, default=4e-5)
    t.add_argument("--head-lr", type=float, default=2e-4)
    t.add_argument("--l2sp", type=float, default=1.0)
    t.add_argument("--top-init", choices=("identity", "pretrained"), default="identity")
    t.add_argument("--head-warmup-epochs", type=int, default=3)
    t.add_argument("--warmup-head-lr", type=float, default=1e-3)
    t.add_argument("--buckeye-share", type=float, default=0.375)
    t.add_argument("--max-batch-seconds", type=float, default=70.0)
    t.add_argument("--split-csv", default="stage1_split.csv")
    t.add_argument("--export-csv", default="export_sets.csv")
    t.add_argument("--smoke", type=int, default=0, help="use only N items per split (test run)")
    r = sub.add_parser("report")
    r.add_argument("out", type=Path)
    r.add_argument("--system", action="append", required=True, metavar="NAME=RESCORE_DIR")
    r.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args()
    if a.synthetic_smoke_test:
        smoke(a.synthetic_smoke_test)
    elif a.cmd == "compute":
        compute(a.out, a.xlsr, a.device, False, a.repeats)
    elif a.cmd == "direct-md":
        direct_md(a.out, a.epochs, a.skip_vn, oof=not a.in_sample_only)
    elif a.cmd == "baseline-epadb":
        baseline_epadb(a.out)
    elif a.cmd == "train-trunk":
        train_trunk(a)
    elif a.cmd == "report":
        # Paired comparison: every system is scored on the utterances all of them cover.
        systems_ = dict(spec.split("=", 1) for spec in a.system)
        common = set.intersection(*({r["sample_id"] for r in tr.read_csv(Path(f) / "phones.csv")}
                                    for f in systems_.values()))  # fmt: skip
        res = {}
        for name, folder in systems_.items():
            sub_dir = a.out / "common" / name
            for f in ("phones.csv", "per_counts.csv"):
                rows = [r for r in tr.read_csv(Path(folder) / f) if r["sample_id"] in common]
                if rows:
                    tr.write_csv(sub_dir / f, rows)
            res[name] = tr.evaluate_folder(sub_dir, lambda s: s.split("_")[0] if not
                                           s.startswith("epadb") else s.split("_")[1],
                                           {}, a.n_boot, mode="stratified")  # fmt: skip
        print(f"{len(common)} utterances common to all systems")
        tr.dump(a.out / "ablation.json", res)
        (a.out / "ablation.md").write_text(tr.markdown(res), encoding="utf-8")
        print(tr.markdown(res))
    else:
        p.error("choose a subcommand or --synthetic-smoke-test")


if __name__ == "__main__":
    main()

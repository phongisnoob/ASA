"""Paper 2 (v2) audit: noise over speech, C/S/D strata, n = 200 deep sample, re-initialisation.

Protocol: docs/reports/xai_audit/02_method_design_on_asa.md, section 8. Inference only.

python scripts/xai/paper2_audit.py population --system l18      (then --system zerovn)
python scripts/xai/paper2_audit.py deep --system l18            (then --system zerovn)
python scripts/xai/paper2_audit.py recheck --system l18         (then --system zerovn)
python scripts/xai/paper2_audit.py aggregate                    -> results/paper2_v2_summary.json

`l18` is DirectMDHead (seed 42) and 7c19bf8 (seeds 42, 52, 62) on frozen XLS-R 300M; `zerovn` is
the fully fine-tuned Zero-VN seed 42. All results are cached under .tmp/xai/cache/paper2, so an
interrupted command goes on where it stopped.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before CUDA starts

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO)]
from scripts.xai import run_xai_demo as v1  # noqa: E402

SEED = 42
CACHE = v1.CACHE / "cache/paper2"
OUT = REPO / "docs/reports/xai_audit"
SEEDS = (42, 52, 62)
LABELS = ("correct", "substitution", "deletion")
GROUPS = ("s", "th_dh", "final_tdk", "other")
N_DEEP, N_REINIT, N_S_CORRECT, N_RECHECK = 200, 30, 30, 10
BANDS_KHZ = ((0, 1), (1, 2), (2, 4), (4, 8))
VOICED, UNVOICED = ("Z", "ZH", "D", "R", "N"), ("SH", "T", "K", "CH")
NOISES = ("pink", "babble")
SNRS = (20, 15, 10)
SWAPS = ("swap_same", "swap_zero", "swap_cross", "swap_cross_10db")
CONDITIONS = (
    "clean",
    *(f"{n}_{s}" for n in NOISES for s in SNRS),
    *(f"{n}_10_{scope}" for n in NOISES for scope in ("speech_only", "silence_only")),
    *SWAPS,
    "zero_edit",  # the clean waveform again, in another row of another batch
)
ROWS = 8  # every encoder batch has this many rows, so a row's result never depends on the batch
ZV_RUNS = REPO / ".tmp/v3_retrain_dl/runs"
ZV_CKPT = ZV_RUNS / "espeak_seed_42/epoch_12.pt"
ZV_TEMPERATURE = 1.5
ZV_ROWS = REPO / ".tmp/v3_retrain/rescore/zero_vn__vn_loso/phones.csv"
ZV_ARTIFACTS = {
    "l2arctic": REPO / ".tmp/v3_retrain/m4ft/artifacts/zero_vn__vn_loso",
    "epadb": REPO / ".tmp/v3_retrain/external/artifacts/zero_vn/seed_42",
}
PINS = REPO / "docs/reports/v3_dual_path_retrain_2026-12-15/selected_checkpoints.json"
GOLD = REPO / ".tmp/v3/rescore/gold_with_insertions.csv"
KEYS = {"l18": ("directmd_s42", "linear_s42", "linear_s52", "linear_s62"),
        "zerovn": ("zerovn_s42",)}  # fmt: skip
DEEP_KEYS = {"l18": ("directmd_s42", "linear_s42"), "zerovn": ("zerovn_s42",)}


# ---- data ----------------------------------------------------------------------------------------


def talk_pool() -> tuple[dict, dict]:
    """Babble voices per corpus (every speaker of the corpus) and {utterance id: prompt}."""
    from scripts.xai.additive_noise import Talk

    pool: dict = defaultdict(list)
    prompts = {}
    with v1.MANIFEST.open(encoding="utf-8") as s:
        for r in csv.DictReader(s):
            if r["dataset"] in v1.CORPORA:
                # ARCTIC prompts are numbered: the id is safer than the free text
                sid = r["utterance_id"]
                prompt = (sid.split("_", 1)[1] if r["dataset"] == "l2arctic"
                          else " ".join(r["text"].lower().split()))  # fmt: skip
                pool[r["dataset"]].append(Talk(sid, r["speaker_id"], prompt, Path(r["audio_path"])))
                prompts[sid] = prompt
    return dict(pool), prompts


def noises(ctx: dict, u, n: int) -> tuple[dict, list[str]]:
    from scripts.xai import additive_noise as an

    prompt = ctx["prompts"].get(u.sid) or u.sid.split("_", 1)[1]
    babble, ids = an.babble_noise(n, u.sid, u.speaker, prompt, ctx["pool"][u.corpus])
    return {"pink": an.pink_noise(n, u.sid), "babble": babble}, ids


def condition_waves(ctx: dict, u, wav: np.ndarray) -> tuple[np.ndarray, dict]:
    """One row per CONDITIONS entry, plus the measured SNRs and the babble voices."""
    from scripts.xai import additive_noise as an
    from scripts.xai.perturbations import silence_swap_waves

    noise, ids = noises(ctx, u, len(wav))
    waves, snr = {"clean": wav, "zero_edit": wav}, {}
    for n in NOISES:
        for s in SNRS:
            waves[f"{n}_{s}"] = an.add_noise(wav, noise[n], u.segments, s)
            snr[f"{n}_{s}"] = an.measured_snr_db(wav, waves[f"{n}_{s}"], u.segments)
        for scope in ("speech_only", "silence_only"):
            waves[f"{n}_10_{scope}"] = an.add_noise(wav, noise[n], u.segments, 10, scope)
    for name, (which, level) in {"swap_same": ("same", None), "swap_zero": (None, None),
                                 "swap_cross": ("cross", None),
                                 "swap_cross_10db": ("cross", 10)}.items():  # fmt: skip
        waves[name] = silence_swap_waves(wav, u.segments, u.silences, v1.donor_for(ctx, u, which),
                                         level)  # fmt: skip
    return np.stack([waves[c] for c in CONDITIONS]), {"snr_db": snr, "babble": ids}


def realized() -> dict:
    """{(utterance, phone_index): realised phone} of the L2-ARCTIC annotation."""
    with GOLD.open(encoding="utf-8") as s:
        return {(r["sample_id"], int(r["phone_index"])): r["realized_phone"]
                for r in csv.DictReader(s) if r["label"] in LABELS}  # fmt: skip


def group4(u, i: int) -> str:
    g = v1.groups_of(u, i)
    return next((x for x in ("s", "th_dh", "final_tdk") if x in g), "other")


def has_frame(u, i: int) -> bool:
    return bool(np.isfinite(u.phones[i]["linear_l18"]["log_margin"]))


def select_deep(utts: list, n: int = N_DEEP) -> tuple[list[dict], dict]:
    """Section 8.5: strata of label x phone group, blind to every model decision."""
    rng = np.random.default_rng(SEED)
    cells: dict = {(a, g): [] for a in LABELS for g in GROUPS}
    pool = [(u, i) for u in utts for i in sorted(u.phones) if has_frame(u, i)]
    for k in rng.permutation(len(pool)):
        u, i = pool[k]
        cells[u.phones[i]["label"], group4(u, i)].append({"utt": u, "idx": i})
    counts: dict = {}
    taken: list[dict] = []
    per_utt: dict = defaultdict(int)
    for k, label in enumerate(LABELS):
        want, got = n // 3 + (k < n % 3), 0
        queues = {g: list(cells[label, g]) for g in GROUPS}
        while got < want and any(queues.values()):  # one from each group in turn = equal shares
            for g in GROUPS:
                while queues[g] and got < want:
                    t = queues[g].pop(0)
                    if per_utt[t["utt"].sid] < 3:
                        per_utt[t["utt"].sid] += 1
                        taken.append(t | {"label": label, "group": g})
                        counts[f"{label}/{g}"] = counts.get(f"{label}/{g}", 0) + 1
                        got += 1
                        break
    order = rng.permutation(len(taken))  # an interrupted run is still a random subset
    taken = [taken[k] for k in order]
    left = dict.fromkeys(LABELS, N_REINIT // 3)
    for k, t in enumerate(taken):
        t["number"], t["reinit"] = k, left[t["label"]] > 0
        left[t["label"]] -= t["reinit"]
    return taken, counts


def select_s(utts: list) -> list[dict]:
    """Section 8.7: every scored /s/ error of L2-ARCTIC and 30 random correct /s/."""
    real = realized()
    s = [(u, i) for u in utts for i in sorted(u.phones)
         if u.segments[i].phone == "S" and has_frame(u, i)]  # fmt: skip
    right = [x for x in s if x[0].phones[x[1]]["label"] == "correct"]
    pick = np.random.default_rng(SEED).choice(len(right), N_S_CORRECT, replace=False)
    out = []
    for u, i in [x for x in s if x[0].phones[x[1]]["label"] != "correct"] + [
        right[k] for k in sorted(pick)
    ]:
        label, phone = u.phones[i]["label"], real[u.sid, u.segments[i].phone_index]
        kind = {"correct": "C", "deletion": "D"}.get(label) or (
            "S_voiced" if phone in VOICED else "S_unvoiced"
        )
        assert kind[0] != "S" or phone in VOICED + UNVOICED, phone
        out.append({"utt": u, "idx": i, "label": label, "kind": kind, "realized": phone})
    return out


# ---- models --------------------------------------------------------------------------------------


class Precomputed:
    """Stands in for the trunk: hands the models hidden states that were computed elsewhere."""

    def __init__(self, device):
        self.device, self.h = device, None

    def hidden(self, raw_wavs, norm_stats=None):
        return self.h


class FineTunedHead:
    """Final layer norm + CTC head of Wav2Vec2ForCTC, with the calibrated temperature."""

    def __new__(cls, *args):
        from torch import nn

        class Module(nn.Module):
            def __init__(self, norm, head, temperature):
                super().__init__()
                self.norm, self.head, self.temperature = norm, head, temperature

            def classify_hidden_states(self, h):
                return self.head(self.norm(h)) / self.temperature

        return Module(*args)


def seed_artifacts(corpus: str, speaker: str, seed: int) -> dict:
    from asa_m4.schemas.calibration import CalibrationArtifact

    base = (v1.VN_OPS / f"heldout_{speaker}/seed_{seed}" if corpus == "l2arctic"
            else v1.EPADB_CAL.with_name(f"cal_s{seed}"))  # fmt: skip
    return {op: CalibrationArtifact.from_dict(json.loads(
        (base / f"{op}_auto.json").read_text(encoding="utf-8"))) for op in ("OP1", "OP2")}


def zerovn_artifacts(corpus: str, speaker: str) -> dict:
    from asa_m4.schemas.calibration import CalibrationArtifact

    base = ZV_ARTIFACTS[corpus]
    base = base / speaker / "seed_42" if corpus == "l2arctic" else base
    return {op: CalibrationArtifact.from_dict(json.loads(
        (base / f"{op}_auto.json").read_text(encoding="utf-8"))) for op in ("OP1", "OP2")}


def zerovn_platt() -> dict:
    """p_error of Zero-VN: Platt on the published L2-ARCTIC margins, without the scored speaker;
    EpaDB uses all four Vietnamese speakers. It never enters a decision or an AUC."""
    from asa_m4.calibration.calibrator import _fit_platt
    from asa_m4.config import CalibrationSettings

    with ZV_ROWS.open(encoding="utf-8") as s:
        rows = [r for r in csv.DictReader(s)
                if r["seed"] == "42" and r["op"] == "OP2" and r["log_margin"]]  # fmt: skip
    out = {}
    for fold in (*v1.VN, "epadb"):
        use = [r for r in rows if r["speaker_id"] != fold]
        m = _fit_platt(np.array([float(r["log_margin"]) for r in use]),
                       np.array([int(r["label"] != "correct") for r in use]),
                       CalibrationSettings())  # fmt: skip
        out[fold] = (m["a"], m["b"])
    return out


def load_trunk(system: str, device: str):
    """(trunk, CTC head or None)."""
    import torch

    from scripts.xai.adapters import XLSRTrunk

    if system == "l18":
        return XLSRTrunk.load(v1.XLSR, device=device), None
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    sha, pin = v1.sha256(ZV_CKPT), json.loads(PINS.read_text(encoding="utf-8"))["zero_vn_s42"]
    assert sha == pin["sha256"], "Zero-VN checkpoint differs from its pin"
    assert pin["temperature"] == ZV_TEMPERATURE
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download("facebook/wav2vec2-xlsr-53-espeak-cv-ft",
                                 revision="2c733782da5604684829819a5eb744c193fe9398",
                                 local_files_only=True)  # fmt: skip
    cfg = Wav2Vec2Config.from_pretrained(snapshot, vocab_size=40, pad_token_id=0)
    model = Wav2Vec2ForCTC(cfg)
    state = torch.load(ZV_CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    enc = model.wav2vec2
    head = FineTunedHead(enc.encoder.layer_norm, model.lm_head, ZV_TEMPERATURE)
    return XLSRTrunk(enc, n_layers=len(enc.encoder.layers), device=device), head


def load_models(system: str, trunk, zv_head, keys) -> dict:
    """{(corpus, fold, key): MDDExplainableModel} on the given trunk (real or Precomputed)."""
    import torch

    from asa_m3.single_encoder import DirectMDHead
    from scripts.xai.adapters import MDDExplainableModel, load_linear_head

    platt = json.loads((v1.HEADS / "platt.json").read_text(encoding="utf-8"))
    zv_platt = zerovn_platt() if system == "zerovn" else {}
    out = {}
    for corpus, fold in [*(("l2arctic", s) for s in v1.VN), ("epadb", "epadb")]:
        for key in keys:
            kind, seed = key.rsplit("_s", 1)
            if kind == "directmd":
                saved = torch.load(v1.HEADS / f"{fold}.pt", weights_only=True)
                md = DirectMDHead()
                md.load_state_dict(saved["state_dict"])
                model = MDDExplainableModel(trunk, "directmd", md, thresholds=saved["thresholds"])
            elif kind == "linear":
                ckpt = v1.linear_checkpoint(fold).parents[1] / f"seed_{seed}/best.pt"
                model = MDDExplainableModel(
                    trunk, "linear_l18", load_linear_head(ckpt),
                    artifacts=seed_artifacts(corpus, fold, int(seed)),
                    platt=(platt[fold]["a"], platt[fold]["b"]) if seed == "42" else None,
                )  # fmt: skip
            else:
                model = MDDExplainableModel(trunk, "linear_l18", zv_head,
                                            artifacts=zerovn_artifacts(corpus, fold),
                                            platt=zv_platt[fold])  # fmt: skip
            out[corpus, fold, key] = model
    return out


def encode(trunk, waves: np.ndarray):
    """Hidden states in batches of exactly ROWS rows, without any cache."""
    import torch

    from scripts.xai.adapters import normalise

    x = normalise(waves)
    out = []
    for a in range(0, len(x), ROWS):
        part = x[a : a + ROWS]
        full = np.concatenate([part, np.repeat(part[-1:], ROWS - len(part), 0)])
        with torch.no_grad():
            for b in chunks(ROWS, x.shape[1]):
                out.append(trunk.transformer(trunk.cnn(torch.from_numpy(full[b]).to(trunk.device))))
    return torch.cat(out)[: len(x)]


def chunks(rows: int, samples: int) -> list[slice]:
    """Long utterances do not fit in 4 GB eight at a time. All batches have the same size: the GPU
    rounds differently for another batch size, and two equal rows must give equal numbers."""
    limit = max(1, min(rows, 8 * 6 * 16000 // samples))
    size = max(k for k in range(1, limit + 1) if rows % k == 0)
    return [slice(a, min(a + size, rows)) for a in range(0, rows, size)]


# ---- population ----------------------------------------------------------------------------------


def make_context(system: str) -> dict:
    utts = {c: v1.load_utts(c) for c in v1.CORPORA}
    # the donor noise of v1, so that its silence-swap numbers must come out again
    donors = {c: v1.make_donors(utts[c], {t["utt"].sid for t in v1.select_targets(utts[c], 60)[0]})
              for c in v1.CORPORA}  # fmt: skip
    pool, prompts = talk_pool()
    deep, counts = {}, {}
    for c in v1.CORPORA:
        deep[c], counts[c] = select_deep(utts[c])
    code = ("adapters", "perturbations", "attributions", "metrics", "additive_noise", "reinit",
            "paper2_audit")  # fmt: skip
    return {"system": system, "utts": utts, "donors": donors, "pool": pool, "prompts": prompts,
            "deep": deep, "deep_counts": counts, "s": select_s(utts["l2arctic"]),
            "code_sha256": {n: v1.sha256(Path(__file__).with_name(f"{n}.py")) for n in code}}


def pack(out: dict, row: int) -> dict:
    return {"logit": [float(f"{v:.8g}") for v in out["logit"][row]],
            "p": [float(f"{v:.8g}") for v in out["p_error"][row]],
            "op2": out["decision_op2"][row].astype(int).tolist()}  # fmt: skip


def run_population(ctx: dict, device: str) -> None:
    trunk, zv = load_trunk(ctx["system"], device)
    stub = Precomputed(trunk.device)
    models = load_models(ctx["system"], stub, zv, KEYS[ctx["system"]])
    cache = v1.Cache(CACHE / f"population_{ctx['system']}.jsonl", "v2")
    for corpus in v1.CORPORA:
        t0, done = time.time(), 0
        for n, u in enumerate(ctx["utts"][corpus]):
            if u.sid in cache.data:
                continue
            waves, info = condition_waves(ctx, u, u.wave())

            def score(u=u, waves=waves, corpus=corpus):
                stub.h = encode(trunk, waves)
                res = {}
                for key in KEYS[ctx["system"]]:
                    out = models[corpus, v1.fold_of(corpus, u.speaker), key].predict_all(
                        waves, u.segments
                    )
                    res[key] = {c: pack(out, k) for k, c in enumerate(CONDITIONS)}
                return v1.clean(res)

            repaired, res = 0, score()
            while (again := score()) != res:  # accepted only when two full passes are identical
                repaired, res = repaired + 1, again
            for key, r in res.items():
                if r["zero_edit"] != r["clean"]:
                    raise RuntimeError(f"{u.sid} {key}: the unedited copy got another score")
            cache.add(u.sid, {"scores": res, "info": info, "repaired": repaired})
            done += 1
            if done % 50 == 0 or n + 1 == len(ctx["utts"][corpus]):
                pace = (time.time() - t0) / done
                print(f"population {ctx['system']} {corpus} {n + 1}/{len(ctx['utts'][corpus])} "
                      f"{pace:.2f} s/utterance", flush=True)  # fmt: skip


# ---- deep ----------------------------------------------------------------------------------------


def forget(trunk) -> None:
    trunk._cache.clear()
    trunk._cache_bytes = 0


def twice(trunk, compute):
    """compute() twice from the waveform; repeated until two runs in a row are identical."""
    forget(trunk)
    a = v1.clean(compute())
    while True:
        forget(trunk)
        b = v1.clean(compute())
        if a == b:
            return a
        a = b


def region_spans(u, i: int, seconds: float) -> dict:
    """target / near_speech / far_speech / silence partition the utterance (section 8.1)."""
    from scripts.xai.perturbations import subtract_intervals

    s = u.segments[i]
    target, whole = [(s.t_start, s.t_end)], [(0.0, seconds)]
    outside = subtract_intervals(whole, target)
    silence = [(a, min(b, seconds)) for a, b in subtract_intervals(u.silences, target)]
    speech = subtract_intervals(outside, silence)
    ring = [(max(0.0, s.t_start - 0.1), min(seconds, s.t_end + 0.1))]
    far = subtract_intervals(speech, ring)
    return {"target": target, "near_speech": subtract_intervals(speech, far), "far_speech": far,
            "all_speech": speech, "silence": silence, "outside": outside}  # fmt: skip


def region_occlusion(model, wav, u, i: int) -> dict:
    from scripts.xai import perturbations as pt

    spans = {k: v for k, v in region_spans(u, i, len(wav) / 16000).items() if v}
    keys = [(b, k) for b in pt.BASELINES for k in spans]
    batch = np.stack([wav, *(pt.mask_intervals(wav, spans[k], b) for b, k in keys)])
    out = model.predict_batch(batch, u.segments, i)
    res: dict = {"logit": out["logit"][0], "p_error": out["p_error"][0],
                 "op2": bool(out["decision_op2"][0]),
                 "seconds": {k: sum(b - a for a, b in v) for k, v in spans.items()},
                 **{b: {} for b in pt.BASELINES}}  # fmt: skip
    for n, (b, k) in enumerate(keys, start=1):
        res[b][k] = out["logit"][0] - out["logit"][n]
    return res


def faithfulness(model, wav, attr, rank_seed: int, u, i: int) -> dict:
    from scripts.xai import metrics as mt

    res = {}
    for name, a in {"ig": attr, "random": mt.random_ranking(len(attr), rank_seed)}.items():
        c = mt.comprehensiveness_and_deletion_auc(model, wav, a, u.segments, i)
        s = mt.sufficiency_and_insertion_auc(model, wav, a, u.segments, i)
        res[name] = {"comprehensiveness": c["comprehensiveness_pred"],
                     "sufficiency": s["sufficiency_pred"]}  # fmt: skip
    return res


def occlusion(model, wav, u, i: int, verify: bool = True) -> np.ndarray:
    """Delta logit of 40 ms pink-noise windows every 40 ms, interpolated to the 20 ms frames. The
    windows with the largest effect are computed again outside the cache; any difference means a
    faulty GPU row, and then the whole sweep is repeated."""
    from scripts.xai import perturbations as pt
    from scripts.xai.adapters import frame_centers

    centres = frame_centers((len(wav) - 400) // 320 + 1)
    mids = np.arange(centres[0], centres[-1] + 1e-9, 0.04)
    base = pt.baseline_wave(len(wav), "pink_noise")
    batch = np.stack([np.asarray(wav, np.float32), *(
        pt._blend(wav, base, pt._mask_weight(len(wav), [(m - 0.02, m + 0.02)], 5)) for m in mids
    )])  # fmt: skip
    while True:
        logit = model.predict_batch(batch, u.segments, i)["logit"]
        if not verify:
            break
        top = [0, *(1 + np.argsort(-np.abs(logit[0] - logit[1:]))[: ROWS - 1])]
        saved, size = model.trunk._cache.copy(), model.trunk._cache_bytes
        forget(model.trunk)
        again = model.predict_batch(batch[top], u.segments, i)["logit"]
        model.trunk._cache, model.trunk._cache_bytes = saved, size
        if np.isfinite(logit).all() and np.abs(again - logit[top]).max() < 1e-2:
            break
        print("  occlusion repeated after a GPU mismatch", flush=True)
        forget(model.trunk)
    return np.interp(centres, mids, logit[0] - logit[1:])


def localisation(attr: np.ndarray, u, i: int) -> dict:
    from scripts.xai import metrics as mt
    from scripts.xai.adapters import frames_of_interval

    T, s = len(attr), u.segments[i]
    S = frames_of_interval(T, s.t_start, s.t_end)
    S40 = mt.expand_frames(S, T, 40)
    sil = [frames_of_interval(T, a, b) for a, b in u.silences]
    B = np.setdiff1d(np.concatenate(sil), S) if sil else np.zeros(0, int)
    return {"mass40": mt.in_span_mass(attr, S40), "chance40": mt.chance_share(S40, T),
            "pointing40": mt.pointing_game_hit(attr, S40),
            "leakage": mt.silence_leakage_ratio(attr, B), "chance_sil": mt.chance_share(B, T)}


def reinit_check(model, wav, u, i: int, ig: dict, occ: np.ndarray) -> list[dict]:
    from scipy.stats import spearmanr

    from scripts.xai import attributions as at
    from scripts.xai.reinit import cascade

    x, x0 = at._input_and_baseline(model, wav, "zero")
    out = []
    for stage in cascade(model, SEED):
        other = at._ig(model, x, x0, u.segments, i, 40, ig["steps_used"], 0.0)["attr"]
        sweep = occlusion(model, wav, u, i, verify=False)
        out.append({
            "stage": stage,
            "logit": float(model.predict_batch(wav, u.segments, i)["logit"][0]),
            "rho_ig": float(spearmanr(np.abs(ig["attr"]), np.abs(other)).statistic),
            "rho_occ": float(spearmanr(np.abs(occ), np.abs(sweep)).statistic),
        })  # fmt: skip
    return out


def sweeps(models: list, t: dict, babble: np.ndarray) -> list[tuple]:
    """(clean, babble) occlusion of every model; models on one trunk share the encoder outputs."""
    out: list[list] = [[] for _ in models]
    for wav in (t["utt"].wave(), babble):
        forget(models[0].trunk)
        for k, model in enumerate(models):
            out[k].append(occlusion(model, wav, t["utt"], t["idx"]))
    return [(a, b) for a, b in out]


def deep_one(model, t: dict, occ: np.ndarray, occ_noisy: np.ndarray) -> dict:
    from scripts.xai import attributions as at

    u, i, wav = t["utt"], t["idx"], t["utt"].wave()
    while not np.isfinite((ig := at.integrated_gradients_frames(model, wav, u.segments, i))["attr"]
                          ).all():  # fmt: skip
        print("  IG repeated after a GPU mismatch", flush=True)
    res = {
        "ig": ig,
        "occ": occ,
        "loc_ig": localisation(ig["attr"], u, i),
        "loc_occ": localisation(occ, u, i),
        "loc_occ_babble": localisation(occ_noisy, u, i),
        "reinit": reinit_check(model, wav, u, i, ig, occ) if t["reinit"] else None,
    }
    res["regions"] = twice(model.trunk, lambda: region_occlusion(model, wav, u, i))
    res["faith"] = twice(model.trunk, lambda: faithfulness(
        model, wav, ig["attr"], SEED + t["number"], u, i))  # fmt: skip
    return v1.clean(res)


def s_bands(model, u, i: int) -> dict:
    """Delta logit when one band of the target segment becomes pink noise."""
    import torch

    from scripts.xai import perturbations as pt

    wav = u.wave()
    n, s, hop = len(wav), u.segments[i], 64
    x = torch.from_numpy(np.array(wav, np.float32))
    window = torch.hann_window(256)
    diff = torch.from_numpy(pt.baseline_wave(n, "pink_noise")) - x
    spec = torch.stft(diff, 256, hop, window=window, return_complex=True)
    freqs = np.arange(spec.shape[0]) * 16000 / 256
    times = np.arange(spec.shape[1]) * hop / 16000
    inside = pt._soft_band(times, s.t_start, s.t_end, hop / 16000)
    batch = [x.numpy()]
    for lo, hi in BANDS_KHZ:
        cell = np.outer(pt._soft_band(freqs, lo * 1000, hi * 1000, 125), inside)
        delta = torch.istft(torch.from_numpy(cell).float() * spec, 256, hop, window=window,
                            length=n)  # fmt: skip
        batch.append((x + delta).numpy())
    out = model.predict_batch(np.stack(batch), u.segments, i)
    return {"logit": out["logit"][0], "op2": bool(out["decision_op2"][0]),
            "bands": (out["logit"][0] - out["logit"][1:]).tolist()}  # fmt: skip


def deep_key(t: dict, key: str) -> str:
    return f"{t['utt'].sid}:{t['utt'].segments[t['idx']].phone_index}:{key}"


def prepare_deep(ctx: dict, device: str) -> tuple[dict, v1.Cache]:
    from scripts.xai import attributions as at

    if ctx["system"] == "zerovn":
        at.FRAMES_PER_BATCH = 700  # 24 layers instead of 18 in the same GPU memory
    trunk, zv = load_trunk(ctx["system"], device)
    models = load_models(ctx["system"], trunk, zv, DEEP_KEYS[ctx["system"]])
    return models, v1.Cache(CACHE / f"deep_{ctx['system']}.jsonl", "v2")


def noisy_babble(ctx: dict, u) -> np.ndarray:
    from scripts.xai.additive_noise import add_noise

    wav = u.wave()
    return add_noise(wav, noises(ctx, u, len(wav))[0]["babble"], u.segments, 10)


def run_deep(ctx: dict, device: str) -> None:
    models, cache = prepare_deep(ctx, device)
    keys = DEEP_KEYS[ctx["system"]]
    for t in ctx["s"]:
        for key in keys:
            name = "sband:" + deep_key(t, key)
            if name not in cache.data:
                model = models["l2arctic", t["utt"].speaker, key]
                cache.add(name, twice(model.trunk, lambda m=model, t=t: s_bands(
                    m, t["utt"], t["idx"])))  # fmt: skip
    print("s-bands done", flush=True)
    # corpora alternate, so an interrupted run has a random subset of both
    todo = [(c, t) for pair in zip(*(ctx["deep"][c] for c in v1.CORPORA), strict=True)
            for c, t in zip(v1.CORPORA, pair, strict=True)]  # fmt: skip
    t0, done = time.time(), 0
    for n, (corpus, t) in enumerate(todo):
        if all(deep_key(t, k) in cache.data for k in keys):
            continue
        both = [models[corpus, v1.fold_of(corpus, t["utt"].speaker), k] for k in keys]
        for key, model, occ in zip(keys, both, sweeps(both, t, noisy_babble(ctx, t["utt"])),
                                   strict=True):  # fmt: skip
            if deep_key(t, key) not in cache.data:
                cache.add(deep_key(t, key), deep_one(model, t, *occ))
        done += 1
        pace = (time.time() - t0) / done
        print(f"deep {ctx['system']} {n + 1}/{len(todo)} {corpus} {pace:.1f} s/target, "
              f"left ~{pace * (len(todo) - n - 1) / 60:.0f} min", flush=True)  # fmt: skip


def recheck(ctx: dict, device: str) -> None:
    """Random targets once more from the waveform; writes the largest differences."""
    models, cache = prepare_deep(ctx, device)
    worst: dict = defaultdict(float)
    n = 0
    for corpus in v1.CORPORA:
        plain = [t for t in ctx["deep"][corpus] if not t["reinit"]]
        for k in np.random.default_rng(SEED).choice(len(plain), N_RECHECK, replace=False):
            t = plain[int(k)]
            keys = DEEP_KEYS[ctx["system"]]
            both = [models[corpus, v1.fold_of(corpus, t["utt"].speaker), k] for k in keys]
            for key, model, occ in zip(keys, both, sweeps(both, t, noisy_babble(ctx, t["utt"])),
                                       strict=True):  # fmt: skip
                old = cache.data[deep_key(t, key)]
                new = deep_one(model, t, *occ)
                n += 1
                for part in ("loc_ig", "loc_occ", "loc_occ_babble"):
                    worst[part] = max(worst[part], *(abs(new[part][q] - old[part][q])
                                                     for q in old[part]))  # fmt: skip
                for b in ("zero", "pink_noise"):
                    worst["regions"] = max(worst["regions"], *(
                        abs(new["regions"][b][q] - v) for q, v in old["regions"][b].items()))
                for a in ("ig", "random"):
                    worst["faith"] = max(worst["faith"], *(
                        abs(new["faith"][a][q] - v) for q, v in old["faith"][a].items()))
            print("recheck", corpus, deep_key(t, ""), dict(worst), flush=True)
    v1.dump(CACHE / f"recheck_{ctx['system']}.json", {"n": n, "max_abs_difference": worst})


# ---- command line --------------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("stage", choices=("population", "deep", "recheck", "aggregate"))
    p.add_argument("--system", choices=tuple(KEYS), default="l18")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.stage == "aggregate":
        from scripts.xai import paper2_aggregate

        paper2_aggregate.main()
        return
    if args.device == "cuda" and v1.CHILD not in os.environ:
        v1.supervise()
        return
    import torch

    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.65)
    ctx = make_context(args.system)
    try:
        {"population": run_population, "deep": run_deep, "recheck": recheck}[args.stage](
            ctx, args.device
        )
    except torch.AcceleratorError as exc:
        print("GPU fault:", str(exc).splitlines()[0], flush=True)
        os._exit(v1.GPU_FAULT)


if __name__ == "__main__":
    main()

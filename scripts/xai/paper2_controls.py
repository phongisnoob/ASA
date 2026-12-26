"""Paper 2 v4: controlled frozen / fine-tuned ladder, external system, noise-trained heads, natural
fills and planted edits. Protocol: docs/reports/xai_audit/02_method_design_on_asa.md, section 9.

python scripts/xai/paper2_controls.py headonly --seed 42      train the frozen-encoder arm (GPU)
python scripts/xai/paper2_controls.py features                noisy layer-18 training features (GPU)
python scripts/xai/paper2_controls.py heads                   DirectMDHead arms (CPU)
python scripts/xai/paper2_controls.py population --system S   all test phones, 8 conditions (GPU)
python scripts/xai/paper2_controls.py fills --system S        noise and natural fills (GPU)
python scripts/xai/paper2_controls.py planted --system S      edits with a known place (GPU)
python scripts/xai/paper2_controls.py localise --system S     attribution against that place (GPU)

S: l18 | espeak | fullft42 | fullft52 | fullft62. Everything goes to .tmp/xai_v4 and is resumed;
exit code 75 means a GPU fault: run the same command again.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before CUDA starts

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts/multidataset"), str(REPO / "modules/m3/src")]
from scripts.xai import additive_noise as an  # noqa: E402
from scripts.xai import paper2_audit as p2  # noqa: E402
from scripts.xai import perturbations as pt  # noqa: E402
from scripts.xai import run_xai_demo as v1  # noqa: E402
from scripts.xai.adapters import SR, frames_of_interval  # noqa: E402

WORK = REPO / ".tmp/xai_v4"
PKG = REPO / ".tmp/v3_finetune/pkg"
SEEDS = p2.SEEDS
FULLFT = {42: "espeak_seed_42/epoch_12.pt", 52: "espeak_seed_52/epoch_13.pt",
          62: "espeak_seed_62/epoch_15.pt"}  # fmt: skip
SYSTEMS = ("l18", "espeak", *(f"fullft{s}" for s in SEEDS))
CONDS = ("clean", "pink_20", "pink_10", "babble_20", "babble_10", "babble_10_speech_only",
         "babble_10_silence_only", "swap_same")  # fmt: skip
# arm -> training copies: clean repeats, pink copies, babble copies
ARMS = {"clean1": (1, 0, 0), "clean3": (3, 0, 0), "pink": (1, 2, 0), "babble": (1, 0, 2),
        "multi": (1, 1, 1)}  # fmt: skip
FOLDS = (*v1.VN, "epadb")
SNR_RANGE = (5.0, 20.0)
DRAWS = 4  # natural fills and length-matched windows per target
N_PLANTED, N_LOCALISE = 150, 40
FIT = (0.8, 1.25)  # donor length / replaced length
GPU_FAULT = 75


# ---- training ------------------------------------------------------------------------------------


def snapshot() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download("facebook/wav2vec2-xlsr-53-espeak-cv-ft",
                                  revision="2c733782da5604684829819a5eb744c193fe9398",
                                  local_files_only=True))  # fmt: skip


def warm_rows() -> dict:
    from asa_m3 import raw_training as rt

    res = PKG / "code/resources"
    p2i = json.loads((res / "phone_to_id.json").read_text(encoding="utf-8"))
    return rt.cmu_rows_from_ipa(
        json.loads((snapshot() / "vocab.json").read_text(encoding="utf-8")),
        json.loads((res / "espeak_ipa_to_arpabet.json").read_text(encoding="utf-8")),
        p2i.get("phone_to_id", p2i),
    )


def train_headonly(seed: int) -> None:
    """The Zero-VN trainer, data and schedule with every encoder weight frozen."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from asa_m3 import raw_training as rt

    out = WORK / f"headonly/seed_{seed}"
    if (out / "head.pt").is_file():
        return
    with tarfile.open(PKG / "code/asa_m3.tar") as t:
        member = t.extractfile("asa_m3/raw_training.py")
        assert member is not None
        shipped = member.read().decode("utf-8").split()
    assert shipped == Path(rt.__file__).read_text(encoding="utf-8").split(), (
        "the trainer differs from the one that made Zero-VN")
    wavs = WORK / "wav"
    if not (wavs / "DONE").is_file():
        for tar in sorted(PKG.glob("wav_*.tar")):
            with tarfile.open(tar) as t:
                t.extractall(wavs, filter="data")
        (wavs / "DONE").touch()
    reference = json.loads((v1.REPO / ".tmp/v3_retrain_dl/runs" / f"espeak_seed_{seed}"
                            / "provenance.json").read_text(encoding="utf-8"))  # fmt: skip
    assert v1.sha256(PKG / "stage1_split.csv") == reference["split_sha256"]
    config = rt.RawTrainingConfig(**reference["config"])
    config.trainable_top_layers, config.top_k = 0, 1
    model = rt.build_model(snapshot(), config, warm_rows())
    assert sorted(n for n, p in model.named_parameters() if p.requires_grad) == [
        "lm_head.bias", "lm_head.weight"]  # fmt: skip
    items = {k: rt.read_split(PKG / "stage1_split.csv", k, wavs) for k in ("train", "validation")}
    assert [len(v) for v in items.values()] == [reference["n_train"], reference["n_dev"]]
    for old in out.glob("*"):  # an interrupted attempt starts again from the same seed
        old.unlink()
    with sdpa_kernel(SDPBackend.MATH):
        done = rt.train(model, items["train"], items["validation"], config, out, "cuda",
                        log=lambda s: print(s[:300], flush=True))  # fmt: skip
    epoch = done["top_k_by_dev_per"][0]["epoch"]
    ckpt = out / f"epoch_{epoch:02d}.pt"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    torch.save({k: state[f"lm_head.{k}"].float() for k in ("weight", "bias")}, out / "head.pt")
    ckpt.unlink()
    print("DONE headonly", seed, done["top_k_by_dev_per"], flush=True)


def training_sets() -> dict[str, list[dict]]:
    import ablate_single_encoder as ab

    audio = {r["utterance_id"]: r["audio_path"] for r in ab.tr.read_csv(v1.MANIFEST)
             if r["dataset"] == "epadb"}  # fmt: skip
    sets = {"l2arctic": ab.load_vn(), "epadb": ab.load_epadb("m4_calibration_dev")}
    for corpus, utts in sets.items():
        for u in utts:
            sid = u["sample_id"]
            u["wav"] = v1.VN_WAV / f"{sid}.wav" if corpus == "l2arctic" else Path(audio[sid])
    return sets


def noisy_copies(wav: np.ndarray, sid: str, segments, pool: list) -> dict[str, np.ndarray]:
    """pink_0, pink_1, babble_0, babble_1; `pool` holds the voices of the OTHER corpus."""
    out = {}
    for k in range(2):
        tag = f"train{k}:{sid}"
        snr = np.random.default_rng(an.seed_of("v4", tag)).uniform(*SNR_RANGE, 2)
        noise = {"pink": an.pink_noise(len(wav), tag),
                 "babble": an.babble_noise(len(wav), tag, "", "", pool)[0]}  # fmt: skip
        for name, level in zip(noise, snr, strict=True):
            out[f"{name}_{k}"] = an.add_noise(wav, noise[name], segments, float(level))
    return out


def training_features() -> None:
    """Pooled [n_phones, 2048] inputs of DirectMDHead for the clean and the noisy copies. The pool
    has no trained weights (one layer), so the head can be trained on them directly."""
    import ablate_single_encoder as ab
    import torch

    from asa_m3.single_encoder import DirectMDHead
    from scripts.xai.adapters import XLSRTrunk, load_raw_wave, segments_from_m2

    trunk = XLSRTrunk.load(v1.XLSR, device="cuda")
    pool, _ = p2.talk_pool()
    pooler = DirectMDHead().requires_grad_(False)
    other = {"l2arctic": "epadb", "epadb": "l2arctic"}
    for corpus, utts in training_sets().items():
        by_id = {u["sample_id"]: u for u in utts}
        for n, x in enumerate(ab.md_examples(utts)):
            path = WORK / f"features/{corpus}/{x['sample_id']}.pt"
            if path.is_file():
                continue
            u = by_id[x["sample_id"]]
            wav = load_raw_wave(u["wav"])
            copies = noisy_copies(wav, u["sample_id"], segments_from_m2(u["m2"]),
                                  pool[other[corpus]])  # fmt: skip
            waves = np.stack(list(copies.values()))
            h = agree(lambda w=waves: p2.encode(trunk, w).cpu())
            assert h.shape[1] == len(x["x"]), x["sample_id"]
            seg = torch.from_numpy(x["seg"])
            feats = {"clean": pooler.pool(torch.from_numpy(x["x"]), seg)}
            feats |= {k: pooler.pool(row, seg) for k, row in zip(copies, h, strict=True)}
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"feats": feats, "phone": torch.from_numpy(x["phone"]),
                        "y": torch.from_numpy(x["y"]), "speaker": x["speaker"],
                        "sample_id": x["sample_id"]}, path.with_suffix(".tmp"))  # fmt: skip
            path.with_suffix(".tmp").replace(path)
            if n % 100 == 0:
                print("features", corpus, n, "of", len(utts), flush=True)


def arm_copies(arm: str) -> list[str]:
    clean, pink, babble = ARMS[arm]
    if pink + babble == 0:
        return ["clean"] * clean
    return ["clean"] * clean + [f"pink_{k}" for k in range(pink)] + [
        f"babble_{k}" for k in range(babble)]  # fmt: skip


def train_pooled(examples: list[tuple], seed: int, epochs: int = 8):
    """ablate_single_encoder.train_md on pooled inputs: same draws, same updates."""
    import random

    import torch

    from asa_m3.single_encoder import DirectMDHead, bce_loss

    torch.manual_seed(seed)
    rng = random.Random(seed)
    head = DirectMDHead()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    ys = torch.cat([y for _, _, y in examples]).numpy()
    pos_weight = float((len(ys) - ys.sum()) / max(ys.sum(), 1))
    for _ in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        head.train()
        for i in order:
            z, phone, y = examples[i]
            loss = bce_loss(pooled_logits(head, z, phone), y, pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return head.eval()


def pooled_logits(head, z, phone):
    import torch

    return head.mlp(torch.cat([z, head.phone(phone)], -1)).squeeze(-1)


def train_heads() -> None:
    import torch

    torch.set_num_threads(6)
    data = {c: [torch.load(f, weights_only=True)
                for f in sorted((WORK / f"features/{c}").glob("*.pt"))]
            for c in v1.CORPORA}  # fmt: skip
    # md_examples keeps the sorted order of sample ids for L2-ARCTIC and manifest order for EpaDB
    order = {u["sample_id"]: k for us in training_sets().values() for k, u in enumerate(us)}
    for fold in FOLDS:
        utts = sorted(data["epadb" if fold == "epadb" else "l2arctic"],
                      key=lambda u: order[u["sample_id"]])  # fmt: skip
        train = [u for u in utts if u["speaker"] != fold]
        for arm in ARMS:
            for seed in SEEDS:
                out = WORK / f"heads/{fold}_{arm}_s{seed}.pt"
                if out.is_file():
                    continue
                t0 = time.time()
                examples = [(u["feats"][c], u["phone"], u["y"])
                            for c in arm_copies(arm) for u in train]  # fmt: skip
                head = train_pooled(examples, seed)
                out.parent.mkdir(parents=True, exist_ok=True)
                torch.save(head.state_dict(), out)
                print("head", fold, arm, seed, f"{time.time() - t0:.0f} s", flush=True)


# ---- systems -------------------------------------------------------------------------------------


def load_system(system: str, stub: bool):
    """(trunk, {(fold, key): MDDExplainableModel}). With `stub` the models read precomputed hidden
    states from models' trunk `.h`; otherwise they run the encoder themselves."""
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    from asa_m3 import raw_training as rt
    from asa_m3.single_encoder import DirectMDHead
    from scripts.xai.adapters import MDDExplainableModel, XLSRTrunk, load_linear_head

    if system == "l18":
        trunk = XLSRTrunk.load(v1.XLSR, device="cuda")
        host: Any = p2.Precomputed(trunk.device) if stub else trunk
        models = {}
        for fold in FOLDS:
            for seed in SEEDS:
                for arm in ARMS:
                    head = DirectMDHead()
                    head.load_state_dict(torch.load(WORK / f"heads/{fold}_{arm}_s{seed}.pt",
                                                    weights_only=True))  # fmt: skip
                    models[fold, f"{arm}_s{seed}"] = MDDExplainableModel(host, "directmd", head)
                ckpt = v1.linear_checkpoint(fold).parents[1] / f"seed_{seed}/best.pt"
                models[fold, f"linear_s{seed}"] = MDDExplainableModel(
                    host, "linear_l18", load_linear_head(ckpt))  # fmt: skip
        return trunk, models

    snap = snapshot()
    if system == "espeak":
        source = Wav2Vec2ForCTC.from_pretrained(snap, local_files_only=True)
        w, b = rt.warm_head(source.lm_head.weight.data, source.lm_head.bias.data, warm_rows())
        weights = {"public": {"weight": w, "bias": b}}
        for seed in SEEDS:
            weights[f"headonly_s{seed}"] = torch.load(WORK / f"headonly/seed_{seed}/head.pt",
                                                      weights_only=True)  # fmt: skip
        encoder = source.wav2vec2
    else:
        seed = int(system[-2:])
        ckpt = p2.ZV_RUNS / FULLFT[seed]
        pin = json.loads(p2.PINS.read_text(encoding="utf-8"))[f"zero_vn_s{seed}"]
        assert v1.sha256(ckpt) == pin["sha256"], "Zero-VN checkpoint differs from its pin"
        model = Wav2Vec2ForCTC(Wav2Vec2Config.from_pretrained(snap, vocab_size=40, pad_token_id=0))
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(
            {k: v.float() if v.is_floating_point() else v for k, v in state.items()})
        weights = {f"fullft_s{seed}": model.lm_head.state_dict()}
        encoder = model.wav2vec2
    trunk = XLSRTrunk(encoder, n_layers=len(encoder.encoder.layers), device="cuda")
    host = p2.Precomputed(trunk.device) if stub else trunk
    models = {}
    for key, state in weights.items():
        head = torch.nn.Linear(1024, 40)
        head.load_state_dict(state)
        model = MDDExplainableModel(host, "linear_l18",
                                    p2.FineTunedHead(encoder.encoder.layer_norm, head, 1.0))
        models |= {(fold, key): model for fold in FOLDS}
    return trunk, models


def agree(compute, equal=None):
    """compute() until two passes in a row are identical and finite (this GPU misreads rows)."""
    import torch

    prev = compute()
    while True:
        cur = compute()
        if isinstance(cur, torch.Tensor):
            if torch.equal(cur, prev) and bool(torch.isfinite(cur).all()):
                return cur
        elif cur == prev:
            return cur
        print("  repeated after a GPU mismatch", flush=True)
        prev = cur


def score_rows(trunk, models: dict, fold: str, u, waves: np.ndarray, only=None) -> dict:
    """{key: [row][phone] logits}, accepted after two identical passes."""
    mine = {k: m for (f, k), m in models.items() if f == fold}
    host = next(iter(mine.values())).trunk

    def once():
        host.h = p2.encode(trunk, waves)
        return v1.clean({k: [[float(f"{x:.8g}") for x in row] for row in
                             m.predict_all(waves, u.segments, only=only)["logit"]]
                         for k, m in mine.items()})  # fmt: skip

    return agree(once)


# ---- stages on test speech -----------------------------------------------------------------------


def run_population(system: str) -> None:
    ctx = p2.make_context("l18")
    trunk, models = load_system(system, stub=True)
    rows = [p2.CONDITIONS.index(c) for c in CONDS]
    cache = v1.Cache(WORK / f"out/population_{system}.jsonl", "v4")
    t0, done = time.time(), 0
    for corpus in v1.CORPORA:
        for u in ctx["utts"][corpus]:
            if u.sid not in cache.data:
                waves = p2.condition_waves(ctx, u, u.wave())[0][rows]
                cache.add(u.sid, score_rows(trunk, models, v1.fold_of(corpus, u.speaker), u, waves))
                done += 1
                if done % 50 == 0:
                    print("population", system, corpus, done, f"{(time.time() - t0) / done:.2f} "
                          "s/utterance", flush=True)  # fmt: skip


def speech_of(u) -> np.ndarray:
    """The utterance without its silences."""
    wav = u.wave()
    return wav[an.speech_samples(len(wav), u.segments)]


def natural_wave(ctx: dict, u, n: int, tag: str) -> np.ndarray:
    """Speech of the same speaker from other sentences, as long and as loud as the target's."""
    prompt = ctx["prompts"].get(u.sid)
    others = [o for o in ctx["utts"][u.corpus] if o.speaker == u.speaker and o.sid != u.sid
              and (prompt is None or ctx["prompts"].get(o.sid) != prompt)]  # fmt: skip
    rng = np.random.default_rng(an.seed_of("natural", tag))
    parts: list[np.ndarray] = []
    for k in rng.permutation(len(others)):
        parts.append(speech_of(others[k]))
        if sum(map(len, parts)) >= 2 * n:
            break
    x = np.resize(np.concatenate(parts), 2 * n)
    x = x[int(rng.integers(n)) :][:n].astype(np.float32)
    wav = u.wave()
    return x * np.float32(an._rms(wav[an.speech_samples(n, u.segments)]) / an._rms(x))


def matched_windows(far: list, d: float, tag: str) -> list[tuple[float, float]]:
    """DRAWS windows of length d, uniform over the starts that fit inside far speech."""
    room = [(a, b - d) for a, b in far if b - a >= d]
    if not room:
        return []
    rng = np.random.default_rng(an.seed_of("matched", tag))
    size = np.array([b - a + 1e-9 for a, b in room])
    out = []
    for k in rng.choice(len(room), DRAWS, p=size / size.sum()):
        t = float(rng.uniform(room[k][0], room[k][1] + 1e-12))
        out.append((t, t + d))
    return out


def fill_rows(ctx: dict, u, i: int) -> tuple[list[list], np.ndarray]:
    """[[fill, region, draw], ...] and one waveform each; the first row is the clean audio."""
    wav, s = u.wave(), u.segments[i]
    tag = f"{u.sid}:{s.phone_index}"
    spans = p2.region_spans(u, i, len(wav) / SR)
    windows = matched_windows(spans["far_speech"], s.t_end - s.t_start, tag)
    names: list[list] = [["clean", "", 0]]
    waves = [wav]
    fills = [("pink", 0, pt.baseline_wave(len(wav), "pink_noise"))]
    fills += [("natural", k, natural_wave(ctx, u, len(wav), f"{tag}:{k}")) for k in range(DRAWS)]
    for fill, k, other in fills:
        regions = {r: spans[r] for r in ("target", "far_speech", "outside") if spans[r]}
        chosen = {"matched": windows[k : k + 1]} if fill == "natural" else {}
        for region, where in (regions | chosen).items():
            if where:
                names.append([fill, region, k])
                waves.append(pt._blend(wav, other, pt._mask_weight(len(wav), where, 5)))
        if fill == "pink":
            for j, w in enumerate(windows):
                names.append(["pink", "matched", j])
                waves.append(pt._blend(wav, other, pt._mask_weight(len(wav), [w], 5)))
    return names, np.stack(waves)


def run_fills(system: str) -> None:
    ctx = p2.make_context("l18")
    trunk, models = load_system(system, stub=True)
    cache = v1.Cache(WORK / f"out/fills_{system}.jsonl", "v4")
    for corpus in v1.CORPORA:
        for n, t in enumerate(ctx["deep"][corpus]):
            u, i, key = t["utt"], t["idx"], p2.deep_key(t, "")
            if key in cache.data:
                continue
            names, waves = fill_rows(ctx, u, i)
            res = score_rows(trunk, models, v1.fold_of(corpus, u.speaker), u, waves, only=[i])
            cache.add(key, {"sid": u.sid, "speaker": u.speaker, "corpus": corpus,
                            "label": t["label"], "rows": names,
                            "logit": {k: [r[0] for r in v] for k, v in res.items()}})  # fmt: skip
            if n % 50 == 0:
                print("fills", system, corpus, n, flush=True)


def donor_table(utts: list) -> dict[str, list[tuple]]:
    """{speaker: [(utterance, position)]} of phones labelled correct."""
    out: dict[str, list[tuple]] = {}
    for u in utts:
        out.setdefault(u.speaker, []).extend(
            (u, i) for i in sorted(u.phones) if u.phones[i]["label"] == "correct"
        )
    return out


def seconds(u, i: int) -> float:
    return u.segments[i].t_end - u.segments[i].t_start


def splice(wav: np.ndarray, place, donor_utt, j: int) -> np.ndarray:
    """Put phone j of `donor_utt` at `place`, stretched to fit and at the loudness of `wav`."""
    a, b = round(place.t_start * SR), min(round(place.t_end * SR), len(wav))
    src, d = donor_utt.wave(), donor_utt.segments[j]
    x = src[round(d.t_start * SR) : round(d.t_end * SR)].astype(np.float64)
    fitted = np.interp(np.linspace(0, len(x) - 1, b - a), np.arange(len(x)), x)
    other = np.zeros(len(wav), np.float32)
    other[a:b] = fitted * an._rms(wav) / an._rms(src)
    return pt._blend(wav, other, pt._mask_weight(len(wav), [(a / SR, b / SR)], 5))


def plan_edits(donors: list[tuple], u, i: int) -> list[dict] | None:
    """Two edits per kind for the correct phone i of u; None if the speaker has no fitting donor."""
    s = u.segments[i]
    rng = np.random.default_rng(an.seed_of("planted", u.sid, s.phone_index))
    vowel = s.phone in v1.VOWELS
    d = seconds(u, i)
    fits = [(o, j) for o, j in donors if o.sid != u.sid and FIT[0] <= seconds(o, j) / d <= FIT[1]]
    same = [x for x in fits if x[0].segments[x[1]].phone == s.phone]
    diff = [x for x in fits if x[0].segments[x[1]].phone != s.phone
            and (x[0].segments[x[1]].phone in v1.VOWELS) == vowel]  # fmt: skip
    if len(same) < 2 or len(diff) < 2:
        return None
    out = [{"kind": "same@target", "place": i, "donor": same[k]}
           for k in rng.choice(len(same), 2, replace=False)]  # fmt: skip
    far = []
    for k in rng.permutation(len(diff)):
        o, j = diff[k]
        room = [q for q, r in enumerate(u.segments)
                if (r.t_start > s.t_end + 0.1 or r.t_end < s.t_start - 0.1)
                and r.phone != o.segments[j].phone
                and FIT[0] <= seconds(o, j) / (r.t_end - r.t_start) <= FIT[1]]  # fmt: skip
        if room:
            out.append({"kind": "diff@target", "place": i, "donor": (o, j)})
            far.append({"kind": "diff@far", "place": int(rng.choice(room)), "donor": (o, j)})
        if len(far) == 2:
            return out + far
    return None


def planted_sample(utts: list) -> list[tuple]:
    """[(utterance, position, edits)]: N_PLANTED correct phones, at most one per utterance."""
    donors = donor_table(utts)
    rng = np.random.default_rng(p2.SEED)
    pool = [(u, i) for us in donors.values() for u, i in us if p2.has_frame(u, i)]
    out, used = [], set()
    for k in rng.permutation(len(pool)):
        u, i = pool[k]
        if u.sid in used or (edits := plan_edits(donors[u.speaker], u, i)) is None:
            continue
        used.add(u.sid)
        out.append((u, i, edits))
        if len(out) == N_PLANTED:
            break
    return out


def edited(u, e: dict) -> np.ndarray:
    return splice(u.wave(), u.segments[e["place"]], *e["donor"])


def describe(u, e: dict) -> dict:
    o, j = e["donor"]
    r = u.segments[e["place"]]
    return {"kind": e["kind"], "span": [r.t_start, r.t_end], "phone": o.segments[j].phone,
            "donor": o.sid}  # fmt: skip


def run_planted(system: str) -> None:
    ctx = p2.make_context("l18")
    trunk, models = load_system(system, stub=True)
    cache = v1.Cache(WORK / f"out/planted_{system}.jsonl", "v4")
    for corpus in v1.CORPORA:
        sample = planted_sample(ctx["utts"][corpus])
        print("planted", system, corpus, len(sample), "phones", flush=True)
        for u, i, edits in sample:
            key = f"{u.sid}:{u.segments[i].phone_index}"
            if key in cache.data:
                continue
            waves = np.stack([u.wave(), *(edited(u, e) for e in edits)])
            res = score_rows(trunk, models, v1.fold_of(corpus, u.speaker), u, waves, only=[i])
            cache.add(key, {"sid": u.sid, "speaker": u.speaker, "corpus": corpus,
                            "edits": [describe(u, e) for e in edits],
                            "logit": {k: [r[0] for r in v] for k, v in res.items()}})  # fmt: skip


def place_auc(change: np.ndarray, frames: np.ndarray) -> float:
    """ROC-AUC of |attribution change| for the frames that were edited (0.5 = chance)."""
    from scipy.stats import rankdata

    y = np.zeros(len(change), bool)
    y[frames] = True
    if y.all() or not y.any():
        return float("nan")
    r = rankdata(np.abs(change))
    n = y.sum()
    return float((r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def run_localise(system: str) -> None:
    from scripts.xai import attributions as at

    if system != "l18":
        at.FRAMES_PER_BATCH = 700  # 24 layers instead of 18 in the same GPU memory
    ctx = p2.make_context("l18")
    trunk, models = load_system(system, stub=False)
    keys = [k for k in dict.fromkeys(k for _, k in models)
            if k in ("clean1_s42", "linear_s42", "public", "headonly_s42", "fullft_s42")]
    cache = v1.Cache(WORK / f"out/localise_{system}.jsonl", "v4")
    for corpus in v1.CORPORA:
        for n, (u, i, edits) in enumerate(planted_sample(ctx["utts"][corpus])[:N_LOCALISE]):
            chosen = [next(e for e in edits if e["kind"] == k) for k in ("diff@target", "diff@far")]
            for key in keys:
                name = f"{u.sid}:{u.segments[i].phone_index}:{key}"
                if name in cache.data:
                    continue
                model = models[v1.fold_of(corpus, u.speaker), key]

                def attribution(wav, model=model, u=u, i=i):
                    p2.forget(trunk)
                    while True:
                        ig = at.integrated_gradients_frames(model, wav, u.segments, i)["attr"]
                        if np.isfinite(ig).all():
                            break
                    occ = p2.occlusion(model, wav, u, i)
                    return {"ig": ig, "occ": occ,
                            "logit": float(model.predict_batch(wav, u.segments, i)["logit"][0])}

                base = attribution(u.wave())
                res = {}
                for e in chosen:
                    new = attribution(edited(u, e))
                    r = u.segments[e["place"]]
                    frames = frames_of_interval(len(base["ig"]), r.t_start, r.t_end)
                    res[e["kind"]] = {"d_logit": new["logit"] - base["logit"],
                                      "n_frames": len(frames), "n": len(base["ig"]),
                                      **{f"auc_{a}": place_auc(new[a] - base[a], frames)
                                         for a in ("ig", "occ")}}  # fmt: skip
                cache.add(name, {"sid": u.sid, "speaker": u.speaker, "corpus": corpus,
                                 "key": key, "edits": res})  # fmt: skip
            print("localise", system, corpus, n + 1, flush=True)


def main() -> None:
    import torch

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = {"population": run_population, "fills": run_fills, "planted": run_planted,
              "localise": run_localise}  # fmt: skip
    p.add_argument("stage", choices=("headonly", "features", "heads", *stages))
    p.add_argument("--system", choices=SYSTEMS, default="l18")
    p.add_argument("--seed", type=int, choices=SEEDS, default=42)
    args = p.parse_args()
    try:
        if args.stage == "headonly":
            train_headonly(args.seed)
        elif args.stage == "heads":
            train_heads()
        else:
            torch.use_deterministic_algorithms(True, warn_only=False)
            if args.stage == "features":
                training_features()
            else:
                stages[args.stage](args.system)
    except torch.AcceleratorError as e:
        print("GPU fault:", str(e).splitlines()[0], flush=True)
        os._exit(GPU_FAULT)


if __name__ == "__main__":
    main()

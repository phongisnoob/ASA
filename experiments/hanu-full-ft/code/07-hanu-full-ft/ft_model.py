"""Dữ liệu, mô hình student và vòng huấn luyện của thí nghiệm 07-hanu-full-ft (chạy trên Colab).

Student (mọi cấu hình): encoder zero_vn_6spk 24 tầng + đầu CTC 40 lớp + DirectMDHead trên tầng 18.
Nhãn giả của HANU chỉ đi vào BCE của DirectMDHead, không bao giờ vào CTC: `Utt.ref` của HANU luôn là
None và `batch_loss` chỉ đọc `ref` của câu nhãn thật.
Test không bao giờ vào huấn luyện: mọi hàm học tham số gọi `guard` ở dòng đầu.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from fullft_common import LAMBDA_U, MDD_LAYER, P_CORRECT, P_ERROR, PHONE_FIELDS, SETS, UTT_FIELDS

ASA = Path(os.environ["ASA_DIR"]).resolve()
sys.path[:0] = [str(ASA / p) for p in ("scripts/multidataset", "modules/m2/src", "modules/m3/src",
                                       "modules/m4/src")]  # fmt: skip
import ablate_single_encoder as abl  # noqa: E402

from asa_m3 import raw_training as rt  # noqa: E402
from asa_m3.cli import inventory  # noqa: E402
from asa_m3.ctc import greedy_decode  # noqa: E402
from asa_m3.metrics import align_counts  # noqa: E402
from asa_m3.single_encoder import DirectMDHead, bce_loss  # noqa: E402
from asa_m3.timing import frame_intervals  # noqa: E402

P2I = inventory().phone_to_id
I2P = {i: p for p, i in P2I.items()}
XLSR_REPO = "facebook/wav2vec2-xls-r-300m"
XLSR_REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"
XLSR_BIN_SHA256 = "d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0"
# seed -> (epoch, SHA-256); build_notebook.py kiểm tra khớp code/drive_manifest.json.
ZERO_VN = {
    42: (11, "d0e6094b1d317302dacc2a130cce23f2f5182c0f318b80e7d978841af837313b"),
    52: (13, "bfa6931ad67eb7a9d84a64a245e1332923f0c8cbaf3aee72863e7441a50213c6"),
    62: (12, "e3531ec7f9bee47327851f9bdb46c682af867385282df1ffc3f79f13c6dd96fc"),
}
TRAIN_SETS = ("labelled_train", "hanu_train")
HP = {
    "layer": MDD_LAYER, "lambda_u": LAMBDA_U, "p_correct": P_CORRECT, "p_error": P_ERROR,
    "head_epochs": 8,  # DirectMDHead từ đầu (A và teacher), như ablate_single_encoder.train_md
    "ctc_epochs": 12,  # đầu CTC tuyến tính của teacher; bản gốc fit-linear đạt đỉnh ở epoch 5-10
    "top_lr": 2e-5, "layer_decay": 0.92, "ctc_lr": 2e-5, "mdd_lr": 1e-4,
    "weight_decay": 0.01, "warmup_ratio": 0.1, "clip_norm": 1.0,
    "step_seconds": 64.0,  # audio nhãn thật mỗi bước tối ưu; HANU thêm một lượng bằng thế
}  # fmt: skip


def sha256(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# ---- gói dữ liệu -------------------------------------------------------------------------------


@dataclass
class Utt:
    sample_id: str
    set: str
    corpus: str
    speaker_id: str
    audio_path: str
    seconds: float
    wav_sha256: str
    ref: list[int] | None  # âm nghe được (nhãn người); None = không dùng cho CTC và PER
    index: np.ndarray  # phone_index
    phone: list[str]
    word: list[int | None]
    start: np.ndarray
    end: np.ndarray
    y: np.ndarray  # 1 = lỗi, 0 = đúng, nan = không có nhãn


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_pack(pack: Path) -> dict[str, list[Utt]]:
    """set -> danh sách câu. Âm vị không có mốc thời gian bị bỏ (đếm và in ra)."""
    refs = json.loads((pack / "refs.json").read_text(encoding="utf-8"))
    phones: dict[str, list[dict]] = {}
    no_time = 0
    for r in read_csv(pack / "phones.csv"):
        assert tuple(r) == PHONE_FIELDS, tuple(r)
        if r["start_s"] == "" or r["end_s"] == "":
            no_time += 1
            continue
        phones.setdefault(r["sample_id"], []).append(r)
    out: dict[str, list[Utt]] = {s: [] for s in SETS}
    empty = 0
    for r in read_csv(pack / "utterances.csv"):
        assert tuple(r) == UTT_FIELDS, tuple(r)
        ps = sorted(phones.get(r["sample_id"], []), key=lambda p: int(p["phone_index"]))
        empty += not ps
        hanu = r["set"].startswith("hanu")
        ref = None if hanu else refs.get(r["sample_id"])
        assert not hanu or (r["sample_id"] not in refs and not any(p["label"] for p in ps)), \
            f"{r['sample_id']}: HANU không được có nhãn trong gói"  # fmt: skip
        out[r["set"]].append(Utt(
            r["sample_id"], r["set"], r["corpus"], r["speaker_id"], str(pack / r["wav"]),
            float(r["duration_s"]), r["wav_sha256"],
            [P2I[p] for p in ref] if ref and all(p in P2I for p in ref) else None,
            np.array([int(p["phone_index"]) for p in ps], int), [p["phone"] for p in ps],
            [int(p["word_index"]) if p["word_index"] else None for p in ps],
            np.array([float(p["start_s"]) for p in ps]), np.array([float(p["end_s"]) for p in ps]),
            np.array([{"": np.nan, "correct": 0.0}.get(p["label"], 1.0) for p in ps], np.float32),
        ))  # fmt: skip
    if no_time or empty:
        print(f"{no_time} âm vị không có mốc thời gian (không chấm); {empty} câu không có alignment "
              "(vẫn dùng cho CTC và PER nếu có chuỗi âm nghe được)")  # fmt: skip
    return out


def verify_alignments(data: dict[str, list[Utt]]) -> dict:
    """Kiểm tra alignment đi kèm gói (M2/MFA chạy sẵn ở local; Colab không chạy MFA)."""
    import soundfile as sf

    bad, seen, n = Counter(), {}, 0
    for u in (u for us in data.values() for u in us):
        if u.sample_id in seen:
            continue
        seen[u.sample_id] = u
        n += len(u.phone)
        info = sf.info(u.audio_path)
        bad["wav sai định dạng"] += (info.samplerate, info.channels) != (16000, 1)
        bad["wav sai SHA-256"] += sha256(Path(u.audio_path)) != u.wav_sha256
        bad["độ dài khác utterances.csv"] += abs(info.duration - u.seconds) > 0.05
        bad["âm vị ngoài inventory"] += sum(p not in P2I for p in u.phone)
        bad["mốc thời gian sai"] += int(((u.start < 0) | (u.end < u.start)
                                         | (u.end > info.duration + 0.1)).sum())  # fmt: skip
        bad["âm vị không theo thứ tự"] += int((np.diff(u.index) <= 0).any()
                                              or (np.diff(u.start) < -1e-6).any())  # fmt: skip
    errors = {k: v for k, v in bad.items() if v}
    assert not errors, f"Alignment trong gói có lỗi: {errors}"
    return {"utterances": len(seen), "phones": n}


def guard(utts: list[Utt], data: dict[str, list[Utt]]) -> None:
    """Chặn rò rỉ: chỉ tập TRAIN_SETS, không trùng người nói hay file audio với mọi tập còn lại."""
    held = [u for s, us in data.items() if s not in TRAIN_SETS for u in us]
    speakers = {(u.corpus, u.speaker_id) for u in held}
    wavs = {u.wav_sha256 for u in held}
    for u in utts:
        assert u.set in TRAIN_SETS, f"{u.sample_id} thuộc {u.set}, không được dùng để học"
        assert (u.corpus, u.speaker_id) not in speakers, f"{u.speaker_id} có trong tập chọn/đánh giá"
        assert u.wav_sha256 not in wavs, f"{u.sample_id}: audio có trong tập chọn/đánh giá"


# ---- mô hình -----------------------------------------------------------------------------------


class Student(torch.nn.Module):
    def __init__(self, ctc: torch.nn.Module, mdd: DirectMDHead | None = None):
        super().__init__()
        self.ctc = ctc
        self.mdd = mdd or DirectMDHead(hidden=ctc.config.hidden_size)


def ctc_model(xlsr: Path, state: dict | None = None) -> torch.nn.Module:
    """Wav2Vec2ForCTC 40 lớp theo config XLS-R. Tắt SpecAugment vì nó che cả âm vị cần chấm."""
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    model = Wav2Vec2ForCTC(Wav2Vec2Config.from_pretrained(
        str(xlsr), vocab_size=rt.NUM_CLASSES, pad_token_id=0, layerdrop=0.0,
        apply_spec_augment=False))  # fmt: skip
    if state is not None:
        model.load_state_dict({k: v.float() if v.is_floating_point() else v
                               for k, v in state.items()})  # fmt: skip
    return model.eval()


def load_zero_vn(path: Path, seed: int, xlsr: Path) -> torch.nn.Module:
    assert sha256(path) == ZERO_VN[seed][1], f"sai SHA-256: {path}"
    return ctc_model(xlsr, torch.load(path, map_location="cpu", weights_only=True))


def cut(utts: list[Utt], micro: float) -> list[list[Utt]]:
    """Micro-batch theo độ dài: số câu x câu dài nhất <= `micro` giây (micro = 0: từng câu một)."""
    out: list[list[Utt]] = []
    for u in sorted(utts, key=lambda u: u.seconds):
        if out and (len(out[-1]) + 1) * u.seconds <= micro:
            out[-1].append(u)
        else:
            out.append([u])
    return out


def encode(w2v, batch: list[Utt], layer: int, dtype) -> tuple[list, torch.Tensor, torch.Tensor, list]:
    """(h tầng `layer` float32 từng câu, đầu ra tầng cuối, số khung, số mẫu). dtype None = float32."""
    device = next(w2v.parameters()).device
    x, n = rt.collate(batch)
    mask = None
    if len(batch) > 1:
        mask = (torch.arange(x.shape[1])[None, :] < n[:, None]).long().to(device)
    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
        out = w2v(x.to(device), attention_mask=mask, output_hidden_states=True)
    frames = rt.frame_lengths(w2v, n).to(device)
    hidden = out.hidden_states[layer].float()
    return [hidden[k, : frames[k]] for k in range(len(batch))], out.last_hidden_state, frames, n.tolist()


def frame_times(u_samples: int, n_frames: int, config) -> tuple[np.ndarray, np.ndarray]:
    return frame_intervals(n_frames, u_samples, 16000, config)[:2]


def segments(u: Utt, n_samples: int, n_frames: int, config) -> torch.Tensor:
    """Khung [đầu, cuối) của từng âm vị, như `ablate_single_encoder.segments`. Âm vị nằm sau khung
    cuối dùng khung cuối; nếu không, `pool` gộp trên tập rỗng và cho NaN."""
    s, e = frame_times(n_samples, n_frames, config)
    centres = (s + e) / 2
    a = np.minimum(np.searchsorted(centres, u.start), n_frames - 1)
    b = np.clip(np.searchsorted(centres, u.end), a + 1, n_frames)
    return torch.from_numpy(np.stack([a, b], 1))


def phone_ids(u: Utt) -> torch.Tensor:
    return torch.tensor([P2I[p] for p in u.phone], dtype=torch.long)


def head_logits(mdd: DirectMDHead, z: torch.Tensor, phones: torch.Tensor) -> torch.Tensor:
    """DirectMDHead.forward trên vector đã gộp (với một tầng, `pool` không phụ thuộc trọng số)."""
    return mdd.mlp(torch.cat([z, mdd.phone(phones)], -1)).squeeze(-1)


@torch.no_grad()
def features(st: Student, utts: list[Utt], hp: dict, dtype, micro: float) -> Iterator[tuple]:
    """(câu, vector gộp [N, 2H] trên CPU, chuỗi CTC greedy) ở chế độ suy luận."""
    st.eval()
    for batch in cut(utts, micro):
        hs, top, frames, samples = encode(st.ctc.wav2vec2, batch, hp["layer"], dtype)
        logits = st.ctc.lm_head(top.float()).cpu()
        for k, u in enumerate(batch):
            seg = segments(u, samples[k], len(hs[k]), st.ctc.config).to(hs[k].device)
            yield (u, st.mdd.pool(hs[k], seg).cpu(),
                   greedy_decode(logits[k, : frames[k]].numpy(), 0)[0])  # fmt: skip


@torch.no_grad()
def mdd_scores(mdd: DirectMDHead, u: Utt, z: torch.Tensor) -> np.ndarray:
    mdd.eval()  # quên eval thì dropout làm nhiễu điểm
    device = next(mdd.parameters()).device
    out = head_logits(mdd, z.to(device), phone_ids(u).to(device)).cpu().numpy()
    assert np.isfinite(out).all(), f"{u.sample_id}: logit NaN/Inf"
    return out


# ---- DirectMDHead từ đầu (cấu hình A và teacher) -----------------------------------------------


def positive_weight(utts: list[Utt]) -> float:
    y = np.concatenate([u.y for u in utts])
    return float((y == 0).sum() / max((y == 1).sum(), 1))


def fit_mdd(utts: list[Utt], z: dict[str, torch.Tensor], seed: int, hp: dict, device: str,
            data: dict, log=None) -> DirectMDHead:  # fmt: skip
    """Cùng công thức với `ablate_single_encoder.train_md`: mỗi bước một câu, AdamW 1e-3."""
    guard(utts, data)
    assert {u.set for u in utts} == {"labelled_train"}
    torch.manual_seed(seed)
    rng = random.Random(seed)
    items = []
    for u in utts:
        m = np.isfinite(u.y)
        if m.any():
            items.append((z[u.sample_id][m].to(device), phone_ids(u)[m].to(device),
                          torch.from_numpy(u.y[m]).to(device)))  # fmt: skip
    head = DirectMDHead(hidden=items[0][0].shape[1] // 2).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    pw = positive_weight(utts)
    for epoch in range(1, hp["head_epochs"] + 1):
        head.train()
        rng.shuffle(items)
        total = 0.0
        for x, ph, y in items:
            loss = bce_loss(head_logits(head, x, ph), y, pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
        head.eval()
        if log:
            log(epoch, head, total / len(items))
    return head


# ---- fine-tune (cấu hình B, C, D, L) -----------------------------------------------------------


def make_trainable(st: Student, full: bool, checkpointing: bool) -> list[torch.nn.Parameter]:
    """full: mọi thứ trừ CNN feature extractor; ngược lại chỉ DirectMDHead."""
    st.requires_grad_(full)
    if full:
        st.ctc.freeze_feature_encoder()
        if hasattr(st.ctc.wav2vec2, "masked_spec_embed"):
            st.ctc.wav2vec2.masked_spec_embed.requires_grad_(False)  # không dùng khi tắt SpecAugment
        if checkpointing:
            st.ctc.gradient_checkpointing_enable({"use_reentrant": False})
    st.mdd.requires_grad_(True)
    return [p for p in st.parameters() if p.requires_grad]


def param_groups(st: Student, hp: dict) -> list[dict]:
    """LLRD của encoder và đầu CTC lấy từ `raw_training`; DirectMDHead có tốc độ học riêng."""
    cfg = rt.RawTrainingConfig(top_lr=hp["top_lr"], head_lr=hp["ctc_lr"],
                               layer_decay=hp["layer_decay"], weight_decay=hp["weight_decay"])  # fmt: skip
    return [*rt.llrd_param_groups(st.ctc, cfg),
            {"params": list(st.mdd.parameters()), "lr": hp["mdd_lr"],
             "weight_decay": hp["weight_decay"]}]  # fmt: skip


def warmup_cosine(total: int, warmup_ratio: float):
    warm = max(1, round(total * warmup_ratio))
    return lambda s: ((s + 1) / warm if s < warm else
                      0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))


def epoch_plan(real: list[Utt], hanu: list[Utt], step_seconds: float, rng: random.Random):
    """Các bước của một epoch: [(câu nhãn thật, câu HANU)]. Epoch gồm mọi câu nhãn thật và một mẫu
    HANU mới có cùng số giây, rải đều vào các bước."""
    budget = sum(u.seconds for u in real)
    pool, chosen = list(hanu), []
    rng.shuffle(pool)
    for u in pool:
        if budget <= 0:
            break
        chosen.append(u)
        budget -= u.seconds
    r = rt.bucket_batches(real, step_seconds, rng)
    h = rt.bucket_batches(chosen, step_seconds, rng)
    n = len(r)
    return [(r[i], [u for b in h[i * len(h) // n : (i + 1) * len(h) // n] for u in b])
            for i in range(n)]  # fmt: skip


def bce_sum(logit: torch.Tensor, y: np.ndarray, pw: float) -> torch.Tensor:
    m = np.isfinite(y)
    t = torch.from_numpy(y[m]).to(logit.device)
    return F.binary_cross_entropy_with_logits(logit[torch.from_numpy(m).to(logit.device)], t,
                                              pos_weight=torch.tensor(pw, device=logit.device),
                                              reduction="sum")  # fmt: skip


def batch_loss(st: Student, batch: list[Utt], y: dict[str, np.ndarray], pw: float, hp: dict, dtype,
               pooled: dict | None) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """(tổng BCE theo âm vị, tổng CTC theo câu). `pooled` có sẵn: encoder đóng băng, không có CTC."""
    device = next(st.mdd.parameters()).device
    zero = torch.zeros((), device=device)
    if pooled is not None:
        zs = [pooled[u.sample_id][0].to(device) for u in batch]
    else:
        hs, top, frames, samples = encode(st.ctc.wav2vec2, batch, hp["layer"], dtype)
        zs = [st.mdd.pool(h, segments(u, n, len(h), st.ctc.config).to(device))
              for h, u, n in zip(hs, batch, samples, strict=True)]  # fmt: skip
    bce = sum((bce_sum(head_logits(st.mdd, z, phone_ids(u).to(device)), y[u.sample_id], pw)
               for z, u in zip(zs, batch, strict=True)), zero)  # fmt: skip
    ok = [k for k, u in enumerate(batch) if u.ref]
    assert all(batch[k].set == "labelled_train" for k in ok), "CTC chỉ nhận nhãn thật"
    if pooled is not None or not ok:
        return bce, zero
    logits = st.ctc.lm_head(top[ok].float())
    ctc, _ = rt.ctc_loss_with_entropy(logits, frames[ok], [batch[k].ref for k in ok], 0.0)
    return bce, ctc * len(ok)


def evaluate(st: Student, cal: list[Utt], val: list[Utt], y: dict, pw: float, hp: dict, dtype,
             micro: float, pooled: dict | None) -> dict:  # fmt: skip
    """BCE trên nhãn giả đã lọc của HANU-Cal và trên nhãn thật. Chỉ để theo dõi."""
    loss, n, ys, ls, per = 0.0, 0, [], [], np.zeros(2)
    stream = (((u, *pooled[u.sample_id]) for u in cal + val) if pooled is not None
              else features(st, cal + val, hp, dtype, micro))  # fmt: skip
    for u, z, hyp in stream:
        logit = mdd_scores(st.mdd, u, z)
        if u.set == "hanu_cal":
            loss += float(bce_sum(torch.from_numpy(logit), y[u.sample_id], pw))
            n += int(np.isfinite(y[u.sample_id]).sum())
            continue
        m = np.isfinite(u.y)
        ys.append(u.y[m])
        ls.append(logit[m])
        if u.ref:
            per += [sum(align_counts(u.ref, hyp)), len(u.ref)]
    return {"cal_pseudo_loss": loss / n,
            "val_real_roc_auc": float(abl.tm.weighted_auc(np.concatenate(ys), np.concatenate(ls))[0]),
            "val_real_per": 100 * per[0] / per[1]}  # fmt: skip


def snapshot(st: Student, full: bool) -> dict:
    half = {k: (v.half() if v.is_floating_point() else v).cpu().clone()
            for k, v in st.ctc.state_dict().items()} if full else None  # fmt: skip
    return {"mdd": {k: v.cpu().clone() for k, v in st.mdd.state_dict().items()}, "ctc": half}


def finetune(st: Student, full: bool, data: dict, y: dict[str, np.ndarray], epochs: int, seed: int,
             hp: dict, profile: dict, lam: float, pooled: dict | None = None):  # fmt: skip
    """(checkpoint của epoch cuối, đường học). `y`: sample_id -> nhãn BCE (nan = bỏ qua) của labelled_train,
    hanu_train (naive hoặc filtered) và hanu_cal (luôn filtered). Epoch 0 = cấu hình A."""
    real = data["labelled_train"]
    hanu = [u for u in data["hanu_train"] if np.isfinite(y[u.sample_id]).any()] if lam > 0 else []
    cal = [u for u in data["hanu_cal"] if np.isfinite(y[u.sample_id]).any()]
    guard(real + hanu, data)
    assert full or pooled is not None
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = next(st.parameters()).device
    dtype, micro = profile["dtype"], profile["micro_seconds"]
    pw = positive_weight(real)
    params = make_trainable(st, full, profile["checkpointing"])
    groups = param_groups(st, hp) if full else param_groups(st, hp)[-1:]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8)
    plans = [epoch_plan(real, hanu, hp["step_seconds"], rng) for _ in range(epochs)]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, warmup_cosine(sum(map(len, plans)), hp["warmup_ratio"]))  # fmt: skip
    scaler = torch.amp.GradScaler(device.type, enabled=full and dtype == torch.float16)

    def step(group_real: list[Utt], group_hanu: list[Utt]) -> np.ndarray:
        """Một bước tối ưu. Mỗi loss chia cho mẫu số của CẢ bước, nên cỡ micro-batch không đổi loss."""
        opt.zero_grad(set_to_none=True)
        count = lambda us: max(sum(int(np.isfinite(y[u.sample_id]).sum()) for u in us), 1)  # noqa: E731
        n_real, n_pseudo = count(group_real), count(group_hanu)
        n_ctc = max(sum(u.ref is not None for u in group_real), 1)
        parts = np.zeros(3)
        for group, w_bce, n in ((group_real, 1.0, n_real), (group_hanu, lam, n_pseudo)):
            for chunk in cut(group, micro if full else math.inf):
                bce, ctc = batch_loss(st, chunk, y, pw, hp, dtype, pooled)
                bce, ctc = bce / n, ctc / n_ctc
                scaler.scale(w_bce * bce + ctc).backward()
                parts += [float(bce.detach()) if group is group_real else 0.0, float(ctc.detach()),
                          float(bce.detach()) if group is group_hanu else 0.0]  # fmt: skip
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, hp["clip_norm"])
        scaler.step(opt)
        scaler.update()
        return parts

    val = data["labelled_val"]
    ev = lambda: evaluate(st, cal, val, y, pw, hp, dtype, micro, pooled)  # noqa: E731
    curves = [{"epoch": 0, **ev()}]
    print(f"  epoch 0 (= A): cal {curves[0]['cal_pseudo_loss']:.4f}", flush=True)
    for epoch, plan in enumerate(plans, 1):
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        st.train(full)
        st.mdd.train()
        rows = []
        for i, (r, h) in enumerate(plan, 1):
            while True:
                try:
                    rows.append(step(r, h))
                    break
                except torch.OutOfMemoryError:
                    if all(len(c) == 1 for c in cut(r, micro) + cut(h, micro)):
                        raise
                # ra khỏi `except` rồi mới dọn: traceback còn giữ tensor của lần chạy hỏng
                micro /= 2
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"  hết VRAM: giảm micro-batch còn {micro:g} s, làm lại bước {i}", flush=True)
            sched.step()
            if i % 25 == 0:
                print(f"  epoch {epoch} bước {i}/{len(plan)} BCE thật/CTC/BCE giả "
                      f"{np.nanmean(rows, 0).round(4).tolist()}", flush=True)  # fmt: skip
        rows = np.array(rows)
        skipped = int((~np.isfinite(rows)).any(1).sum())  # fp16 tràn số: GradScaler đã bỏ bước đó
        assert skipped <= len(rows) // 10, f"{skipped}/{len(rows)} bước có loss NaN/Inf"
        mean = np.nanmean(np.where(np.isfinite(rows), rows, np.nan), 0)
        row = {"epoch": epoch, "train_loss": mean[0] + mean[1] + lam * mean[2],
               "loss_bce_real": mean[0], "loss_ctc_real": mean[1] if full else "",
               "loss_bce_pseudo": mean[2] if hanu else "", **ev(), "wall_s": time.time() - t0,
               "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20
               if device.type == "cuda" else ""}  # fmt: skip
        curves.append(row)
        print(f"  epoch {epoch}: train {row['train_loss']:.4f} cal {row['cal_pseudo_loss']:.4f} "
              f"val AUC {row['val_real_roc_auc']:.4f} PER {row['val_real_per']:.2f} "
              f"{row['wall_s']:.0f} s", flush=True)  # fmt: skip
    return snapshot(st, full), [{**c, "picked": int(c["epoch"] == epochs)} for c in curves]

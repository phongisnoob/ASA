"""Raw-audio CTC fine-tuning of a wav2vec2 encoder with a 40-class CMU-39 head (ASA v3 Phase 2).

Unlike ``cached_training`` (frozen layer-18 features + linear head), this trains the Transformer
on 16 kHz canonical WAVs:

* CNN feature encoder frozen; Transformer layers trained with layer-wise LR decay (LLRD).
* SpecAugment / LayerDrop from the wav2vec2 config; FP16 autocast; gradient checkpointing.
* AdamW (no decay on biases / norms), linear warmup then linear decay, clipping, gradient
  accumulation, length-bucketed batches by total padded audio seconds.
* Light confidence regularisation: an entropy bonus on frame posteriors (beta * mean entropy is
  subtracted from the CTC loss) against the logit-norm inflation seen in v2.
* Buckeye (native) utterances are resampled each epoch to a fixed share of the epoch's audio.
* Optional L2-SP anchor toward reference weights (VN-Adapted Stage 2).
* Optional warm start of the CMU-39 head from a phone-recognition head (IPA vocabulary), via the
  M2 eSpeak IPA -> ARPABET table ("standard" single-phone entries only).

The class order is M3's: blank 0, then the M2 phone IDs 1..39.
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .audio import load_canonical_audio
from .ctc import greedy_decode
from .metrics import align_counts

NUM_CLASSES = 40
BLANK_ID = 0


@dataclass
class RawTrainingConfig:
    seed: int = 42
    epochs: int = 15
    head_lr: float = 2e-4
    top_lr: float = 4e-5
    layer_decay: float = 0.92
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    grad_accum: int = 2
    max_batch_seconds: float = 70.0
    clip_norm: float = 1.0
    entropy_beta: float = 0.01
    fp16: bool = True
    gradient_checkpointing: bool = True
    mask_time_prob: float = 0.05
    mask_time_length: int = 10
    layerdrop: float = 0.05
    buckeye_share: float = 0.375
    top_k: int = 5
    # VN-Adapted Stage 2: train only the top `trainable_top_layers` layers (None = all)
    trainable_top_layers: int | None = None
    l2sp_lambda: float = 0.0
    extra: dict = field(default_factory=dict)


# ---- head warm start ------------------------------------------------------------------------


def cmu_rows_from_ipa(
    ipa_vocab: dict[str, int], ipa_to_arpabet: dict, phone_to_id: dict[str, int]
) -> dict[int, list[int]]:
    """CMU class id -> IPA vocab ids whose 'standard' mapping is exactly that one phone.

    Blank (0) takes the IPA model's CTC blank, its pad token (id 0 in wav2vec2 CTC vocabularies).
    """
    rows: dict[int, list[int]] = defaultdict(list)
    rows[BLANK_ID] = [ipa_vocab["<pad>"]]
    for entry in ipa_to_arpabet["entries"]:
        token, arpa = entry["source_token"], entry["arpabet"]
        if entry["confidence"] == "standard" and len(arpa) == 1 and token in ipa_vocab:
            rows[phone_to_id[arpa[0]]].append(ipa_vocab[token])
    missing = sorted(set(range(NUM_CLASSES)) - set(rows))
    if missing:
        raise ValueError(f"No standard IPA source token for CMU classes {missing}")
    return dict(rows)


def warm_head(
    weight: torch.Tensor, bias: torch.Tensor, rows: dict[int, list[int]]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean of the mapped IPA rows of a [V, H] head, giving a [40, H] head."""
    w = torch.stack([weight[rows[c]].mean(0) for c in range(NUM_CLASSES)])
    b = torch.stack([bias[rows[c]].mean() for c in range(NUM_CLASSES)])
    return w, b


def build_model(
    pretrained: Path,
    config: RawTrainingConfig,
    warm_rows: dict[int, list[int]] | None = None,
) -> torch.nn.Module:
    """wav2vec2 CTC model with a 40-class head; the head is warm-started when `warm_rows` is set."""
    from transformers import Wav2Vec2ForCTC

    source = Wav2Vec2ForCTC.from_pretrained(pretrained) if warm_rows is not None else None
    model = Wav2Vec2ForCTC.from_pretrained(
        pretrained,
        vocab_size=NUM_CLASSES,
        pad_token_id=BLANK_ID,
        ctc_loss_reduction="mean",
        ctc_zero_infinity=True,
        mask_time_prob=config.mask_time_prob,
        mask_time_length=config.mask_time_length,
        layerdrop=config.layerdrop,
        ignore_mismatched_sizes=True,
    )
    if source is not None:
        assert warm_rows is not None
        w, b = warm_head(source.lm_head.weight.data, source.lm_head.bias.data, warm_rows)
        model.lm_head.weight.data.copy_(w)
        model.lm_head.bias.data.copy_(b)
        del source
    model.freeze_feature_encoder()
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    if config.trainable_top_layers is not None:
        n = len(model.wav2vec2.encoder.layers)
        for p in model.wav2vec2.parameters():
            p.requires_grad = False
        for layer in model.wav2vec2.encoder.layers[n - config.trainable_top_layers :]:
            for p in layer.parameters():
                p.requires_grad = True
    return model


# ---- optimisation -----------------------------------------------------------------------------


def _no_decay(name: str) -> bool:
    return name.endswith("bias") or "layer_norm" in name or "masked_spec_embed" in name


def llrd_param_groups(model: torch.nn.Module, config: RawTrainingConfig) -> list[dict]:
    """Head at head_lr; Transformer layer i (of n) at top_lr * decay**(n-1-i); the remaining
    trainable encoder parameters (positional conv, projection, norms) one step below layer 0."""
    layers = model.wav2vec2.encoder.layers
    n = len(layers)
    layer_of = {id(p): i for i, layer in enumerate(layers) for p in layer.parameters()}
    head_ids = {id(p) for p in model.lm_head.parameters()}
    groups: dict[tuple[float, bool], list] = defaultdict(list)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in head_ids:
            lr = config.head_lr
        elif id(p) in layer_of:
            lr = config.top_lr * config.layer_decay ** (n - 1 - layer_of[id(p)])
        else:
            lr = config.top_lr * config.layer_decay**n
        groups[(lr, _no_decay(name))].append(p)
    return [
        {"params": ps, "lr": lr, "weight_decay": 0.0 if nd else config.weight_decay}
        for (lr, nd), ps in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    ]


def lr_lambda(total_steps: int, warmup_ratio: float) -> Callable[[int], float]:
    warm = max(1, int(round(total_steps * warmup_ratio)))

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return max(0.0, (total_steps - step) / max(1, total_steps - warm))

    return f


def ctc_loss_with_entropy(
    logits: torch.Tensor,
    frame_lengths: torch.Tensor,
    targets: list[list[int]],
    entropy_beta: float,
) -> tuple[torch.Tensor, dict]:
    """Mean CTC loss (per target length, as HF) minus beta * mean frame entropy (valid frames)."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    flat = torch.tensor([t for seq in targets for t in seq], dtype=torch.long)
    target_lengths = torch.tensor([len(seq) for seq in targets], dtype=torch.long)
    ctc = F.ctc_loss(
        log_probs.transpose(0, 1),
        flat.to(logits.device),
        frame_lengths,
        target_lengths.to(logits.device),
        blank=BLANK_ID,
        reduction="mean",
        zero_infinity=True,
    )
    mask = torch.arange(logits.shape[1], device=logits.device)[None, :] < frame_lengths[:, None]
    entropy = -(log_probs.exp() * log_probs).sum(-1)
    mean_entropy = (entropy * mask).sum() / mask.sum()
    norm = (logits.float().norm(dim=-1) * mask).sum() / mask.sum()
    loss = ctc - entropy_beta * mean_entropy
    parts = {"ctc": ctc.item(), "entropy": mean_entropy.item(), "logit_norm": norm.item()}
    return loss, parts


def l2sp_penalty(model: torch.nn.Module, anchor: dict[str, torch.Tensor]) -> torch.Tensor:
    terms = [
        (p - anchor[n]).pow(2).sum()
        for n, p in model.named_parameters()
        if p.requires_grad and n in anchor
    ]
    return torch.stack(terms).sum() if terms else torch.zeros(())


# ---- data ------------------------------------------------------------------------------------


@dataclass
class Item:
    sample_id: str
    dataset: str
    speaker_id: str
    audio_path: str
    phone_ids: list[int]
    seconds: float


def read_split(path: Path, split: str, audio_root: Path | None = None) -> list[Item]:
    """Rows of an M3 `verified_split.csv`; `audio_root` replaces the folder of each WAV path."""
    import soundfile as sf

    items = []
    with path.open(encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if r["split"] != split:
                continue
            if r.get("verified_actual_phones", "true").lower() != "true":
                raise ValueError(f"{r['sample_id']}: only verified actual phones may train M3")
            audio = Path(r["audio_path"])
            if audio_root is not None:
                audio = audio_root / Path(r["audio_path"].replace("\\", "/")).name
            items.append(
                Item(
                    r["sample_id"],
                    r.get("dataset", "l2arctic"),
                    r["speaker_id"],
                    str(audio),
                    json.loads(r["phone_ids"]),
                    sf.info(str(audio)).duration,
                )
            )
    return items


def epoch_items(items: list[Item], buckeye_share: float, rng: random.Random) -> list[Item]:
    """All non-Buckeye items plus a fresh random Buckeye subset holding `buckeye_share` of the
    epoch's audio (all Buckeye items if there are not enough)."""
    other = [i for i in items if i.dataset != "buckeye"]
    native = [i for i in items if i.dataset == "buckeye"]
    if not native or buckeye_share <= 0:
        return list(other)
    budget = buckeye_share / (1 - buckeye_share) * sum(i.seconds for i in other)
    rng.shuffle(native)
    chosen, total = [], 0.0
    for item in native:
        if total >= budget:
            break
        chosen.append(item)
        total += item.seconds
    return other + chosen


def bucket_batches(
    items: list[Item], max_batch_seconds: float, rng: random.Random
) -> list[list[Item]]:
    """Shuffle, sort within windows of 50 batches' worth by length, cut so that
    batch size * longest item <= max_batch_seconds, then shuffle the batches."""
    pool = list(items)
    rng.shuffle(pool)
    batches: list[list[Item]] = []
    window = max(1, int(50 * max_batch_seconds / 4))
    for start in range(0, len(pool), window):
        chunk = sorted(pool[start : start + window], key=lambda i: i.seconds)
        batch: list[Item] = []
        for item in chunk:
            if (
                batch
                and (len(batch) + 1) * max(item.seconds, batch[-1].seconds) > max_batch_seconds
            ):
                batches.append(batch)
                batch = []
            batch.append(item)
        if batch:
            batches.append(batch)
    rng.shuffle(batches)
    return batches


def collate(batch: list[Item]) -> tuple[torch.Tensor, torch.Tensor]:
    waves = [torch.from_numpy(load_canonical_audio(Path(i.audio_path))[0]) for i in batch]
    lengths = torch.tensor([len(w) for w in waves])
    x = torch.zeros(len(waves), int(lengths.max()))
    for k, w in enumerate(waves):
        x[k, : len(w)] = w
    return x, lengths


def frame_lengths(model: torch.nn.Module, lengths: torch.Tensor) -> torch.Tensor:
    return model._get_feat_extract_output_lengths(lengths).long()


# ---- evaluation ------------------------------------------------------------------------------


@torch.inference_mode()
def log_probs_of(
    model: torch.nn.Module, items: Iterable[Item], device: str, fp16: bool
) -> Iterable[tuple[Item, np.ndarray]]:
    """Per-utterance [frames, 40] log-probabilities, one utterance at a time (no padding)."""
    model.eval()
    for item in items:
        x, lengths = collate([item])
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and device == "cuda"):
            logits = model(x.to(device)).logits
        n = int(frame_lengths(model, lengths)[0])
        yield item, F.log_softmax(logits[0, :n].float(), dim=-1).cpu().numpy()


def phone_error_rate(model: torch.nn.Module, items: list[Item], device: str, fp16: bool) -> dict:
    s = d = i = n = frames = 0
    entropy = 0.0
    for item, lp in log_probs_of(model, items, device, fp16):
        hyp = greedy_decode(np.exp(lp), BLANK_ID)[0]
        a, b, c = align_counts(item.phone_ids, hyp)
        s, d, i, n = s + a, d + b, i + c, n + len(item.phone_ids)
        entropy += float(-(np.exp(lp) * lp).sum())
        frames += lp.shape[0]
    return {"per": 100 * (s + d + i) / max(n, 1), "S": s, "D": d, "I": i, "N": n,
            "mean_frame_entropy": entropy / max(frames, 1)}  # fmt: skip


# ---- training loop ---------------------------------------------------------------------------


def train(
    model: torch.nn.Module,
    train_items: list[Item],
    dev_items: list[Item],
    config: RawTrainingConfig,
    out_dir: Path,
    device: str,
    anchor: dict[str, torch.Tensor] | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Train; keep the `top_k` epoch checkpoints by dev PER (`epoch_XX.pt`, fp16 state dicts)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    model.to(device)
    if anchor is not None:
        anchor = {k: v.to(device) for k, v in anchor.items()}
    # Each epoch draws its own Buckeye subset, so the step count is estimated from one draw.
    probe = bucket_batches(epoch_items(train_items, config.buckeye_share, random.Random(0)),
                           config.max_batch_seconds, random.Random(0))  # fmt: skip
    total_steps = config.epochs * math.ceil(len(probe) / config.grad_accum)
    optimizer = torch.optim.AdamW(llrd_param_groups(model, config), betas=(0.9, 0.98), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(total_steps, config.warmup_ratio)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config.fp16 and device == "cuda")
    kept: list[tuple[float, int]] = []
    history = []
    step = 0
    for epoch in range(1, config.epochs + 1):
        model.train()
        batches = bucket_batches(
            epoch_items(train_items, config.buckeye_share, rng), config.max_batch_seconds, rng
        )
        stats: dict[str, float] = defaultdict(float)
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        for b, batch in enumerate(batches, 1):
            x, lengths = collate(batch)
            x = x.to(device)
            mask = (torch.arange(x.shape[1])[None, :] < lengths[:, None]).long().to(device)
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=config.fp16 and device == "cuda"
            ):
                logits = model(x, attention_mask=mask).logits
            loss, parts = ctc_loss_with_entropy(
                logits, frame_lengths(model, lengths).to(device),
                [i.phone_ids for i in batch], config.entropy_beta,
            )  # fmt: skip
            if anchor is not None and config.l2sp_lambda > 0:
                penalty = l2sp_penalty(model, anchor)
                loss = loss + config.l2sp_lambda * penalty
                parts["l2sp"] = penalty.item()
            scaler.scale(loss / config.grad_accum).backward()
            for k, v in parts.items():
                stats[k] += v
            stats["seconds"] += float(lengths.sum()) / 16000
            if b % config.grad_accum == 0 or b == len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], config.clip_norm
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
            if b % 50 == 0:
                log(f"epoch {epoch} batch {b}/{len(batches)} ctc {stats['ctc'] / b:.4f} "
                    f"ent {stats['entropy'] / b:.3f} norm {stats['logit_norm'] / b:.1f} "
                    f"{stats['seconds'] / (time.time() - t0):.1f}x realtime")  # fmt: skip
        train_seconds = time.time() - t0
        dev = phone_error_rate(model, dev_items, device, config.fp16)
        row = {
            "epoch": epoch,
            "step": step,
            "train_ctc": stats["ctc"] / len(batches),
            "train_entropy": stats["entropy"] / len(batches),
            "train_logit_norm": stats["logit_norm"] / len(batches),
            "train_l2sp": stats.get("l2sp", 0.0) / len(batches),
            "train_audio_hours": stats["seconds"] / 3600,
            "train_wall_seconds": train_seconds,
            "dev": dev,
            "lr_head": optimizer.param_groups[-1]["lr"],
        }
        history.append(row)
        with (out_dir / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        log(json.dumps(row))
        kept.append((dev["per"], epoch))
        kept.sort()
        if (dev["per"], epoch) in kept[: config.top_k]:
            state = {
                k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()
            }
            torch.save(state, out_dir / f"epoch_{epoch:02d}.pt")
        for _, old in kept[config.top_k :]:
            (out_dir / f"epoch_{old:02d}.pt").unlink(missing_ok=True)
        kept = kept[: config.top_k]
    summary = {
        "config": asdict(config),
        "top_k_by_dev_per": [{"epoch": e, "dev_per": p} for p, e in kept],
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary

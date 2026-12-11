"""Raw-audio CTC fine-tuning (v3 Phase 2) on a tiny randomly initialised wav2vec2."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest
import soundfile as sf
import torch

transformers = pytest.importorskip("transformers")

from asa_m3 import raw_training as rt  # noqa: E402


def _tiny_pretrained(path, vocab_size=6):
    config = transformers.Wav2Vec2Config(
        vocab_size=vocab_size,
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        intermediate_size=64,
        conv_dim=(16, 16),
        conv_stride=(5, 4),
        conv_kernel=(10, 8),
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2,
        feat_extract_norm="layer",
        do_stable_layer_norm=True,
        pad_token_id=0,
    )
    torch.manual_seed(0)
    transformers.Wav2Vec2ForCTC(config).save_pretrained(path)
    return path


def _ipa_resources():
    phones = [f"P{i}" for i in range(1, 40)]
    vocab = {"<pad>": 0, "<s>": 1, **{f"ipa{i}": i + 1 for i in range(1, 40)}, "ipa1b": 41}
    table = {"entries": [
        *({"source_token": f"ipa{i}", "arpabet": [p], "confidence": "standard"}
          for i, p in enumerate(phones, 1)),
        {"source_token": "ipa1b", "arpabet": ["P1"], "confidence": "standard"},
        {"source_token": "ipa2", "arpabet": ["P3"], "confidence": "ambiguous"},
    ]}  # fmt: skip
    return vocab, table, {p: i for i, p in enumerate(phones, 1)}


def test_cmu_rows_and_warm_head_use_standard_single_phone_entries():
    vocab, table, p2i = _ipa_resources()
    rows = rt.cmu_rows_from_ipa(vocab, table, p2i)
    assert rows[0] == [0] and rows[1] == [2, 41] and rows[3] == [4]  # ambiguous ipa2 ignored
    weight, bias = torch.randn(42, 8), torch.randn(42)
    w, b = rt.warm_head(weight, bias, rows)
    assert w.shape == (40, 8)
    assert torch.allclose(w[1], (weight[2] + weight[41]) / 2) and torch.allclose(b[0], bias[0])


def test_cmu_rows_reject_uncovered_classes():
    vocab, table, p2i = _ipa_resources()
    table["entries"] = [e for e in table["entries"] if e["arpabet"] != ["P39"]]
    with pytest.raises(ValueError, match="39"):
        rt.cmu_rows_from_ipa(vocab, table, p2i)


def test_build_model_warm_starts_head_and_freezes_cnn(tmp_path):
    src = _tiny_pretrained(tmp_path / "src", vocab_size=42)
    rows = {c: [c + 1] for c in range(40)}
    model = rt.build_model(src, rt.RawTrainingConfig(gradient_checkpointing=False), rows)
    source = transformers.Wav2Vec2ForCTC.from_pretrained(src)
    assert model.lm_head.out_features == 40
    assert torch.allclose(model.lm_head.weight[5], source.lm_head.weight[6])
    assert not any(p.requires_grad for p in model.wav2vec2.feature_extractor.parameters())
    assert model.config.mask_time_prob == 0.05 and model.config.layerdrop == 0.05


def test_llrd_groups_decay_by_depth_and_skip_frozen(tmp_path):
    cfg = rt.RawTrainingConfig(
        head_lr=3e-4, top_lr=5e-5, layer_decay=0.9, gradient_checkpointing=False
    )
    model = rt.build_model(_tiny_pretrained(tmp_path / "m"), cfg)
    groups = rt.llrd_param_groups(model, cfg)
    lr_of = {id(p): g["lr"] for g in groups for p in g["params"]}
    layers = model.wav2vec2.encoder.layers
    assert lr_of[id(model.lm_head.weight)] == 3e-4
    assert lr_of[id(layers[2].attention.q_proj.weight)] == pytest.approx(5e-5)
    assert lr_of[id(layers[0].attention.q_proj.weight)] == pytest.approx(5e-5 * 0.81)
    assert not any(id(p) in lr_of for p in model.wav2vec2.feature_extractor.parameters())
    decay = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    assert decay[id(layers[0].attention.q_proj.bias)] == 0.0
    assert decay[id(layers[0].attention.q_proj.weight)] == 0.01


def test_top_layers_only_for_stage2(tmp_path):
    cfg = rt.RawTrainingConfig(trainable_top_layers=1, gradient_checkpointing=False)
    model = rt.build_model(_tiny_pretrained(tmp_path / "m"), cfg)
    layers = model.wav2vec2.encoder.layers
    assert all(p.requires_grad for p in layers[2].parameters())
    assert not any(p.requires_grad for p in layers[1].parameters())
    assert all(p.requires_grad for p in model.lm_head.parameters())


def _items(n, dataset="l2arctic", seconds=2.0):
    return [rt.Item(f"{dataset}{k}", dataset, "s", "", [1], seconds) for k in range(n)]


def test_epoch_items_hold_the_buckeye_share():
    items = _items(30) + _items(200, "buckeye")
    chosen = rt.epoch_items(items, 0.375, random.Random(1))
    native = sum(i.seconds for i in chosen if i.dataset == "buckeye")
    assert len([i for i in chosen if i.dataset != "buckeye"]) == 30
    assert native / sum(i.seconds for i in chosen) == pytest.approx(0.375, abs=0.02)


def test_bucket_batches_respect_padded_budget_and_cover_all():
    rng = random.Random(0)
    items = [rt.Item(str(k), "x", "s", "", [1], rng.uniform(1, 10)) for k in range(300)]
    batches = rt.bucket_batches(items, 30.0, random.Random(2))
    assert sorted(i.sample_id for b in batches for i in b) == sorted(i.sample_id for i in items)
    assert all(len(b) * max(i.seconds for i in b) <= 30.0 or len(b) == 1 for b in batches)


def test_entropy_bonus_lowers_loss_by_beta_times_entropy():
    torch.manual_seed(0)
    logits = torch.randn(2, 20, 40)
    lengths = torch.tensor([20, 15])
    targets = [[1, 2, 3], [4, 5]]
    base, parts = rt.ctc_loss_with_entropy(logits, lengths, targets, 0.0)
    bonus, _ = rt.ctc_loss_with_entropy(logits, lengths, targets, 0.1)
    assert float(base - bonus) == pytest.approx(0.1 * parts["entropy"], rel=1e-5)


def test_train_end_to_end_on_cpu_keeps_top_k(tmp_path):
    model = rt.build_model(
        _tiny_pretrained(tmp_path / "m"), rt.RawTrainingConfig(gradient_checkpointing=False)
    )
    items = []
    rng = np.random.default_rng(0)
    for k in range(4):
        path = tmp_path / f"u{k}.wav"
        sf.write(path, rng.normal(0, 0.1, 16000).astype(np.float32), 16000, subtype="PCM_16")
        items.append(
            rt.Item(f"u{k}", "buckeye" if k == 3 else "l2arctic", "s", str(path), [1, 2, 3], 1.0)
        )
    cfg = rt.RawTrainingConfig(epochs=3, top_k=2, fp16=False, gradient_checkpointing=False,
                               max_batch_seconds=2.0, head_lr=1e-3, l2sp_lambda=0.1)  # fmt: skip
    anchor = {n: p.detach().clone() for n, p in model.named_parameters()}
    summary = rt.train(
        model, items, items[:2], cfg, tmp_path / "run", "cpu", anchor, log=lambda _: None
    )
    assert [
        json.loads(line)["epoch"]
        for line in (tmp_path / "run/history.jsonl").read_text().splitlines()
    ] == [1, 2, 3]
    kept = sorted(p.name for p in (tmp_path / "run").glob("epoch_*.pt"))
    assert len(kept) == 2 and kept == sorted(
        f"epoch_{e['epoch']:02d}.pt" for e in summary["top_k_by_dev_per"]
    )
    assert summary["history"][0]["train_l2sp"] >= 0

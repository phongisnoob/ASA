"""SharedTrunkSplitTop / DirectMDHead on a tiny random wav2vec2 (no download)."""

from __future__ import annotations

import copy

import pytest
import torch

transformers = pytest.importorskip("transformers")

from asa_m3.single_encoder import (  # noqa: E402
    DirectMDHead,
    SharedTrunkSplitTop,
    bce_loss,
    count_parameters,
)

LAYERS, SPLIT, HIDDEN = 6, 4, 32


def tiny_encoder():
    cfg = transformers.Wav2Vec2Config(
        hidden_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=2,
        intermediate_size=64, conv_dim=(16, 16), conv_kernel=(10, 3), conv_stride=(5, 2),
        num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2, do_stable_layer_norm=True,
        feat_extract_norm="layer", hidden_dropout=0.0, attention_dropout=0.0,
        activation_dropout=0.0, feat_proj_dropout=0.0, layerdrop=0.0, mask_time_prob=0.0,
    )  # fmt: skip
    torch.manual_seed(0)
    return transformers.Wav2Vec2Model(cfg).eval()


def test_one_trunk_pass_gives_both_heads_and_matches_hf_hidden_state():
    enc = tiny_encoder()
    model = SharedTrunkSplitTop(enc, num_classes=40, split_layer=SPLIT).eval()
    x = torch.randn(2, 1600)
    calls = []
    hooks = [layer.register_forward_hook(lambda *a, k=k: calls.append(k))
             for k, layer in enumerate(enc.encoder.layers)]  # fmt: skip
    det, diag = model(x)
    for h in hooks:
        h.remove()
    assert calls == list(range(LAYERS))  # each layer runs once: shared 1..SPLIT, then the top
    assert det.shape == diag.shape and det.shape[0] == 2 and det.shape[-1] == 40
    with torch.no_grad():
        ref = enc(x, output_hidden_states=True)
        trunk = model.trunk(x)
    torch.testing.assert_close(trunk, ref.hidden_states[SPLIT])
    torch.testing.assert_close(model.top(trunk), ref.last_hidden_state)


def test_padding_mask_matches_hf_and_unpadded_audio():
    enc = tiny_encoder()
    model = SharedTrunkSplitTop(enc, split_layer=SPLIT).eval()
    torch.manual_seed(2)
    short, long_ = torch.randn(1, 1200), torch.randn(1, 2000)
    x = torch.zeros(2, 2000)
    x[0, :1200], x[1] = short[0], long_[0]
    mask = torch.zeros(2, 2000, dtype=torch.long)
    mask[0, :1200], mask[1] = 1, 1
    with torch.no_grad():
        model(x, attention_mask=mask)
        trunk = model.trunk(x)
        top = model.top(trunk)
        ref = enc(x, attention_mask=mask, output_hidden_states=True)
        alone = enc(short, output_hidden_states=True)
    n = alone.last_hidden_state.shape[1]
    torch.testing.assert_close(trunk[0, :n], ref.hidden_states[SPLIT][0, :n])
    torch.testing.assert_close(top[0, :n], ref.last_hidden_state[0, :n])
    torch.testing.assert_close(top[0, :n], alone.last_hidden_state[0], atol=1e-4, rtol=1e-4)


def test_identity_top_starts_on_the_split_layer_features():
    model = SharedTrunkSplitTop(tiny_encoder(), split_layer=SPLIT).identity_top().eval()
    x = torch.randn(2, 1600)
    with torch.no_grad():
        h = model.trunk(x)
        torch.testing.assert_close(model.top(h), torch.nn.functional.layer_norm(h, h.shape[-1:]))
    model.diagnosis_head.load_state_dict(model.detection_head.state_dict())
    det, diag = model(x)
    torch.testing.assert_close(det, diag)
    loss = diag.pow(2).mean()  # the zeroed projections still receive gradient
    loss.backward()
    grad = model.encoder.encoder.layers[SPLIT].feed_forward.output_dense.weight.grad
    assert grad is not None and grad.abs().sum() > 0


def test_only_top_layers_and_diagnosis_head_train():
    model = SharedTrunkSplitTop(tiny_encoder(), split_layer=SPLIT)
    model.load_detection_head(torch.zeros(40, HIDDEN), torch.zeros(40), freeze=True)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert all(n.startswith(("encoder.encoder.layers.", "encoder.encoder.layer_norm",
                             "diagnosis_head")) for n in trainable)  # fmt: skip
    layers = {int(n.split(".")[3]) for n in trainable if n.startswith("encoder.encoder.layers.")}
    assert layers == set(range(SPLIT, LAYERS))
    _, diag = model(torch.randn(1, 1600))
    diag.sum().backward()
    assert model.encoder.encoder.layers[0].attention.k_proj.weight.grad is None
    assert model.encoder.encoder.layers[-1].attention.k_proj.weight.grad is not None


def test_fewer_parameters_than_dual_path():
    shared = SharedTrunkSplitTop(tiny_encoder(), split_layer=SPLIT)
    dual = 2 * count_parameters(tiny_encoder()) + 2 * (HIDDEN * 40 + 40)
    assert count_parameters(shared) < dual
    assert count_parameters(shared) == count_parameters(shared.encoder) + 2 * (HIDDEN * 40 + 40)
    assert count_parameters(shared, trainable_only=True) < count_parameters(shared) / 2


def test_direct_md_head_pools_segments_and_learns():
    torch.manual_seed(1)
    head = DirectMDHead(hidden=8, n_layers=2, phone_dim=4, mlp_dim=16, dropout=0.0)
    hidden = torch.randn(2, 50, 8)
    seg = torch.tensor([[0, 5], [5, 5], [10, 30]])
    pooled = head.pool(hidden, seg)
    assert pooled.shape == (3, 16)
    assert torch.isfinite(pooled).all()  # empty segment widened to one frame
    phones = torch.tensor([1, 2, 3])
    y = torch.tensor([1, 0, 0])
    opt = torch.optim.Adam(head.parameters(), lr=0.05)
    first = None
    for _ in range(60):
        loss = bce_loss(head(hidden, seg, phones), y)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first / 4


def test_rejects_post_norm_encoders_and_bad_split():
    enc = tiny_encoder()
    with pytest.raises(ValueError):
        SharedTrunkSplitTop(enc, split_layer=LAYERS)
    post = copy.deepcopy(enc)
    post.config.do_stable_layer_norm = False
    with pytest.raises(ValueError):
        SharedTrunkSplitTop(post)

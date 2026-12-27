"""Phase 3: groups, removal and exact coalition arithmetic. All signals here are synthetic."""

from types import SimpleNamespace as Seg

import numpy as np
import pytest

pytest.importorskip("torch")

from scripts.xai_v2 import phase3_groups as gr
from scripts.xai_v2 import phase3_run as p3

SR = 16000
SEGS = [Seg(t_start=a, t_end=b) for a, b in ((0.2, 0.3), (0.3, 0.38), (0.38, 0.5), (0.7, 1.2))]
SIL = [(0.0, 0.2), (0.5, 0.7)]


def length(iv):
    return sum(b - a for a, b in iv)


@pytest.mark.parametrize("idx", range(4))
def test_groups_are_disjoint_and_cover_the_wave(idx):
    g = gr.groups_of(SEGS, idx, SIL, 1.5)
    assert sum(map(length, g.values())) == pytest.approx(1.5)
    w = sum(gr.pt._mask_weight(int(1.5 * SR), v, 0) for v in g.values())
    assert np.all(w == 1)  # every sample in exactly one group
    assert g["silence"][-1] == (pytest.approx(1.2), 1.5)  # audio that no phone covers


def test_near_and_far_by_hand():
    g = gr.groups_of(SEGS, 1, SIL, 1.5)
    assert np.allclose(g["near"], [(0.2, 0.3), (0.38, 0.48)])
    assert np.allclose(g["far"], [(0.48, 0.5), (0.7, 1.2)])
    assert np.allclose(gr.neighbours(SEGS, 1), [(0.2, 0.3), (0.38, 0.5)])
    assert np.allclose(gr.neighbours(SEGS, 3), [(0.38, 0.5)])


def test_the_rings_partition_the_speech_context():
    g = gr.groups_of(SEGS, 1, SIL, 1.5)
    r = gr.rings(SEGS, 1, SIL, 1.5)
    assert sum(map(length, r)) == pytest.approx(length(g["near"]) + length(g["far"]))
    assert length(r[0]) == pytest.approx(0.08) and length(r[0] + r[1]) == pytest.approx(0.2)


def test_a_stretch_has_the_asked_length_and_stays_inside():
    where = [(0.48, 0.5), (0.7, 1.2)]
    for at in (0, 0.01, 0.5, 1):
        out = gr.stretch_of(where, 0.08, at)
        assert length(out) == pytest.approx(0.08)
        assert not gr.pt.subtract_intervals(out, where)
    assert np.allclose(gr.stretch_of(where, 0.08, 0), [(0.48, 0.5), (0.7, 0.76)])
    assert length(gr.stretch_of(where, 9, 0.5)) == pytest.approx(0.52)


def test_removal_leaves_kept_groups_bit_identical():
    rng = np.random.default_rng(0)
    wav, noise = rng.normal(0, 1, (2, int(1.5 * SR))).astype(np.float32)
    g = gr.groups_of(SEGS, 1, SIL, 1.5)
    for kept in range(16):
        out = gr.keep(wav, g, kept, noise)
        for k, name in enumerate(gr.GROUPS):
            inside = gr.pt._mask_weight(len(wav), g[name], 0) > 0
            assert np.array_equal(out[inside], wav[inside]) == bool(kept >> k & 1)
    assert np.array_equal(gr.keep(wav, g, 0, noise)[80:-80], noise[80:-80])


def test_background_has_the_level_of_the_own_silence():
    rng = np.random.default_rng(1)
    wav = rng.normal(0, 1, int(1.5 * SR)).astype(np.float32)
    wav[: int(0.2 * SR)] *= 0.01
    noise = gr.background(rng.normal(0, 5, 9000).astype(np.float32), wav, [(0.0, 0.2)])
    assert np.sqrt(np.mean(noise**2)) == pytest.approx(0.01, rel=0.05)
    assert len(noise) == len(wav)


# v over (target, near, far, silence); has(S, k) = group k is kept
def game(f):
    return np.array([f(*(s >> k & 1 for k in range(4))) for s in range(16)], float)


@pytest.mark.parametrize(
    ("f", "phi", "t_by_near"),
    [
        (lambda t, n, f, s: 3 * t + 2 * n - f, (3, 2, -1, 0), 0),  # additive
        (lambda t, n, f, s: 5 * t, (5, 0, 0, 0), 0),  # target only
        (lambda t, n, f, s: 4 * n, (0, 4, 0, 0), 0),  # context only
        (lambda t, n, f, s: t + 2 * t * n, (2, 1, 0, 0), 2),  # they help each other
        (lambda t, n, f, s: t + n - t * n, (0.5, 0.5, 0, 0), -1),  # they replace each other
    ],
)
def test_shapley_and_interaction_by_hand(f, phi, t_by_near):
    v = game(f)
    assert np.allclose(gr.shapley(v), phi)
    assert gr.shapley(v).sum() == pytest.approx(v[15] - v[0])
    assert gr.interaction(v, 1, 2) == pytest.approx(t_by_near)
    assert gr.interaction(v, 2, 1) == pytest.approx(t_by_near)  # symmetric
    assert gr.pair_index(v)[0, 1] == pytest.approx(t_by_near)


def test_pair_index_of_a_three_way_product_by_hand():
    pair = gr.pair_index(game(lambda t, n, f, s: t * n * f))
    assert pair[0, 1] == pytest.approx(0.5) and pair[0, 3] == 0


def test_shapley_equals_the_mean_over_all_orders():
    from itertools import permutations

    v = np.random.default_rng(2).normal(size=16)
    total = np.zeros(4)
    for order in permutations(range(4)):
        s = 0
        for i in order:
            total[i] += v[s | 1 << i] - v[s]
            s |= 1 << i
    assert np.allclose(gr.shapley(v), total / 24)


def test_hypotheses_on_known_games():
    v = game(lambda t, n, f, s: 3 * t + n + f + 2 * t * n)
    # loss of target 5, of near+far 4; target alone loses 3 without context
    assert p3.h1(v) == pytest.approx(2) and p3.h2(v) == pytest.approx(1)


def test_separation_subtracts_the_correct_phone():
    def row(a):
        x = {f"{d}/{k}": a + k for d in p3.FILLS for k in range(15)} | {"original": a + 15}
        return {"logit": {"directmd": x}}

    assert np.allclose(p3.separation((row(7.0), row(2.0)), "directmd"), 5)


def test_debiased_cka():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(200, 300))
    turn = np.linalg.qr(rng.normal(size=(300, 300)))[0]
    assert gr.debiased_cka(x, 3 * x @ turn + 1) == pytest.approx(1)
    assert abs(gr.debiased_cka(x, rng.normal(size=(200, 300)))) < 0.05  # biased CKA gives ~0.6


def test_states_equal_the_hidden_states_of_transformers():
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    from scripts.xai.adapters import XLSRTrunk, normalise

    torch.manual_seed(0)
    config = Wav2Vec2Config(hidden_size=16, num_hidden_layers=19, num_attention_heads=2,
                            intermediate_size=16, conv_dim=(8,) * 7, num_feat_extract_layers=7,
                            num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2,
                            do_stable_layer_norm=True, feat_extract_norm="layer")  # fmt: skip
    model = Wav2Vec2Model(config).eval()
    wav = np.random.default_rng(4).normal(size=(2, 8000)).astype(np.float32)
    with torch.no_grad():
        hidden = model(torch.from_numpy(normalise(wav)), output_hidden_states=True).hidden_states
    got = p3.states(XLSRTrunk(model, 18, "cpu"), wav, np.arange(3, 6), None)
    for k, layer in enumerate(p3.LAYERS[1:], start=1):
        assert np.allclose(got[:, k], hidden[layer][:, 3:6].mean(1).numpy(), atol=1e-5)

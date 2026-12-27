"""Phase 3: groups, removal and exact coalition arithmetic. All signals here are synthetic."""

import json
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
    assert np.allclose(gr.stretch_of(where, 0.08, 1), [(1.12, 1.2)])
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


# ---- the run itself: waves, states and statistics ----


def utterance():
    rng = np.random.default_rng(5)
    wav = rng.normal(0, 0.1, int(1.5 * SR)).astype(np.float32)
    wav[: int(0.2 * SR)] *= 0.05
    pool = rng.normal(0, 0.3, 40000).astype(np.float32)
    return wav, Seg(sid="u", segments=SEGS, silences=SIL), pool


def test_every_wave_of_a_phone_is_the_one_its_name_says():
    wav, u, pool = utterance()
    made = p3.waves_of(wav, u, 1, pool)
    f, free = made["frozen"], made["free"]
    g = gr.groups_of(SEGS, 1, SIL, 1.5)
    assert np.array_equal(f["original"], wav) and len(f) == 1 + 5 * 15 + 7 and len(free) == 15
    for k in range(15):  # the free copies are the first donor's waves, bit for bit
        assert np.array_equal(free[f"free_norm/{k}"], f[f"donor0/{k}"])
    mid = slice(int(0.32 * SR), int(0.36 * SR))  # inside the target
    a, b, c = (f[f"donor{k}/14"][mid] for k in range(3))
    assert not np.allclose(a, b) and not np.allclose(b, c) and not np.allclose(a, c)
    assert np.all(f["zero/14"][mid] == 0) and np.array_equal(f["zero/1"][mid], wav[mid])
    changed = np.flatnonzero(f["far_as_long_as_target"] != wav) / SR
    assert changed.min() >= 0.48 and len(changed) / SR == pytest.approx(0.08, abs=0.002)
    ring = gr.pt._mask_weight(len(wav), gr.rings(SEGS, 1, SIL, 1.5)[1], 0) > 0
    assert np.array_equal(f["ring/1"][~ring], wav[~ring]) and np.any(f["ring/1"] != wav)
    assert length(g["target"]) == pytest.approx(0.08)


def test_background_ignores_short_pauses_and_their_edges():
    rng = np.random.default_rng(6)
    wav = rng.normal(0, 0.01, SR).astype(np.float32)
    wav[:320] = 5  # speech leaking into the first 20 ms of the pause
    wav[8000:9000] = 5  # a pause of 62 ms, too short to count
    noise = gr.background(rng.normal(0, 1, 9000).astype(np.float32), wav,
                          [(0.0, 0.3), (0.5, 0.5625)])  # fmt: skip
    assert np.sqrt(np.mean(noise**2)) == pytest.approx(0.01, rel=0.1)


def test_silence_wins_over_a_phone_but_not_over_the_target():
    g = gr.groups_of(SEGS, 1, [(0.25, 0.32), *SIL], 1.5)
    assert g["target"] == [(0.3, 0.38)]
    assert np.allclose(g["near"], [(0.2, 0.25), (0.38, 0.48)])


def test_states_use_the_given_statistics():
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    from scripts.xai.adapters import XLSRTrunk

    torch.manual_seed(1)
    config = Wav2Vec2Config(hidden_size=16, num_hidden_layers=18, num_attention_heads=2,
                            intermediate_size=16, conv_dim=(8,) * 7, num_feat_extract_layers=7,
                            num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2,
                            do_stable_layer_norm=True, feat_extract_norm="layer",
                            conv_bias=True)  # fmt: skip
    trunk = XLSRTrunk(Wav2Vec2Model(config).eval(), 18, "cpu")
    wav = np.random.default_rng(7).normal(0.2, 2, (1, 8000)).astype(np.float32)
    own = p3.states(trunk, wav, np.arange(3), (float(wav.mean()), float(wav.std())))
    assert np.allclose(own, p3.states(trunk, wav, np.arange(3), None), atol=1e-5)
    other = p3.states(trunk, wav, np.arange(3), (3.0, 0.5))
    assert not np.allclose(own, other, atol=1e-3)


def fake_rows(game_wrong, game_right, flags):
    """Two speakers x 3 utterances whose scores follow known games over (t, n, f, s)."""
    out = []
    names = [f"ring/{k}" for k in range(5)] + ["neighbours", "far_as_long_as_target"]
    for s in "ab":
        for n in range(3):
            for label, g in (("substitution", game_wrong), ("correct", game_right)):
                v = game(g)
                shift = zip(p3.FILLS, (-1, 0, 1, 50, 50, 50), strict=True)
                x = {f"{d}/{k}": v[k] + e for d, e in shift for k in range(15)}
                x |= {"original": v[15]} | dict.fromkeys(names, 0.0)
                d = {k: flags(k) for k in x}
                out.append({"speaker": s, "sid": f"{s}{n}", "label": label, "phone": "S",
                            "logit": {"directmd": x}, "decision": {"directmd": d}})  # fmt: skip
    return out


def test_the_report_of_a_detector_from_known_games():
    rows = fake_rows(lambda t, n, f, s: 5 * t + 2 * n + 4 * s + t * n, lambda t, n, f, s: t,
                     lambda k: k in ("donor0/14", "donor1/14"))  # fmt: skip
    r = p3.of_model(p3.pairs_of(rows), set(), "directmd", True)

    # the mean of the three donors is exact, except that the original has no donor shift
    assert r["loss_when_removed"]["target"]["mean"] == pytest.approx(5)
    assert r["loss_when_removed"]["near+far"]["mean"] == pytest.approx(3)
    assert r["H1"]["mean"] == pytest.approx(1) and r["H2"]["mean"] == pytest.approx(2)
    assert r["separation_retained"]["context_only"]["mean"] == pytest.approx(6)  # silence stays
    assert r["comprehensiveness_target"]["mean"] == pytest.approx(5)
    assert r["sufficiency_target"]["mean"] == pytest.approx(7)
    flips = r["phones"]["correct"]["share_of_decisions_changed"]
    assert flips["target"] == pytest.approx(2 / 3) and flips["near"] == 0
    assert r["shapley"]["silence"]["mean"] == pytest.approx(4)
    # inside one phone the shifts -1, 0, 1 cancel only if all three donors are averaged
    assert r["phones"]["correct"]["loss_when_removed"]["target"]["mean"] == pytest.approx(1)


def test_the_saved_states_are_of_the_removed_group():
    assert {k: gr.FULL & ~v for k, v in p3.STATES.items()} == {
        "near": 13, "far": 11, "silence": 7, "context": 1, "target": 14}  # fmt: skip


def test_movement_is_one_when_every_phone_becomes_an_unrelated_one(tmp_path, monkeypatch):
    rng = np.random.default_rng(8)
    n, width = 60, 400
    x = rng.normal(size=(n, 6, len(p3.LAYERS), width)) * 7 + 3
    x[:, 1] = x[:, 0]  # near: nothing moves
    np.savez(tmp_path / "states.npz",
             **{f"epadb|s{i % 4}|u{i // 2}|{i}|frozen": x[i] for i in range(n)})  # fmt: skip
    monkeypatch.setattr(p3, "WORK", tmp_path)
    at = p3.layers_of("epadb", "frozen")["18"]
    assert at["near"]["l2"]["mean"] == 0 and at["near"]["cka"] == pytest.approx(1)
    assert at["far"]["l2"]["mean"] == pytest.approx(1, abs=0.03)
    assert at["far"]["cosine_distance"]["mean"] == pytest.approx(1, abs=0.05)


def test_the_scoring_loop_with_a_fake_model(tmp_path, monkeypatch):
    """Which wave gets which name, statistics and layer states in the files that are written."""
    from types import SimpleNamespace as Ns

    wav, u, pool = utterance()
    phones = [{"label": x, "linear_l18": {"log_margin": 0.0}}
              for x in ("correct", "substitution", "correct", "correct")]  # fmt: skip
    segs = [Ns(phone=x, t_start=q.t_start, t_end=q.t_end)
            for x, q in zip("ABCD", SEGS, strict=True)]  # fmt: skip
    utt = Ns(sid="u", segments=segs, silences=SIL, phones=phones, wave=lambda: wav)
    own = (float(wav.mean()), float(wav.std()))

    def predict(x, segments, idx, stats):
        v = x.sum(1, dtype=np.float64) + 1000 * (stats is None) + 1e4 * idx
        return {"logit": v, "decision_op1": v > 0}

    model = Ns(predict_batch=predict, trunk="trunk",
               _md_spans=lambda segs, n: [np.array([3, 5])])  # fmt: skip
    seen = []
    monkeypatch.setattr(p3, "states", lambda *a: seen.append(a) or np.zeros((6, 7, 2)))
    monkeypatch.setattr(p3, "CORPORA", ("epadb",))
    monkeypatch.setattr(p3, "KINDS", ("linear_l18",))
    monkeypatch.setattr(p3, "WORK", tmp_path)
    monkeypatch.setattr(p3, "RESULTS", tmp_path)
    monkeypatch.setattr(p3, "sample_of", lambda s, c: ([("spk", "u", 1, 2)], None))
    plan = {"sample_sha256": p3.ps.sample_hash([("spk", "u", 1, 2)])}
    (tmp_path / "plan.json").write_text(json.dumps({"corpora": {"epadb": plan}}))
    rd = Ns(load_models=lambda *a: {("fold", "linear_l18"): model}, fold_of=lambda c, s: "fold",
            make_donors=lambda utts, sids: {"spk": {"wav": pool}})  # fmt: skip
    monkeypatch.setattr(p3.run, "Session", lambda *a: Ns(rd=rd, ctx={"utts": {"epadb": [utt]}}))
    p3.score(tmp_path, None)

    rows = [json.loads(x) for x in (tmp_path / "scores.jsonl").read_text().splitlines()]
    assert [(x["idx"], x["label"], x["phone"]) for x in rows] == [
        (1, "substitution", "B"), (2, "correct", "C")]  # fmt: skip
    for row in rows:
        made = p3.waves_of(wav, utt, row["idx"], pool)
        want = {k: predict(x[None], None, row["idx"], own)["logit"][0]
                for k, x in made["frozen"].items()}  # fmt: skip
        want |= {k: predict(x[None], None, row["idx"], None)["logit"][0]
                 for k, x in made["free"].items()}  # fmt: skip
        assert row["logit"]["linear_l18"] == pytest.approx(want)
    assert [a[3] for a in seen] == [own, None] * 2 and seen[0][2].tolist() == [3, 4]
    made = p3.waves_of(wav, utt, 1, pool)["frozen"]
    names = ["original", "donor0/13", "donor0/11", "donor0/7", "donor0/1", "donor0/14"]
    saved = dict(zip(["original", *p3.STATES], seen[0][1], strict=True))
    for key, name in zip(("original", "near", "far", "silence", "context", "target"),
                         names, strict=True):  # fmt: skip
        assert np.array_equal(saved[key], made[name])

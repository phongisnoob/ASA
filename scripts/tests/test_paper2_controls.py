"""Paper 2 v4 controls on synthetic audio and tiny models."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.tests.test_xai import SEGMENTS, SILENCE, SR, wav  # noqa: F401
from scripts.xai import paper2_controls as c4
from scripts.xai import paper2_controls_aggregate as a4
from scripts.xai import run_xai_demo as v1
from scripts.xai.adapters import PhoneSegment
from scripts.xai.additive_noise import Talk


class FakeUtt(v1.Utt):
    audio: np.ndarray

    def wave(self):
        return self.audio


def make_utt(sid: str, phones: str, step: float = 0.1) -> FakeUtt:
    segs = [PhoneSegment(k, p, k + 1, round(k * step, 3), round((k + 1) * step, 3))
            for k, p in enumerate(phones.split())]  # fmt: skip
    u = FakeUtt(sid, "l2arctic", "a", None, segs, [], set())
    rng = np.random.default_rng(len(sid) + ord(sid[-1]))
    u.audio = (0.1 * rng.standard_normal(int(len(segs) * step * SR))).astype(np.float32)
    u.phones = {k: {"label": "correct", "linear_l18": {"log_margin": 1.0}}
                for k in range(len(segs))}  # fmt: skip
    return u


def test_arms_have_equal_steps_and_their_own_noise():
    copies = {a: c4.arm_copies(a) for a in c4.ARMS}
    assert copies["clean1"] == ["clean"]
    assert all(len(v) == 3 for a, v in copies.items() if a != "clean1")
    assert not any("babble" in x for x in copies["pink"])
    assert not any("pink" in x for x in copies["babble"])
    assert copies["multi"] == ["clean", "pink_0", "babble_0"]


def test_training_noise_is_reproducible_and_in_range(wav, tmp_path):  # noqa: F811
    import soundfile as sf

    from scripts.xai.additive_noise import measured_snr_db

    pool = []
    for k in range(5):
        path = tmp_path / f"{k}.wav"
        sf.write(path, 0.1 * np.random.default_rng(k).standard_normal(SR), SR)
        pool.append(Talk(f"v{k}", f"voice{k}", f"p{k}", path))
    one, two = (c4.noisy_copies(wav, "u", SEGMENTS, pool) for _ in range(2))
    assert list(one) == ["pink_0", "babble_0", "pink_1", "babble_1"]
    for k, v in one.items():
        np.testing.assert_array_equal(v, two[k])
        assert 5 - 0.2 <= measured_snr_db(wav, v, SEGMENTS) <= 20 + 0.2
    assert not np.array_equal(one["pink_0"], one["pink_1"])


def test_pooled_training_equals_published_training():
    """Same draws and updates as ablate_single_encoder.train_md on the same frames."""
    import ablate_single_encoder as ab

    from asa_m3.single_encoder import DirectMDHead

    rng = np.random.default_rng(0)
    frames, pooled = [], []
    pooler = DirectMDHead()
    for _ in range(4):
        x = rng.standard_normal((30, 1024)).astype(np.float32)
        seg = np.array([[0, 5], [5, 12], [12, 30]])
        phone, y = rng.integers(1, 40, 3), rng.integers(0, 2, 3)
        frames.append({"x": x, "seg": seg, "phone": phone, "y": y})
        with torch.no_grad():
            z = pooler.pool(torch.from_numpy(x), torch.from_numpy(seg))
        pooled.append((z, torch.from_numpy(phone), torch.from_numpy(y)))
    a, b = ab.train_md(frames, 42, epochs=2), c4.train_pooled(pooled, 42, epochs=2)
    a = a[0] if isinstance(a, tuple) else a
    for k, v in b.state_dict().items():
        assert torch.allclose(v, a.state_dict()[k].cpu(), atol=1e-5), k


def test_matched_windows_lie_in_far_speech():
    far = [(0.0, 0.3), (1.0, 1.05), (2.0, 3.0)]
    windows = c4.matched_windows(far, 0.1, "x")
    assert len(windows) == c4.DRAWS and windows == c4.matched_windows(far, 0.1, "x")
    for a, b in windows:
        assert b - a == pytest.approx(0.1)
        assert any(lo <= a and b <= hi + 1e-9 for lo, hi in far)
    assert c4.matched_windows(far, 2.0, "x") == []


def test_natural_fill_uses_other_sentences_at_the_same_level():
    utts = [make_utt(s, "AA S T AA S T") for s in ("u1", "u2", "u3")]
    ctx = {"utts": {"l2arctic": utts}, "prompts": {"u1": "p", "u2": "p", "u3": "q"}}
    n = len(utts[0].audio)
    x = c4.natural_wave(ctx, utts[0], n, "t")
    assert len(x) == n
    assert np.sqrt(np.mean(x**2)) == pytest.approx(np.sqrt(np.mean(utts[0].audio**2)), rel=1e-4)
    gain = np.abs(x).max() / np.abs(utts[2].audio).max()
    assert np.isin(np.round(x / gain, 4), np.round(utts[2].audio, 4)).mean() > 0.95  # only u3


def test_fill_rows_touch_only_their_region():
    utts = [make_utt(s, "AA S T AA S T AA S T AA") for s in ("u1", "u2")]
    ctx = {"utts": {"l2arctic": utts}, "prompts": {"u1": "p", "u2": "q"}}
    names, waves = c4.fill_rows(ctx, utts[0], 1)
    assert names[0] == ["clean", "", 0]
    a, b = int(0.1 * SR), int(0.2 * SR)
    for (_, region, _), w in zip(names[1:], waves[1:], strict=True):
        changed = np.flatnonzero(w != waves[0])
        if region == "target":
            assert changed.min() >= a and changed.max() < b
        else:
            assert not ((changed >= a) & (changed < b)).any()
    count = {(f, r): 0 for f, r, _ in names}
    for f, r, _ in names:
        count[f, r] += 1
    assert count["pink", "matched"] == count["natural", "matched"] == c4.DRAWS
    assert count["pink", "target"] == 1 and count["natural", "target"] == c4.DRAWS


def test_planted_edits_change_only_the_known_place():
    utts = [make_utt(s, "AA S T EH SH K AA S T EH") for s in ("u1", "u2", "u3")]
    sample = c4.planted_sample(utts)
    assert sample and len({u.sid for u, _, _ in sample}) == len(sample)
    for u, i, edits in sample:
        assert [e["kind"] for e in edits] == ["same@target"] * 2 + ["diff@target"] * 2 + [
            "diff@far"] * 2  # fmt: skip
        target = u.segments[i]
        for e in edits:
            o, j = e["donor"]
            r = u.segments[e["place"]]
            assert o.sid != u.sid
            assert (o.segments[j].phone == target.phone) == (e["kind"] == "same@target")
            if e["kind"] == "diff@far":
                assert r.t_start > target.t_end + 0.1 or r.t_end < target.t_start - 0.1
            changed = np.flatnonzero(c4.edited(u, e) != u.wave())
            assert changed.min() >= round(r.t_start * SR) and changed.max() < round(r.t_end * SR)
        assert [e["donor"] for e in edits[2:4]] == [e["donor"] for e in edits[4:]]


def test_place_auc():
    change = np.array([0, 0.1, -5, 4, 0.2, 0])
    assert c4.place_auc(change, np.array([2, 3])) == 1.0
    assert c4.place_auc(np.ones(6), np.array([2, 3])) == 0.5
    assert np.isnan(c4.place_auc(change, np.array([], int)))


def test_agree_needs_two_identical_passes():
    values = iter([1, 2, 3, 3, 4])
    assert c4.agree(lambda: next(values)) == 3


def test_fast_auc_equals_reference():
    from scripts.xai.paper2_aggregate import auc_draws

    rng = np.random.default_rng(5)
    u = np.repeat(np.arange(25), 12)
    y = (rng.random(300) < 0.3).astype(float)
    s = np.round(rng.standard_normal(300) + y, 1)  # many ties
    w = np.vstack([np.ones(25), rng.integers(0, 3, (150, 25))]).astype(float)
    np.testing.assert_allclose(a4.auc_draws(y, s, w, u), auc_draws(y, s, w, u)[0], atol=1e-12)


def test_verdicts_need_both_corpora():
    def cells(*ci):
        return dict(enumerate({"ci95": list(c)} for c in ci))

    assert a4.decide(cells((0.1, 0.2), (0.05, 0.3))) == "supported"
    assert a4.decide(cells((0.1, 0.2), (-0.05, 0.3))) == "unclear"
    assert a4.decide(cells((-0.2, -0.1), (-0.3, -0.05))) == "refuted"
    assert a4.decide(cells((-0.2, -0.1), (-0.3, -0.05)), -1) == "supported"
    assert a4.decide(cells((0.2, 0.4), (0.1, 0.3)), -1, -0.5) == "supported"  # below one half
    assert a4.decide(cells((-0.005, 0.2), (-0.002, 0.3)), 1, a4.NONINFERIOR) == "supported"


def test_fill_values_pair_windows_with_their_fill():
    names = [["clean", "", 0], ["pink", "target", 0], ["pink", "far_speech", 0],
             ["pink", "outside", 0], *(["pink", "matched", k] for k in range(4)),
             *(["natural", r, k] for k in range(2) for r in ("target", "outside", "matched"))]
    logit = [1, 3, 2, 5, 1.5, 4, 1, 0, 2, 5, 1.5, 0, 5, 3]
    r = {"rows": names, "logit": {"m": logit}}
    pink, natural = (a4.fill_values(r, "m", f) for f in ("pink", "natural"))
    assert (pink["target"], pink["far"], pink["far_wins"], pink["r_tc"]) == (2, 1, 0, 0.5)
    assert pink["matched_wins"] == 0.25
    # draw 0: target 1, window 0.5; draw 1: target 1, window 2
    assert natural["matched_wins"] == 0.5 and np.isnan(natural["far_wins"])

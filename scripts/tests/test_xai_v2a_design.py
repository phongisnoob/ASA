"""Sampling, joints and toy detectors with a known explanation. No encoder."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts.xai_v2 import phase3_groups as gr
from scripts.xai_v2_autonomous import attribution as ab
from scripts.xai_v2_autonomous import coalitions as co
from scripts.xai_v2_autonomous import crossover as cx
from scripts.xai_v2_autonomous import pairs as pr
from scripts.xai_v2_autonomous import planted as pl
from scripts.xai_v2_autonomous import runner
from scripts.xai_v2_autonomous import validity as va

SR = 16000


def utterance(sid: str, speaker: str, phones: str, wrong: str = "") -> NS:
    segments = [NS(phone=p, phone_id=1, t_start=0.3 + 0.1 * i, t_end=0.4 + 0.1 * i)
                for i, p in enumerate(phones)]  # fmt: skip
    labels = {i: {"label": "substitution" if str(i) in wrong else "correct"}
              for i in range(len(phones))}  # fmt: skip
    end = 0.3 + 0.1 * len(phones)
    wav = np.random.default_rng(abs(hash(sid)) % 99).normal(0, 0.1, round((end + 0.3) * SR))
    return NS(sid=sid, speaker=speaker, segments=segments, phones=labels,
              silences=[(0.0, 0.3), (end, end + 0.3)], wave=lambda: wav.astype(np.float32))


def test_pairs_share_phone_and_speaker_and_never_reuse_a_token():
    utts = [utterance(f"{s}{k}", s, "abcab", wrong="0" if k % 2 else "4") for s in "xy"
            for k in range(6)]  # fmt: skip
    got = pr.matched_pairs(utts, 5, 1)
    assert len(got) == 10 and got == pr.matched_pairs(utts, 5, 1)
    for w, r in got:
        assert w.wrong and not r.wrong
        assert (w.speaker, w.phone) == (r.speaker, r.phone) and w.sid != r.sid
    assert len({t for p in got for t in p}) == 20
    assert {w.phone for w, _ in got} == {"a", "b"}


def test_crossed_cells_use_four_utterances():
    utts = [utterance(f"x{k}", "x", "ab", wrong="0" if k < 3 else "") for k in range(6)]
    got = pr.crossed_cells(utts, 1)
    assert list(got) == ["x/a"]
    tokens = [t for v in got["x/a"].values() for t in v]
    assert len({t.sid for t in tokens}) == 4 and sum(t.wrong for t in tokens) == 2
    utts[0].segments[0].t_end = 0.9  # too long for any swap, so another error is taken
    assert "x0" not in {t.sid for t in pr.crossed_cells(utts, 1)["x/a"][True]}


def test_context_split_covers_the_speech_context_once():
    u = utterance("u", "x", "abcdefgh")
    for edge in co.EDGES:
        inner, outer = co.split_at(edge, u.segments, 3, u.silences, 1.4)
        assert sum(b - a for a, b in inner + outer) == pytest.approx(0.7)
        assert all(b <= 0.7 + edge + 1e-9 and a >= 0.6 - edge - 1e-9 for a, b in inner)


TOYS = {  # f(target, near, far, silence present) with a known main cause
    "target only": (lambda t, n, f, s: 2 * t, [2, 0, 0, 0]),
    "context only": (lambda t, n, f, s: 3 * f, [0, 0, 3, 0]),
    "additive": (lambda t, n, f, s: t + 2 * n + 3 * f + 4 * s, [1, 2, 3, 4]),
    "interaction": (lambda t, n, f, s: 4 * t * n, [2, 2, 0, 0]),
    "prior": (lambda t, n, f, s: 5.0, [0, 0, 0, 0]),  # phone or position: no audio at all
}


@pytest.mark.parametrize("name", TOYS)
def test_shapley_on_toys(name):
    f, want = TOYS[name]
    v = np.array([f(*(s >> k & 1 for k in range(4))) for s in range(16)], float)
    assert gr.shapley(v) == pytest.approx(want)
    assert gr.shapley(v).sum() == pytest.approx(v[15] - v[0])
    if name == "interaction":  # removing one region at a time counts the pair twice
        assert gr.loss(v, 1) + gr.loss(v, 2) == 2 * (v[15] - v[0])
        assert gr.interaction(v, 1, 2) == 4


def test_ig_frames_are_counted_once():
    u = utterance("u", "x", "abcd")
    g = gr.groups_of(u.segments, 1, u.silences, 1.0)
    got = ab.by_region(np.ones(49), g)
    assert sum(v[0] for v in got.values()) == 49 and got["target"][0] == pytest.approx(5, abs=1)
    assert ab.by_region(-np.ones(49), g)["silence"][1] == got["silence"][1]


def test_tone_stays_in_its_region():
    u = utterance("u", "x", "abcdefgh")
    where = pl.places(u, 3, 1.4)
    assert where and pl.places(utterance("v", "x", "ab"), 0, 0.8) is None  # no far speech
    waves = pl.versions(u, 3, where)
    g = gr.groups_of(u.segments, 3, u.silences, 1.4)
    for k, name in enumerate(gr.GROUPS, start=1):
        at = np.flatnonzero(waves[k] != waves[0]) / SR
        assert any(a <= at.min() and at.max() < b for a, b in g[name])


def test_joints_flag_a_cut_and_a_jump_and_pass_nothing_changed():
    rng, t = np.random.default_rng(3), np.arange(SR) / SR
    wav = sum(np.sin(2 * np.pi * 120 * k * t) / k for k in range(1, 20)) * 0.05
    wav = (wav + rng.normal(0, 0.001, SR)).astype(np.float32)
    f0 = va.pitch(wav)
    rule = va.fit([va.boundary(wav, x, f0) for x in np.linspace(0.1, 0.9, 200)])
    quiet = wav.copy()
    quiet[8000:9600] *= 0.2
    assert not va.passes(va.joints(quiet, (0.5, 0.6)), rule)
    noise = wav.copy()
    noise[8000:9600] = rng.normal(0, 0.05, 1600)
    assert not va.passes(va.joints(noise, (0.5, 0.6)), rule)
    ok = [va.passes(va.joints(wav, (x, x + 0.1)), rule) for x in np.linspace(0.1, 0.8, 40)]
    assert np.mean(ok) > 0.8
    assert va.boundary(wav, 0.0, f0) is None


def test_crossover_helpers():
    x = np.random.default_rng(0).normal(size=1600)
    assert len(cx.own_twice(x)) == 1600 and not np.array_equal(cx.own_twice(x), x)
    assert cx.fits(150, 100) and not cx.fits(151, 100) and cx.fits(100, 150)
    u = utterance("u", "x", "abc")
    assert pr.neighbours(u, 0)[0] == "#" and pr.neighbours(u, 2)[1] == "#"


def test_repeated_scoring_is_compared_number_by_number():
    a = {"x": [1.0, None], "y": {"z": 2.0}, "name": "n"}
    assert runner.difference(a, {"x": [1.0, None], "y": {"z": 2.5}, "name": "n"}) == 0.5
    assert runner.difference(a, {"x": [1.0, 3.0], "y": {"z": 2.0}, "name": "n"}) == float("inf")

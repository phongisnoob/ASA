"""Phase 4: noise, reverberation, narrow bands and their statistics. All signals are synthetic."""

from types import SimpleNamespace as Seg

import numpy as np
import pytest

pytest.importorskip("torch")

from scripts.xai_v2 import phase4_conditions as pc
from scripts.xai_v2 import phase4_probes as pp
from scripts.xai_v2 import phase4_run as p4

SR = 16000
SEGS = [Seg(t_start=a, t_end=b) for a, b in ((0.3, 0.6), (0.6, 0.8), (1.0, 1.4))]
U = Seg(sid="u", speaker="s", segments=SEGS)


def speech(n=int(1.7 * SR)):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.001, n)
    for s in SEGS:
        x[int(s.t_start * SR) : int(s.t_end * SR)] += rng.normal(0, 0.1, round((s.t_end - s.t_start) * SR))  # fmt: skip  # noqa: E501
    return x.astype(np.float32)


@pytest.mark.parametrize("room", range(3))
@pytest.mark.parametrize("seconds", pc.REVERB)
def test_the_room_has_the_asked_reverberation_time_and_keeps_the_direct_sound(room, seconds):
    h = pc.impulse_response(room, seconds)
    assert pc.reverberation_time(h) == pytest.approx(seconds, rel=0.02)
    assert h[0] == pytest.approx(1) and np.argmax(h) == 0


def test_reverberation_time_of_a_known_decay():
    t = np.arange(SR) / SR
    assert pc.reverberation_time(10 ** (-3 * t / 0.5)) == pytest.approx(0.5, rel=0.01)


def test_channels_keep_length_and_speech_level_and_cut_the_band():
    wav = speech()
    k = pc.an.speech_samples(len(wav), SEGS)
    for f, top in ((pc.telephone, 3400), (pc.low_pass, 4000)):
        y = f(wav, SEGS)
        assert len(y) == len(wav) and y.dtype == np.float32
        assert pc.an._rms(y[k]) == pytest.approx(pc.an._rms(wav[k]), rel=1e-3)
        power = np.abs(np.fft.rfft(y)) ** 2
        hz = np.fft.rfftfreq(len(y), 1 / SR)
        assert power[hz > top + 900].sum() / power.sum() < 0.01


def test_telephone_does_not_shift_the_signal():
    t = np.arange(int(1.7 * SR)) / SR
    wav = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    y = pc.telephone(wav, SEGS)
    lags = range(-8, 9)
    c = [np.dot(wav[100:-100], np.roll(y, -k)[100:-100]) for k in lags]
    assert abs(list(lags)[int(np.argmax(c))]) <= 1


def test_every_scope_changes_only_its_place_with_one_gain():
    wav = speech()
    noise = {"pink": np.random.default_rng(1).normal(0, 1, len(wav)).astype(np.float32)}
    c = pc.utterance_conditions(wav, U, noise, noise)
    talk = pc.an.speech_samples(len(wav), SEGS)
    deep = pc._mask_weight(len(wav), [(0.305, 0.795), (1.005, 1.395)], 0) > 0  # beyond the ramps
    assert np.array_equal(c["pink/silence_only/10"][deep], wav[deep])
    assert np.array_equal(c["pink/speech_only/10"][~talk], wav[~talk])
    parts = sum(c[f"pink/{s}/10"] - wav for s in ("silence_only", "speech_only"))
    assert np.allclose(parts, c["pink/full/10"] - wav, atol=1e-6)
    assert pc.an.measured_snr_db(wav, c["pink/full/10"], SEGS) == pytest.approx(10, abs=0.01)
    waves, local = pc.local_conditions(wav, U, 1, noise, [(0.5, 0.6)])
    inside = pc._mask_weight(len(wav), [(0.6, 0.8)], 0) > 0
    assert np.array_equal(waves["pink/target/5"][~inside], wav[~inside])
    assert np.array_equal(waves["pink/near/5"][inside], wav[inside])
    assert local["pink/10"] == pytest.approx(10, abs=1)


def test_auc_by_hand():
    wrong = np.array([1, 1, 0, 0], bool)
    assert p4.auc(np.array([4.0, 2, 3, 1]), wrong) == 0.75
    assert p4.auc(np.array([1.0, 1, 1, 1]), wrong) == 0.5
    assert np.isnan(p4.auc(np.array([1.0]), np.array([True])))


def rows():
    """Two speakers; under the condition one correct phone of speaker b becomes flagged."""
    out = []
    for s in "ab":
        logit = {"clean": [2.0, -1.0, -2.0], "c": [2.0, 3.0 if s == "b" else -1.0, -2.0]}
        op = {k: [int(x > 0) for x in v] for k, v in logit.items()}
        out.append({"speaker": s, "key": s, "only": [0, 1, 2], "phone": ["S", "AA", "T"],
                    "label": ["substitution", "correct", "correct"], "published": logit["clean"],
                    "scores": {"directmd": {"logit": logit, "op1": op, "op2": op}}})  # fmt: skip
    return out


def test_condition_against_clean_by_hand():
    t = p4.Table(rows(), "directmd")
    r = p4.of_condition(t, "c")
    assert r["auc_change"]["speakers"] == [0, -0.5]
    assert r["op1"]["false_rejection_change"]["speakers"] == [0, 0.5]
    assert r["op1"]["error_recall_change"]["mean"] == 0
    assert r["op1"]["accepted_to_flagged"] == pytest.approx(1 / 6)
    assert r["op1"]["flagged_to_accepted"] == 0
    assert p4.breakdown(t, "c")["vowel"]["decisions_changed"] == 0.5


def test_the_bootstrap_interval_of_no_change_is_zero():
    t = p4.Table(rows(), "directmd")
    assert p4.bootstrap(t, ("clean",), "clean") == [0, 0]


# ---- probes ----


def utterances(signal: float, n=60, speakers=6):
    """Column 0 raises the error rate inside every speaker by `signal`; the rest is chance."""
    rng, out = np.random.default_rng(3), []
    for i in range(n * speakers):
        x = rng.normal(size=25)
        wrong = rng.random(12) < 0.3 + signal * np.sign(x[0])
        out.append(pp.Utterance(str(i), f"s{i % speakers}", x, list("ABCDEF" * 2), wrong))
    return out


@pytest.mark.parametrize("center", [False, True])
def test_a_probe_finds_a_planted_cue_and_nothing_else(center, monkeypatch):
    monkeypatch.setattr(pp, "CONTROLS", 3)
    folds = pp.leave_one_out(utterances(0.2))
    yes = pp.gain(folds, slice(0, 10), center)
    assert yes["gain"]["t_ci95"][0] > 0.05
    assert yes["gain_with_features_of_another_utterance"]["largest"] < 0.05
    assert abs(pp.gain(folds, slice(10, 15), center)["gain"]["mean"]) < 0.05


def test_folds_share_no_speaker():
    data = {"l2arctic": utterances(0)}
    for a, b in [*pp.folds_of(data, "l2arctic"), *pp.leave_one_out(data["l2arctic"])]:
        assert not {u.speaker for u in a} & {u.speaker for u in b}


def test_features_know_silence_without_long_pauses():
    wav = speech()
    f = pp.features(wav, SEGS, [(0.0, 0.3), (0.8, 1.0), (1.4, 1.7)])
    assert len(f) == 25 and np.isfinite(f).all()
    assert f[0] == pytest.approx(-60, abs=1) and f[1] == pytest.approx(40, abs=1)
    assert f[10:15] == pytest.approx([0.3, 0.3, 0.2, 3, 1.7])
    assert np.isnan(pp.features(wav, SEGS, [])[:10]).all()


def test_spectrum_of_a_tone():
    s = pp.spectrum(np.sin(2 * np.pi * 1500 * np.arange(SR) / SR))
    assert np.argmax(s) == 3 and s[3] == pytest.approx(0, abs=0.1)


def test_phones_without_a_score_are_left_out_and_counted():
    r = rows()
    for name in ("clean", "c"):
        r[0]["scores"]["directmd"]["logit"][name][2] = float("nan")
    t = p4.Table(r, "directmd")
    assert t.without_score == 1 and len(t.wrong) == 5 and len(t.get["op2"]["c"]) == 5
    assert p4.of_condition(t, "c")["auc"]["speakers"] == [1, 0.5]

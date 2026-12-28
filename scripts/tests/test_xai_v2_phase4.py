"""Phase 4: noise, reverberation, narrow bands and their statistics. All signals are synthetic."""

from types import SimpleNamespace as Seg

import numpy as np
import pytest

pytest.importorskip("torch")

from scripts.xai_v2 import phase4_conditions as pc
from scripts.xai_v2 import phase4_exploratory as pe
from scripts.xai_v2 import phase4_probes as pp
from scripts.xai_v2 import phase4_reverb as pr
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


# ---- added after the review ----


def test_the_tested_conditions_are_those_of_the_plan():
    three = ("pink", "babble", "room")
    assert p4.PRIMARY == {
        "noise_in_silence_10db": tuple(f"{k}/silence_only/10" for k in three),
        "noise_everywhere_10db": tuple(f"{k}/full/10" for k in three),
        "reverberation_0.6s": ("reverb/0.6",), "telephone": ("telephone",)}  # fmt: skip


@pytest.mark.parametrize("module", [pc, pr])
def test_reverberation_is_in_place_at_the_same_level_and_in_the_asked_room(module, monkeypatch):
    wav, asked = speech(), []
    real = module.impulse_response
    monkeypatch.setattr(module, "impulse_response", lambda k, s: asked.append((k, s)) or real(k, s))
    k = pc.an.speech_samples(len(wav), SEGS)
    out = {(sid, s): module.reverberant(wav, SEGS, s, sid) for sid in "abcdef" for s in pc.REVERB}
    assert [s for _, s in asked] == list(pc.REVERB) * 6 and len({r for r, _ in asked}) > 1
    for y in out.values():
        assert pc.an._rms(y[k]) == pytest.approx(pc.an._rms(wav[k]), rel=1e-3)
        lags = np.arange(-400, 401)
        c = [np.dot(wav[400:-400], np.roll(y, -g)[400:-400]) for g in lags]
        assert lags[int(np.argmax(c))] == 0


@pytest.mark.parametrize("room", range(3))
@pytest.mark.parametrize("seconds", pc.REVERB)
def test_the_corrected_room_has_no_gain_at_very_low_frequencies(room, seconds):
    h = pr.impulse_response(room, seconds)
    assert pc.reverberation_time(h) == pytest.approx(seconds, rel=0.02) and np.argmax(h) == 0
    power = np.abs(np.fft.rfft(h, 1 << 16)) ** 2
    hz = np.fft.rfftfreq(1 << 16, 1 / SR)
    assert power[hz < 20].mean() < power[(hz > 1000) & (hz < 4000)].mean()


def test_telephone_cuts_below_300_hz_and_has_8_bits(monkeypatch):
    wav = speech()
    hz = np.fft.rfftfreq(len(wav), 1 / SR)
    y = pc.telephone(wav, SEGS)
    power = np.abs(np.fft.rfft(y)) ** 2
    assert power[hz < 150].sum() / power.sum() < 1e-3
    monkeypatch.setattr(pc.np, "rint", lambda x: x)
    error = 20 * np.log10(pc.an._rms(y - pc.telephone(wav, SEGS)) / pc.an._rms(y))
    assert -45 < error < -30  # 8-bit mu-law has a signal-to-noise ratio of about 38 dB


def test_the_second_draw_is_another_noise():
    wav, rng = speech(), np.random.default_rng(4)
    a, b = ({"pink": rng.normal(0, 1, len(wav)).astype(np.float32)} for _ in range(2))
    c = pc.utterance_conditions(wav, U, a, b)
    want = pc.an.add_noise(wav, b["pink"], SEGS, 10)
    assert np.array_equal(c["pink/full/10/again"], want)
    assert not np.allclose(want, c["pink/full/10"])


def test_babble_never_uses_the_target_speaker_or_sentence(monkeypatch):
    monkeypatch.setattr(pc.an, "load_raw_wave", lambda path: speech())
    talk = [pc.an.Talk(f"{s}{p}", s, p, f"{s}{p}") for s in "abcdef" for p in ("one", "two")]
    for k in range(20):
        _, ids = pc.an.babble_noise(2000, f"u{k}", "a", "one", talk, k)
        assert len(ids) == 4 and not any(i[0] == "a" or i.endswith("one") for i in ids)


def test_babble_voices_come_from_the_encoder_training_part_only(tmp_path, monkeypatch):
    folder = tmp_path / "data/manifests/multi_dataset"
    folder.mkdir(parents=True)
    lines = ["utterance_id,dataset,speaker_id,text,split_role,audio_path"]
    for role in ("m3_stage1_train", "m4_calibration_dev", "test_epadb"):
        lines.append(f"{role},epadb,{role}_speaker,Some  Words,{role},x.wav")
    (folder / "unified_manifest.csv").write_text("\n".join(lines), encoding="utf-8")
    s = Seg(rd=Seg(make_donors=lambda *a: {}), ctx={"utts": {"epadb": [], "l2arctic": []}})
    monkeypatch.setattr(p4.run, "Session", lambda *a: s)
    x = p4.Inputs(tmp_path, "cpu")
    assert [t.sid for t in x.talk["epadb"]] == ["m3_stage1_train"] and not x.talk["l2arctic"]
    assert x.text["test_epadb"] == "some words"


def test_interval_over_speakers_by_hand():
    r = p4.over_speakers(np.array([1.0, 2, 3, np.nan]))
    half = 4.302653 * 1 / np.sqrt(3)  # t(0.975, 2) x sd / sqrt(3)
    assert r["n_speakers"] == 3 and r["t_ci95"] == pytest.approx([2 - half, 2 + half], abs=1e-5)


def test_recall_and_false_rejection_at_both_thresholds():
    r = rows()
    for x in r:
        x["scores"]["directmd"]["op2"] = {"clean": [1, 0, 0], "c": [0, 1, 0]}
    c = p4.of_condition(p4.Table(r, "directmd"), "c")["op2"]
    assert (c["error_recall"]["mean"], c["false_rejection"]["mean"]) == (0, 0.5)
    assert (c["error_recall_change"]["mean"], c["false_rejection_change"]["mean"]) == (-1, 0.5)


def test_local_noise_by_hand():
    def phone(target, near):
        names = [f"{k}/{s}/{d}" for k in pc.NOISES for s in ("target", "near") for d in pc.SNRS]
        x = {n: [1 + (target if "/target/" in n else near)] for n in names} | {"clean": [1.0]}
        return {"directmd": {"logit": x, "op1": {n: [int(v[0] > 2.5)] for n, v in x.items()}}}

    some = [{"speaker": s, "only": [4, 7], "scores": {"4": phone(2, 1), "7": phone(-3, 0)}}
            for s in "aaabbb"]  # fmt: skip
    r = p4.of_local(some, "directmd")  # the first of the two phones is the mispronounced one
    assert r["target/10"]["separation_change"]["mean"] == 5
    assert r["near/5"]["separation_change"]["mean"] == 1
    assert r["target/20"]["abs_logit_change"]["mean"] == 2.5
    assert r["target/20"]["decisions_changed"]["mean"] == 0.5


def test_corrected_reverberation_replaces_the_first_and_keeps_it():
    def record(v):
        return [{"key": "a", "scores": {"m": {"logit": {"clean": [0], "reverb/0.6": [v]}}}}]

    got = p4.with_corrected_reverb(record(1), record(2))[0]["scores"]["m"]["logit"]
    assert got == {"clean": [0], "reverb/0.6": [2], "artefact_reverb/0.6": [1]}
    with pytest.raises(SystemExit):
        p4.with_corrected_reverb(record(1), [])


def score_rows(some, value):
    label = {True: "substitution", False: "correct"}
    return [{"key": u.key, "speaker": u.speaker, "only": list(range(len(u.phones))),
             "phone": u.phones, "label": [label[bool(w)] for w in u.wrong],
             "published": [0.0] * len(u.phones),
             "scores": {"m": {"logit": {"clean": [value(u, p, w) for p, w in
                                                  zip(u.phones, u.wrong, strict=True)]}}}}
            for u in some]  # fmt: skip


def test_the_score_follows_a_feature_only_if_it_does_in_unseen_speakers():
    some = utterances(0.1)
    follows = score_rows(some, lambda u, p, w: 2 * u.features[0] + 50 * w + 9 * ord(p))
    r = pp.score_follows(follows, some, "m", slice(0, 3))["r2_unseen_speakers"]
    assert r > 0.7  # the phone and the label explain nothing here, they are taken out
    turned = score_rows(some, lambda u, p, w: u.features[0] * (-1) ** int(u.speaker[1:]))
    few = [u for u in some if u.speaker in ("s0", "s1")]
    keep = [x for x in turned if x["speaker"] in ("s0", "s1")]
    assert pp.score_follows(keep, few, "m", slice(0, 3))["r2_unseen_speakers"] < 0


def test_same_phone_auc_by_hand():
    score, wrong = np.array([3.0, 1, 2, 9, 8]), np.array([1, 0, 0, 0, 1], bool)
    phone = np.array(list("AAABB"))
    assert pe.same_phone_auc(score, wrong, phone) == pytest.approx(2 / 3)


def test_a_planted_feature_has_the_asked_strength():
    some = utterances(0)
    d = pe.plant({"x": some}, 1.0, np.random.default_rng(0))["x"]
    z = np.array([u.features[-1] for u in d])
    assert all(np.array_equal(a.features[:-1], b.features[:-1])
               for a, b in zip(some, d, strict=True))  # fmt: skip
    excess = np.array([u.wrong.mean() for u in some])
    who = np.array([u.speaker for u in some])
    assert np.corrcoef(z[who == "s1"], excess[who == "s1"])[0, 1] > 0.99


def test_a_record_cut_off_by_a_crash_is_scored_again(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_bytes(b'{"key": "a"}\n{"key": "b"}\n{"key": "c", "sco')
    assert p4.finished(path) == {"a", "b"}
    assert path.read_bytes() == b'{"key": "a"}\n{"key": "b"}\n'
    path.write_bytes(b'{"key"')
    assert p4.finished(path) == set() and p4.finished(tmp_path / "none") == set()

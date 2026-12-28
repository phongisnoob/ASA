"""Fills and recording conditions on signals with a known answer."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.xai_v2_autonomous import audio as au

SR = au.SR
T = np.arange(2 * SR) / SR
SEGMENTS = [SimpleNamespace(t_start=0.5, t_end=1.0), SimpleNamespace(t_start=1.0, t_end=1.5)]
SILENCES = [(0.0, 0.5), (1.5, 2.0)]


def speech_like(seed: int = 0) -> np.ndarray:
    """Harmonics and noise with a 4 Hz envelope between 0.5 and 1.5 s, over quiet noise."""
    rng = np.random.default_rng(seed)
    x = sum(np.sin(2 * np.pi * 120 * k * T + k) / k for k in range(1, 30))
    x = (x + 0.3 * rng.standard_normal(len(T))) * (1 + 0.8 * np.sin(2 * np.pi * 4 * T))
    x *= (T >= 0.5) & (T < 1.5)
    return (0.05 * x + 0.0005 * rng.standard_normal(len(T))).astype(np.float32)


U = SimpleNamespace(sid="a", speaker="s", segments=SEGMENTS, silences=SILENCES, wave=speech_like)


def test_evened_noise_has_no_hum_and_a_steady_level():
    rng = np.random.default_rng(1)
    hum = 5 * np.sin(2 * np.pi * 15 * T) + rng.standard_normal(len(T)) * np.where(T < 1, 0.1, 1)
    y = au.even(hum)
    power = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / SR)
    assert power[f < 40].sum() / power.sum() < 0.01
    levels = [au.rms(b) for b in np.array_split(y, 10)]
    assert max(levels) / min(levels) < 1.6
    assert np.isfinite(au.even(np.zeros(SR))).all()


@pytest.mark.parametrize("kind", ["room", "pink"])
def test_fill_has_the_level_of_the_own_silence(kind):
    wav = speech_like() + (0.02 * np.sin(2 * np.pi * 10 * T)).astype(np.float32)  # with hum
    pool = au.even(np.random.default_rng(2).standard_normal(SR))
    got = au.fill(kind, wav, SILENCES, pool, 5)
    want = au.rms(np.concatenate(au.silent_parts(au.high_pass(wav), SILENCES)))
    assert au.rms(got) == pytest.approx(want, rel=1e-3) and len(got) == len(wav)
    assert not au.fill("zero", wav, SILENCES, pool, 5).any()


def test_pools_leave_the_speaker_out_and_use_everybody_else():
    utts = [SimpleNamespace(speaker=s, silences=SILENCES,
                            wave=lambda k=k: speech_like(k))
            for k, s in enumerate("abc")]  # fmt: skip
    pools = au.silence_pools(utts, 0)
    each = {k: len(v) for k, v in pools.items()}
    assert set(each) == set("abc") and each["a"] == pytest.approx(2 * 0.92 * SR, rel=0.01)
    own = au.even(au.silent_parts(speech_like(0), SILENCES)[0])[:500]
    assert abs(np.corrcoef(own, pools["a"][:500])[0, 1]) < 0.3


@pytest.mark.parametrize("kind", ["pink", "white"])
@pytest.mark.parametrize("snr", au.SNRS)
def test_noise_has_the_asked_level_in_the_band_of_speech(kind, snr):
    wav = speech_like()
    noise = au.noise_of(kind, U, "", len(wav), [], np.zeros(1), 3)
    new = au.add_noise(wav, noise, SEGMENTS, snr)
    assert au.measured_snr(wav, new, [(0.5, 1.5)]) == pytest.approx(snr, abs=0.2)


def test_scopes_leave_the_rest_untouched_and_add_up():
    wav = speech_like()
    noise = au.noise_of("white", U, "", len(wav), [], np.zeros(1), 3)
    new = {w: au.add_noise(wav, noise, SEGMENTS, 10, w)
           for w in ("full", "speech_only", "silence_only")}  # fmt: skip
    inside = (T >= 0.5) & (T < 1.5)
    assert (new["speech_only"][~inside] == wav[~inside]).all()
    middle = (T >= 0.51) & (T < 1.49)
    assert (new["silence_only"][middle] == wav[middle]).all()
    both = new["speech_only"] + new["silence_only"] - wav
    assert np.abs(both - new["full"]).max() < 1e-5
    one = au.add_noise(wav, noise, SEGMENTS, 10, [(0.5, 1.0)])
    assert (one[~((T >= 0.5) & (T < 1.0))] == wav[~((T >= 0.5) & (T < 1.0))]).all()
    assert au.measured_snr(wav, one, [(1.2, 1.4)]) == float("inf")


@pytest.mark.parametrize("name", au.CHANNEL)
def test_channels_keep_length_and_time(name):
    wav = speech_like()
    new = au.CHANNEL[name](wav, U)
    assert new.shape == wav.shape and new.dtype == np.float32 and np.isfinite(new).all()
    assert abs(au.lag(wav, new)) <= 1


def test_channels_do_what_their_name_says():
    wav = speech_like()
    f = np.fft.rfftfreq(len(wav), 1 / SR)

    def high(x):
        return (np.abs(np.fft.rfft(x))[f > 4300] ** 2).sum()

    assert (au.CHANNEL["sham/again"](wav, U) == wav).all()
    assert au.rms(au.CHANNEL["sham/resample_48k"](wav, U) - wav) < 0.05 * au.rms(wav)
    assert high(au.CHANNEL["band/8k"](wav, U)) < 0.01 * high(wav)
    assert au.rms(au.CHANNEL["gain/+12"](wav, U)) / au.rms(wav) == pytest.approx(3.981, rel=1e-3)
    y = au.CHANNEL["clip/10%"](wav, U)
    assert np.mean(np.abs(y) >= np.abs(y).max() * 0.9999) == pytest.approx(0.1, abs=0.01)
    for kind in ("codec/mp3", "codec/opus", "codec/ulaw_8k"):
        y = au.CHANNEL[kind](wav, U)
        assert 0.8 < np.corrcoef(wav, y)[0, 1] < 0.99999


def test_reverberation_of_an_impulse_and_of_a_tone():
    wav = np.zeros(2 * SR, np.float32)
    wav[SR // 2] = 1
    for name, seconds in (("reverb/0.3", 0.3), ("reverb/0.6", 0.6)):
        y = au.CHANNEL[name](wav, U)
        assert np.argmax(np.abs(y)) == SR // 2 and not np.abs(y[: SR // 2]).max() > 1e-6
        from scripts.xai_v2.phase4_conditions import reverberation_time

        assert reverberation_time(y[SR // 2 :]) == pytest.approx(seconds, abs=0.05)
    hum = np.sin(2 * np.pi * 20 * T).astype(np.float32)  # V2's first version raised this 30 dB
    tone = np.sin(2 * np.pi * 1000 * T).astype(np.float32)
    raised = [au.rms(au.CHANNEL["reverb/0.6"](x + 0.1 * tone, U)[SR:]) for x in (0 * hum, hum)]
    assert raised[1] / raised[0] < 3 * au.rms(hum + 0.1 * tone) / au.rms(0.1 * tone)

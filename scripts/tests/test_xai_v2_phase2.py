"""Phase 2 code on invented emissions and signals. No speech and no trained weights."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.xai_v2 import phase2_judges as ju  # noqa: E402


def _emission(symbols: list[str], strong: float = 0.9) -> torch.Tensor:
    """One frame of every symbol set, a blank between them."""
    n = 1 + len(ju.NAMES)
    e = torch.full((2 * len(symbols) + 1, n), (1 - strong) / (n - 1), dtype=torch.double)
    for t in range(len(e)):
        e[t, 0 if t % 2 == 0 else 1 + ju.NAMES.index(symbols[t // 2])] = strong
    return e.log()


def test_every_phone_has_symbols_and_the_cmu_set_is_complete():
    from scripts.xai.adapters import PHONE_TO_ID  # the inventory of the detectors

    assert set(ju.PHONES) == {p for p in PHONE_TO_ID if p.isalpha() and p.isupper()}
    for says in ju.SAYS.values():
        assert all(n in ju.SETS for s in says for n in s.split())


def test_scores_equal_a_sum_over_all_paths():
    e = _emission(["s", "ih"], 0.6)
    got = ju.sequence_scores(e, ["S", "IH"], 0)[ju.PHONES.index("Z")]
    z, i = 1 + ju.NAMES.index("z"), 1 + ju.NAMES.index("ih")
    total = 0.0
    for path in itertools.product((0, z, i), repeat=len(e)):
        squeezed = [k for n, k in enumerate(path) if k and (n == 0 or k != path[n - 1])]
        if squeezed == [z, i]:
            total += float(np.exp(sum(e[t, k].item() for t, k in enumerate(path))))
    assert got == pytest.approx(np.log(total), abs=1e-9)


def test_the_judge_hears_the_phone_that_is_there():
    e = _emission(["th", "ih", "s"])
    s = ju.sequence_scores(e, ["S", "IH", "S"], 0)
    assert ju.PHONES[int(np.argmax(s))] == "TH"
    assert ju.PHONES[int(np.argmax(ju.sequence_scores(e, ["TH", "IH", "Z"], 2)))] == "S"
    # a diphthong heard as two symbols
    s = ju.sequence_scores(_emission(["a", "ih", "t"]), ["AA", "T"], 0)
    assert ju.PHONES[int(np.argmax(s))] == "AY"


def test_symbols_are_summed_and_missing_ones_get_the_floor():
    p = torch.tensor([[0.5, 0.2, 0.3]]).log()
    e = ju.group_symbols(p, {"_": 0, "s": 1, "sː": 2}, 0)
    assert e[0, 0].exp().item() == pytest.approx(0.5)
    assert e[0, 1 + ju.NAMES.index("s")].exp().item() == pytest.approx(0.5)
    assert e[0, 1 + ju.NAMES.index("z")].item() == ju.FLOOR


def test_best_threshold():
    assert 1 < ju.best_threshold(np.array([2.0, 3, 4]), np.array([-1.0, 0, 1])) < 2


# ---- audio ---------------------------------------------------------------------------------------

T = (0.5, 0.62)


def _wave(seed: int = 0, seconds: float = 1.2) -> np.ndarray:
    t = np.arange(round(seconds * 16000)) / 16000
    noise = np.random.default_rng(seed).normal(0, 0.01, len(t))
    return (0.1 * np.sin(2 * np.pi * 140 * t) + noise).astype(np.float32)


def test_only_the_target_changes_and_level_and_length_are_kept():
    from scripts.xai_v2 import phase2_audio as au

    wav, donor = _wave(), 3 * _wave(1)[4000:5600]
    out = au.replace_phone(wav, T, donor)
    a, b = au.samples(*T, len(wav))
    assert np.array_equal(out[:a], wav[:a]) and np.array_equal(out[b:], wav[b:])
    assert len(out) == len(wav) and np.abs(out[a:b] - wav[a:b]).max() > 0.01
    assert au.rms(out[a:b]) == pytest.approx(au.rms(wav[a:b]), rel=0.05)
    with pytest.raises(ValueError, match="stretched"):
        au.replace_phone(wav, T, donor[:900])


def test_a_phone_put_back_in_its_own_place_changes_nothing():
    from scripts.xai_v2 import phase2_audio as au

    wav = _wave()
    a, b = au.samples(*T, len(wav))
    assert np.abs(au.replace_phone(wav, T, wav[a:b]) - wav).max() < 1e-6


@pytest.mark.parametrize("ratio", (0.67, 0.9, 1.2, 1.5))
def test_stretch_keeps_the_pitch(ratio):
    from scripts.xai_v2 import phase2_audio as au

    t = np.arange(1600) / 16000
    out = au.stretch(np.sin(2 * np.pi * 200 * t), round(1600 * ratio))
    assert len(out) == round(1600 * ratio)
    spectrum = np.abs(np.fft.rfft(out * np.hanning(len(out)), 16000))
    assert abs(int(np.argmax(spectrum)) - 200) <= 8
    assert 0.6 < au.rms(out) < 0.8


def test_bands_add_up_and_equal_energy_is_removed():
    from scripts.xai_v2 import phase2_audio as au

    wav = _wave()
    parts = [au.band_part(wav, [T], k, k) for k in range(8)]
    a, b = au.samples(*T, len(wav))
    fade = 100
    assert np.allclose(sum(parts)[a + fade : b - fade], wav[a + fade : b - fade], atol=1e-5)
    low, high = parts[0], parts[7]
    e = min(np.sum(low**2), np.sum(high**2)) / 2
    for part in (low, high):
        out = au.attenuate(wav, part, e)
        k = part == 0
        assert np.array_equal(out[k], wav[k])
        assert np.sum((wav.astype(float) - out) ** 2) == pytest.approx(e, rel=1e-3)
    assert np.array_equal(au.attenuate(wav, low, 0.0), wav)


@pytest.mark.parametrize("n", (6400, 8001, 16123, 19200))
def test_all_bands_together_give_back_the_audio(n):
    from scripts.xai_v2 import phase2_audio as au

    wav = np.random.default_rng(n).normal(0, 0.05, n).astype(np.float32)
    whole = au.band_part(wav, [(0.0, n / 16000)], 0, 7)
    assert np.abs(whole - wav).max() < 1e-6


def test_empty_bands_change_nothing():
    from scripts.xai_v2 import phase2_audio as au

    t = np.arange(19200) / 16000
    wav = (0.1 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    top = au.band_part(wav, [T], 7, 7)  # nothing up there
    assert np.abs(au.attenuate(wav, top) - wav).max() < 1e-3
    nowhere = au.band_part(wav, [(0.5, 0.5)], 0, 7)  # an interval without samples
    assert np.array_equal(au.attenuate(wav, nowhere), wav)
    assert au.EDGES[-1] == pytest.approx(8000)  # no band lies above Nyquist


def test_crossfades_leave_no_click():
    from scripts.xai_v2 import phase2_audio as au

    t = np.arange(19200) / 16000
    wav = (0.1 * np.sin(2 * np.pi * 140 * t)).astype(np.float32)
    out = au.replace_phone(wav, T, np.cos(2 * np.pi * 140 * t[:1920]))
    assert np.abs(np.diff(out)).max() < 1.5 * np.abs(np.diff(wav)).max()


def test_measures():
    from scripts.xai_v2 import phase2_audio as au

    pytest.importorskip("parselmouth")
    t = np.arange(16000) / 16000
    assert au.centroid(np.sin(2 * np.pi * 3000 * t), T) == pytest.approx(3000, abs=30)
    levels = au.band_levels(np.sin(2 * np.pi * 7000 * t), T)
    assert int(np.argmax(levels)) == 7
    # a 120 Hz pulse train through two resonances
    from scipy.signal import lfilter

    x = (np.arange(16000) % 133 == 0).astype(float)
    for f, bw in ((700, 80), (1200, 90), (2600, 150), (3500, 200)):
        r = np.exp(-np.pi * bw / 16000)
        x = lfilter([1], [1, -2 * r * np.cos(2 * np.pi * f / 16000), r * r], x)
    f1, f2 = au.formants(x / np.abs(x).max(), T)
    assert f1 == pytest.approx(700, rel=0.1) and f2 == pytest.approx(1200, rel=0.1)
    loud = np.concatenate([np.full(8000, 0.01), np.full(8000, 0.1)])
    assert au.join_jump(loud, (0.5, 0.7)) == pytest.approx(20, abs=0.1)


# ---- P3 ------------------------------------------------------------------------------------------


def test_characteristic_bands_and_matched_control():
    from scripts.xai_v2 import phase2_bands as pb

    rng = np.random.default_rng(0)
    flat = rng.normal(0, 1, (50, 8))
    high, low = flat + 9 * (np.arange(8) >= 6), flat + 9 * (np.arange(8) < 2)
    assert pb.characteristic({"high": high, "low": low}) == {"high": (6, 7), "low": (0, 1)}

    pairs = {(k, k + 1): e for k, e in enumerate((10.0, 9, 6, 40, 50, 9, 2))}
    assert pb.control(pairs, (0, 1)) == (5, 6)  # not (1, 2), which overlaps


def test_the_two_edits_take_out_the_same_energy_inside_the_target_only():
    from scripts.xai_v2 import phase2_audio as au
    from scripts.xai_v2 import phase2_bands as pb

    wav = np.random.default_rng(3).normal(0, 0.05, 19200).astype(np.float32)
    made = pb.edits(wav, T, (0, 1))
    a, b = au.samples(*T, len(wav))
    outside = np.r_[0:a, b : len(wav)]
    for name in ("characteristic", "control", *(f"target/{k}" for k in range(8))):
        assert np.array_equal(made["waves"][name][outside], wav[outside])
    for k in range(8):
        assert np.array_equal(made["waves"][f"near/{k}"][a:b], wav[a:b])
    sizes = [np.sum((made["waves"][k].astype(float) - wav) ** 2)
             for k in ("characteristic", "control")]  # fmt: skip
    assert sizes[0] == pytest.approx(sizes[1], rel=1e-3) and sizes[0] > 0


def test_p3_sign_and_close_energies():
    from scripts.xai_v2 import phase2_bands as pb

    row = {"logit": {"m": {"original": 1.0, "characteristic": -1.0, "control": 1.5}}}
    assert pb.p3(row, "m") == pytest.approx(1.5)
    assert pb.is_close({"info": {"energy_of_control_over_characteristic": 0.6}})
    assert not pb.is_close({"info": {"energy_of_control_over_characteristic": 2.1}})

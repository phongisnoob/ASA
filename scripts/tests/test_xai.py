"""XAI audit: perturbations, attributions and metrics on a tiny random model (no data, no GPU)."""

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / d) for d in (".", "modules/m3/src", "modules/m4/src")]
from asa_m3.model import FrozenXLSRCTC  # noqa: E402
from asa_m3.single_encoder import DirectMDHead  # noqa: E402
from asa_m4.acoustic.segment_scorer import score_segment  # noqa: E402
from scripts.xai import attributions as at  # noqa: E402
from scripts.xai import metrics as mt  # noqa: E402
from scripts.xai import perturbations as pt  # noqa: E402
from scripts.xai.adapters import (  # noqa: E402
    SR,
    MDDExplainableModel,
    PhoneSegment,
    XLSRTrunk,
    frame_centers,
    frames_of_interval,
    torch_log_margin,
)

N_LAYERS, HIDDEN = 4, 32
# 2 s: sil | AA | S | sil (inner pause) | T | sil
SEGMENTS = [
    PhoneSegment(0, "AA", 1, 0.40, 0.60),
    PhoneSegment(1, "S", 29, 0.60, 0.80),
    PhoneSegment(2, "T", 31, 1.10, 1.30),
]
SILENCE = [(0.0, 0.40), (0.80, 1.10), (1.30, 2.0)]
TARGET = 1


@pytest.fixture(scope="module", autouse=True)
def few_threads():
    n = torch.get_num_threads()
    torch.set_num_threads(min(n, 4))
    yield
    torch.set_num_threads(n)


@pytest.fixture(scope="module")
def encoder():
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    torch.manual_seed(42)
    # the kernels and strides of XLS-R (hop 320, receptive field 400), everything else tiny
    cfg = Wav2Vec2Config(
        hidden_size=HIDDEN, num_hidden_layers=N_LAYERS + 1, num_attention_heads=2,
        intermediate_size=64, conv_dim=(16,) * 7, conv_kernel=(10, 3, 3, 3, 3, 2, 2),
        conv_stride=(5, 2, 2, 2, 2, 2, 2), num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2, do_stable_layer_norm=True, feat_extract_norm="layer",
        conv_bias=True,  # as XLS-R: without it the layer norms blow up a silent input
        initializer_range=0.1,  # the default 0.02 gives a nearly linear, nearly constant model
    )  # fmt: skip
    return Wav2Vec2Model(cfg).eval()


@pytest.fixture(scope="module")
def models(encoder):
    trunk = XLSRTrunk(encoder, n_layers=N_LAYERS, device="cpu")
    torch.manual_seed(7)
    linear = FrozenXLSRCTC(encoder=encoder, num_classes=40, hidden_state_layer=N_LAYERS,
                           normalize_hidden_states=True)  # fmt: skip
    return {
        "directmd": MDDExplainableModel(trunk, "directmd", DirectMDHead(HIDDEN, 40),
                                        thresholds={"OP1": 0.0, "OP2": 1.0}),
        "linear_l18": MDDExplainableModel(trunk, "linear_l18", linear, platt=(-1.0, 0.0)),
    }  # fmt: skip


@pytest.fixture(params=["directmd", "linear_l18"])
def model(request, models):
    return models[request.param]


@pytest.fixture(scope="module")
def wav():
    rng = np.random.default_rng(42)
    x = 0.002 * rng.standard_normal(2 * SR)
    t = np.arange(len(x)) / SR
    for s, f in zip(SEGMENTS, (220, 5000, 1500), strict=True):
        on = (t >= s.t_start) & (t < s.t_end)
        x[on] += 0.3 * np.sin(2 * np.pi * f * t[on])
    return x.astype(np.float32)


class KeyFrameModel:
    """p_error = 0.1 + 0.2 * (number of KEYS frames whose centre sample is still 0.5)."""

    KEYS, T = (5, 6, 7, 8), 20
    wav = np.full(400 + 320 * (T - 1), 0.5, np.float32)

    def __init__(self, inverted=False):
        self.inverted, self.batches = inverted, []

    def predict_batch(self, raw_wavs, segments, target_idx, norm_stats=None):
        self.batches.append(np.array(raw_wavs))
        at_centre = raw_wavs[:, [200 + 320 * k for k in self.KEYS]]
        p = 0.1 + 0.2 * (at_centre == 0.5).sum(1)
        return {"p_error": 1 - p if self.inverted else p}


ORACLE = np.zeros(20)
ORACLE[[5, 6, 7, 8]] = [4, -3, 2, 1]  # the sign must not matter


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))


# --- the wrapped model --------------------------------------------------------------------------
def test_trunk_equals_hf_hidden_state_and_cnn_path_equals_waveform_path(encoder, model, wav):
    x = torch.from_numpy((wav - wav.mean()) / wav.std())[None]
    with torch.no_grad():
        ref = encoder(x, output_hidden_states=True).hidden_states[N_LAYERS]
    h = model.trunk.hidden(wav[None])
    assert h.shape[1] == len(frame_centers(h.shape[1])) == 99
    assert torch.allclose(h, ref, atol=1e-4)
    full = model.predict_batch(wav[None], SEGMENTS, TARGET)["logit"][0]
    with torch.no_grad():
        f = model.forward_from_cnn_features(model.extract_cnn_features(wav), SEGMENTS, TARGET)
    assert f[0].item() == pytest.approx(full, abs=1e-4)


def test_torch_log_margin_matches_m4_score_segment():
    rng = np.random.default_rng(42)
    for _ in range(50):
        T, target = int(rng.integers(5, 60)), int(rng.integers(1, 40))
        lo = int(rng.integers(0, T - 1))
        idx = np.arange(lo, int(rng.integers(lo + 1, T + 1)))
        w = rng.uniform(0.1, 1, len(idx))
        logits = torch.from_numpy(rng.normal(0, 4, (1, T, 40)).astype(np.float32))
        lp = torch.log_softmax(logits[0], -1).double().numpy()
        ref = score_segment(np.exp(lp), lp, idx, w, target, 0, 1e-8).log_margin
        assert abs(torch_log_margin(logits, idx, w, target)[0].item() - ref) < 1e-5


# --- perturbations ------------------------------------------------------------------------------
@pytest.mark.parametrize("baseline", pt.BASELINES)
def test_mask_is_local_finite_and_does_not_clip(baseline):
    x = (0.99 * np.sin(2 * np.pi * 300 * np.arange(SR) / SR)).astype(np.float32)
    before = x.copy()
    y = pt.mask_intervals(x, [(0.3, 0.5)], baseline)
    a, b = int(0.3 * SR), int(0.5 * SR)
    assert np.array_equal(x, before), "the input must not be edited in place"
    assert np.isfinite(y).all() and np.abs(y).max() <= 1
    assert np.array_equal(y[:a], x[:a]) and np.array_equal(y[b:], x[b:])
    core = rms(y[a + 80 : b - 80])
    if baseline == "zero":
        assert core == 0
    else:
        assert -46 < 20 * math.log10(core) < -34  # pink noise, -40 dBFS over the whole file
        assert np.array_equal(y, pt.mask_intervals(x, [(0.3, 0.5)], baseline))  # seeded


def test_fade_has_less_click_energy_than_a_hard_cut():
    x = (0.9 * np.cos(2 * np.pi * 300 * np.arange(SR) / SR)).astype(np.float32)
    a, b = int(0.3 * SR), int(0.5 * SR)  # the cosine is at its maximum at both cuts
    hard = x.copy()
    hard[a:b] = 0

    def click(y):
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
        return spec[np.fft.rfftfreq(len(y), 1 / SR) > 4000].sum()

    assert click(pt.mask_intervals(x, [(0.3, 0.5)], "zero")) < 0.01 * click(hard)


def test_stft_round_trip_and_band_occlusion_hits_the_right_cell(wav):
    recorded = []

    class Recorder:
        def predict_batch(self, raw_wavs, segments, target_idx, norm_stats=None):
            recorded.append(np.array(raw_wavs))
            e = (raw_wavs[:, int(0.62 * SR) : int(0.78 * SR)] ** 2).mean(1)
            return {"logit": e, "p_error": e}

    # a band above Nyquist is an empty mask: STFT -> ISTFT must give the input back
    out = pt.spectrogram_tf_occlusion(Recorder(), wav, SEGMENTS, TARGET, time_bins=10,
                                      freq_bands=((4000, 8000), (0, 1000), (9000, 9500)),
                                      baseline="zero")  # fmt: skip
    waves = recorded[0]
    assert np.array_equal(waves[0], wav)
    assert np.abs(waves[21:] - wav).max() < 1e-5
    # full-band occlusion with a zero baseline = wav - ISTFT(STFT(wav)) must cancel
    pt.spectrogram_tf_occlusion(Recorder(), wav, SEGMENTS, TARGET, time_bins=1,
                                freq_bands=((0, 8000),), baseline="zero")  # fmt: skip
    assert np.abs(recorded[1][1]).max() < 1e-5
    # the 5 kHz tone sits at 0.6-0.8 s: only that cell carries its energy
    d = out["delta_logit"]
    assert d.shape == (3, 10) and np.argmax(d.ravel()) == 3
    assert np.abs(d[1]).max() < 0.01 * d[0, 3]


def test_silence_swap_keeps_speech_and_reaches_the_snr(wav):
    donor = np.random.default_rng(1).normal(0, 0.05, SR // 5).astype(np.float32)  # is looped
    speech = np.zeros(len(wav), bool)
    for s in SEGMENTS:
        speech[round(s.t_start * SR) : round(s.t_end * SR)] = True
    for snr in (0, 10, 20):
        y = pt.silence_swap_waves(wav, SEGMENTS, SILENCE, donor, target_snr_db=snr)
        assert np.array_equal(y[speech], wav[speech])
        noise = np.concatenate(
            [y[round(a * SR) + 80 : round(b * SR) - 80] for a, b in SILENCE]
        )  # inside the fades
        assert 20 * math.log10(rms(wav[speech]) / rms(noise)) == pytest.approx(snr, abs=0.5)
    y = pt.silence_swap_waves(wav, SEGMENTS, SILENCE)  # no donor: digital silence
    assert np.array_equal(y[speech], wav[speech]) and rms(y[int(0.9 * SR) : SR]) == 0


def test_segments_stay_fixed_under_every_perturbation(model, wav, monkeypatch):
    """No perturbation may re-align: every forward call must see the original spans."""
    seen, segments = [], list(SEGMENTS)
    snapshot, original = copy.deepcopy(segments), wav.copy()
    real = model.predict_batch

    def spy(raw_wavs, segs, target_idx, norm_stats=None):
        seen.append((copy.deepcopy(list(segs)), target_idx, np.shape(raw_wavs)[-1]))
        return real(raw_wavs, segs, target_idx, norm_stats)

    monkeypatch.setattr(model, "predict_batch", spy)
    a = pt.temporal_sliding_occlusion(model, wav, segments, TARGET)["attr_logit"]
    pt.span_region_occlusion(model, wav, segments, TARGET, SILENCE)
    pt.spectrogram_tf_occlusion(model, wav, segments, TARGET, time_bins=4)
    pt.counterfactual_silence_swap(model, wav, segments, TARGET, SILENCE, None)
    mt.comprehensiveness_and_deletion_auc(model, wav, a, segments, TARGET)
    mt.sufficiency_and_insertion_auc(model, wav, a, segments, TARGET)
    assert len(seen) == 6 and len(a) == 99
    assert all(s == (snapshot, TARGET, len(wav)) for s in seen)
    assert segments == snapshot and np.array_equal(wav, original)


# --- the leak path the audit exists for ---------------------------------------------------------
def test_silence_only_edit_changes_the_score_of_a_phone_elsewhere(model, wav):
    """Pooling is restricted to the span, yet the score depends on audio far outside it."""
    s, far = SEGMENTS[TARGET], [(1.45, 1.95)]
    y = pt.mask_intervals(wav, far, "zero")
    y[int(1.5 * SR) : int(1.9 * SR)] += 0.2 * np.sin(np.arange(int(0.4 * SR)))
    assert np.array_equal(y[: int(1.45 * SR)], wav[: int(1.45 * SR)])
    fixed = (float(wav.mean()), float(wav.std()))
    p = model.predict_batch(np.stack([wav, y]), SEGMENTS, TARGET, norm_stats=fixed)["logit"]
    assert abs(p[0] - p[1]) > 1e-4  # normalisation path closed: this is the transformer
    # the CNN alone is local: with fixed statistics the span's own CNN frames do not move
    norm = [torch.from_numpy((w - fixed[0]) / fixed[1])[None] for w in (wav, y)]
    with torch.no_grad():
        c0, c1 = (model.trunk.cnn(w)[0] for w in norm)
    S = frames_of_interval(len(c0), s.t_start, s.t_end)
    assert torch.equal(c0[S], c1[S]) and not torch.equal(c0, c1)
    r = pt.span_region_occlusion(model, wav, SEGMENTS, TARGET, SILENCE)["silence"]
    assert r["seconds"] == pytest.approx(1.4) and r["d_logit"] != 0


# --- attributions -------------------------------------------------------------------------------
def test_integrated_gradients_completeness(model, wav):
    # 160 nodes pass the tolerance in one global rule, the only case Captum can reproduce
    r = at.integrated_gradients_frames(model, wav, SEGMENTS, TARGET, steps=160)
    assert r["steps_used"] == 160
    assert r["attr"].shape == (99,) and r["completeness_error"] < 0.05
    gap = r["f_x"] - r["f_baseline"]
    assert r["f_x"] == pytest.approx(
        model.predict_batch(wav[None], SEGMENTS, TARGET)["logit"][0], abs=1e-4)  # fmt: skip
    assert r["attr"].sum() == pytest.approx(gap, abs=0.05 * abs(gap) + 1e-6)


def test_integrated_gradients_match_captum(model, wav):
    captum = pytest.importorskip("captum.attr")  # not in the CI environment
    r = at.integrated_gradients_frames(model, wav, SEGMENTS, TARGET, steps=160)
    x = model.extract_cnn_features(wav)
    # baseline = digital silence on the utterance's own mean/std, through the same CNN
    silent = torch.full((1, len(wav)), float(-wav.mean() / wav.std()))
    with torch.no_grad():
        base = model.trunk.cnn(silent)
    ref = captum.IntegratedGradients(
        lambda z: model.forward_from_cnn_features(z, SEGMENTS, TARGET)
    ).attribute(x, base, n_steps=r["steps_used"], method="gausslegendre", internal_batch_size=16)
    ref = ref.sum(-1)[0].detach().double().numpy()
    assert np.abs(r["attr"] - ref).max() < 1e-3 * np.abs(ref).max() + 1e-6


def state(model):
    return {
        **{f"trunk.{k}": v.clone() for k, v in model.trunk.state_dict().items()},
        **{f"head.{k}": v.clone() for k, v in model.head.state_dict().items()},
    }


def test_adebayo_randomises_copies_only(model, wav, monkeypatch):
    before, score = state(model), model.predict_batch(wav[None], SEGMENTS, TARGET)["logit"][0]
    layers = [3, 2]

    def unchanged():
        after = state(model)
        assert before.keys() == after.keys()
        assert all(torch.equal(before[k], after[k]) for k in before)
        model.trunk._cache.clear()  # score again with the live weights, not from the cache
        model.trunk._cache_bytes = 0
        assert model.predict_batch(wav[None], SEGMENTS, TARGET)["logit"][0] == score

    stages = at.adebayo_sanity_check(
        model, wav, SEGMENTS, TARGET, layers_to_randomize=layers, steps=8
    )["stages"]
    unchanged()
    assert len(stages) >= 1 + len(layers)  # head, then one more layer at a time
    assert stages[-1]["spearman_abs"] < 0.99  # the explanation does react to the weights
    assert all(-1 <= s[k] <= 1 for s in stages for k in ("spearman_abs", "cosine"))

    calls, real = [0], MDDExplainableModel.forward_from_cnn_features

    def failing(self, *args, **kwargs):
        calls[0] += 1
        if any(not torch.equal(v, before[f"head.{k}"]) for k, v in self.head.state_dict().items()):
            raise RuntimeError("boom")  # weights are randomised at this very moment
        return real(self, *args, **kwargs)

    monkeypatch.setattr(MDDExplainableModel, "forward_from_cnn_features", failing)
    with pytest.raises(RuntimeError, match="boom"):
        at.adebayo_sanity_check(model, wav, SEGMENTS, TARGET, layers_to_randomize=layers, steps=8)
    monkeypatch.undo()
    assert calls[0] >= 2
    unchanged()


# --- metrics ------------------------------------------------------------------------------------
def test_mass_pointing_and_leakage():
    a = np.array([0.0, -4.0, 1.0, 2.0, 0.0, 1.0])
    S, sil = np.array([1, 2]), np.array([0, 5])
    rest = np.setdiff1d(np.arange(6), S)
    assert mt.in_span_mass(a, S) == pytest.approx(5 / 8)
    assert mt.in_span_mass(a, S) + mt.in_span_mass(a, rest) == pytest.approx(1)
    assert mt.silence_leakage_ratio(a, sil) == pytest.approx(1 / 8)
    assert mt.pointing_game_hit(a, S) == 1 and mt.pointing_game_hit(a, rest) == 0
    assert mt.chance_share(S, 6) == pytest.approx(mt.in_span_mass(np.ones(6), S))
    assert mt.expand_frames(S, 6).tolist() == [0, 1, 2, 3, 4]  # 40 ms = 2 frames, clipped
    assert mt.in_span_mass(np.zeros(6), S) == 0 == mt.in_span_mass(a, np.array([], int))


@pytest.mark.parametrize("inverted", [False, True])
def test_deletion_and_insertion_match_hand_computed_values(inverted):
    m = KeyFrameModel(inverted)
    args = (m, m.wav, ORACLE, SEGMENTS, 0, "zero")
    d = mt.comprehensiveness_and_deletion_auc(*args)
    i = mt.sufficiency_and_insertion_auc(*args)
    assert [len(b) for b in m.batches] == [7, 8]  # one call each: original (+ k=0) + 6 grid points
    # T = 20: the grid removes 1, 2, 3, 4, 6, 10 frames, so p falls .9 .7 .5 .3 .1 .1 .1
    sign, flip = (-1, lambda p: 1 - p) if inverted else (1, lambda p: p)
    assert d["curve"] == pytest.approx([flip(p) for p in (0.9, 0.7, 0.5, 0.3, 0.1, 0.1, 0.1)])
    assert i["curve"] == pytest.approx([flip(p) for p in (0.1, 0.3, 0.5, 0.7, 0.9, 0.9, 0.9)])
    assert d["comprehensiveness"] == pytest.approx(sign * 0.6)
    assert d["aopc"] == pytest.approx(sign * 3.6 / 7)
    assert d["deletion_auc"] == pytest.approx(flip(0.13 / 0.5))
    assert i["sufficiency"] == pytest.approx(sign * 0.2)
    assert i["sufficiency_abs"] == pytest.approx(0.2)
    assert i["insertion_auc"] == pytest.approx(flip(0.37 / 0.5))
    # the predicted-class view does not depend on which class was predicted
    assert d["comprehensiveness_pred"] == pytest.approx(0.6)
    assert d["deletion_auc_pred"] == pytest.approx(0.26)
    assert i["sufficiency_pred"] == pytest.approx(0.2)
    assert i["insertion_auc_pred"] == pytest.approx(0.74)


def test_insertion_starts_from_a_fully_masked_file():
    m = KeyFrameModel()
    mt.sufficiency_and_insertion_auc(m, m.wav, ORACLE, SEGMENTS, 0, "zero")
    assert np.array_equal(m.batches[0][0], m.wav)
    assert not m.batches[0][1].any(), "no original sample may survive at k = 0, edges included"


def test_oracle_attribution_beats_random_rankings():
    m = KeyFrameModel()

    def run(a):
        d = mt.comprehensiveness_and_deletion_auc(m, m.wav, a, SEGMENTS, 0)
        i = mt.sufficiency_and_insertion_auc(m, m.wav, a, SEGMENTS, 0)
        return np.array([d["comprehensiveness"], -d["deletion_auc"],
                         -i["sufficiency"], i["insertion_auc"]])  # fmt: skip

    rankings = [mt.random_ranking(m.T, seed) for seed in range(20)]
    assert all(sorted(r) == list(range(1, m.T + 1)) for r in rankings)
    assert np.array_equal(rankings[3], mt.random_ranking(m.T, 3))
    control = np.array([run(r) for r in rankings])
    assert (run(ORACLE) >= control.max(0)).all()
    assert (run(ORACLE) > control.mean(0) + 0.2).all()


def test_background_metrics():
    assert mt.background_flip_rate([True, False, True, False], [True, True, False, False]) == 0.5
    d = mt.mean_abs_delta_bg([0.5, 0.5, 0.5], [0.4, 0.7, 0.5])
    assert d["mean"] == pytest.approx(0.1) and d["p95"] == pytest.approx(0.19)
    assert mt.target_to_context_ratio(-0.6, 0.2) == pytest.approx(3)
    r = mt.target_to_context_ratio([0.4, 1e-6], [0.1, 1e-7])
    assert r[0] == pytest.approx(4) and np.isnan(r[1])  # nothing moved: undefined, not 10


def test_bootstrap_is_deterministic_clustered_and_restores_the_process_state():
    rng = np.random.default_rng(0)
    # 3 speakers x 10 utterances x 5 phones; phones of an utterance share their value
    spk = np.repeat(["a", "b", "c"], 50)
    utt = np.repeat(np.arange(30), 5)
    v = np.repeat(rng.normal(size=30), 5)
    argv, path = list(sys.argv), list(sys.path)
    r = mt.bootstrap_summary(v, spk, utt, B=200)
    assert sys.argv == argv and sys.path == path
    assert set(r) == {"point", "ci95", "n"} and len(r["ci95"]) == 2 and r["n"] == 150
    assert r["point"] == pytest.approx(v.mean()) and r["ci95"][0] < r["point"] < r["ci95"][1]
    assert r == mt.bootstrap_summary(v, spk, utt, B=200)
    assert r != mt.bootstrap_summary(v, spk, utt, B=200, seed=43)

    def width(x):
        return x["ci95"][1] - x["ci95"][0]

    # treating the copies as independent phones would shrink the interval by about sqrt(5)
    assert width(r) > 1.6 * width(mt.bootstrap_summary(v, spk, np.arange(150), B=200))
    # NaN phones are ignored, all-NaN input is reported as empty
    r_nan = mt.bootstrap_summary(np.r_[v, np.nan], [*spk, "a"], np.r_[utt, 0], B=200)
    assert r_nan == r
    assert mt.bootstrap_summary([np.nan], ["a"], ["u"], B=10)["n"] == 0
    # paired: a constant shift has no sampling error, however noisy the values are
    p = mt.paired_bootstrap_diff(v + 0.3, v, spk, utt, B=200)
    assert p["point"] == pytest.approx(0.3) and width(p) < 1e-9

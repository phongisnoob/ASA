"""Phase 1 code on tiny random models and hand-made maps. No speech and no trained weights."""

from __future__ import annotations

import copy
import itertools
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("scipy")

from scripts.tests.test_xai import (  # noqa: E402
    HIDDEN,
    SEGMENTS,
    SILENCE,
    SR,
    TARGET,
    encoder,  # noqa: F401
    wav,  # noqa: F401
)
from scripts.xai import attributions as at  # noqa: E402
from scripts.xai.adapters import (  # noqa: E402
    FrozenXLSRCTC,
    frame_centers,
    frames_of_interval,
)

from asa_m3.single_encoder import DirectMDHead  # noqa: E402  isort: skip
from scripts.xai_v2 import phase1_heads as ph  # noqa: E402
from scripts.xai_v2 import phase1_maps as pm  # noqa: E402
from scripts.xai_v2 import phase1_run as run  # noqa: E402
from scripts.xai_v2 import phase1_stats as st  # noqa: E402
from scripts.xai_v2.cache import Trunk, weights_digest  # noqa: E402

KINDS = ("directmd", "linear_l18")
DONOR = (0.01 * np.random.default_rng(5).standard_normal(SR)).astype(np.float32)


@pytest.fixture(scope="module")
def detectors(encoder):  # noqa: F811
    trunk = Trunk(copy.deepcopy(encoder), n_layers=5, device="cpu")
    torch.manual_seed(7)
    linear = FrozenXLSRCTC(encoder=encoder, num_classes=40, hidden_state_layer=4,
                           normalize_hidden_states=True)  # fmt: skip
    head = DirectMDHead(HIDDEN, 40)
    return {"directmd": pm.Detector(trunk, "directmd", head, thresholds={"OP1": 0.0, "OP2": 0.0}),
            "linear_l18": pm.Detector(trunk, "linear_l18", linear, platt=(-1.0, 0.0))}  # fmt: skip


@pytest.fixture
def sig(wav):  # noqa: F811
    return pm.Signal(wav, SEGMENTS, SILENCE)


# ---- baselines and edits -------------------------------------------------------------------------


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=float))))


def test_matched_noise_is_the_recordings_own_silence(sig):
    noise, source = pm.matched_noise(sig, DONOR)
    own = np.concatenate([sig.wav[round((a + 0.05) * SR) : round((b - 0.05) * SR)]
                          for a, b in SILENCE if b - a >= 0.1])  # fmt: skip
    assert source == "own_silence" and len(noise) == len(sig.wav)
    assert np.abs(noise).max() <= math.sqrt(2) * np.abs(own).max() + 1e-6  # no speech got in
    assert _rms(noise) == pytest.approx(_rms(own), rel=0.1)


def test_short_silence_uses_the_donor_at_the_level_of_that_silence(sig):
    a = SILENCE[0][0]
    short = pm.Signal(sig.wav, SEGMENTS, [(a, a + 0.15)])
    noise, source = pm.matched_noise(short, DONOR)
    level = _rms(sig.wav[round(a * SR) : round((a + 0.15) * SR)])
    assert source == "donor" and _rms(noise) == pytest.approx(level, rel=1e-3)


def test_context_baseline_differs_only_inside_the_target(sig):
    waves, _ = pm.baseline_waves(sig, TARGET, DONOR)
    s, t = SEGMENTS[TARGET], np.arange(len(sig.wav)) / SR
    changed = waves["context"] != sig.wav
    assert changed.any() and not changed[(t < s.t_start) | (t >= s.t_end)].any()


def test_noise_edit_has_the_planned_snr(sig):
    noise = pm.edit(sig, "noise_30db", "u", DONOR).wav - sig.wav
    speech = np.zeros(len(noise), bool)
    for s in SEGMENTS:
        speech[round(s.t_start * SR) : round(s.t_end * SR)] = True
    snr = 20 * math.log10(_rms(sig.wav[speech]) / _rms(noise[speech]))
    assert snr == pytest.approx(30, abs=0.05)


def test_each_utterance_gets_its_own_noise(sig):
    a, b, again = (pm.edit(sig, "noise_30db", u, DONOR).wav for u in ("u", "v", "u"))
    assert not np.array_equal(a, b) and np.array_equal(a, again)


def test_silence_swap_keeps_every_speech_sample(sig):
    new = pm.edit(sig, "silence_swap", "u", DONOR).wav
    for s in SEGMENTS:
        a, b = round(s.t_start * SR), round(s.t_end * SR)
        assert np.array_equal(new[a:b], sig.wav[a:b])
    assert not np.array_equal(new, sig.wav)
    with pytest.raises(ValueError, match="changed nothing"):
        pm.edit(pm.Signal(sig.wav, SEGMENTS, []), "silence_swap", "u", DONOR)


def test_shift_moves_every_frame_set_by_five(sig):
    new = pm.edit(sig, "shift_100ms", "u", DONOR)
    T, U = ((len(w) - 400) // 320 + 1 for w in (sig.wav, new.wav))
    assert U == T + 5 and np.array_equal(new.wav[1600:], sig.wav)
    for a, b in zip(sig.segments, new.segments, strict=True):
        old = frames_of_interval(T, a.t_start, a.t_end)
        assert np.array_equal(frames_of_interval(U, b.t_start, b.t_end), old + 5)
    assert new.silences == [(0.0, 0.1), *((a + 0.1, b + 0.1) for a, b in SILENCE)]
    marker = np.arange(U)
    assert np.array_equal(pm.original_frames(marker, "shift_100ms"), np.arange(T) + 5)
    assert np.array_equal(pm.original_frames(marker, "noise_30db"), marker)


# ---- integrated gradients ------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_ig_with_silence_is_v1s_map_and_is_complete(detectors, sig, kind):
    r = pm.ig_record(detectors[kind], sig, TARGET, np.zeros(len(sig.wav), np.float32))
    v1 = at.integrated_gradients_frames(detectors[kind], sig.wav, SEGMENTS, TARGET)
    assert r["attr"] == v1["attr"].tolist() and r["status"] == "ok"
    assert r["residual"] == pytest.approx(abs(r["f_x"] - r["f_baseline"] - sum(r["attr"])))
    assert v1["completeness_error"] < 0.05
    assert r["residual"] < 0.05 * abs(r["f_x"] - r["f_baseline"]) + 1e-6


def test_no_relative_error_when_the_ends_have_the_same_score(detectors, sig):
    r = pm.ig_record(detectors["directmd"], sig, TARGET, sig.wav)
    assert r["low_delta"] and r["completeness_error"] is None and not r["not_converged"]
    assert r["residual"] < 1e-5  # not 0 for every number of threads


@pytest.mark.parametrize("delta, total, low, bad", [
    (1.0, 0.97, False, False), (1.0, 0.9, False, True), (-1.0, -0.9, False, True),
    (0.05, 0.049, True, False), (0.05, 0.01, True, True)])  # fmt: skip
def test_flags_by_hand(detectors, sig, monkeypatch, delta, total, low, bad):
    monkeypatch.setattr(at, "_ig", lambda *a: {
        "attr": np.array([total, 0.0]), "f_x": delta, "f_baseline": 0.0, "steps_used": 40,
        "completeness_error": abs(delta - total) / abs(delta)})  # fmt: skip
    r = pm.ig_record(detectors["directmd"], sig, TARGET, np.zeros(len(sig.wav), np.float32))
    assert (r["low_delta"], r["not_converged"]) == (low, bad)
    assert (r["completeness_error"] is None) == low


def test_veto_uses_the_whole_receptive_field(monkeypatch):
    from scripts.xai import adapters as ad

    seen, decode = [], ad.greedy_decode
    monkeypatch.setattr(ad, "greedy_decode", lambda p, t, b: seen.append(t) or decode(p, t, b))
    pm.Detector._matched(np.full((50, 40), 1 / 40), SEGMENTS)
    c = frame_centers(50)
    assert np.allclose(seen[0].starts, c - 0.0125) and np.allclose(seen[0].ends, c + 0.0125)


def test_normalisation_protocols(detectors, sig):
    model, zero = detectors["directmd"], np.zeros(len(sig.wav), np.float32)
    pink = pm.pt.baseline_wave(len(sig.wav), "pink_noise")
    frozen, free = (pm.ig_record(model, sig, TARGET, pink, free=f) for f in (False, True))
    assert frozen["f_x"] == pytest.approx(free["f_x"], abs=1e-6)
    assert st.similarity(frozen["attr"], free["attr"])["cosine"] < 0.999
    loud = pm.ig_record(model, sig, TARGET, np.float32(3) * pink, free=True)
    assert loud["attr"] == pytest.approx(free["attr"], rel=1e-2, abs=1e-4)  # level is divided out
    assert pm.ig_record(model, sig, TARGET, zero)["baseline_dbfs"] is None


def test_gain_is_no_stability_test(detectors, sig):
    """Why the plan leaves gain out: the utterance normalisation removes it."""
    zero = np.zeros(len(sig.wav), np.float32)
    a = pm.ig_record(detectors["directmd"], sig, TARGET, zero)["attr"]
    quiet = pm.Signal(sig.wav * np.float32(0.5), SEGMENTS, SILENCE)
    b = pm.ig_record(detectors["directmd"], quiet, TARGET, zero)["attr"]
    assert st.similarity(a, b)["cosine"] > 0.9999


# ---- randomised models ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("parts", [(p,) for p in pm.PARTS] + [pm.PARTS, pm.PARTS[:4]])
def test_only_the_named_parts_change_and_never_the_original(detectors, kind, parts):
    model = detectors[kind]
    before = weights_digest(model.trunk), weights_digest(model.head)
    new = pm.randomised(model, parts, seed=1)
    assert pm.changed_parts(model, new) == set(parts)
    assert (weights_digest(model.trunk), weights_digest(model.head)) == before
    assert new.trunk is not model.trunk and new.head is not model.head


def test_a_cascade_keeps_the_weights_of_its_earlier_stages(detectors):
    model = detectors["directmd"]
    one, two = (pm.randomised(model, p, 1) for p in (("head", "top_layers"), pm.PARTS))
    assert pm.changed_parts(one, two) == {"low_layers", "position", "cnn"}
    other = pm.randomised(model, pm.PARTS, 2)
    assert pm.changed_parts(two, other) == set(pm.PARTS)


def test_a_randomisation_without_effect_is_refused(detectors, monkeypatch):
    monkeypatch.setattr(pm, "fresh", lambda module, *a: copy.deepcopy(module))
    with pytest.raises(RuntimeError, match="outputs changed in \\[\\]"):
        pm.randomised(detectors["directmd"], ("position",), 1)
    with pytest.raises(ValueError, match="Unknown"):
        pm.randomised(detectors["directmd"], ("tail",), 1)


def test_top_layers_are_the_last_four():
    assert pm.N_TOP == 4  # layers 15 to 18 of the plan


def test_one_unchanged_module_of_a_part_is_noticed(detectors):
    model = detectors["directmd"]
    half = pm.randomised(model, ("position",), 1)
    half.trunk.pos_conv_embed = copy.deepcopy(model.trunk.pos_conv_embed)
    with pytest.raises(RuntimeError, match="Only some modules changed in \\['position'\\]"):
        pm.changed_parts(model, half)
    layers = pm.randomised(model, ("top_layers",), 1)
    layers.trunk.layers[-1] = copy.deepcopy(model.trunk.layers[-1])
    with pytest.raises(RuntimeError, match="top_layers"):
        pm.changed_parts(model, layers)


def test_library_initialisation(detectors):
    model = detectors["directmd"]
    parts = ("head", *run.TRANSFORMER)
    a, b = (pm.randomised(model, parts, 1, init) for init in ("torch", "transformers"))
    linear = [m.weight for m in b.trunk.layers.modules() if isinstance(m, torch.nn.Linear)]
    assert torch.cat([w.flatten() for w in linear]).std() == pytest.approx(0.02, rel=0.05)
    conv = b.trunk.pos_conv_embed.conv
    std = 2 * math.sqrt(1 / (conv.kernel_size[0] * conv.in_channels))
    assert float(conv.weight.std()) == pytest.approx(std, rel=0.1) and not conv.bias.any()
    assert weights_digest(a.head) == weights_digest(b.head)
    assert weights_digest(a.trunk.feature_projection) == weights_digest(b.trunk.feature_projection)


# ---- faithfulness --------------------------------------------------------------------------------


class CountingModel:
    """Logit = how many of two chosen 20 ms cells still hold the loud signal."""

    cells = (10, 11)

    def predict_batch(self, waves, segments, idx):
        rms = np.array([[_rms(w[200 + 320 * t - 100 : 200 + 320 * t + 100]) > 0.1
                         for t in self.cells] for w in waves])  # fmt: skip
        logit = rms.sum(1).astype(float)
        return {"logit": logit, "p_error": logit / 4}


def test_faithfulness_by_hand():
    T = 40
    sig_ = pm.Signal(np.full(400 + 39 * 320, 0.5, np.float32), [], [])
    good = np.zeros(T)
    good[list(CountingModel.cells)] = [2, -3]  # the sign of an attribution does not matter
    r = pm.faithfulness(CountingModel(), sig_, 0, good, 1)
    # the two cells are the top 5% of 40 frames: removed at every k, kept at every k
    assert r["comprehensiveness"] == {"logit": 2.0, "p": 0.5}
    assert r["sufficiency"] == {"logit": 0.0, "p": 0.0}
    assert pm.faithfulness(CountingModel(), sig_, 0, good, -1)["comprehensiveness"]["logit"] == -2
    bad = np.arange(T, 0, -1.0)
    bad[list(CountingModel.cells)] = 0
    r = pm.faithfulness(CountingModel(), sig_, 0, bad, 1)
    assert r["comprehensiveness"]["logit"] == 0 and r["sufficiency"]["logit"] == 2


def test_shifted_maps_are_rolls_and_reproducible():
    a = np.arange(30.0)
    rolls = pm.shifted(a, "k")
    assert len(rolls) == 20 and all(sorted(r) == sorted(a) and r[0] != 0 for r in rolls)
    assert all(np.array_equal(x, y) for x, y in zip(rolls, pm.shifted(a, "k"), strict=True))
    assert len(pm.shifted(np.ones(1), "k")) == 20  # T = 1 must not fail


# ---- comparing maps ------------------------------------------------------------------------------


def test_similarity_by_hand():
    a = np.array([10.0, -8, 1, 2, 3, 4, 5, 6, 7, 0.5])
    same = st.similarity(a, 3 * a)
    assert all(v == pytest.approx(1) for v in same.values())
    flipped = st.similarity(a, -a)
    assert flipped["spearman_abs"] == pytest.approx(1)
    assert flipped["spearman_signed"] == pytest.approx(-1)
    assert flipped["cosine"] == pytest.approx(-1)
    assert flipped["top10_jaccard"] == 1 and flipped["top10_same_sign"] == 0
    moved = a.copy()
    moved[[0, 4]] = moved[[4, 0]]
    assert st.similarity(a, moved)["top10_jaccard"] == 0


def test_similarity_edge_cases():
    assert math.isnan(st.spearman([1, 1, 1], [1, 2, 3]))
    assert math.isnan(st.spearman([1], [2]))
    assert math.isnan(st.similarity(np.zeros(5), np.ones(5))["cosine"])
    with pytest.raises(ValueError, match="time lines"):
        st.similarity(np.ones(5), np.ones(6))


def test_regions_are_disjoint_and_cover_the_utterance(wav):  # noqa: F811
    T = (len(wav) - 400) // 320 + 1
    r = st.region_frames(SEGMENTS, TARGET, SILENCE, T)
    assert np.array_equal(np.sort(np.concatenate(list(r.values()))), np.arange(T))
    s, c = SEGMENTS[TARGET], frame_centers(T)
    assert np.array_equal(r["target"], frames_of_interval(T, s.t_start, s.t_end))
    near = c[r["near_speech"]]
    assert len(near) and ((near >= s.t_start - 0.1) & (near < s.t_end + 0.1)).all()
    assert not ((c[r["far_speech"]] >= s.t_start - 0.1) & (c[r["far_speech"]] < s.t_end)).any()


def test_mass40_by_hand():
    seg = [SimpleNamespace(t_start=0.2, t_end=0.24)]  # centres 0.2125 and 0.2325: frames 10, 11
    a = np.ones(20)
    assert st.mass40(a, seg, 0) == pytest.approx(6 / 20)  # frames 8 to 13
    a[8:14] = 0
    assert math.isnan(st.mass40(a, seg, 0))
    assert math.isnan(st.mass40(a, [SimpleNamespace(t_start=0.2, t_end=0.21)], 0))  # no frame


def test_unusable_maps_have_a_reason():
    assert pm.status_of(np.array([0.0, np.nan])) == "non_finite"
    assert pm.status_of(np.zeros(3)) == "all_zero"
    assert pm.status_of(np.array([0.0, -1])) == "ok"


# ---- inference -----------------------------------------------------------------------------------


def test_sign_flip_by_hand():
    assert st.sign_flip_p([1, 2, 3]) == 2 / 8
    assert st.sign_flip_p([1, -1]) == 1
    assert st.sign_flip_p([0.1] * 10) == 2 / 1024
    assert st.sign_flip_p([3, 2, -1]) == 4 / 8  # |mean| >= 4/3: +++, ++-, and their mirrors


def test_holm_by_hand():
    p = st.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert p == {"a": pytest.approx(0.03), "c": pytest.approx(0.06), "b": pytest.approx(0.06)}
    q = st.holm({"a": 0.02, "b": float("nan")})
    assert q["a"] == 0.04 and math.isnan(q["b"])  # an undefined test still counts


def test_summary_weights_speakers_equally():
    rows = [("a", 1.0)] * 8 + [("b", 3.0)] * 2 + [("b", float("nan"))]
    r = st.summary(rows, test=True)
    assert (r["mean"], r["n_utterances"], r["n_undefined"], r["n_speakers"]) == (2, 10, 1, 2)
    half = 12.7062 * math.sqrt(2) / math.sqrt(2)  # t(0.975, 1) * sd / sqrt(n)
    assert r["t_ci95"] == pytest.approx([2 - half, 2 + half], rel=1e-4)
    assert r["utterance_ci95"] == [2, 2] and r["p"] == 0.5
    assert "mean" not in st.summary(rows[:4])  # fewer than 5: counts only


# ---- hypotheses on hand-made maps ----------------------------------------------------------------

BASE = np.array([1.0, 2, 3, 4, 5])


def _with_rho(rho: float) -> list[float]:
    """A permutation of 1..5 whose rank correlation with 1..5 is rho."""
    for p in itertools.permutations(BASE):
        if abs(st.spearman(p, BASE) - rho) < 1e-9:
            return list(p)
    raise ValueError(rho)


def _record(a, **flags):
    a = list(map(float, a))
    return {"attr": a, "status": pm.status_of(np.array(a)), "low_delta": False,
            "not_converged": False, "op2": True, **flags}  # fmt: skip


RHO = {"e": {"pink": 0.9, "noise_30db": 0.8, "silence_swap": 0.6, "shift_100ms": 0.4},
       "c": {"pink": 0.5, "noise_30db": 0.7, "silence_swap": 0.3, "shift_100ms": 0.1}}  # fmt: skip
LAST = {"e": (4.0, 1.0, 2.0), "c": (8.0, 1.0, 0.5)}  # last value of the random maps, seeds 1 to 3


def _maps(kind="directmd", e="e", c="c"):
    """zero(e) = 1..5, zero(c) has rho 0.2 with it; the others as in RHO and LAST."""
    data = {}
    c_map = np.array(_with_rho(0.2))
    for key, t, base in ((e, "e", BASE), (c, "c", c_map)):
        data[f"{key}/{kind}/trained/zero"] = _record(base)
        for name, rho in RHO[t].items():
            order = np.array(_with_rho(rho))  # as a relabelling of the ranks of `base`
            data[f"{key}/{kind}/trained/{name}"] = _record(order[base.astype(int) - 1])
        for s, last in zip((1, 2, 3), LAST[t], strict=True):
            data[f"{key}/{kind}/random_s{s}/zero"] = _record([1, 1, 1, 1, last])
    for t, x in ((e, 1.0), (c, 0.6)):
        for h in ph.MAPPED_HEADS:
            true = h.startswith("true")
            data[f"{t}/{kind}/{h}/zero"] = _record(BASE if true else _with_rho(x - 0.5))
    return data


def _last(a, key):
    return a[-1] / a.sum()


def test_hypotheses_by_hand():
    m = st.Maps(_maps())
    assert st.reference(m, "e", "c", "directmd") == pytest.approx(0.2)
    assert st.h1(m, "e", "c", "directmd") == pytest.approx((0.9 + 0.5) / 2 - 0.2)
    edits = (0.8 + 0.6 + 0.4 + 0.7 + 0.3 + 0.1) / 6
    assert st.h2(m, "e", "c", "directmd") == pytest.approx(edits - 0.2)
    assert st.h4(m, "e", "c") == pytest.approx(1 - (0.5 + 0.1) / 2)
    c_last = _maps()["c/directmd/trained/zero"]["attr"][-1]
    expected = np.mean([
        math.log2(5 / 15) - np.mean([math.log2(v / (4 + v)) for v in LAST["e"]]),
        math.log2(c_last / 15) - np.mean([math.log2(v / (4 + v)) for v in LAST["c"]]),
    ])  # fmt: skip
    assert st.h3(m, "e", "c", "directmd", _last) == pytest.approx(expected)


def test_the_seven_tests_are_not_mixed_up():
    """10 speakers; the two detectors have different maps."""
    data, utts = {}, []
    for k in range(10):
        utts.append((f"s{k}", f"u{k}/e", f"u{k}/c"))
        data |= _maps("directmd", f"u{k}/e", f"u{k}/c")
        other = _maps("linear_l18", f"u{k}/e", f"u{k}/c")
        for t in "ec":
            other[f"u{k}/{t}/linear_l18/trained/pink"] = _record(
                6 - np.array(other[f"u{k}/{t}/linear_l18/trained/zero"]["attr"]))  # fmt: skip
            other[f"u{k}/{t}/linear_l18/random_s1/zero"] = _record([1, 1, 1, 1, 100])
        data |= other
    r = st.confirmatory(st.Maps(data), utts, _last, True, True)
    assert r["H1/directmd"]["mean"] == pytest.approx(0.5)
    assert r["H1/linear_l18"]["mean"] == pytest.approx(-1.2)
    assert r["H2/directmd"]["mean"] == pytest.approx(r["H2/linear_l18"]["mean"])
    assert r["H4/directmd"]["mean"] == pytest.approx(0.7)
    for kind in KINDS:
        want = st.h3(st.Maps(data), "u0/e", "u0/c", kind, _last)
        assert r[f"H3/{kind}"]["mean"] == pytest.approx(want)
    # only random_s1 differs: last value 100 instead of 4 (e) and 8 (c), one of three seeds
    gap = np.mean([math.log2(100 / 104) - math.log2(v / (4 + v)) for v in (4, 8)]) / 3
    assert r["H3/directmd"]["mean"] - r["H3/linear_l18"]["mean"] == pytest.approx(gap)
    assert r["H1/directmd"]["result"] == "as_predicted"
    assert r["H1/linear_l18"]["result"] == "opposite"
    assert r["H1/directmd"]["p"] == 2 / 1024 and r["H1/directmd"]["p_holm"] == 14 / 1024
    held = st.confirmatory(st.Maps(data), utts, _last, True, False)
    assert held["H4/directmd"] == {"p_holm": None, "result": st.WITHHELD}
    assert held["H1/directmd"]["p_holm"] == 14 / 1024  # the family stays at seven


def test_unusable_and_flagged_maps():
    data = _maps()
    data["e/directmd/trained/pink"] = _record([0.0] * 5)
    assert math.isnan(st.h1(st.Maps(data), "e", "c", "directmd"))  # never half an utterance
    assert math.isfinite(st.h2(st.Maps(data), "e", "c", "directmd"))
    data = _maps()
    data["e/directmd/trained/pink"]["low_delta"] = True
    assert math.isfinite(st.h1(st.Maps(data), "e", "c", "directmd"))
    assert math.isnan(st.h1(st.Maps(data, drop_flagged=True), "e", "c", "directmd"))
    data = _maps()
    for name in ("random_s1", "perm_1"):  # expected of a model that has learned no labels
        data[f"e/directmd/{name}/zero"]["low_delta"] = True
    strict = st.Maps(data, drop_flagged=True)
    assert math.isfinite(st.h3(strict, "e", "c", "directmd", _last))
    assert math.isfinite(st.h4(strict, "e", "c"))
    data["e/directmd/random_s1/zero"]["not_converged"] = True
    assert math.isnan(st.h3(strict, "e", "c", "directmd", _last))
    data["e/directmd/true_s42/zero"]["low_delta"] = True
    assert math.isnan(st.h4(strict, "e", "c"))
    del data["c/directmd/true_s42/zero"]
    with pytest.raises(SystemExit, match="Missing map"):
        st.h4(st.Maps(data), "e", "c")


def test_label_controls_by_hand():
    utts, data = [(f"s{k}", f"u{k}/e", f"u{k}/c") for k in range(6)], {}
    for _, *targets in utts:
        for t in targets:
            for h in ph.MAPPED_HEADS:
                data[f"{t}/directmd/{h}/zero"] = _record(BASE)
            for h in ph.AGAIN_HEADS:
                data[f"{t}/directmd/{h}/zero"] = _record(_with_rho(0.3))
    r = st.label_controls(st.Maps(data), utts)
    assert r["same_true_labels"]["mean"] == pytest.approx(1)
    assert r["same_permuted_labels"]["mean"] == pytest.approx(0.3)
    assert r["same_true_minus_same_permuted"]["mean"] == pytest.approx(0.7)


def test_strata_count_utterances_not_phones():
    rows = [(f"s{k % 2}", f"c/u{k}/{i}", float(i)) for k in range(4) for i in (0, 1)]
    assert "mean" not in st.by_utterance(rows)  # 8 phones, but only 4 utterances
    rows += [("s0", "c/u9/0", 0.5)]
    assert st.by_utterance(rows)["n_utterances"] == 5


def test_directions_of_the_descriptive_tables(monkeypatch):
    """Trained maps: flat. Edited maps: more mass on the target. Random maps: less mass there."""
    phones = {TARGET: {"label": "substitution"}, 0: {"label": "correct"}}
    T, data, targets, utts = 99, {}, [], []
    for k in range(6):
        u = SimpleNamespace(corpus="c", sid=f"u{k}", segments=SEGMENTS, silences=SILENCE,
                            phones=phones)  # fmt: skip
        utts.append((f"s{k % 2}", f"c/u{k}/{TARGET}", f"c/u{k}/0"))
        for idx in (TARGET, 0):
            t = run.Target(u, idx, True)
            targets.append(t)
            flat = 1 + 0.01 * np.arange(T)
            inside = st.region_frames(SEGMENTS, idx, SILENCE, T)["target"]
            more, less = flat.copy(), flat.copy()
            more[inside] *= 3
            less[inside] /= 3
            for name in ("zero", "input_x_gradient", "pink"):
                data[f"{t.key}/directmd/trained/{name}"] = _record(flat)
                data[f"{t.key}/directmd/random_s1/{name}"] = _record(less)
            for name in st.EDITS:
                data[f"{t.key}/directmd/trained/{name}"] = _record(more, op2=k == 0)
                data[f"{t.key}/directmd/random_s1/{name}"] = _record(less)
    m, session = st.Maps(data), SimpleNamespace(targets=targets)
    r = st.stability(m, session, utts, "directmd")["noise_30db"]
    assert r["mass_change"]["target"]["mean"] > 0 > r["mass_change"]["silence"]["mean"]
    n = {g: v["n_utterances"] for g, v in r["spearman_abs_by_stratum"].items()}
    assert (n["decision_changed"], n["decision_kept"]) == (5, 1)
    assert n["error"] == n["substitution"] == n["correct"] == 6 and n["deletion"] == 0
    monkeypatch.setattr(run, "VARIANTS", run.VARIANTS[:2])
    by_key = {t.key: t for t in targets}
    s = st.randomisation(m, utts, utts, "directmd",
                         lambda a, k: st.mass40(a, SEGMENTS, by_key[k].idx))  # fmt: skip
    assert s["random_s1"]["log2_mass40_trained_over_random"]["mean"] > 0
    own = s["h1_h2_of_a_random_model"]
    assert own["H1/random_s1"]["mean"] == pytest.approx(
        np.mean([st.h1(m, e, c, "directmd", "random_s1") for _, e, c in utts]))  # fmt: skip


def test_faith_summary_signs():
    utts = [(f"s{k}", f"u{k}/e", f"u{k}/c") for k in range(6)]

    def r(x):
        return {m: {"logit": x, "p": x / 10} for m in ("comprehensiveness", "sufficiency")}

    data = {f"{t}/directmd": {"status": "ok", "ig": r(3.0), "occlusion": r(1.0),
                              "shifted": [r(0.0), r(1.0)]} for _, *ts in utts
            for t in ts}  # fmt: skip
    out = st.faith_summary(data, utts, "directmd")["comprehensiveness_logit"]
    assert (out["ig_minus_occlusion"]["mean"], out["ig_minus_shifted"]["mean"]) == (2, 2.5)
    data["u0/e/directmd"] = {"status": "non_finite"}
    out = st.faith_summary(data, utts, "directmd")["sufficiency_p"]
    assert out["ig"]["n_undefined"] == 1


# ---- label permutation and heads -----------------------------------------------------------------


def _examples(n=12, dim=8):
    rng = np.random.default_rng(3)
    out = []
    for k in range(n):
        phones = [("S", "T", "AA")[i] for i in rng.integers(0, 3, 6)]
        out.append({
            "speaker": "ab"[k % 2], "phone_name": phones, "sample_id": str(k),
            "x": rng.standard_normal((20, dim)).astype(np.float32),
            "seg": np.array([[3 * i, 3 * i + 3] for i in range(6)]),
            "phone": np.array([{"S": 1, "T": 2, "AA": 3}[p] for p in phones]),
            "y": (rng.random(6) < 0.4).astype(np.float32), "rows": [(i, "") for i in range(6)],
        })  # fmt: skip
    return out


def test_permutation_keeps_the_error_count_of_every_cell():
    ex = _examples()
    before = [u["y"].copy() for u in ex]
    one, again, two = (ph.permuted_labels(ex, k) for k in (1, 1, 2))

    def cells(ys):
        out: dict = {}
        for u, y in zip(ex, ys, strict=True):
            for p, v in zip(u["phone_name"], y, strict=True):
                out[u["speaker"], p] = out.get((u["speaker"], p), 0) + v
        return out

    assert cells(one) == cells(two) == cells(before)
    assert all(np.array_equal(a, b) for a, b in zip(one, again, strict=True))
    assert any(not np.array_equal(a, b) for a, b in zip(one, two, strict=True))
    assert any(not np.array_equal(a, b) for a, b in zip(one, before, strict=True))
    assert all(np.array_equal(u["y"], y) for u, y in zip(ex, before, strict=True))  # not mutated


def test_pooled_training_equals_the_original_trainer():
    sys.path.insert(0, str(Path(run.REPO) / "scripts/multidataset"))
    import ablate_single_encoder as ab

    ex = _examples()
    a, b = ab.train_md(ex, 42, epochs=2), ph.train_pooled(ph.pooled(ex), 42, epochs=2)
    for (k, x), y in zip(a.state_dict().items(), b.state_dict().values(), strict=True):
        assert torch.allclose(x, y, atol=1e-6), k


def test_within_phone_auc_by_hand():
    # S: errors 3, 1 against correct 2 -> 1 of 2 pairs; T: tie -> half; AA: no pair
    score, y, phone = [3, 1, 2, 5, 5, 9], [1, 1, 0, 1, 0, 1], ["S", "S", "S", "T", "T", "AA"]
    assert ph.within_phone_auc(score, y, phone) == (pytest.approx(1.5 / 3), 3)
    prior = [0.9, 0.9, 0.9, 0.1, 0.1, 0.5]  # knows only the phone
    assert ph.within_phone_auc(prior, y, phone)[0] == 0.5
    assert math.isnan(ph.within_phone_auc([1], [1], ["S"])[0])
    assert ph.within_phone_auc([3, 2, 1], [1, 1, 0], ["S"] * 3)[0] == 1  # errors score higher


def _save_head(path, logits, y, phone, speaker):
    torch.save({"logits": torch.tensor(logits, dtype=torch.float), "y": torch.tensor(y),
                "phone": phone, "speaker": speaker}, path)  # fmt: skip


def test_the_gate_ignores_which_speakers_err_often(tmp_path):
    """Score = the speaker only. Speaker a errs often and scores high: no leak, yet the pooled AUC
    is far above 0.5."""
    y = [1.0] * 8 + [0.0] * 2 + [1.0] * 2 + [0.0] * 8
    for name in ph.HEADS:
        _save_head(tmp_path / f"f_{name}.pt", [1.0] * 10 + [0.0] * 10, y, ["S"] * 20,
                   ["a"] * 10 + ["b"] * 10)  # fmt: skip
    r = st.label_performance(tmp_path, ("f",))
    assert r["heads"]["perm_1"]["within_phone_auc"] == pytest.approx(0.8)
    assert r["permuted_mean"] == 0.5 and r["null_as_expected"]
    for name in ph.HEADS:  # a real leak: right inside each speaker too
        _save_head(tmp_path / f"f_{name}.pt", y, y, ["S"] * 20, ["a"] * 10 + ["b"] * 10)
    r = st.label_performance(tmp_path, ("f",))
    assert r["permuted_mean"] == 1 and not r["null_as_expected"]


def test_each_head_gets_its_own_labels_and_seed(monkeypatch):
    calls = {}
    monkeypatch.setattr(ph, "train_pooled", lambda ex, seed: calls.setdefault(
        name, (seed, np.concatenate([y.numpy() for *_, y in ex]))))  # fmt: skip
    ex = _examples()
    for name in ("true_s42", "true_s52", "perm_1", "perm_2", "again_1"):
        ph.train_one(name, ex, ph.pooled(ex))
    assert [calls[n][0] for n in calls] == [42, 52, 1, 2, 101]
    true = np.concatenate([u["y"] for u in ex])
    assert np.array_equal(calls["true_s42"][1], true) and np.array_equal(calls["true_s52"][1], true)
    assert np.array_equal(calls["perm_1"][1], np.concatenate(ph.permuted_labels(ex, 1)))
    assert np.array_equal(calls["perm_1"][1], calls["again_1"][1])
    assert not np.array_equal(calls["perm_1"][1], calls["perm_2"][1])


@pytest.mark.parametrize("shift", [0.0, 0.1])
def test_heads_are_compared_with_the_reference_branch(tmp_path, monkeypatch, shift):
    ex = _examples()
    data = {"l2arctic": ex, "epadb_dev": ex, "epadb_test": ex}
    monkeypatch.setattr(ph, "load_examples", lambda rd, root: data)
    threads: list[int] = []
    monkeypatch.setattr(torch, "set_num_threads", threads.append)
    (tmp_path / ".tmp/xai_v4/heads").mkdir(parents=True)
    train, _ = ph.partition(data, "a")
    for seed in ph.REFERENCE_SEEDS:
        state = ph.train_one(f"true_s{seed}", train, ph.pooled(train)).state_dict()
        state["mlp.3.bias"] += shift
        torch.save(state, tmp_path / f".tmp/xai_v4/heads/a_clean1_s{seed}.pt")
    names = [f"true_s{s}" for s in ph.REFERENCE_SEEDS]
    if shift:
        with pytest.raises(SystemExit, match="differ from the reference"):
            ph.run_heads(None, tmp_path, tmp_path / "heads", ("a",), names)
    else:
        ph.run_heads(None, tmp_path, tmp_path / "heads", ("a",), names)
        assert (tmp_path / "heads/a_vs_reference.json").is_file()
    assert threads == [6]  # another number gives other heads


def test_a_speaker_on_both_sides_is_refused():
    data = {"l2arctic": _examples(), "epadb_dev": _examples(), "epadb_test": _examples()}
    train, test = ph.partition(data, "a")
    assert {u["speaker"] for u in train} == {"b"} and {u["speaker"] for u in test} == {"a"}
    with pytest.raises(RuntimeError):
        ph.partition(data, "epadb")


# ---- features and faults -------------------------------------------------------------------------


def test_nan_features_are_made_again_and_never_kept(detectors, sig, monkeypatch):
    trunk = pm.clone_trunk(detectors["directmd"].trunk)
    good, n = trunk.transformer, []

    def once(x):
        n.append(1)
        return good(x) * (float("nan") if len(n) == 1 else 1)

    monkeypatch.setattr(trunk, "transformer", once)
    assert torch.isfinite(trunk.hidden(sig.wav)).all() and len(n) == 2
    monkeypatch.setattr(trunk, "transformer", lambda x: good(x) * float("nan"))
    assert torch.isnan(trunk.hidden(sig.wav + np.float32(0.1) * DONOR[0:1])).any()
    assert not trunk._cache and trunk._cache_bytes == 0


def test_supervisor(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "WORK", tmp_path)
    codes, seen = [], []

    def child(cmd, env, cwd, check):
        assert cmd[-2:] == ["maps", "x"] and env[run.CHILD] == "1"
        seen.append(1)
        code, grows = codes.pop(0)
        if grows:
            with (tmp_path / "maps.jsonl").open("a") as f:
                f.write("x")
        return SimpleNamespace(returncode=code)

    monkeypatch.setattr(run.subprocess, "run", child)
    codes[:] = [(75, True)] * 8 + [(0, True)]  # progress between the faults: goes on
    with pytest.raises(SystemExit) as e:
        run.supervise(["maps", "x"])
    assert e.value.code == 0 and len(seen) == 9
    codes[:] = [(75, False)] * 9
    with pytest.raises(SystemExit, match="5 GPU faults in a row"):
        run.supervise(["maps", "x"])
    codes[:] = [(1, False)]  # any other failure is not repeated
    with pytest.raises(SystemExit) as e:
        run.supervise(["maps", "x"])
    assert e.value.code == 1


def test_planned_number_of_maps():
    targets = [run.Target(None, i, subset=i < 100) for i in range(270)]
    n = {v.name: len(run.jobs(targets, v)) for v in run.VARIANTS}
    assert len(n) == len(run.VARIANTS)
    assert n["trained"] == 270 * 9 * 2 and n["random_s1"] == 270 * 2 + 100 * 4 * 2
    assert sum(n.values()) == 9500 + 800 + 300 + 200
    for v in run.VARIANTS[1:4]:
        assert v.parts == ("head", "top_layers", "low_layers", "position")  # never the CNN


# ---- the runner, end to end ----------------------------------------------------------------------


@pytest.fixture
def small(detectors, wav, tmp_path, monkeypatch):  # noqa: F811
    """A session of 2 speakers x 3 utterances with the tiny detectors in place of the real ones."""
    from scripts.xai.run_xai_demo import Cache

    rng = np.random.default_rng(11)
    phones = {0: {"label": "correct"}, TARGET: {"label": "substitution"}}
    wav = wav[: round(1.4 * SR)]  # noqa: F811
    silences = [(0.0, 0.4), (0.8, 1.1), (1.3, 1.4)]
    waves = {s + str(k): (wav + rng.normal(0, 0.01, len(wav))).astype(np.float32)
             for s in "ab" for k in range(3)}  # fmt: skip
    utts = [SimpleNamespace(corpus="epadb", sid=sid, speaker=sid[0], segments=SEGMENTS,
                            silences=silences, phones=phones, wave=lambda w=w: w)
            for sid, w in waves.items()]  # fmt: skip
    targets = [run.Target(u, i, u.sid[1] < "2") for u in utts for i in (TARGET, 0)]
    session = SimpleNamespace(
        targets=targets, device="cpu", rd=SimpleNamespace(VN=()), fold=lambda t: "epadb",
        sample={"epadb": [(u.speaker, u.sid, TARGET, 0) for u in utts]}, donor=lambda t: DONOR,
        signal=lambda t: pm.Signal(t.utt.wave(), SEGMENTS, silences),
    )  # fmt: skip
    monkeypatch.setattr(run, "WORK", tmp_path)
    monkeypatch.setattr(run, "RESULTS", tmp_path / "out")
    monkeypatch.setattr(run, "SUBSET_UTTERANCES", 2)
    monkeypatch.setattr(run, "load_base", lambda s: detectors["directmd"].trunk)
    monkeypatch.setattr(pm, "load_detector", lambda rd, fold, kind, trunk: pm.with_parts(
        detectors[kind], trunk, detectors[kind].head))  # fmt: skip
    monkeypatch.setattr(at, "MAX_STEPS", 8)  # speed; convergence is not tested here
    monkeypatch.setattr(pm, "STEPS", 8)
    (tmp_path / "heads").mkdir()
    for k, name in enumerate((*ph.HEADS, *ph.AGAIN_HEADS)):
        torch.manual_seed(k)
        torch.save({"state_dict": DirectMDHead(HIDDEN, 40).state_dict(),
                    "logits": torch.randn(40), "y": torch.tensor([0.0, 1] * 20),
                    "phone": ["S"] * 40, "speaker": ["a", "b"] * 10 + ["b", "a"] * 10},
                   tmp_path / f"heads/epadb_{name}.pt")  # fmt: skip
    return session, lambda name: Cache(tmp_path / f"{name}.jsonl", "fp")


def _direct(detectors, session, t, kind, name):
    """What the plan asks for, written without the runner."""
    sig, model, zero = session.signal(t), detectors[kind], np.zeros(len(t.utt.wave()), np.float32)
    waves, _ = pm.baseline_waves(sig, t.idx, DONOR)
    if name in pm.EDITS:
        new = pm.edit(sig, name, t.utt.sid, DONOR)
        r = pm.ig_record(model, new, t.idx, np.zeros(len(new.wav), np.float32))
        return r["attr"][5:] if name == "shift_100ms" else r["attr"]
    if name == "input_x_gradient":
        x, x0 = pm._pair(model, sig.wav, zero, False)
        grad = at._gradients(model, x, sig.segments, t.idx)
        return (grad * (x - x0)).sum(-1)[0].tolist()
    if name == "pink_free":
        return pm.ig_record(model, sig, t.idx, waves["pink"], free=True)["attr"]
    return pm.ig_record(model, sig, t.idx, waves[name])["attr"]


def test_every_record_is_the_map_it_is_called(small, detectors):
    session, cache = small
    session.targets = session.targets[:1]
    maps, t = cache("maps"), session.targets[0]
    run.run_maps(session, maps, [run.TRAINED, *run.VARIANTS[4:6]])
    attrs = {}
    for kind in KINDS:
        for name in run.TRAINED.maps:
            r = maps.data[run.map_key(t, kind, "trained", name)]
            attrs[kind, name] = r["attr"]
            assert r["attr"] == pytest.approx(_direct(detectors, session, t, kind, name), rel=1e-3,
                                              abs=1e-6), (kind, name)  # fmt: skip
        out = detectors[kind].predict_batch(t.utt.wave(), SEGMENTS, t.idx)
        r = maps.data[run.map_key(t, kind, "trained", "zero")]
        assert r["op2"] == bool(out["decision_op2"][0])
        assert r["logit"] == pytest.approx(float(out["logit"][0]), abs=1e-5)
    for a, b in itertools.combinations(attrs.values(), 2):
        assert a != b
    for name in ("true_s42", "true_s52"):
        saved = torch.load(run.WORK / f"heads/epadb_{name}.pt", weights_only=True)
        model = pm.with_parts(detectors["directmd"], detectors["directmd"].trunk,
                              detectors["directmd"].head)  # fmt: skip
        model.head.load_state_dict(saved["state_dict"])
        want = _direct({"directmd": model}, session, t, "directmd", "zero")
        got = maps.data[run.map_key(t, "directmd", name, "zero")]["attr"]
        assert got == pytest.approx(want, rel=1e-3, abs=1e-6)


def test_randomised_models_of_the_runner(small, detectors):
    session, _ = small
    base = run.load_base(session)
    models = run.variant_models(session, base, run.VARIANTS[1])
    for kind in KINDS:
        new = models["epadb", kind]
        assert pm.changed_parts(detectors[kind], new) == set(run.VARIANTS[1].parts)
    assert len({id(m.trunk) for m in models.values()}) == 1


def test_a_changed_weight_leaves_no_map_behind(small, monkeypatch):
    session, cache = small
    session.targets = session.targets[:1]
    make, first = run.make_map, session.targets[0].key

    def corrupt(session, model, t, name):
        r = make(session, model, t, name)
        if name == "pink":
            next(model.trunk.parameters()).data[0] += 1
        return r

    monkeypatch.setattr(run, "make_map", corrupt)
    for _ in range(2):  # running it again must not get around the check
        maps = cache("maps")
        with pytest.raises(SystemExit, match="weights changed"):
            run.run_maps(session, maps, run.VARIANTS[:1])
        assert [k for k in maps.data if "weights" not in k] == [f"{first}/directmd/trained/zero"]


def test_transient_and_lasting_nan(small, detectors, monkeypatch):
    session, _ = small
    t, model, make, n = session.targets[0], detectors["directmd"], run.make_map, []

    def flaky(*a):
        r = make(*a)
        n.append(1)
        return r if len(n) > 1 else {**r, "status": "non_finite"}

    monkeypatch.setattr(run, "make_map", flaky)
    assert run.finite_map(session, model, t, "zero")["status"] == "ok" and len(n) == 2
    monkeypatch.setattr(run, "make_map", make)
    monkeypatch.setattr(type(model), "predict_batch", lambda *a: {
        "logit": np.array([np.nan]), "decision_op2": np.array([False])})  # fmt: skip
    r = run.make_map(session, model, t, "zero")
    assert r["status"] == "non_finite" and r["op2"] is None


def test_faith_scores_each_map_with_the_decided_class(small, monkeypatch):
    session, cache = small
    session.targets = session.targets[:2]
    maps, faith = cache("maps"), cache("faith")
    run.run_maps(session, maps, run.VARIANTS[:1])
    for k, r in maps.data.items():
        if "attr" in r:
            r["op2"] = "/0/" not in k
    calls = []

    def score(model, sig, idx, attr, sign):
        calls.append((np.asarray(attr).tolist(), sign))
        return {"comprehensiveness": {"logit": len(calls) == 1 and math.nan}, "sufficiency": {}}

    monkeypatch.setattr(pm, "faithfulness", score)
    monkeypatch.setattr(pm, "shifted", lambda a, key: [np.roll(a, 1)])
    run.run_faith(session, maps, faith)
    ig = maps.data[run.map_key(session.targets[0], "directmd", "trained", "zero")]["attr"]
    rec = faith.data[f"{session.targets[0].key}/directmd"]
    # the first try had a NaN, so it is made again
    assert [c[0] for c in calls[3:6]] == [ig, rec["occlusion_attr"], np.roll(ig, 1).tolist()]
    assert {s for _, s in calls[:9]} == {1} and {s for _, s in calls[9:]} == {-1}
    assert rec["status"] == "ok"


def test_runner_makes_every_planned_map_once_and_aggregates(small, tmp_path, monkeypatch):
    session, cache = small
    maps = cache("maps")
    run.run_maps(session, maps)
    keys = {k for k in maps.data if not k.startswith("weights/")}
    # 12 targets x (9 + 3) x 2 detectors + 12 x 6 heads; 8 subset targets x (8 stages + 4 maps of
    # random_s1) x 2 + 8 x 3 heads
    assert len(keys) == 12 * 12 * 2 + 12 * 6 + 8 * 12 * 2 + 8 * 3
    w = {k: v for k, v in maps.data.items() if k.startswith("weights/")}
    assert len({v["original"] for v in w.values()}) == 1
    used = {k: v["used"] for k, v in w.items()}
    assert used["weights/trained"] == used["weights/true_s42"] == w["weights/trained"]["original"]
    assert len({v for k, v in used.items() if "random" in k or "only" in k}) == 8
    assert w["weights/perm_1"]["heads"] != w["weights/again_1"]["heads"]

    size = (tmp_path / "maps.jsonl").stat().st_size
    run.run_maps(session, cache("maps"))  # resumed from disk: nothing left to do
    assert (tmp_path / "maps.jsonl").stat().st_size == size
    with pytest.raises(SystemExit, match="recheck"):
        st.aggregate(session, maps, cache("faith"), tmp_path / "heads", tmp_path / "out")
    run.run_recheck(session, cache("maps"), cache("recheck"))
    check = json.loads((tmp_path / "out/recheck.json").read_text())
    assert check["min_cosine"] > 0.999 and check["n_bad"] == 0

    monkeypatch.setattr(pm, "shifted", lambda a, key, n=2: [np.roll(a, 3), np.roll(a, 9)])
    faith = cache("faith")
    run.run_faith(session, maps, faith)
    assert len(faith.data) == 12 * 2
    part = SimpleNamespace(data=dict(list(faith.data.items())[:5]))
    with pytest.raises(SystemExit, match="faith step is not finished"):
        st.aggregate(session, maps, part, tmp_path / "heads", tmp_path / "out")
    maps.data[f"{session.targets[0].key}/directmd/trained/pink"]["low_delta"] = True
    st.aggregate(session, maps, faith, tmp_path / "heads", tmp_path / "out")
    r = json.loads((tmp_path / "out/confirmatory.json").read_text())["corpora"]["epadb"]
    undefined = [r[k]["H1/directmd"]["n_undefined"] for k in ("all_maps", "without_flagged_maps")]
    assert undefined[1] > undefined[0]
    assert len(r["all_maps"]) == 7 and r["role"] == "confirmatory"
    assert all(v["n_speakers"] == 2 for v in r["all_maps"].values())
    assert {v["result"] for v in r["all_maps"].values()} <= {
        "not_detected", "withheld_label_null_failed"}  # p >= 0.5 with two speakers  # fmt: skip
    text = (tmp_path / "out/baseline_comparison.csv").read_text().splitlines()
    assert len(text) == 1 + 2 * 10 * 5  # detectors x pairs of baselines x metrics


def test_recheck_resumes_and_stops_on_a_wrong_map(small, monkeypatch, tmp_path):
    session, cache = small
    session.targets = session.targets[:2]
    variants = (run.TRAINED,)
    monkeypatch.setattr(run, "VARIANTS", variants)
    maps = cache("maps")
    run.run_maps(session, maps, variants)
    monkeypatch.setattr(run, "RECHECK_SHARE", 4 / 36)
    make, n = run.finite_map, []

    def fault(*a):
        n.append(1)
        if len(n) == 3:
            raise RuntimeError("fault")
        return make(*a)

    monkeypatch.setattr(run, "finite_map", fault)
    with pytest.raises(RuntimeError, match="fault"):
        run.run_recheck(session, maps, cache("recheck"))
    run.run_recheck(session, maps, cache("recheck"))
    assert len(n) == 3 + 2  # the two finished ones were kept

    first = maps.data[next(iter(cache("recheck").data))]
    (tmp_path / "recheck.jsonl").unlink()
    first["status"] = "non_finite"  # stored as unusable, now fine: the GPU is not to be trusted
    with pytest.raises(SystemExit, match="1 maps differ"):
        run.run_recheck(session, maps, cache("recheck"))
    first["status"], first["attr"] = "ok", first["attr"][::-1]
    (tmp_path / "recheck.jsonl").unlink()
    with pytest.raises(SystemExit, match="Do not aggregate"):
        run.run_recheck(session, maps, cache("recheck"))


def test_pilot_resumes_and_scales_by_audio(small, monkeypatch, tmp_path):
    session, cache = small
    session.planned, session.targets = session.targets * 3, session.targets[:2]
    monkeypatch.setattr(run, "VARIANTS", (run.TRAINED,))
    monkeypatch.setattr(pm, "shifted", lambda a, key: [np.roll(a, 3)])
    maps = cache("pilot")
    run.run_maps(session, maps)
    for r in maps.data.values():
        r["seconds"] = 3600.0  # one hour per map, all utterances have the same length
    run.run_pilot(session, maps, cache("pilot_faith"))
    r = json.loads((tmp_path / "out/pilot_cpu.json").read_text())
    assert r["expected_hours_of_maps"] == pytest.approx(36 * 9 * 2)
    assert r["expected_hours_of_faith"] > 0

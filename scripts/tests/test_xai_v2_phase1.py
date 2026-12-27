"""Phase 1 code on tiny random models and hand-made maps. No speech and no trained weights."""

from __future__ import annotations

import copy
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
    assert r["status"] == "all_zero" and r["residual"] == 0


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
    monkeypatch.setattr(pm, "fresh", lambda module, seed: copy.deepcopy(module))
    with pytest.raises(RuntimeError, match="outputs changed in \\[\\]"):
        pm.randomised(detectors["directmd"], ("position",), 1)
    with pytest.raises(ValueError, match="Unknown"):
        pm.randomised(detectors["directmd"], ("tail",), 1)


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

A = [1.0, 2, 3, 4, 5]
R = A[::-1]  # rank correlation with A: -1
P = [2.0, 1, 3, 4, 5]  # rank correlation with A: 0.9


def _record(a, **flags):
    return {"attr": a, "status": pm.status_of(np.array(a)), "low_delta": False,
            "not_converged": False, "op2": True, **flags}  # fmt: skip


def _maps(kind="directmd"):
    data = {}
    for t, base in (("e", A), ("c", R)):  # reference: rho = -1
        same = P if t == "e" else P[::-1]
        for name in ("pink", *pm.EDITS):
            data[f"{t}/{kind}/trained/{name}"] = _record(same)
        data[f"{t}/{kind}/trained/zero"] = _record(base)
        for s in (1, 2, 3):
            data[f"{t}/{kind}/random_s{s}/zero"] = _record([1.0] * 4 + [4.0])
        for h in ph.MAPPED_HEADS:
            data[f"{t}/{kind}/{h}/zero"] = _record(A if h.startswith("true") else R)
    return data


def test_hypotheses_by_hand():
    m = st.Maps(_maps())
    assert st.h1(m, "e", "c", "directmd") == pytest.approx(0.9 + 1)
    assert st.h2(m, "e", "c", "directmd") == pytest.approx(0.9 + 1)
    assert st.h4(m, "e", "c") == pytest.approx(1 + 1)

    def last(a, key):  # share in the last frame: trained 5/15 and 1/15, random 4/8
        return a[-1] / a.sum()

    expected = (math.log2((5 / 15) / 0.5) + math.log2((1 / 15) / 0.5)) / 2
    assert st.h3(m, "e", "c", "directmd", last) == pytest.approx(expected)


def test_unusable_and_flagged_maps():
    data = _maps()
    data["e/directmd/trained/pink"] = _record([0.0] * 5)
    assert math.isnan(st.h1(st.Maps(data), "e", "c", "directmd"))  # never half an utterance
    assert math.isfinite(st.h2(st.Maps(data), "e", "c", "directmd"))
    data = _maps()
    data["e/directmd/trained/pink"] = _record(P, low_delta=True)
    assert math.isfinite(st.h1(st.Maps(data), "e", "c", "directmd"))
    assert math.isnan(st.h1(st.Maps(data, drop_flagged=True), "e", "c", "directmd"))
    data = _maps()
    data["e/directmd/random_s1/zero"]["low_delta"] = True  # expected of a randomised model
    strict = st.Maps(data, drop_flagged=True)
    assert math.isfinite(st.h3(strict, "e", "c", "directmd", lambda a, key: 0.5))
    data["e/directmd/random_s1/zero"]["not_converged"] = True
    assert math.isnan(st.h3(strict, "e", "c", "directmd", lambda a, key: 0.5))
    del data["c/directmd/true_s42/zero"]
    with pytest.raises(SystemExit, match="Missing map"):
        st.h4(st.Maps(data), "e", "c")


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


def test_a_speaker_on_both_sides_is_refused():
    data = {"l2arctic": _examples(), "epadb_dev": _examples(), "epadb_test": _examples()}
    train, test = ph.partition(data, "a")
    assert {u["speaker"] for u in train} == {"b"} and {u["speaker"] for u in test} == {"a"}
    with pytest.raises(RuntimeError):
        ph.partition(data, "epadb")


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
    for k, name in enumerate(ph.HEADS):
        torch.manual_seed(k)
        torch.save({"state_dict": DirectMDHead(HIDDEN, 40).state_dict(),
                    "logits": torch.randn(40), "y": torch.tensor([0.0, 1] * 20),
                    "phone": ["S"] * 40, "speaker": ["a", "b"] * 10 + ["b", "a"] * 10},
                   tmp_path / f"heads/epadb_{name}.pt")  # fmt: skip
    return session, lambda name: Cache(tmp_path / f"{name}.jsonl", "fp")


def test_runner_makes_every_planned_map_once_and_aggregates(small, tmp_path, monkeypatch):
    session, cache = small
    maps = cache("maps")
    run.run_maps(session, maps)
    keys = {k for k in maps.data if not k.startswith("weights/")}
    # 12 targets x (9 + 3) x 2 detectors + 12 x 6 heads + 8 subset targets x 7 stages x 2
    assert len(keys) == 12 * 12 * 2 + 12 * 6 + 8 * 7 * 2
    w = {k: v for k, v in maps.data.items() if k.startswith("weights/")}
    assert len({v["original"] for v in w.values()}) == 1
    used = {k: v["used"] for k, v in w.items()}
    assert used["weights/trained"] == used["weights/true_s42"] == w["weights/trained"]["original"]
    assert len({v for k, v in used.items() if "random" in k or "only" in k}) == 7

    assert run.run_maps(session, cache("maps")) == {}  # resumed from disk: nothing left to do
    run.run_recheck(session, cache("maps"))
    assert json.loads((tmp_path / "out/recheck.json").read_text())["min_cosine"] > 0.999

    monkeypatch.setattr(pm, "shifted", lambda a, key, n=2: [np.roll(a, 3), np.roll(a, 9)])
    faith = cache("faith")
    run.run_faith(session, maps, faith)
    assert len(faith.data) == 12 * 2
    st.aggregate(session, maps, faith, tmp_path / "heads", tmp_path / "out")
    r = json.loads((tmp_path / "out/confirmatory.json").read_text())["corpora"]["epadb"]
    assert len(r["all_maps"]) == 7 and r["role"] == "confirmatory"
    assert all(v["n_speakers"] == 2 for v in r["all_maps"].values())
    assert {v["result"] for v in r["all_maps"].values()} <= {
        "not_detected", "withheld_label_null_failed"}  # p >= 0.5 with two speakers  # fmt: skip
    text = (tmp_path / "out/baseline_comparison.csv").read_text().splitlines()
    assert len(text) == 1 + 2 * 10 * 5  # detectors x pairs of baselines x metrics


def test_recheck_stops_on_a_wrong_map(small):
    session, cache = small
    session.targets = session.targets[:2]
    maps = cache("maps")
    run.run_maps(session, maps, run.VARIANTS[:1])
    for r in maps.data.values():
        if "attr" in r:
            r["attr"] = r["attr"][::-1]
    with pytest.raises(SystemExit, match="Do not aggregate"):
        run.run_recheck(session, maps)

"""Paper 2 (v2) audit: noise, re-initialisation, statistics and report consistency."""

import csv
import json
import re

import numpy as np
import pytest
import torch
from test_xai import SEGMENTS, SILENCE, TARGET, encoder, few_threads, models, wav  # noqa: F401

from scripts.xai import additive_noise as an
from scripts.xai import paper2_aggregate as agg
from scripts.xai import paper2_audit as p2
from scripts.xai import reinit
from scripts.xai import run_xai_demo as v1
from scripts.xai.adapters import SR

SUMMARY = p2.OUT / "results/paper2_v2_summary.json"


@pytest.fixture
def pool(tmp_path):
    import soundfile as sf

    rng = np.random.default_rng(0)
    out = []
    for k in range(7):
        x = np.r_[np.zeros(4000), 0.1 * (k + 1) * rng.standard_normal(SR // 2), np.zeros(4000)]
        sf.write(tmp_path / f"{k}.wav", np.clip(x, -1, 1), SR)
        out.append(an.Talk(f"u{k}", f"spk{k}", f"prompt{k}", tmp_path / f"{k}.wav"))
    return out


@pytest.mark.parametrize("snr", [20, 15, 10])
@pytest.mark.parametrize("kind", ["pink", "babble"])
def test_noise_reaches_the_active_speech_snr(wav, pool, snr, kind):  # noqa: F811
    noise = (an.pink_noise(len(wav), "a") if kind == "pink"
             else an.babble_noise(len(wav), "a", "spk0", "prompt1", pool)[0])  # fmt: skip
    noisy = an.add_noise(wav, noise, SEGMENTS, snr)
    assert abs(an.measured_snr_db(wav, noisy, SEGMENTS) - snr) < 0.2
    # over the whole file the ratio is lower, because half of it is silence
    whole = 20 * np.log10(np.sqrt(np.mean(wav**2)) / np.sqrt(np.mean((noisy - wav) ** 2)))
    assert whole < snr - 1


def test_noise_is_reproducible_and_utterance_specific(wav, pool):  # noqa: F811
    n = len(wav)
    np.testing.assert_array_equal(an.pink_noise(n, "a"), an.pink_noise(n, "a"))
    assert not np.array_equal(an.pink_noise(n, "a"), an.pink_noise(n, "b"))
    first, ids = an.babble_noise(n, "a", "spk0", "prompt1", pool)
    again, _ = an.babble_noise(n, "a", "spk0", "prompt1", pool)
    np.testing.assert_array_equal(first, again)
    assert len(set(ids)) == 4 and not {"u0", "u1"} & set(ids)  # not the speaker, not the prompt
    with pytest.raises(ValueError, match="other speakers"):
        an.babble_noise(n, "a", "spk0", "x", pool[:4])


def test_noise_scopes_partition_the_full_noise(wav):  # noqa: F811
    noise = an.pink_noise(len(wav), "a")
    full, speech, silence = (an.add_noise(wav, noise, SEGMENTS, 10, s) - wav for s in an.SCOPES)
    np.testing.assert_allclose(speech + silence, full, atol=1e-6)
    active = an.speech_samples(len(wav), SEGMENTS)
    assert not silence[active][200:-200][:1000].any() and not speech[: int(0.39 * SR)].any()


@pytest.mark.parametrize("kind", ["directmd", "linear_l18"])
def test_cascade_reinitialises_changes_outputs_and_restores(models, wav, kind):  # noqa: F811
    model = models[kind]
    before = model.predict_batch(wav, SEGMENTS, TARGET)["logit"][0]
    head = {k: v.clone() for k, v in model.head.state_dict().items()}
    layers = [{k: v.clone() for k, v in m.state_dict().items()} for m in model.trunk.layers]
    logits, stages = [before], []
    for stage in reinit.cascade(model, 42, encoder_groups=((1,), (2, 3))):
        stages.append(stage)
        logits.append(model.predict_batch(wav, SEGMENTS, TARGET)["logit"][0])
        if kind == "directmd":
            changed = not torch.equal(model.head.mlp[3].weight, head["mlp.3.weight"])
        else:
            changed = not torch.equal(model.head.head.weight, head["head.weight"])
        assert changed
    assert stages[-2:] == ["encoder_4", "encoder_3_2"]
    assert len(set(logits)) == len(logits)  # no stage is a no-op
    assert model.predict_batch(wav, SEGMENTS, TARGET)["logit"][0] == before
    assert all(torch.equal(v, head[k]) for k, v in model.head.state_dict().items())
    for old, new in zip(layers, model.trunk.layers, strict=True):
        assert all(torch.equal(v, old[k]) for k, v in new.state_dict().items())


def test_fresh_weights_are_drawn_not_permuted():
    layer = torch.nn.Linear(8, 8)
    fresh = reinit.fresh_copy(layer, 1)
    assert not torch.equal(layer.weight.flatten().sort()[0], fresh.weight.flatten().sort()[0])
    assert torch.equal(fresh.weight, reinit.fresh_copy(layer, 1).weight)


@pytest.mark.parametrize("kind", ["directmd", "linear_l18"])
def test_zero_edit_control(models, wav, kind):  # noqa: F811
    trunk = models[kind].trunk
    batch = np.stack([wav, *(wav * g for g in np.linspace(0.5, 0.9, 11)), wav])
    batch[1:-1, 100:200] = 0.1
    h = p2.encode(trunk, batch)
    out = {}
    models[kind].trunk = stub = p2.Precomputed(trunk.device)
    try:
        stub.h = h
        out = models[kind].predict_all(batch, SEGMENTS)
    finally:
        models[kind].trunk = trunk
    assert (out["decision_op2"][0] == out["decision_op2"][-1]).all()
    assert np.abs(out["p_error"][0] - out["p_error"][-1]).max() < 1e-6


def test_regions_partition_the_utterance():
    u = v1.Utt("x", "l2arctic", "a", None, SEGMENTS, SILENCE, set())
    r = p2.region_spans(u, TARGET, 2.0)
    length = {k: sum(b - a for a, b in v) for k, v in r.items()}
    parts = ("target", "near_speech", "far_speech", "silence")
    assert sum(length[k] for k in parts) == pytest.approx(2.0)
    assert r["near_speech"] == [(pytest.approx(0.5), pytest.approx(0.6))]
    assert r["far_speech"] == [(0.4, pytest.approx(0.5)), (1.1, 1.3)]
    assert length["all_speech"] == pytest.approx(length["near_speech"] + length["far_speech"])


def test_bootstrap_auc_and_median_match_reference():
    from scripts.xai.metrics import _tier2_metrics

    rng = np.random.default_rng(3)
    u = np.repeat(np.arange(20), 15)
    y = (rng.random(300) < 0.3).astype(float)
    s = np.round(rng.standard_normal(300) + y, 1)  # many ties
    w = np.vstack([np.ones(20), rng.integers(0, 3, (120, 20))]).astype(float)
    roc, ap = agg.auc_draws(y, s, w, u)
    for k in (0, 5, 120):
        assert (roc[k], ap[k]) == pytest.approx(_tier2_metrics().weighted_auc(y, s, w[k][u]))
    med = agg.median_draws(s, u, w)
    for k in (0, 5, 120):
        assert med[k] == pytest.approx(np.median(np.repeat(s, w[k][u].astype(int))))


@pytest.mark.skipif(not SUMMARY.is_file(), reason="v2 results not generated yet")
def test_published_controls_and_r_tc_scale():
    """R_TC is the |delta logit| ratio in the JSON, the tables and the figures."""
    from scripts.xai import paper2_render as render

    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    tex = (p2.OUT / "paper2_tables.tex").read_text(encoding="utf-8")
    assert data["meta"]["max_abs_snr_error_db"] < 0.2
    deep = list(csv.DictReader((p2.OUT / "results/paper2_v2_deep.csv").open(encoding="utf-8")))
    for corpus in v1.CORPORA:
        for key in agg.MAIN:
            control = data["population"][corpus][key]["control"]
            assert control["flip_rate"] == 0 and control["max_abs_delta_p"] < 1e-6
            rows = [r for r in deep if r["corpus"] == corpus and r["model"] == key]
            ratio = [float(r["abs_target"]) / (float(r["abs_outside"]) + 1e-8) for r in rows]
            cell = data["deep"][corpus][key]["all"]["r_tc"]
            assert np.median(ratio) == pytest.approx(cell["point"], rel=0.05)
            assert render.figure_values(data)["r_tc"][corpus][key] == cell["point"]
            row = next(x for x in tex.splitlines() if x.startswith("$R_{TC}$"))
            assert f"{cell['point']:.2f}" in re.findall(r"\d+\.\d\d", row)


def test_micro_batches_all_have_the_same_size():
    for seconds in np.arange(1, 60, 0.5):
        parts = p2.chunks(p2.ROWS, int(seconds * 16000))
        assert len({s.stop - s.start for s in parts}) == 1
        assert parts[0].start == 0 and parts[-1].stop == p2.ROWS

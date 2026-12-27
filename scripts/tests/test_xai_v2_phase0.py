"""Phase 0: reproducers of defects of the frozen v1 audit code. Code defects are strict xfails.
The v1 code stays frozen, so they stay too; fixes and their tests are in scripts/xai_v2. Tiny random
models, no speech."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("scipy")

from scripts.tests.test_xai import (  # noqa: E402
    SEGMENTS,
    SILENCE,
    SR,
    TARGET,
    encoder,  # noqa: F401
    models,  # noqa: F401
    wav,  # noqa: F401
)
from scripts.xai import attributions as at  # noqa: E402
from scripts.xai import metrics as mt  # noqa: E402
from scripts.xai import perturbations as pt  # noqa: E402
from scripts.xai.adapters import PhoneSegment, frame_centers, frames_of_interval  # noqa: E402
from scripts.xai_v2.phase0_baseline import differences  # noqa: E402


@pytest.mark.xfail(strict=True, reason="R01: XLSRTrunk's cache key ignores the weights")
def test_hidden_follows_a_weight_change(models, wav):  # noqa: F811
    trunk = models["directmd"].trunk
    trunk._cache.clear()
    before = trunk.hidden(wav)
    weight = trunk.layers[-1].feed_forward.output_dense.weight
    saved = weight.detach().clone()
    try:
        weight.data.zero_()
        true = trunk.transformer(trunk.cnn(torch.from_numpy(_norm(wav))[None]))
        assert not torch.allclose(true, before, atol=1e-3)  # the edit matters ...
        assert torch.allclose(trunk.hidden(wav), true, atol=1e-4)  # ... and hidden() must see it
    finally:
        weight.data.copy_(saved)
        trunk._cache.clear()
        trunk._cache_bytes = 0


@pytest.mark.xfail(strict=True, reason="R12: a segment after the last frame pools zero frames")
def test_directmd_segment_after_the_last_frame_has_a_frame(models, wav):  # noqa: F811
    model, T = models["directmd"], (len(wav) - 400) // 320 + 1
    t0 = float(frame_centers(T)[-1]) + 0.001
    spans = model._md_spans([*SEGMENTS, PhoneSegment(3, "T", 31, t0, len(wav) / SR)], T)
    assert (spans[:, 1] > spans[:, 0]).all()


@pytest.mark.parametrize("kind", ["directmd", "linear_l18"])
def test_an_untrained_model_passes_criterion_e3(models, wav, kind):  # noqa: F811
    """R03: both heads read only the target frames, so IG mass inside the phone is high before any
    training. A lift above 2 is therefore no evidence of learned reliance on the phone."""
    a = at.integrated_gradients_frames(models[kind], wav, SEGMENTS, TARGET)["attr"]
    s = SEGMENTS[TARGET]
    near = mt.expand_frames(frames_of_interval(len(a), s.t_start, s.t_end), len(a), 40)
    assert mt.in_span_mass(a, near) / mt.chance_share(near, len(a)) > 2


def test_v1_other_speech_starts_at_the_target_boundary(models, wav):  # noqa: F811
    """R04: the v1 report calls this region "speech more than 100 ms away". It is all other speech:
    AA (0.40-0.60 s, adjacent to the target) and T (1.10-1.30 s)."""
    r = pt.span_region_occlusion(models["directmd"], wav, SEGMENTS, TARGET, SILENCE)
    assert r["other_speech"]["seconds"] == pytest.approx(0.4)
    assert SEGMENTS[TARGET - 1].t_end == SEGMENTS[TARGET].t_start


def test_differences_reports_numbers_text_and_shape():
    a = {"x": 1.0, "y": [1, 2], "z": "a", "same": None}
    b = {"x": 1.5, "y": [1, 2, 3], "z": "b", "same": None}
    assert dict(differences(a, b)) == {".x": 0.5, ".y": math.inf, ".z": math.inf}
    assert differences(a, a) == []


def _norm(x):
    return ((x - x.mean()) / x.std()).astype(np.float32)

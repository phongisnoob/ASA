"""Silence probe: finds a planted signal, stays at chance without one, and cuts out speech."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.xai import silence_probe as sp  # noqa: E402


def fake(signal: float, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    n, per = 400, 30
    X = rng.normal(size=(n, 50))
    speaker = np.repeat(list("abcd"), n // 4)
    utt = np.repeat(np.arange(n), per)
    base = np.repeat([-2.0, -1.0, 0.0, -1.5], n // 4)  # speakers differ in error rate
    p = 1 / (1 + np.exp(-(base + signal * X[:, 3])))
    d = {"X": X + np.repeat(np.eye(4, 50) * 5, n // 4, 0), "speaker": speaker, "utt": utt,
         "phone": rng.integers(1, 40, n * per),
         "y": (rng.random(n * per) < p[utt]) * 1.0}  # fmt: skip
    return [(sp.subset(d, speaker != k), sp.subset(d, speaker == k)) for k in "abcd"]


@pytest.mark.parametrize(("signal", "low", "high"), [(0.8, 0.62, 1.0), (0.0, 0.46, 0.54)])
def test_probe_finds_only_a_real_signal(signal, low, high):
    folds = fake(signal)
    assert low < sp.macro_auc(folds, sp.probe(folds)) < high


def test_auc_matches_pairwise_count_with_ties():
    rng = np.random.default_rng(1)
    y, s = rng.integers(0, 2, 500).astype(float), rng.integers(0, 9, 500).astype(float)
    d = s[y > 0][:, None] - s[y == 0][None]
    assert sp.auc(y, s) == pytest.approx(((d > 0) + 0.5 * (d == 0)).mean())


def test_strict_silence_drops_edges_and_speech():
    rng = np.random.default_rng(2)
    wav = rng.normal(0, 1e-3, 32000).astype(np.float32)
    wav[16000:] = rng.normal(0, 0.3, 16000)  # speech from 1.0 s
    wav[8000:9600] = rng.normal(0, 0.3, 1600)  # speech wrongly labelled as silence
    x = sp.silence_audio(wav, [(0.0, 1.02)], [(1.02, 2.0)], strict=True)
    assert 0.8 * 16000 < len(x) < 0.94 * 16000
    assert np.abs(x).max() < 0.01

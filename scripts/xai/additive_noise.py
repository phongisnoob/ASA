"""Additive noise over speech at a fixed active-speech SNR (Paper 2 protocol, section 8.3).

noisy = wav + gain * noise * scope. The gain is set once per utterance so that
RMS(wav) / RMS(gain * noise), both measured on the samples inside phone segments, equals the target
SNR; silence never enters the SNR. `speech_only` and `silence_only` use the same gain and add up
to `full`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.xai.adapters import load_raw_wave
from scripts.xai.perturbations import _mask_weight, baseline_wave

SCOPES = ("full", "speech_only", "silence_only")
TALKERS = 4


@dataclass(frozen=True)
class Talk:
    """An utterance that may be used as a babble voice."""

    sid: str
    speaker: str
    prompt: str
    path: Path


def seed_of(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:16], 16)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)))


def speech_samples(n: int, segments) -> np.ndarray:
    return _mask_weight(n, [(s.t_start, s.t_end) for s in segments], 0) > 0


def pink_noise(n: int, sid: str, seed: int = 42) -> np.ndarray:
    return baseline_wave(n, "pink_noise", seed_of(seed, sid, "pink"))


def trim_silence(wav: np.ndarray, floor_db: float = 35, win: int = 320) -> np.ndarray:
    """Cut leading and trailing 20 ms windows more than floor_db below the loudest one."""
    k = len(wav) // win
    level = np.sqrt((wav[: k * win].reshape(k, win).astype(np.float64) ** 2).mean(1))
    on = np.flatnonzero(level > level.max() * 10 ** (-floor_db / 20))
    return wav[on[0] * win : (on[-1] + 1) * win]


def babble_noise(n: int, sid: str, speaker: str, prompt: str, pool: list[Talk],
                 seed: int = 42) -> tuple[np.ndarray, list[str]]:  # fmt: skip
    """Sum of TALKERS looped, RMS-normalised utterances of different speakers, none of them the
    target speaker and none with the target's prompt. Returns the noise and the ids used."""
    rng = np.random.default_rng(seed_of(seed, sid, "babble"))
    allowed: dict[str, list[Talk]] = {}
    for t in sorted(pool, key=lambda t: t.sid):
        if t.speaker != speaker and t.prompt != prompt and t.sid != sid:
            allowed.setdefault(t.speaker, []).append(t)
    if len(allowed) < TALKERS:
        raise ValueError(f"{sid}: only {len(allowed)} other speakers for {TALKERS}-talker babble")
    out, ids = np.zeros(n), []
    for spk in rng.choice(sorted(allowed), TALKERS, replace=False):
        talk = allowed[str(spk)][int(rng.integers(len(allowed[str(spk)])))]
        voice = trim_silence(load_raw_wave(talk.path)).astype(np.float64)
        start = int(rng.integers(len(voice)))
        out += np.resize(np.roll(voice, -start), n) / _rms(voice)
        ids.append(talk.sid)
    return out.astype(np.float32), ids


def add_noise(wav: np.ndarray, noise: np.ndarray, segments, snr_db: float,
              scope: str = "full", fade_ms: float = 5) -> np.ndarray:  # fmt: skip
    wav = np.asarray(wav, np.float32)
    active = speech_samples(len(wav), segments)
    gain = _rms(wav[active]) / 10 ** (snr_db / 20) / _rms(noise[active])
    if scope == "full":
        w = np.ones(len(wav), np.float32)
    else:
        w = _mask_weight(len(wav), [(s.t_start, s.t_end) for s in segments], fade_ms)
        if scope == "silence_only":
            w = 1 - w
        elif scope != "speech_only":
            raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    return wav + np.float32(gain) * np.asarray(noise, np.float32) * w


def measured_snr_db(wav: np.ndarray, noisy: np.ndarray, segments) -> float:
    active = speech_samples(len(wav), segments)
    return 20 * np.log10(_rms(wav[active]) / _rms((noisy - wav)[active]))

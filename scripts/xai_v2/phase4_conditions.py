"""Phase 4: recording conditions made from a clean wave. Plan: phase_4_plan.md. Runs no model.

Noise: `phase_1` additive noise, one gain per utterance so that speech RMS / noise RMS inside the
phone intervals has the asked value; every scope uses this same gain. So "10 dB in the silence" is
the noise of a 10 dB recording, present in the silence only. The 5 ms ramps of the additive-noise
module lie inside the speech, so a little of it reaches the first and last 5 ms of the speech.
Reverberation: image-source model of a box room (Allen & Berkley 1979) with one absorption for all
walls and frequencies. The direct sound stays at its place, so the phone times remain valid.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfiltfilt

from scripts.xai.adapters import SR
from scripts.xai.perturbations import _loop_noise, _mask_weight
from scripts.xai_v2 import additive_noise as an

SEED = 20261229
NOISES, SCOPES, SNRS = ("pink", "babble", "room"), an.SCOPES, (20, 10, 5)
REVERB = (0.3, 0.6)  # s, reverberation time
SOUND = 343.0
ROOMS = (  # size, source, microphone in metres
    ((4.0, 3.2, 2.6), (1.2, 1.1, 1.3), (2.0, 1.7, 1.2)),
    ((5.5, 4.1, 2.8), (1.9, 1.3, 1.4), (3.0, 2.2, 1.1)),
    ((6.8, 5.2, 3.0), (2.2, 3.1, 1.5), (3.3, 2.1, 1.2)),
)


def _images(room: int, seconds: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(delay after the direct sound in samples, height, number of reflections) of every image."""
    size, source, mic = (np.array(v) for v in ROOMS[room])
    n = np.ceil(SOUND * seconds / (2 * size)).astype(int) + 1
    m = np.meshgrid(*(np.arange(-k, k + 1) for k in n), indexing="ij")
    direct = np.linalg.norm(source - mic)
    found = []
    for p in np.ndindex(2, 2, 2):
        at = [(1 - 2 * q) * s + 2 * k * z for q, s, k, z in zip(p, source, m, size, strict=True)]
        far = np.sqrt(sum((a - x) ** 2 for a, x in zip(at, mic, strict=True)))
        hits = sum(abs(k - q) + abs(k) for q, k in zip(p, m, strict=True))
        delay = np.rint((far - direct) / SOUND * SR).astype(int)
        ok = delay < seconds * SR
        found.append((delay[ok], direct / far[ok], hits[ok]))
    delay, height, hits = (np.concatenate(x) for x in zip(*found, strict=True))
    return delay, height, hits


@cache
def impulse_response(room: int, seconds: float) -> np.ndarray:
    """Starts at the direct sound, which has height 1. The reflection coefficient of the walls is
    searched until the measured reverberation time is `seconds`."""
    delay, height, hits = _images(room, 1.2 * seconds)
    low, high = 0.3, 0.999
    for _ in range(25):
        reflect = (low + high) / 2
        out = np.bincount(delay, height * reflect**hits, round(1.2 * seconds * SR))
        if reverberation_time(out) < seconds:
            low = reflect
        else:
            high = reflect
    return out


def reverberation_time(h: np.ndarray) -> float:
    """From the slope of the backward-integrated energy between -5 and -25 dB."""
    e = np.cumsum(h[::-1] ** 2)[::-1]
    db = 10 * np.log10(e / e[0] + 1e-30)
    k = np.flatnonzero((db < -5) & (db > -25))
    return float(-60 / np.polyfit(k / SR, db[k], 1)[0])


def _same_speech_level(new: np.ndarray, wav: np.ndarray, segments) -> np.ndarray:
    k = an.speech_samples(len(wav), segments)
    return (new * (an._rms(wav[k]) / max(an._rms(new[k]), 1e-12))).astype(np.float32)


def reverberant(wav: np.ndarray, segments, seconds: float, sid: str) -> np.ndarray:
    h = impulse_response(an.seed_of(SEED, sid, "room") % len(ROOMS), seconds)
    return _same_speech_level(fftconvolve(wav, h)[: len(wav)], wav, segments)


def telephone(wav: np.ndarray, segments) -> np.ndarray:
    """300-3400 Hz without phase shift, 8 kHz, 8-bit mu-law, back to 16 kHz."""
    x = sosfiltfilt(butter(4, (300, 3400), "bandpass", fs=SR, output="sos"), wav)
    x = resample_poly(x, 1, 2)
    peak = max(np.abs(x).max(), 1e-9)
    y = np.sign(x) * np.log1p(255 * np.abs(x) / peak) / np.log(256)
    y = np.rint(y * 127) / 127
    x = np.sign(y) * peak * (256 ** np.abs(y) - 1) / 255
    out = np.zeros(len(wav))
    back = resample_poly(x, 2, 1)[: len(wav)]
    out[: len(back)] = back
    return _same_speech_level(out, wav, segments)


def low_pass(wav: np.ndarray, segments) -> np.ndarray:
    x = sosfiltfilt(butter(8, 4000, "lowpass", fs=SR, output="sos"), wav)
    return _same_speech_level(x, wav, segments)


def noise_of(kind: str, u, prompt: str, n: int, talk: list, pool: np.ndarray, seed: int):
    if kind == "pink":
        return an.pink_noise(n, u.sid, seed)
    if kind == "babble":
        return an.babble_noise(n, u.sid, u.speaker, prompt, talk, seed)[0]
    return _loop_noise(np.roll(pool, -(an.seed_of(seed, u.sid, "room") % len(pool))), n, 5)


def utterance_conditions(wav: np.ndarray, u, noises: dict[str, np.ndarray],
                         second: dict[str, np.ndarray]) -> dict[str, np.ndarray]:  # fmt: skip
    """`noises` and `second`: two independent draws per kind of noise."""
    out = {"clean": wav}
    for k, noise in noises.items():
        for scope in SCOPES:
            for snr in SNRS:
                out[f"{k}/{scope}/{snr}"] = an.add_noise(wav, noise, u.segments, snr, scope)
        out[f"{k}/full/10/again"] = an.add_noise(wav, second[k], u.segments, 10)
    for t in REVERB:
        out[f"reverb/{t}"] = reverberant(wav, u.segments, t, u.sid)
    out["telephone"] = telephone(wav, u.segments)
    out["low_pass"] = low_pass(wav, u.segments)
    return out


def local_conditions(wav: np.ndarray, u, idx: int, noises: dict[str, np.ndarray],
                     near) -> tuple[dict[str, np.ndarray], dict[str, float]]:  # fmt: skip
    """The same noise in the target phone only or in the near speech only, and the SNR inside the
    target phone."""
    s, waves, local = u.segments[idx], {}, {}
    inside = _mask_weight(len(wav), [(s.t_start, s.t_end)], 0) > 0
    for k, noise in noises.items():
        for snr in SNRS:
            added = an.add_noise(wav, noise, u.segments, snr) - wav
            for scope, where in (("target", [(s.t_start, s.t_end)]), ("near", near)):
                w = _mask_weight(len(wav), where, 5)
                waves[f"{k}/{scope}/{snr}"] = (wav + added * w).astype(np.float32)
            local[f"{k}/{snr}"] = float(
                20 * np.log10(max(an._rms(wav[inside]), 1e-9) / max(an._rms(added[inside]), 1e-12))
            )
    return waves, local

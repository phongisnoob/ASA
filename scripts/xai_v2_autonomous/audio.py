"""Background fills and recording conditions, with levels measured above 80 Hz. Runs no model.

Why not V2's: most energy of the EpaDB silences is a hum below 80 Hz of a few recordings, so noise
matched on the full band was 13 dB too weak inside the phones, and "10 dB" of pink noise was
13.6 dB in the band of speech (agents/agent_h_redteam_v2.md, H3 and H5). Every condition keeps the
length and the time of the wave, so the phone times stay valid; the tests check it.
"""

from __future__ import annotations

import io
from functools import cache

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from scripts.xai.adapters import SR
from scripts.xai.perturbations import _loop_noise, _mask_weight, baseline_wave
from scripts.xai_v2 import additive_noise as an
from scripts.xai_v2.phase4_reverb import reverberant

LOW = 80.0  # Hz
BLOCK = SR // 10
SECONDS_EACH = 3.0  # of silence from every other speaker
NOISES = ("pink", "white", "babble", "room")
SNRS = (20, 15, 10, 5)


@cache
def _sos(low: float):
    return butter(4, low, "highpass", fs=SR, output="sos")


def high_pass(x: np.ndarray, low: float = LOW) -> np.ndarray:
    return sosfiltfilt(_sos(low), np.asarray(x, np.float64))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2))) if len(x) else 0.0


# ---- background ----------------------------------------------------------------------------------


def silent_parts(wav: np.ndarray, silences) -> list[np.ndarray]:
    """Silences of at least 0.1 s, 20 ms cut at both ends."""
    spans = [(round((a + 0.02) * SR), round((b - 0.02) * SR)) for a, b in silences if b - a >= 0.1]
    return [wav[a:b] for a, b in spans if b > a]


def even(x: np.ndarray) -> np.ndarray:
    """No hum, RMS 1 in every tenth of a second. Blocks more than 20 dB under the median (digital
    silence) are raised by the gain of that limit only."""
    x = high_pass(x)
    n = max(1, len(x) // BLOCK)
    level = np.array([rms(b) for b in np.array_split(x, n)])
    level = np.maximum(level, np.median(level) / 10)
    centre = (np.arange(n) + 0.5) * len(x) / n
    x = x / np.maximum(np.interp(np.arange(len(x)), centre, level), 1e-12)
    return (x / max(rms(x), 1e-12)).astype(np.float32)


def silence_pools(utts: list, seed: int) -> dict[str, np.ndarray]:
    """{speaker: evened silence of all other speakers}, up to SECONDS_EACH from each of them."""
    order = np.random.default_rng(seed).permutation(len(utts))
    own: dict[str, list[np.ndarray]] = {u.speaker: [] for u in utts}
    for u in (utts[i] for i in order):
        if sum(map(len, own[u.speaker])) < SECONDS_EACH * SR:
            own[u.speaker] += [even(p) for p in silent_parts(u.wave(), u.silences)
                               if len(p) >= BLOCK]  # fmt: skip
    joined = {s: np.concatenate(p)[: round(SECONDS_EACH * SR)] for s, p in own.items() if p}
    return {s: np.concatenate([joined[k] for k in sorted(joined) if k != s])
            for s in sorted(own)}  # fmt: skip


def fill(kind: str, wav: np.ndarray, silences, pool: np.ndarray, seed: int) -> np.ndarray:
    """Background of this recording's own silence level (above 80 Hz): `room` other speakers'
    silence, `pink` noise, `zero`."""
    n = len(wav)
    if kind == "zero":
        return np.zeros(n, np.float32)
    if kind == "pink":
        noise = high_pass(baseline_wave(n, "pink_noise", seed))
    else:
        noise = _loop_noise(np.roll(pool, -(seed % len(pool))), n, 5)
    own = silent_parts(high_pass(wav), silences)
    level = rms(np.concatenate(own)) if own else rms(wav) / 100
    return (noise * (level / max(rms(noise), 1e-12))).astype(np.float32)


# ---- noise ---------------------------------------------------------------------------------------


def noise_of(kind: str, u, text: str, n: int, talk: list, pool: np.ndarray, seed: int):
    """Noise of RMS 1 without anything below 80 Hz."""
    if kind == "white":
        x = np.random.default_rng(an.seed_of(seed, u.sid, "white")).standard_normal(n)
    elif kind == "pink":
        x = an.pink_noise(n, u.sid, seed)
    elif kind == "babble":
        x = an.babble_noise(n, u.sid, u.speaker, text, talk, seed)[0]
    else:
        x = _loop_noise(np.roll(pool, -(an.seed_of(seed, u.sid, "room") % len(pool))), n, 5)
    x = high_pass(x)
    return (x / rms(x)).astype(np.float32)


def add_noise(wav: np.ndarray, noise: np.ndarray, segments, snr_db: float,
              where: str | list = "full") -> np.ndarray:  # fmt: skip
    """One gain per utterance: speech / noise above 80 Hz inside all phones is `snr_db`. `where`
    then keeps the noise everywhere, in the phones, in the silence, or in the given intervals."""
    on = an.speech_samples(len(wav), segments)
    gain = rms(high_pass(wav)[on]) / 10 ** (snr_db / 20) / rms(noise[on])
    phones = [(s.t_start, s.t_end) for s in segments]
    if where == "full":
        w = np.ones(len(wav), np.float32)
    elif where == "silence_only":
        w = 1 - _mask_weight(len(wav), phones, 5)
    else:
        w = _mask_weight(len(wav), phones if where == "speech_only" else where, 5)
    return (wav + np.float32(gain) * noise * w).astype(np.float32)


def measured_snr(wav: np.ndarray, new: np.ndarray, intervals) -> float:
    """dB above 80 Hz inside the intervals; inf if nothing was added there."""
    k = _mask_weight(len(wav), intervals, 0) > 0
    added = high_pass(np.asarray(new, np.float64) - wav)[k]
    if rms(added) < 1e-12:
        return float("inf")
    return 20 * float(np.log10(max(rms(high_pass(wav)[k]), 1e-12) / rms(added)))


# ---- channel -------------------------------------------------------------------------------------


def clip(wav: np.ndarray, share: float) -> np.ndarray:
    """Cut the peaks so that `share` of the speech samples (the loudest) reach the limit."""
    limit = np.quantile(np.abs(wav), 1 - share)
    return np.clip(wav, -limit, limit).astype(np.float32)


def resampled(wav: np.ndarray, rate: int) -> np.ndarray:
    g = np.gcd(rate, SR)
    x = resample_poly(resample_poly(wav.astype(np.float64), rate // g, SR // g), SR // g, rate // g)
    return np.pad(x, (0, max(0, len(wav) - len(x))))[: len(wav)].astype(np.float32)


def lag(a: np.ndarray, b: np.ndarray, most: int = 3000) -> int:
    """Samples by which b is late."""
    n = 2 ** int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.conj(np.fft.rfft(a, n)) * np.fft.rfft(b, n), n)
    k = np.concatenate([c[-most:], c[: most + 1]])
    return int(np.argmax(k)) - most


def codec(wav: np.ndarray, kind: str) -> np.ndarray:
    """Through a real encoder of libsndfile at a peak of -3 dBFS. A constant delay is removed."""
    import soundfile as sf

    ways: dict[str, dict] = {
        "mp3": {"format": "MP3", "subtype": "MPEG_LAYER_III", "compression_level": 0.9},
        "opus": {"format": "OGG", "subtype": "OPUS", "compression_level": 0.9},
        "ulaw_8k": {"format": "WAV", "subtype": "ULAW"}}  # fmt: skip
    how = ways[kind]
    peak = max(float(np.abs(wav).max()), 1e-9) / 0.7
    x, rate = np.asarray(wav, np.float64) / peak, SR
    if kind == "ulaw_8k":
        x, rate = resample_poly(x, 1, 2), SR // 2
    f = io.BytesIO()
    sf.write(f, x, rate, **how)
    f.seek(0)
    y = sf.read(f)[0]
    if kind == "ulaw_8k":
        y = resample_poly(y, 2, 1)
    late = lag(wav, y)
    y = y[late:] if late > 0 else np.pad(y, (-late, 0))
    return (np.pad(y, (0, max(0, len(wav) - len(y))))[: len(wav)] * peak).astype(np.float32)


CHANNEL = {
    "sham/again": lambda w, u: w.copy(),
    "sham/resample_48k": lambda w, u: resampled(w, 48000),
    "sham/high_pass_80": lambda w, u: high_pass(w).astype(np.float32),
    "gain/-12": lambda w, u: w * np.float32(10 ** (-12 / 20)),
    "gain/+12": lambda w, u: w * np.float32(10 ** (12 / 20)),
    "clip/1%": lambda w, u: clip(w, 0.01),
    "clip/10%": lambda w, u: clip(w, 0.10),
    "band/8k": lambda w, u: resampled(w, 8000),
    "codec/mp3": lambda w, u: codec(w, "mp3"),
    "codec/opus": lambda w, u: codec(w, "opus"),
    "codec/ulaw_8k": lambda w, u: codec(w, "ulaw_8k"),
    "reverb/0.3": lambda w, u: reverberant(w, u.segments, 0.3, u.sid),
    "reverb/0.6": lambda w, u: reverberant(w, u.segments, 0.6, u.sid),
}

"""Input perturbations on the RAW 16 kHz waveform, before normalisation and the encoder.

Segments and frame spans are never changed: only the audio is, so a score change measures what
the audio in that place contributed, including through utterance normalisation, the positional
convolution and self-attention. Differences are always f(original) - f(perturbed).
"""

from __future__ import annotations

import numpy as np
import torch

from scripts.xai.adapters import SR, frame_centers

BASELINES = ("zero", "pink_noise")
PINK_RMS = 10 ** (-40 / 20)  # -40 dBFS
FREQ_BANDS = ((0, 1000), (1000, 2500), (2500, 4000), (4000, 8000))


# ---------------------------------------------------------------------- intervals
def merge_intervals(intervals) -> list[tuple[float, float]]:
    """Sorted union; touching intervals are joined, empty ones dropped."""
    out: list[tuple[float, float]] = []
    for a, b in sorted((float(a), float(b)) for a, b in intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1] + 1e-9:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def subtract_intervals(intervals, holes) -> list[tuple[float, float]]:
    out = merge_intervals(intervals)
    for h0, h1 in merge_intervals(holes):
        out = [p for a, b in out for p in ((a, min(b, h0)), (max(a, h1), b)) if p[1] > p[0]]
    return out


def frame_cell(t: int) -> tuple[float, float]:
    """The 20 ms of audio around the centre of frame t."""
    c = 0.0125 + 0.02 * int(t)
    return c - 0.01, c + 0.01


def merge_frames(frames) -> list[tuple[float, float]]:
    return merge_intervals(frame_cell(t) for t in np.unique(frames))


# ---------------------------------------------------------------------- masking
def baseline_wave(n: int, baseline: str, seed: int = 42) -> np.ndarray:
    if baseline == "zero":
        return np.zeros(n, np.float32)
    if baseline != "pink_noise":
        raise ValueError(f"baseline must be one of {BASELINES}, got {baseline!r}")
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    spec[1:] /= np.sqrt(np.arange(1, len(spec)))
    spec[0] = 0
    x = np.fft.irfft(spec, n)
    return (x * PINK_RMS / max(np.sqrt(np.mean(x**2)), 1e-12)).astype(np.float32)


def _mask_weight(n: int, intervals, fade_ms: float) -> np.ndarray:
    """1 inside the intervals, 0 outside, Hann ramps inside each end (none at utterance edges)."""
    w = np.zeros(n, np.float32)
    for t0, t1 in merge_intervals(intervals):
        a, b = max(0, round(t0 * SR)), min(n, round(t1 * SR))
        if b <= a:
            continue
        m = np.ones(b - a, np.float32)
        f = min(round(fade_ms * SR / 1000), (b - a) // 2)
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(f) + 0.5) / max(f, 1))
        if a > 0:
            m[:f] = ramp
        if b < n:
            m[b - a - f :] = ramp[::-1]
        w[a:b] = m
    return w


def _blend(wav: np.ndarray, other: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Crossfade to `other` where w > 0; every other sample is copied bit for bit."""
    out = np.array(wav, np.float32)
    k = w > 0
    out[k] = (1 - w[k]) * out[k] + w[k] * other[k]
    return out


def mask_intervals(wav, intervals, baseline: str = "pink_noise", fade_ms: float = 5,
                   seed: int = 42) -> np.ndarray:  # fmt: skip
    w = _mask_weight(len(wav), intervals, fade_ms)
    return _blend(wav, baseline_wave(len(wav), baseline, seed), w)


# ---------------------------------------------------------------------- occlusion
def temporal_sliding_occlusion(model, wav, segments, target_idx, win_ms=40, hop_ms=20,
                               baseline="pink_noise", fade_ms=5) -> dict:  # fmt: skip
    """Occlude a window centred on every hop. At the default 20 ms hop the value of frame t is
    the effect of the window centred on frame t; other hops are interpolated to frame centres."""
    centers = frame_centers((len(wav) - 400) // 320 + 1)
    mids = np.arange(centers[0], centers[-1] + 1e-9, hop_ms / 1000)
    half = win_ms / 2000
    base = baseline_wave(len(wav), baseline)
    batch = [np.asarray(wav, np.float32)]
    batch += [
        _blend(wav, base, _mask_weight(len(wav), [(m - half, m + half)], fade_ms)) for m in mids
    ]
    out = model.predict_batch(np.stack(batch), segments, target_idx)
    return {
        f"attr_{name}": np.interp(centers, mids, out[key][0] - out[key][1:])
        for name, key in (("logit", "logit"), ("p", "p_error"))
    }


def _row(out: dict, i: int) -> dict:
    return {k: v[i].item() for k, v in out.items()}


def span_region_occlusion(model, wav, segments, target_idx, sil_intervals, fade_ms=5,
                          baseline="pink_noise") -> dict:  # fmt: skip
    """Mask whole regions. `target`, `silence` and `other_speech` partition the utterance;
    `near100` is everything within 100 ms of the target; `outside` everything but the target."""
    s = segments[target_idx]
    target, whole = [(s.t_start, s.t_end)], [(0.0, len(wav) / SR)]
    outside = subtract_intervals(whole, target)
    silence = subtract_intervals(sil_intervals, target)
    regions = {
        "target": target,
        "near100": subtract_intervals(
            [(max(0.0, s.t_start - 0.1), min(whole[0][1], s.t_end + 0.1))], target
        ),
        "other_speech": subtract_intervals(outside, silence),
        "silence": silence,
        "outside": outside,
    }
    present = [k for k, v in regions.items() if v]
    batch = [np.asarray(wav, np.float32)]
    batch += [mask_intervals(wav, regions[k], baseline, fade_ms) for k in present]
    out = model.predict_batch(np.stack(batch), segments, target_idx)
    result: dict = {"orig": _row(out, 0), **dict.fromkeys(regions)}
    for i, k in enumerate(present, start=1):
        r = _row(out, i)
        result[k] = {
            **r,
            "seconds": sum(b - a for a, b in regions[k]),
            "d_logit": result["orig"]["logit"] - r["logit"],
            "d_p": result["orig"]["p_error"] - r["p_error"],
        }
    return result


def _soft_band(x: np.ndarray, lo: float, hi: float, half: float) -> np.ndarray:
    """1 in [lo, hi], raised-cosine edges of +-half around lo and hi (none at the grid ends)."""

    def rise(edge):
        return 0.5 - 0.5 * np.cos(np.pi * np.clip((x - edge + half) / (2 * half), 0, 1))

    up = np.ones_like(x) if lo <= x[0] else rise(lo)
    down = np.zeros_like(x) if hi >= x[-1] else rise(hi)
    return up - down


def spectrogram_tf_occlusion(model, wav, segments, target_idx, n_fft=512, hop_length=160,
                             freq_bands=FREQ_BANDS, time_bins=20,
                             baseline="pink_noise") -> dict:  # fmt: skip
    """Replace one band x time cell of the STFT by the baseline's STFT (soft edges).

    The ISTFT is linear, so the cell is applied as wav + ISTFT(mask * (baseline - wav)): the
    audio away from the cell is untouched and an empty mask returns the input exactly."""
    n = len(wav)
    x = torch.from_numpy(np.array(wav, np.float32))
    window = torch.hann_window(n_fft)
    diff = torch.from_numpy(baseline_wave(n, baseline)) - x
    spec = torch.stft(diff, n_fft, hop_length, window=window, return_complex=True)
    freqs = np.arange(spec.shape[0]) * SR / n_fft
    times = np.arange(spec.shape[1]) * hop_length / SR
    edges = np.linspace(0, n / SR, time_bins + 1)
    f_masks = [_soft_band(freqs, lo, hi, 2 * SR / n_fft) for lo, hi in freq_bands]
    # an STFT frame may sit after the last sample: the last edge must count as the grid end
    t_masks = [
        _soft_band(times, a, b if i < time_bins - 1 else np.inf, hop_length / SR)
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True))
    ]
    batch = [x.numpy()]
    for fm in f_masks:
        cells = torch.from_numpy(np.stack([np.outer(fm, tm) for tm in t_masks])).float() * spec
        delta = torch.istft(cells, n_fft, hop_length, window=window, length=n)
        batch.extend((x + delta).numpy())
    out = model.predict_batch(np.stack(batch), segments, target_idx)
    shape = (len(freq_bands), time_bins)
    return {
        "delta_logit": (out["logit"][0] - out["logit"][1:]).reshape(shape),
        "delta_p": (out["p_error"][0] - out["p_error"][1:]).reshape(shape),
        "time_edges": edges,
        "freq_bands": [tuple(b) for b in freq_bands],
    }


# ---------------------------------------------------------------------- silence swap
def _loop_noise(donor: np.ndarray, n: int, fade_ms: float) -> np.ndarray:
    """Donor cropped to n samples, or looped with equal-power crossfaded joins."""
    donor = np.asarray(donor, np.float32)
    if len(donor) >= n:
        return donor[:n].copy()
    f = min(round(fade_ms * SR / 1000), len(donor) // 2)
    phase = np.pi / 2 * (np.arange(f) + 0.5) / max(f, 1)
    step = len(donor) - f
    piece = donor.copy()
    piece[:f] *= np.sin(phase)
    piece[step:] *= np.cos(phase)
    out = np.zeros(n + len(donor), np.float32)
    for a in range(0, n, step):
        out[a : a + len(donor)] += piece
    out[:f] = donor[:f]  # nothing precedes the first copy: no fade-in
    return out[:n]


def silence_swap_waves(wav, segments, sil_intervals, donor_noise_wav=None, target_snr_db=None,
                       fade_ms=5) -> np.ndarray:  # fmt: skip
    """Replace the sil/sp audio by donor noise (None = digital zero); speech stays bit-identical.

    target_snr_db scales the inserted noise so that speech RMS / noise RMS has that value."""
    n = len(wav)
    speech = [(s.t_start, s.t_end) for s in segments]
    w = _mask_weight(n, subtract_intervals(sil_intervals, speech), fade_ms)
    if donor_noise_wav is None:
        noise = np.zeros(n, np.float32)
    else:
        noise = _loop_noise(donor_noise_wav, n, fade_ms)
        if target_snr_db is not None and (w > 0).any():
            in_speech = _mask_weight(n, speech, 0) > 0
            speech_rms = np.sqrt(np.mean(np.asarray(wav, np.float64)[in_speech] ** 2))
            noise_rms = np.sqrt(np.mean(noise[w > 0].astype(np.float64) ** 2))
            noise = noise * np.float32(
                speech_rms / 10 ** (target_snr_db / 20) / max(noise_rms, 1e-12)
            )
    return _blend(wav, noise, w)


def counterfactual_silence_swap(
    model, wav, segments, target_idx, sil_intervals, donor_noise_wav,
    target_snr_db=None, fade_ms=5, norm_stats=None,
) -> dict:  # fmt: skip
    """norm_stats = (mean, std) of the original wave switches off the normalisation path."""
    swapped = silence_swap_waves(
        wav, segments, sil_intervals, donor_noise_wav, target_snr_db, fade_ms
    )
    batch = np.stack([np.asarray(wav, np.float32), swapped])
    out = model.predict_batch(batch, segments, target_idx, norm_stats)
    orig, new = _row(out, 0), _row(out, 1)
    return {
        "orig": orig,
        "swapped": new,
        "d_logit": orig["logit"] - new["logit"],
        "d_p": orig["p_error"] - new["p_error"],
    }

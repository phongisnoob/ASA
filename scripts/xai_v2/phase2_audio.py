"""Phone replacement, band attenuation and acoustic measures. Plan: phase_2_plan.md, section 3.

Nothing outside the target phone changes, not even by one bit.
"""

from __future__ import annotations

import numpy as np

from scripts.xai.adapters import SR
from scripts.xai.perturbations import _blend, _mask_weight, _soft_band

FADE_MS = 5.0
N_FFT, WIN, HOP = 512, 400, 80  # Hann window of 25 ms, hop of 5 ms
MAX_STRETCH = 1.5


def samples(t0: float, t1: float, n: int) -> tuple[int, int]:
    return max(0, round(t0 * SR)), min(n, round(t1 * SR))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, float) ** 2))) if len(x) else 0.0


def stretch(x: np.ndarray, n: int, win: int = 320, search: int = 80) -> np.ndarray:
    """x with n samples and its pitch kept: overlap-add of 20 ms pieces, each taken where it fits
    the previous one best (WSOLA). The same length returns x itself."""
    x = np.asarray(x, np.float64)
    if n == len(x):
        return x.copy()
    win = min(win, len(x) // 2 * 2, n // 2 * 2)
    hop = win // 2
    w = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(win) + 0.5) / win)
    pad = np.concatenate([x, np.zeros(win)])
    out, norm = np.zeros(n + 2 * win), np.zeros(n + 2 * win)
    last, previous = len(x) - win, None
    for a in range(0, n, hop):
        ideal = round(a * last / max(n - win, 1))
        if previous is None:
            k = 0
        elif a + win >= n:
            k = last  # end where the original ends
        else:
            wanted = pad[previous + hop : previous + hop + win]
            ks = np.arange(max(0, min(ideal, last) - search), min(last, ideal + search) + 1)
            fit = [pad[i : i + len(wanted)] @ wanted / (np.linalg.norm(pad[i : i + win]) + 1e-9)
                   for i in ks]  # fmt: skip
            k = int(ks[int(np.argmax(fit))])
        out[a : a + win] += w * pad[k : k + win]
        norm[a : a + win] += w
        previous = min(k, last)
    return out[:n] / np.maximum(norm[:n], 1e-3)


def replace_phone(wav: np.ndarray, target: tuple[float, float], donor: np.ndarray,
                  fade_ms: float = FADE_MS) -> np.ndarray:  # fmt: skip
    """`donor` (audio of one phone) in the place of the target: same length, same RMS, crossfades
    of `fade_ms` inside the target."""
    a, b = samples(*target, len(wav))
    if not 1 / MAX_STRETCH - 1e-3 <= (b - a) / max(len(donor), 1) <= MAX_STRETCH + 1e-3:
        raise ValueError("The donor would have to be stretched too much")
    piece = stretch(donor, b - a)
    other = np.zeros(len(wav), np.float32)
    other[a:b] = piece * rms(wav[a:b]) / max(rms(piece), 1e-9)
    return _blend(wav, other, _mask_weight(len(wav), [target], fade_ms))


def join_jump(wav: np.ndarray, target: tuple[float, float], ms: float = 10) -> float:
    """The larger level change in dB across the two ends of the target, 10 ms on either side."""
    n, out = round(ms * SR / 1000), 0.0
    for k in samples(*target, len(wav)):
        if k >= n and k + n <= len(wav):
            levels = [20 * np.log10(rms(x) + 1e-5) for x in (wav[k - n : k], wav[k : k + n])]
            out = max(out, abs(levels[1] - levels[0]))
    return out


# ---- frequency bands -----------------------------------------------------------------------------


def band_edges(n: int = 8, lo: float = 60.0, hi: float = 8000.0) -> np.ndarray:
    """n bands of equal width on the mel scale."""
    mel = np.linspace(2595 * np.log10(1 + lo / 700), 2595 * np.log10(1 + hi / 700), n + 1)
    return 700 * (10 ** (mel / 2595) - 1)


EDGES = band_edges()


def _stft(x: np.ndarray):
    import torch

    t = torch.from_numpy(np.asarray(x, np.float64).copy())
    window = torch.hann_window(WIN, dtype=torch.double)
    return torch.stft(t, N_FFT, HOP, WIN, window, return_complex=True), window


def band_part(
    wav: np.ndarray, where: list[tuple[float, float]], first: int, last: int
) -> np.ndarray:
    """What the intervals hold in bands first..last; zero outside the intervals."""
    import torch

    spec, window = _stft(wav)
    f = np.arange(spec.shape[0]) * SR / N_FFT
    keep = _soft_band(f, EDGES[first] if first else 0.0,
                      EDGES[last + 1] if last < len(EDGES) - 2 else SR, SR / N_FFT)  # fmt: skip
    part = torch.istft(spec * torch.from_numpy(keep)[:, None], N_FFT, HOP, WIN, window,
                       length=len(wav)).numpy()  # fmt: skip
    return part * _mask_weight(len(wav), where, FADE_MS)


def attenuate(wav: np.ndarray, part: np.ndarray, energy: float | None = None) -> np.ndarray:
    """Subtract `part`, or the fraction of it whose sum of squares is `energy`. Samples where the
    part is zero are copied bit for bit."""
    share = 1.0
    if energy is not None:
        have = float(np.sum(part**2))
        if energy > have * (1 + 1e-9):
            raise ValueError("The band has less energy than that")
        share = np.sqrt(energy / max(have, 1e-20))
    out = np.array(wav, np.float32)
    k = part != 0
    out[k] = out[k] - share * part[k]
    return out


def band_levels(wav: np.ndarray, target: tuple[float, float]) -> np.ndarray:
    """Share of every band in the energy of the target, in dB."""
    a, b = samples(*target, len(wav))
    x = np.asarray(wav[a:b], float)
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)), max(1024, len(x)))) ** 2
    f = np.linspace(0, SR / 2, len(power))
    e = np.array(
        [power[(f >= lo) & (f < hi)].sum() for lo, hi in zip(EDGES, EDGES[1:], strict=False)]
    )
    return 10 * np.log10(e / max(e.sum(), 1e-20) + 1e-6)


# ---- acoustic measures ---------------------------------------------------------------------------


def centroid(wav: np.ndarray, target: tuple[float, float]) -> float:
    """Spectral centre of gravity in Hz above 300 Hz (below it voicing dominates)."""
    a, b = samples(*target, len(wav))
    x = np.asarray(wav[a:b], float)
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)), 2048)) ** 2
    f = np.linspace(0, SR / 2, len(power))
    k = f >= 300
    return float((f[k] * power[k]).sum() / max(power[k].sum(), 1e-20))


def formants(wav: np.ndarray, target: tuple[float, float]) -> tuple[float, float] | None:
    """Median F1 and F2 in Hz over the middle half of the phone (Praat, Burg). None unless two
    ceilings, 5000 and 5500 Hz, agree within 10% on both."""
    import parselmouth

    a, b = target
    sound = parselmouth.Sound(np.asarray(wav, float), SR)
    found = []
    for ceiling in (5000, 5500):
        track = sound.to_formant_burg(0.005, 5, ceiling)
        times = np.linspace(a + (b - a) / 4, b - (b - a) / 4, 7)
        v = np.array([[track.get_value_at_time(k, t) for k in (1, 2)] for t in times])
        if np.isnan(v).all(0).any():
            return None
        found.append(np.nanmedian(v, 0))
    if (np.abs(found[0] - found[1]) > 0.1 * found[1]).any():
        return None
    return float(found[1][0]), float(found[1][1])

"""Mono 16 kHz audio loading and resampling."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

AUDIO_PREPROCESSING_SPEC={"decode":"SoundFile PCM normalization to float32 [-1,1]","mono":"arithmetic mean across channels before resampling","resampling":"scipy.signal.resample_poly with default Kaiser window beta=5.0; reduced rational factors","target_sample_rate_hz":16000,"normalization":"per-utterance zero mean, population standard deviation; denominator max(std,1e-7); reject std<1e-6","version":"1.1-shared-canonical-and-inference"}
AUDIO_PREPROCESSING_FINGERPRINT=hashlib.sha256(json.dumps(AUDIO_PREPROCESSING_SPEC,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def preprocess_waveform(samples: np.ndarray, source_rate: int, target_rate: int=16000, *, normalize: bool=True, output_dtype=np.float32, clip: bool=False) -> np.ndarray:
    dtype=np.dtype(output_dtype)
    samples=np.asarray(samples,dtype=dtype)
    if samples.ndim==2:
        samples=samples.mean(axis=1)
    if samples.ndim!=1 or not samples.size or source_rate<=0 or target_rate<=0:
        raise ValueError("audio must be non-empty [T] or [T,C] with positive sample rates")
    if source_rate!=target_rate:
        from scipy.signal import resample_poly
        gcd=math.gcd(source_rate,target_rate)
        samples=resample_poly(samples,target_rate//gcd,source_rate//gcd).astype(dtype)
    if not np.isfinite(samples).all():raise ValueError("Audio contains NaN/Inf")
    if clip:samples=np.clip(samples,-1.0,1.0)
    if not normalize:return samples.astype(dtype,copy=False)
    std=float(samples.std())
    if std<1e-6:raise ValueError("Audio has no usable signal")
    return ((samples-float(samples.mean()))/max(std,1e-7)).astype(dtype)


def load_audio(path: Path, sample_rate: int = 16000) -> tuple[np.ndarray, int]:
    try: import soundfile as sf  # noqa: I001 - optional dependency, imported lazily
    except ImportError as exc: raise RuntimeError("Install soundfile to read WAV inputs") from exc
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    try:processed=preprocess_waveform(audio,sr,sample_rate)
    except ValueError as exc:raise ValueError(f"Invalid audio {path}: {exc}") from exc
    return processed,sample_rate


def load_canonical_audio(path: Path, sample_rate: int = 16000) -> tuple[np.ndarray,int]:
    """Load a canonical M2 WAV; reject format drift before shared normalization."""
    try:import soundfile as sf  # noqa: I001 - optional dependency, imported lazily
    except ImportError as exc:raise RuntimeError("Install soundfile to read WAV inputs") from exc
    info=sf.info(str(path))
    if info.samplerate!=sample_rate or info.channels!=1 or info.format!="WAV":
        raise ValueError(f"Canonical audio must be mono WAV at {sample_rate} Hz: {path} ({info.format}, {info.channels} ch, {info.samplerate} Hz)")
    return load_audio(path,sample_rate)

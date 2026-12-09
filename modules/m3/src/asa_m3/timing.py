"""Wav2Vec2 convolution geometry and shared CTC frame intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConvGeometry:
    stride_samples: int
    receptive_field_samples: int

    @property
    def step_seconds_at_16k(self) -> float:
        return self.stride_samples / 16000

    @property
    def receptive_seconds_at_16k(self) -> float:
        return self.receptive_field_samples / 16000


def convolution_geometry(config) -> ConvGeometry:
    kernels = getattr(config, "conv_kernel", None)
    strides = getattr(config, "conv_stride", None)
    if kernels is None and isinstance(config, dict):
        kernels, strides = config.get("conv_kernel"), config.get("conv_stride")
    if not kernels or not strides or len(kernels) != len(strides):
        raise ValueError("Model config must provide matching conv_kernel and conv_stride lists")
    receptive, jump = 1, 1
    for kernel, stride in zip(kernels, strides, strict=True):
        receptive += (int(kernel) - 1) * jump
        jump *= int(stride)
    return ConvGeometry(jump, receptive)


def convolution_output_length(num_samples: int, config) -> int:
    length = int(num_samples)
    kernels = getattr(config, "conv_kernel", None)
    strides = getattr(config, "conv_stride", None)
    if kernels is None and isinstance(config, dict):
        kernels, strides = config.get("conv_kernel"), config.get("conv_stride")
    for kernel, stride in zip(kernels, strides, strict=True):
        length = (length - int(kernel)) // int(stride) + 1
    return max(0, length)


def frame_intervals(num_frames: int, num_samples: int, sample_rate: int, config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return [start,end] receptive intervals and their centers, clipped to audio."""
    if sample_rate <= 0 or num_samples < 0 or num_frames < 0:
        raise ValueError("Invalid frame timing dimensions")
    geometry = convolution_geometry(config)
    if convolution_output_length(num_samples, config) != num_frames:
        raise ValueError("Hidden-state frame count disagrees with XLS-R convolution output length")
    start_samples = np.arange(num_frames, dtype=np.float64) * geometry.stride_samples
    end_samples = np.minimum(start_samples + geometry.receptive_field_samples, num_samples)
    starts = start_samples / sample_rate
    ends = end_samples / sample_rate
    centers = (starts + ends) / 2.0
    valid = ends > starts
    return starts[valid], ends[valid], centers[valid]

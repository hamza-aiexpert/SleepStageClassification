"""Shape-preserving augmentations for EEG epochs.

Expected input: an array of shape ``(time, channels)``, for example
``(6000, 8)``. Every function returns a new array with the same shape and dtype.
The original notebook applied FFT and rolling operations to the wrong axis for
``(6000, 8)`` inputs, which corrupted the signal. These versions are explicit
about the time axis.
"""
from __future__ import annotations

from typing import Iterable, List

import numpy as np

AugmentationNames = List[str]

AUGMENTATION_NAMES = (
    "noise",
    "scale",
    "timeshift",
    "freqshift",
    "timemask",
    "permute",
)

COMBINED = ("noise", "scale", "timeshift", "freqshift")


def resolve_augmentations(name: str) -> AugmentationNames:
    name = name.lower()
    if name == "none":
        return []
    if name == "combined":
        return list(COMBINED)
    if name not in AUGMENTATION_NAMES:
        choices = ", ".join(AUGMENTATION_NAMES + ("none", "combined"))
        raise ValueError(f"Unknown augmentation {name!r}. Choose one of: {choices}")
    return [name]


def inject_noise(
    sample: np.ndarray, rng: np.random.Generator, sigma: float = 0.05
) -> np.ndarray:
    scale = float(np.std(sample))
    noise = rng.normal(0.0, sigma * max(scale, 1e-6), size=sample.shape)
    return (sample + noise).astype(sample.dtype, copy=False)


def scale_signal(
    sample: np.ndarray, rng: np.random.Generator, max_factor: float = 0.1
) -> np.ndarray:
    factor = float(rng.uniform(1.0 - max_factor, 1.0 + max_factor))
    return (sample * factor).astype(sample.dtype, copy=False)


def time_shift(
    sample: np.ndarray, rng: np.random.Generator, max_shift: int = 200
) -> np.ndarray:
    shift = int(rng.integers(-max_shift, max_shift + 1))
    return np.roll(sample, shift, axis=0)


def frequency_shift(
    sample: np.ndarray, rng: np.random.Generator, max_bins: int = 5
) -> np.ndarray:
    spectrum = np.fft.rfft(sample, axis=0)
    shift = int(rng.integers(-max_bins, max_bins + 1))
    spectrum = np.roll(spectrum, shift, axis=0)
    restored = np.fft.irfft(spectrum, n=sample.shape[0], axis=0)
    return restored.astype(sample.dtype, copy=False)


def time_mask(
    sample: np.ndarray, rng: np.random.Generator, mask_ratio: float = 0.1
) -> np.ndarray:
    n = sample.shape[0]
    width = min(max(1, int(round(n * mask_ratio))), n)
    start = int(rng.integers(0, max(1, n - width + 1)))
    output = sample.copy()
    output[start : start + width] = 0
    return output


def permute_segments(
    sample: np.ndarray, rng: np.random.Generator, num_segments: int = 5
) -> np.ndarray:
    n = sample.shape[0]
    num_segments = max(2, min(num_segments, n))
    boundaries = np.linspace(0, n, num_segments + 1, dtype=int)
    segments = [sample[a:b] for a, b in zip(boundaries[:-1], boundaries[1:])]
    order = rng.permutation(len(segments))
    return np.concatenate([segments[i] for i in order], axis=0).astype(
        sample.dtype, copy=False
    )


_FUNCTIONS = {
    "noise": inject_noise,
    "scale": scale_signal,
    "timeshift": time_shift,
    "freqshift": frequency_shift,
    "timemask": time_mask,
    "permute": permute_segments,
}


def apply_augmentations(
    sample: np.ndarray,
    names: Iterable[str],
    rng: np.random.Generator,
    probability: float = 0.5,
) -> np.ndarray:
    output = sample
    for name in names:
        if rng.random() < probability:
            output = _FUNCTIONS[name](output, rng)
    return output

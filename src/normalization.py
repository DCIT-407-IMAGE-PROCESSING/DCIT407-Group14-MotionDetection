"""Image normalization algorithms implemented in NumPy and OpenCV."""

from __future__ import annotations

import cv2
import numpy as np


def minmax_normalize_custom(
    image: np.ndarray,
    out_min: float = 0.0,
    out_max: float = 1.0,
) -> np.ndarray:
    """Scale pixel intensities linearly to [out_min, out_max] using NumPy."""
    if out_max <= out_min:
        raise ValueError("out_max must be greater than out_min")

    arr = np.asarray(image, dtype=np.float32)
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    if max_val - min_val < 1e-8:
        return np.full(arr.shape, out_min, dtype=np.float32)

    scaled = (arr - min_val) / (max_val - min_val)
    return (scaled * (out_max - out_min) + out_min).astype(np.float32)


def minmax_normalize_opencv(
    image: np.ndarray,
    out_min: float = 0.0,
    out_max: float = 1.0,
) -> np.ndarray:
    """Scale pixel intensities linearly to [out_min, out_max] using OpenCV."""
    if out_max <= out_min:
        raise ValueError("out_max must be greater than out_min")

    arr = np.asarray(image, dtype=np.float32)
    return cv2.normalize(
        arr, None, alpha=out_min, beta=out_max, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F
    )


def zscore_normalize_custom(image: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Standardize pixel intensities to zero mean and unit variance in NumPy."""
    arr = np.asarray(image, dtype=np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < eps:
        return np.zeros(arr.shape, dtype=np.float32)
    return ((arr - mean) / std).astype(np.float32)

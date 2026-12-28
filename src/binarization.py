"""Thresholding and binarization algorithms in NumPy and OpenCV."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert a [0, 1] float or [0, 255] image into uint8 [0, 255]."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Input image cannot be empty")
    if float(np.max(arr)) <= 1.0 and float(np.min(arr)) >= 0.0:
        arr = arr * 255.0
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def threshold_custom(image: np.ndarray, thresh: float = 0.15) -> np.ndarray:
    """Apply fixed binary thresholding in NumPy, returning uint8 {0, 255}."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("threshold_custom expects a 2-D image")
    return np.where(arr >= thresh, np.uint8(255), np.uint8(0))


def otsu_threshold_custom(image: np.ndarray) -> Tuple[int, np.ndarray]:
    """Compute Otsu's optimal global threshold in NumPy and return (thresh, mask)."""
    gray_u8 = _to_uint8(image)
    if gray_u8.ndim != 2:
        raise ValueError("otsu_threshold_custom expects a 2-D image")

    hist = np.bincount(gray_u8.ravel(), minlength=256).astype(np.float64)
    total = float(gray_u8.size)
    probs = hist / total

    omega = np.cumsum(probs)
    mu = np.cumsum(probs * np.arange(256, dtype=np.float64))
    mu_total = mu[-1]

    denom = omega * (1.0 - omega)
    valid = denom > 1e-12
    between_var = np.zeros(256, dtype=np.float64)
    between_var[valid] = ((mu_total * omega[valid] - mu[valid]) ** 2) / denom[valid]

    best_thresh = int(np.argmax(between_var))
    mask = np.where(gray_u8 > best_thresh, np.uint8(255), np.uint8(0))
    return best_thresh, mask


def threshold_opencv(
    image: np.ndarray,
    thresh: int = 38,
    use_otsu: bool = False,
) -> Tuple[float, np.ndarray]:
    """Apply fixed or Otsu thresholding via cv2.threshold."""
    gray_u8 = _to_uint8(image)
    if gray_u8.ndim != 2:
        raise ValueError("threshold_opencv expects a 2-D image")
    mode = cv2.THRESH_BINARY | cv2.THRESH_OTSU if use_otsu else cv2.THRESH_BINARY
    val, mask = cv2.threshold(gray_u8, thresh, 255, mode)
    return float(val), mask

"""Ridge and structural edge enhancement in NumPy and OpenCV."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from src.normalization import minmax_normalize_custom
from src.smoothing import convolve2d_custom


_SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
_SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
_LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)


def sobel_gradients_custom(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute horizontal, vertical, and magnitude Sobel gradients in NumPy."""
    gx = convolve2d_custom(image, _SOBEL_X)
    gy = convolve2d_custom(image, _SOBEL_Y)
    magnitude = np.sqrt(gx ** 2 + gy ** 2).astype(np.float32)
    return gx, gy, magnitude


def enhance_ridges_custom(image: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    """Enhance ridge and boundary structures using Sobel and Laplacian response.

    Args:
        image: 2-D normalized grayscale image in [0, 1].
        alpha: Blending weight for ridge response added to the base image.
    """
    if alpha < 0.0:
        raise ValueError("alpha cannot be negative")

    base = np.asarray(image, dtype=np.float32)
    _, _, grad_mag = sobel_gradients_custom(base)
    lap = np.abs(convolve2d_custom(base, _LAPLACIAN))
    ridge_map = minmax_normalize_custom(0.5 * grad_mag + 0.5 * lap, 0.0, 1.0)
    enhanced = base + alpha * ridge_map
    return np.clip(enhanced, 0.0, 1.0).astype(np.float32)


def enhance_ridges_opencv(image: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    """OpenCV equivalent ridge/edge enhancement using Sobel and Laplacian."""
    if alpha < 0.0:
        raise ValueError("alpha cannot be negative")

    base = np.asarray(image, dtype=np.float32)
    gx = cv2.Sobel(base, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(base, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    lap = np.abs(cv2.Laplacian(base, cv2.CV_32F, ksize=3))
    ridge_map = cv2.normalize(
        0.5 * grad_mag + 0.5 * lap, None, 0.0, 1.0, cv2.NORM_MINMAX, dtype=cv2.CV_32F
    )
    return np.clip(base + alpha * ridge_map, 0.0, 1.0).astype(np.float32)

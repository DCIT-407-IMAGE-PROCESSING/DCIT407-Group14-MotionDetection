"""Image smoothing and noise reduction in NumPy and OpenCV."""

from __future__ import annotations

import cv2
import numpy as np


def gaussian_kernel_2d(ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Build a normalized 2-D Gaussian kernel from first principles."""
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd integer")
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    radius = ksize // 2
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def convolve2d_custom(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply 2-D spatial filtering using edge padding and NumPy shifts."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("convolve2d_custom expects a 2-D grayscale image")
    ker = np.asarray(kernel, dtype=np.float32)
    if ker.ndim != 2 or ker.shape[0] % 2 == 0 or ker.shape[1] % 2 == 0:
        raise ValueError("kernel must be a 2-D array with odd dimensions")

    kh, kw = ker.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(arr, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
    height, width = arr.shape
    output = np.zeros((height, width), dtype=np.float32)

    for dy in range(kh):
        for dx in range(kw):
            weight = float(ker[dy, dx])
            if weight != 0.0:
                output += weight * padded[dy : dy + height, dx : dx + width]
    return output


def gaussian_smooth_custom(
    image: np.ndarray,
    ksize: int = 5,
    sigma: float = 1.0,
) -> np.ndarray:
    """Smooth a 2-D image with a custom NumPy Gaussian filter."""
    kernel = gaussian_kernel_2d(ksize=ksize, sigma=sigma)
    return convolve2d_custom(image, kernel)


def gaussian_smooth_opencv(
    image: np.ndarray,
    ksize: int = 5,
    sigma: float = 1.0,
) -> np.ndarray:
    """Smooth an image using cv2.GaussianBlur for comparison."""
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd integer")
    arr = np.asarray(image, dtype=np.float32)
    return cv2.GaussianBlur(arr, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

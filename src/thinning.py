"""Morphological operations and Zhang-Suen thinning in NumPy and OpenCV."""

from __future__ import annotations

import cv2
import numpy as np


def _as_binary_bool(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError("Expected a 2-D binary mask")
    return arr != 0


def _sliding_window_reduce(
    binary: np.ndarray,
    ksize: int,
    reduce_all: bool,
) -> np.ndarray:
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd integer")
    pad = ksize // 2
    padded = np.pad(binary, pad_width=pad, mode="constant", constant_values=False)
    height, width = binary.shape
    result = np.ones((height, width), dtype=bool) if reduce_all else np.zeros((height, width), dtype=bool)

    for dy in range(ksize):
        for dx in range(ksize):
            shifted = padded[dy : dy + height, dx : dx + width]
            if reduce_all:
                result &= shifted
            else:
                result |= shifted
    return np.where(result, np.uint8(255), np.uint8(0))


def erode_custom(mask: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Binary erosion with a square structuring element in NumPy."""
    return _sliding_window_reduce(_as_binary_bool(mask), ksize=ksize, reduce_all=True)


def dilate_custom(mask: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Binary dilation with a square structuring element in NumPy."""
    return _sliding_window_reduce(_as_binary_bool(mask), ksize=ksize, reduce_all=False)


def morph_open_custom(mask: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Binary morphological opening (erosion followed by dilation) in NumPy."""
    return dilate_custom(erode_custom(mask, ksize=ksize), ksize=ksize)


def morph_close_custom(mask: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Binary morphological closing (dilation followed by erosion) in NumPy."""
    return erode_custom(dilate_custom(mask, ksize=ksize), ksize=ksize)


def morph_opencv(
    mask: np.ndarray,
    operation: str = "open",
    ksize: int = 3,
) -> np.ndarray:
    """OpenCV morphological operation ('erode', 'dilate', 'open', 'close')."""
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd integer")
    binary_u8 = np.where(_as_binary_bool(mask), np.uint8(255), np.uint8(0))
    kernel = np.ones((ksize, ksize), dtype=np.uint8)
    ops = {
        "erode": cv2.MORPH_ERODE,
        "dilate": cv2.MORPH_DILATE,
        "open": cv2.MORPH_OPEN,
        "close": cv2.MORPH_CLOSE,
    }
    if operation not in ops:
        raise ValueError(f"Unsupported operation '{operation}'. Choose from {tuple(ops)}")
    return cv2.morphologyEx(binary_u8, ops[operation], kernel)


def zhang_suen_thinning_custom(mask: np.ndarray, max_iters: int = 100) -> np.ndarray:
    """Thin foreground regions to 1-pixel skeletons using Zhang-Suen in NumPy."""
    img = _as_binary_bool(mask).astype(np.uint8)
    padded = np.pad(img, pad_width=1, mode="constant", constant_values=0)

    for _ in range(max_iters):
        changed = False
        for step in (0, 1):
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            center = padded[1:-1, 1:-1]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )

            cond_a = (center == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1)
            if step == 0:
                cond_b = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond_b = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)

            to_delete = cond_a & cond_b
            if np.any(to_delete):
                center[to_delete] = 0
                changed = True

        if not changed:
            break

    return np.where(padded[1:-1, 1:-1] > 0, np.uint8(255), np.uint8(0))

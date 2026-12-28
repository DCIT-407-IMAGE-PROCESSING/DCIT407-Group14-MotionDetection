"""Motion extraction via frame differencing and background subtraction."""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np


def frame_difference_custom(current: np.ndarray, previous: np.ndarray) -> np.ndarray:
    """Compute absolute frame difference |current - previous| using NumPy."""
    curr = np.asarray(current, dtype=np.float32)
    prev = np.asarray(previous, dtype=np.float32)
    if curr.shape != prev.shape:
        raise ValueError(f"Frame shape mismatch: {curr.shape} vs {prev.shape}")
    return np.abs(curr - prev).astype(np.float32)


def frame_difference_opencv(current: np.ndarray, previous: np.ndarray) -> np.ndarray:
    """Compute absolute frame difference using cv2.absdiff."""
    curr = np.asarray(current, dtype=np.float32)
    prev = np.asarray(previous, dtype=np.float32)
    if curr.shape != prev.shape:
        raise ValueError(f"Frame shape mismatch: {curr.shape} vs {prev.shape}")
    return cv2.absdiff(curr, prev)


def build_background_model_custom(
    frames: Iterable[np.ndarray],
    method: str = "median",
) -> np.ndarray:
    """Estimate a static background model from a sequence of frames.

    Args:
        frames: Iterable of 2-D frames with identical shapes.
        method: 'median' (robust to moving objects) or 'mean'.
    """
    stack = np.stack([np.asarray(f, dtype=np.float32) for f in frames], axis=0)
    if stack.size == 0:
        raise ValueError("Cannot build background model from an empty sequence")
    if method == "median":
        return np.median(stack, axis=0).astype(np.float32)
    if method == "mean":
        return np.mean(stack, axis=0).astype(np.float32)
    raise ValueError("method must be 'median' or 'mean'")


def update_running_average(
    background: np.ndarray,
    frame: np.ndarray,
    alpha: float = 0.05,
) -> np.ndarray:
    """Update a running-average background model: B_t = (1 - alpha)*B_{t-1} + alpha*I_t."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0.0 and 1.0")
    bg = np.asarray(background, dtype=np.float32)
    curr = np.asarray(frame, dtype=np.float32)
    return ((1.0 - alpha) * bg + alpha * curr).astype(np.float32)


def background_subtraction_custom(frame: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Compute absolute difference between the current frame and background model."""
    return frame_difference_custom(frame, background)


def background_subtraction_opencv(frame: np.ndarray, background: np.ndarray) -> np.ndarray:
    """OpenCV equivalent background subtraction using cv2.absdiff."""
    return frame_difference_opencv(frame, background)

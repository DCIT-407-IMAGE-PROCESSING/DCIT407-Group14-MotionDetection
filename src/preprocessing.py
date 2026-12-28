"""Preprocessing utilities: frame/dataset loading and grayscale conversion."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def to_grayscale_custom(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR or grayscale image to float32 grayscale in [0, 255].

    Uses ITU-R BT.601 luminance weights: Y = 0.299*R + 0.587*G + 0.114*B.
    """
    arr = np.asarray(frame)
    if arr.ndim == 2:
        return arr.astype(np.float32)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        b = arr[:, :, 0].astype(np.float32)
        g = arr[:, :, 1].astype(np.float32)
        r = arr[:, :, 2].astype(np.float32)
        return 0.114 * b + 0.587 * g + 0.299 * r
    raise ValueError(f"Unsupported frame shape for grayscale conversion: {arr.shape}")


def to_grayscale_opencv(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR or grayscale image to uint8 grayscale using OpenCV."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        return arr.astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return cv2.cvtColor(arr[:, :, :3].astype(np.uint8), cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported frame shape for grayscale conversion: {arr.shape}")


def parse_cdnet_groundtruth(gt_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Parse a CDnet 2014 ground-truth mask into (foreground, valid_mask).

    CDnet 2014 label conventions:
      - 0: static background
      - 50: hard shadow (often treated as background in binary evaluation)
      - 85: outside ROI (ignored in evaluation)
      - 170: unknown motion boundary (ignored in evaluation)
      - 255: moving foreground
    For standard binary masks containing only {0, 1} or {0, 255}, all pixels are valid.
    """
    gt = np.asarray(gt_image)
    if gt.ndim == 3:
        gt = gt[:, :, 0]
    unique_vals = set(np.unique(gt).tolist())
    if unique_vals.issubset({0, 1, 255}):
        foreground = gt > 0
        valid = np.ones_like(foreground, dtype=bool)
        return foreground, valid

    foreground = gt == 255
    valid = (gt != 85) & (gt != 170)
    return foreground, valid


def list_image_files(directory: str | Path) -> list[Path]:
    """Return sorted image file paths inside a directory."""
    folder = Path(directory)
    if not folder.is_dir():
        raise FileNotFoundError(f"Directory not found: {folder}")
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_frame(path: str | Path, grayscale: bool = False) -> np.ndarray:
    """Load an image frame from disk."""
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), flag)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def load_roi_mask(roi_path: Optional[str | Path]) -> Optional[np.ndarray]:
    """Load a boolean region-of-interest mask if a path is provided."""
    if roi_path is None:
        return None
    roi = load_frame(roi_path, grayscale=True)
    return roi > 0


def load_sequence_paths(
    input_dir: str | Path,
    groundtruth_dir: Optional[str | Path] = None,
    limit: Optional[int] = None,
    start_index: int = 0,
) -> Tuple[list[Path], list[Optional[Path]]]:
    """Return aligned lists of input frame paths and optional ground-truth paths."""
    if start_index < 0:
        raise ValueError("start_index cannot be negative")
    input_paths = list_image_files(input_dir)
    end_index = start_index + limit if limit is not None else None
    input_paths = input_paths[start_index:end_index]

    if groundtruth_dir is None:
        return input_paths, [None] * len(input_paths)

    gt_paths = list_image_files(groundtruth_dir)
    gt_slice = gt_paths[start_index:end_index]
    if len(gt_slice) < len(input_paths):
        raise ValueError(
            f"Ground-truth count ({len(gt_slice)}) is smaller than input count ({len(input_paths)})."
        )
    return input_paths, list(gt_slice)

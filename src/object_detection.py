"""Object detection and counting utilities for binary motion masks.

Uses connected-component labeling implemented with NumPy, plus an OpenCV
comparison helper.  The main entry points are:

- detect_objects
- count_objects
- draw_detections
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    """A detected connected region in a binary motion mask."""

    x: int
    y: int
    width: int
    height: int
    area: int

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return self.x, self.y, self.width, self.height


def connected_components_custom(
    binary_mask: np.ndarray,
    connectivity: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Label foreground pixels using flood fill (NumPy first-principles).

    Args:
        binary_mask: 2-D image. Non-zero pixels are foreground.
        connectivity: 4 or 8.

    Returns:
        labels: Integer label image.
        stats: Array with rows [x, y, width, height, area].
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    mask = np.asarray(binary_mask)
    if mask.ndim != 2:
        raise ValueError("binary_mask must be a 2-D array")

    foreground = mask != 0
    height, width = foreground.shape
    labels = np.zeros((height, width), dtype=np.int32)
    next_label = 1
    stats = []

    if connectivity == 4:
        offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    else:
        offsets = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx))

    for start_y in range(height):
        for start_x in range(width):
            if not foreground[start_y, start_x] or labels[start_y, start_x]:
                continue

            queue = deque(((start_y, start_x),))
            labels[start_y, start_x] = next_label
            min_x = max_x = start_x
            min_y = max_y = start_y
            area = 0

            while queue:
                y, x = queue.popleft()
                area += 1
                min_x = min(min_x, x)
                max_x = max(max_x, x)
                min_y = min(min_y, y)
                max_y = max(max_y, y)

                for dy, dx in offsets:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < height and 0 <= nx < width:
                        if foreground[ny, nx] and not labels[ny, nx]:
                            labels[ny, nx] = next_label
                            queue.append((ny, nx))

            stats.append((min_x, min_y, max_x - min_x + 1,
                          max_y - min_y + 1, area))
            next_label += 1

    stats_array = (np.asarray(stats, dtype=np.int32)
                   if stats else np.zeros((0, 5), dtype=np.int32))
    return labels, stats_array

def _validate_area_bounds(min_area, max_area):
    """Validate minimum and maximum object area limits."""

    if min_area <= 0:
        raise ValueError("min_area must be greater than zero")

    if max_area is not None and max_area <= 0:
        raise ValueError("max_area must be greater than zero")

    if max_area is not None and min_area > max_area:
        raise ValueError("min_area cannot be greater than max_area")
def detect_objects(
    binary_mask: np.ndarray,
    min_area: int = 25,
    connectivity: int = 8,
    max_area: Optional[int] = None,
) -> list[Detection]:
    """Detect connected foreground regions and return filtered detections."""
    _validate_area_bounds(min_area, max_area)

    _, stats = connected_components_custom(binary_mask, connectivity)
    detections = []
    for x, y, width, height, area in stats:
        if area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue
        detections.append(Detection(int(x), int(y), int(width), int(height), int(area)))

    return sorted(detections, key=lambda item: (item.y, item.x))


def count_objects(binary_mask: np.ndarray, min_area: int = 25,
                  connectivity: int = 8,
                  max_area: Optional[int] = None) -> int:
    """Return the number of detected objects in a binary motion mask."""
    return len(detect_objects(binary_mask, min_area, connectivity, max_area))


def draw_detections(image: np.ndarray, detections: Iterable[Detection],
                    color: Tuple[int, int, int] = (0, 255, 0),
                    thickness: int = 2) -> np.ndarray:
    """Draw bounding boxes and object numbers on a copy of an image."""
    output = np.ascontiguousarray(image).copy()
    for number, detection in enumerate(detections, start=1):
        x, y, width, height = detection.bbox
        cv2.rectangle(output, (x, y), (x + width - 1, y + height - 1),
                      color, thickness)
        cv2.putText(output, str(number), (x, max(y - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
                    cv2.LINE_AA)
    return output


def opencv_detect_objects(binary_mask: np.ndarray, min_area: int = 25,
                          connectivity: int = 8,
                          max_area: Optional[int] = None) -> list[Detection]:
    """Equivalent detector using cv2.connectedComponentsWithStats."""
    _validate_area_bounds(min_area, max_area)
    mask = np.asarray(binary_mask)
    if mask.ndim != 2:
        raise ValueError("binary_mask must be a 2-D array")

    _count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        (mask != 0).astype(np.uint8), connectivity=connectivity
    )

    detections = []
    for x, y, width, height, area in stats[1:]:
        if area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue
        detections.append(Detection(int(x), int(y), int(width), int(height), int(area)))

    
    return sorted(detections, key=lambda item: (item.y, item.x))

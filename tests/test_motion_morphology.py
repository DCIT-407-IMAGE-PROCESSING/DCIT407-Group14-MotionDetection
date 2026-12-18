
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from motion_morphology import (
    erosion,
    dilation,
    morphological_opening
)

def test_erosion_removes_small_noise():
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[2, 2] = 255

    result = erosion(mask)

    assert np.all(result == 0)

def test_dilation_expands_foreground():
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[2, 2] = 255

    result = dilation(mask)

    assert np.count_nonzero(result == 255) == 9

def test_opening_removes_small_noise():
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[2, 2] = 255

    result = morphological_opening(mask)

    assert np.all(result == 0)

def test_opening_preserves_large_region():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[2:5, 2:5] = 255

    result = morphological_opening(mask)

    assert np.array_equal(result, mask)

def test_erosion_rejects_invalid_kernel():
    mask = np.zeros((5, 5), dtype=np.uint8)

    with pytest.raises(ValueError):
        erosion(mask, kernel_size=2)

def test_morphology_rejects_color_images():
    mask = np.zeros((5, 5, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        dilation(mask)

def test_morphology_rejects_non_binary_values():
    mask = np.array([[0, 100], [255, 0]], dtype=np.uint8)

    with pytest.raises(ValueError):
        erosion(mask)
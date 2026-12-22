
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from motion_binarization import binary_threshold


def test_binary_threshold():
    image = np.array(
        [[10, 30], [50, 100]], dtype=np.uint8
    )

    result = binary_threshold(image, threshold=30)

    expected = np.array(
        [[0, 255], [255, 255]], dtype=np.uint8
    )

    np.testing.assert_array_equal(result, expected)


def test_binary_threshold_output_type():
    image = np.array([[10, 50]], dtype=np.uint8)

    result = binary_threshold(image)

    assert result.dtype == np.uint8


def test_binary_threshold_identifies_background():
    image = np.zeros((3, 3), dtype=np.uint8)

    result = binary_threshold(image)

    assert np.all(result == 0)


def test_binary_threshold_identifies_foreground():
    image = np.full((3, 3), 200, dtype=np.uint8)

    result = binary_threshold(image)

    assert np.all(result == 255)


def test_binary_threshold_rejects_color_images():
    image = np.zeros((3, 3, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        binary_threshold(image)


def test_binary_threshold_invalid_value():
    image = np.zeros((3, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        binary_threshold(image, threshold=300)

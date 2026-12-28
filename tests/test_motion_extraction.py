
import sys
from pathlib import Path

import numpy as np
import pytest

# Make the src directory accessible to Python.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from motion_extraction import (
    frame_differencing,
    background_subtraction,
    adaptive_background_subtraction
)


def test_frame_differencing():
    previous = np.array([[100, 50], [20, 80]], dtype=np.uint8)
    current = np.array([[180, 50], [10, 100]], dtype=np.uint8)

    result = frame_differencing(previous, current)

    expected = np.array([[80, 0], [10, 20]], dtype=np.uint8)

    np.testing.assert_array_equal(result, expected)


def test_frame_differencing_output_type():
    previous = np.zeros((3, 3), dtype=np.uint8)
    current = np.ones((3, 3), dtype=np.uint8) * 100

    result = frame_differencing(previous, current)

    assert result.dtype == np.uint8


def test_frame_differencing_identical_frames():
    frame = np.array([[50, 100], [150, 200]], dtype=np.uint8)

    result = frame_differencing(frame, frame)

    assert np.all(result == 0)


def test_frame_differencing_different_dimensions():
    previous = np.zeros((3, 3), dtype=np.uint8)
    current = np.zeros((4, 4), dtype=np.uint8)

    with pytest.raises(ValueError):
        frame_differencing(previous, current)


def test_frame_differencing_rejects_color_images():
    previous = np.zeros((3, 3, 3), dtype=np.uint8)
    current = np.zeros((3, 3, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        frame_differencing(previous, current)


def test_background_subtraction():
    background = np.array([[100, 50], [20, 80]], dtype=np.uint8)
    current = np.array([[180, 50], [10, 100]], dtype=np.uint8)

    result = background_subtraction(current, background)

    expected = np.array([[80, 0], [10, 20]], dtype=np.uint8)

    np.testing.assert_array_equal(result, expected)


def test_adaptive_background_subtraction():
    current = np.array([[180, 50], [10, 100]], dtype=np.uint8)
    background = np.array([[100, 50], [20, 80]], dtype=np.uint8)

    difference, updated_background = adaptive_background_subtraction(
        current, background, alpha=0.05
    )

    expected_difference = np.array(
        [[80, 0], [10, 20]], dtype=np.uint8
    )

    expected_background = np.array(
        [[104, 50], [19.5, 81]], dtype=np.float32
    )

    np.testing.assert_array_equal(difference, expected_difference)
    np.testing.assert_allclose(updated_background, expected_background)


def test_adaptive_background_invalid_alpha():
    current = np.zeros((3, 3), dtype=np.uint8)
    background = np.zeros((3, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        adaptive_background_subtraction(
            current, background, alpha=0
        )


def test_adaptive_background_rejects_different_dimensions():
    current = np.zeros((3, 3), dtype=np.uint8)
    background = np.zeros((4, 4), dtype=np.uint8)

    with pytest.raises(ValueError):
        adaptive_background_subtraction(current, background)


def test_adaptive_background_updates_correctly():
    current = np.full((2, 2), 200, dtype=np.uint8)
    background = np.full((2, 2), 100, dtype=np.uint8)

    _, updated = adaptive_background_subtraction(
        current, background, alpha=0.2
    )

    assert np.allclose(updated, 120.0)

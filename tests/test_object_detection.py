import cv2
import numpy as np
import pytest

from src.object_detection import (
    connected_components_custom,
    count_objects,
    detect_objects,
    draw_detections,
    opencv_detect_objects,
)


def test_single_component():
    mask = [[0, 0, 0, 0],
            [0, 1, 1, 0],
            [0, 1, 1, 0],
            [0, 0, 0, 0]]
    detections = detect_objects(mask, min_area=1)
    assert len(detections) == 1
    assert detections[0].bbox == (1, 1, 2, 2)
    assert detections[0].area == 4


def test_two_separate_components():
    mask = [[1, 0, 0, 1],
            [1, 0, 0, 1]]
    assert count_objects(mask, min_area=1) == 2


def test_min_area_filter():
    mask = [[1, 0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1, 1]]
    assert count_objects(mask, min_area=3) == 1


def test_invalid_connectivity():
    with pytest.raises(ValueError):
        connected_components_custom([[1]], connectivity=6)


def test_diagonal_pixels_depend_on_connectivity():
    mask = np.eye(3, dtype=np.uint8)
    assert count_objects(mask, min_area=1, connectivity=4) == 3
    assert count_objects(mask, min_area=1, connectivity=8) == 1


def test_empty_mask_has_no_components():
    labels, stats = connected_components_custom(np.zeros((3, 5), dtype=np.uint8))
    assert labels.shape == (3, 5)
    assert np.count_nonzero(labels) == 0
    assert stats.shape == (0, 5)
    assert detect_objects(np.zeros((3, 5)), min_area=1) == []


def test_border_touching_component_has_correct_box():
    mask = np.zeros((4, 5), dtype=np.uint8)
    mask[0:2, 3:5] = 1
    detections = detect_objects(mask, min_area=1)
    assert detections[0].bbox == (3, 0, 2, 2)
    assert detections[0].area == 4


def test_max_area_filter():
    mask = np.array([[1, 1, 0, 1], [1, 1, 0, 0]], dtype=np.uint8)
    assert count_objects(mask, min_area=1, max_area=1) == 1
    assert count_objects(mask, min_area=1, max_area=4) == 2


@pytest.mark.parametrize("min_area, max_area", [(-1, None), (0, -1), (3, 2)])
def test_invalid_area_bounds(min_area, max_area):
    with pytest.raises(ValueError):
        detect_objects([[1]], min_area=min_area, max_area=max_area)
    with pytest.raises(ValueError):
        opencv_detect_objects([[1]], min_area=min_area, max_area=max_area)


@pytest.mark.parametrize("connectivity", [4, 8])
def test_custom_detector_matches_opencv(connectivity):
    rng = np.random.default_rng(407)
    mask = (rng.random((32, 37)) > 0.78).astype(np.uint8)
    expected = opencv_detect_objects(mask, min_area=2, max_area=40,
                                      connectivity=connectivity)
    actual = detect_objects(mask, min_area=2, max_area=40,
                             connectivity=connectivity)
    assert actual == expected


def test_custom_labels_and_stats_are_consistent():
    mask = np.array([[1, 0, 0, 1], [1, 1, 0, 1]], dtype=np.uint8)
    labels, stats = connected_components_custom(mask, connectivity=4)
    assert stats.tolist() == [[0, 0, 2, 2, 3], [3, 0, 1, 2, 2]]
    for label, (_, _, _, _, area) in enumerate(stats, start=1):
        assert int(np.count_nonzero(labels == label)) == int(area)


def test_draw_detections_does_not_mutate_input():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    original = image.copy()
    detections = detect_objects(np.pad(np.ones((3, 3), dtype=np.uint8), 5),
                                min_area=1)
    output = draw_detections(image, detections)
    assert np.array_equal(image, original)
    assert output.shape == image.shape
    assert np.count_nonzero(output) > 0


def test_draw_detections_uses_expected_rectangle_color():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    detection = detect_objects(np.eye(8, dtype=np.uint8), min_area=1,
                               connectivity=4)[0]
    output = draw_detections(image, [detection], color=(1, 2, 3), thickness=1)
    assert tuple(output[detection.y, detection.x]) == (1, 2, 3)


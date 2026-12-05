from src.object_detection import (
    connected_components_custom,
    count_objects,
    detect_objects,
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
    import pytest
    with pytest.raises(ValueError):
        connected_components_custom([[1]], connectivity=6)

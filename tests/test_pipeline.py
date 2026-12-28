import numpy as np
import pytest

from main import generate_synthetic_sequence, run_pipeline
from src.binarization import otsu_threshold_custom, threshold_custom, threshold_opencv
from src.evaluation import evaluate_mask
from src.motion_extraction import (
    background_subtraction_custom,
    build_background_model_custom,
    frame_difference_custom,
    frame_difference_opencv,
)
from src.normalization import (
    minmax_normalize_custom,
    minmax_normalize_opencv,
    zscore_normalize_custom,
)
from src.preprocessing import parse_cdnet_groundtruth, to_grayscale_custom, to_grayscale_opencv
from src.ridge_enhancement import enhance_ridges_custom, enhance_ridges_opencv
from src.smoothing import gaussian_kernel_2d, gaussian_smooth_custom, gaussian_smooth_opencv
from src.thinning import (
    dilate_custom,
    erode_custom,
    morph_open_custom,
    morph_opencv,
    zhang_suen_thinning_custom,
)


def test_grayscale_custom_matches_opencv():
    rng = np.random.default_rng(42)
    bgr = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    custom = to_grayscale_custom(bgr)
    opencv = to_grayscale_opencv(bgr).astype(np.float32)
    assert custom.shape == (16, 16)
    assert np.allclose(custom, opencv, atol=1.0)


def test_normalization_custom_matches_opencv():
    img = np.array([[10, 20], [30, 50]], dtype=np.float32)
    custom = minmax_normalize_custom(img, 0.0, 1.0)
    opencv = minmax_normalize_opencv(img, 0.0, 1.0)
    assert np.allclose(custom, opencv, atol=1e-5)
    assert np.isclose(zscore_normalize_custom(img).mean(), 0.0, atol=1e-5)


def test_gaussian_smoothing_custom_close_to_opencv():
    kernel = gaussian_kernel_2d(ksize=5, sigma=1.0)
    assert np.isclose(kernel.sum(), 1.0, atol=1e-5)

    img = np.zeros((15, 15), dtype=np.float32)
    img[7, 7] = 1.0
    custom = gaussian_smooth_custom(img, ksize=5, sigma=1.0)
    opencv = gaussian_smooth_opencv(img, ksize=5, sigma=1.0)
    assert np.allclose(custom, opencv, atol=1e-3)


def test_ridge_enhancement_bounds():
    img = np.linspace(0.0, 1.0, 100, dtype=np.float32).reshape(10, 10)
    custom = enhance_ridges_custom(img, alpha=0.25)
    opencv = enhance_ridges_opencv(img, alpha=0.25)
    assert custom.shape == img.shape == opencv.shape
    assert 0.0 <= float(custom.min()) <= float(custom.max()) <= 1.0


def test_motion_extraction_custom_matches_opencv():
    prev = np.zeros((8, 8), dtype=np.float32)
    curr = np.zeros((8, 8), dtype=np.float32)
    curr[2:5, 2:5] = 0.8

    diff_c = frame_difference_custom(curr, prev)
    diff_cv = frame_difference_opencv(curr, prev)
    assert np.allclose(diff_c, diff_cv)

    bg = build_background_model_custom([prev, prev, curr], method="median")
    sub_c = background_subtraction_custom(curr, bg)
    assert float(sub_c[3, 3]) == pytest.approx(0.8)


def test_binarization_fixed_and_otsu():
    img = np.array([[0.1, 0.1], [0.8, 0.9]], dtype=np.float32)
    fixed = threshold_custom(img, thresh=0.5)
    assert fixed.tolist() == [[0, 0], [255, 255]]

    otsu_t, otsu_mask = otsu_threshold_custom(img)
    cv_t, cv_mask = threshold_opencv(img, use_otsu=True)
    assert abs(otsu_t - cv_t) <= 5
    assert np.array_equal(otsu_mask, cv_mask)


def test_morphology_and_thinning():
    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[2:7, 2:7] = 255
    mask[0, 0] = 255  # isolated noise pixel

    opened_custom = morph_open_custom(mask, ksize=3)
    opened_cv = morph_opencv(mask, operation="open", ksize=3)
    assert opened_custom[0, 0] == 0
    assert np.array_equal(opened_custom, opened_cv)
    assert np.array_equal(
        dilate_custom(erode_custom(mask, ksize=3), ksize=3), opened_custom
    )

    thinned = zhang_suen_thinning_custom(opened_custom)
    assert 0 < int(np.sum(thinned > 0)) < int(np.sum(opened_custom > 0))


def test_cdnet_evaluation_ignores_unknown_labels():
    pred = np.array([[255, 0], [255, 0]], dtype=np.uint8)
    gt = np.array([[255, 85], [0, 170]], dtype=np.uint8)
    fg, valid = parse_cdnet_groundtruth(gt)
    assert fg.tolist() == [[True, False], [False, False]]
    assert valid.tolist() == [[True, False], [True, False]]

    metrics = evaluate_mask(pred, gt)
    assert metrics.tp == 1
    assert metrics.fp == 1
    assert metrics.fn == 0
    assert metrics.tn == 0
    assert metrics.iou == pytest.approx(0.5)


def test_end_to_end_synthetic_pipeline():
    frames, gt_masks = generate_synthetic_sequence(num_frames=6)
    results = run_pipeline(
        frames,
        groundtruths=gt_masks,
        motion_method="background",
        threshold_value=0.15,
        min_area=50,
        apply_thinning=True,
    )
    assert len(results) == 6
    assert len(results[3].detections) == 2
    assert results[3].thinned_mask is not None
    assert results[3].metrics is not None
    assert results[3].metrics.f1 > 0.85


def test_load_sequence_paths_start_index(tmp_path):
    import cv2

    input_dir = tmp_path / "input"
    gt_dir = tmp_path / "groundtruth"
    input_dir.mkdir()
    gt_dir.mkdir()
    img = np.zeros((4, 4), dtype=np.uint8)
    for idx in range(5):
        cv2.imwrite(str(input_dir / f"in{idx:03d}.png"), img)
        cv2.imwrite(str(gt_dir / f"gt{idx:03d}.png"), img)

    from src.preprocessing import load_sequence_paths

    in_paths, gt_paths = load_sequence_paths(input_dir, gt_dir, limit=2, start_index=2)
    assert [p.name for p in in_paths] == ["in002.png", "in003.png"]
    assert [p.name for p in gt_paths] == ["gt002.png", "gt003.png"]

import cv2
import numpy as np
import pytest

from app import SAMPLE_DATASETS, _load_sample_pair, analyze_frame_pair, decode_uploaded_image
from main import generate_synthetic_sequence


def test_decode_uploaded_image_roundtrip():
    img = np.zeros((16, 20, 3), dtype=np.uint8)
    img[4:10, 6:14] = (50, 180, 220)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    decoded = decode_uploaded_image(buf.tobytes(), grayscale=False)
    assert decoded.shape == (16, 20, 3)
    assert np.array_equal(decoded, img)


def test_decode_invalid_bytes_raises():
    with pytest.raises(ValueError):
        decode_uploaded_image(b"not-an-image")


def test_analyze_frame_pair_basic_and_final():
    frames, masks = generate_synthetic_sequence(num_frames=5)
    ref = np.full_like(frames[0], 60)
    ref[45:75, :, :] = 90
    curr = frames[3]
    gt = masks[3]

    basic = analyze_frame_pair(
        ref, curr, groundtruth_mask=gt,
        use_smoothing=False, ridge_alpha=0.0, use_morphology=False, apply_thinning=False, min_area=40
    )
    final = analyze_frame_pair(
        ref, curr, groundtruth_mask=gt,
        use_smoothing=True, ridge_alpha=0.25, use_morphology=True, apply_thinning=True, min_area=40
    )

    assert len(basic.detections) >= 1
    assert len(final.detections) == 2
    assert final.thinned_mask is not None
    assert final.metrics is not None
    assert final.metrics.f1 > 0.80


def test_analyze_frame_pair_resizes_mismatched_reference():
    ref = np.zeros((60, 80, 3), dtype=np.uint8)
    curr = np.zeros((120, 160, 3), dtype=np.uint8)
    curr[30:60, 40:80] = 220
    out = analyze_frame_pair(ref, curr, min_area=50, apply_thinning=False)
    assert len(out.detections) == 1
    assert out.annotated_bgr.shape == (120, 160, 3)


@pytest.mark.parametrize("dataset_key", list(SAMPLE_DATASETS))
def test_load_sample_pair_returns_valid_frames(dataset_key):
    ref, curr, _gt, label = _load_sample_pair(dataset_key=dataset_key)
    assert ref.ndim == 3 and curr.ndim == 3
    assert ref.shape == curr.shape
    assert label

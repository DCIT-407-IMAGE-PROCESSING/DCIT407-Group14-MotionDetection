import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import (
    SAMPLE_DATASETS,
    _load_sample_pair,
    analyze_frame_pair,
    api,
    decode_uploaded_image,
)
from main import generate_synthetic_sequence


client = TestClient(api)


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


def test_web_ui_and_datasets_endpoints():
    home = client.get("/")
    assert home.status_code == 200
    assert "Surveillance Motion Detection Studio" in home.text

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    ds = client.get("/api/datasets")
    assert ds.status_code == 200
    body = ds.json()["datasets"]
    assert {"highway", "office", "shade", "pedestrians", "busstation", "pets2006"}.issubset(body)


@pytest.mark.parametrize("dataset_key", ["highway", "office", "shade", "pedestrians", "busstation", "pets2006"])
def test_analyze_sample_endpoint(dataset_key):
    res = client.post(
        "/api/analyze-sample",
        json={"dataset": dataset_key, "threshold_value": 0.10, "ridge_alpha": 0.25},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["images"]["final_annotated"].startswith("data:image/png;base64,")
    assert "object_count" in payload["final"]


def test_analyze_upload_endpoint():
    frames, masks = generate_synthetic_sequence(num_frames=5)
    ref = np.full_like(frames[0], 60)
    ref[45:75, :, :] = 90
    _, ref_buf = cv2.imencode(".png", ref)
    _, curr_buf = cv2.imencode(".png", frames[3])
    _, gt_buf = cv2.imencode(".png", masks[3])

    res = client.post(
        "/api/analyze-upload",
        files={
            "reference": ("ref.png", ref_buf.tobytes(), "image/png"),
            "current": ("curr.png", curr_buf.tobytes(), "image/png"),
            "groundtruth": ("gt.png", gt_buf.tobytes(), "image/png"),
        },
        data={"threshold_value": "0.10", "ridge_alpha": "0.25", "min_area": "40"},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["has_groundtruth"] is True
    assert payload["final"]["object_count"] == 2

    bad = client.post(
        "/api/analyze-upload",
        files={
            "reference": ("bad.png", b"not-an-image", "image/png"),
            "current": ("curr.png", curr_buf.tobytes(), "image/png"),
        },
    )
    assert bad.status_code == 400


def test_illumination_compensation_handles_exposure_shift():
    ref = np.full((80, 80, 3), 100, dtype=np.uint8)
    curr = np.full((80, 80, 3), 130, dtype=np.uint8)  # +30% camera exposure drift
    curr[25:55, 25:55] = 240  # single moving object

    uncompensated = analyze_frame_pair(ref, curr, normalize_illumination=False, min_area=50)
    compensated = analyze_frame_pair(ref, curr, normalize_illumination=True, min_area=50)

    assert len(compensated.detections) == 1
    assert compensated.detections[0].area < 1500
    assert np.sum(uncompensated.cleaned_mask > 0) > np.sum(compensated.cleaned_mask > 0)


def test_analyze_sample_custom_ref_frame():
    res = client.post(
        "/api/analyze-sample",
        json={"dataset": "highway", "ref_frame": 529, "frame_num": 530},
    )
    assert res.status_code == 200
    assert "Ref #529 vs Frame #530" in res.json()["source_label"]

    missing = client.post(
        "/api/analyze-sample",
        json={"dataset": "highway", "ref_frame": 99999, "frame_num": 530},
    )
    assert missing.status_code == 400


def test_chromaticity_shadow_suppression_removes_sunlight_shift():
    ref = np.full((80, 80, 3), (80, 110, 140), dtype=np.uint8)
    # Shifted sunlit stripe (same BGR ratios, brighter) + real colored foreground object
    curr = ref.copy()
    curr[15:25, :, :] = (120, 165, 210)
    curr[40:65, 30:55, :] = (210, 40, 40)

    without_suppression = analyze_frame_pair(
        ref, curr, suppress_shadows=False, normalize_illumination=False, min_area=40
    )
    with_suppression = analyze_frame_pair(
        ref, curr, suppress_shadows=True, normalize_illumination=False, min_area=40
    )

    assert len(without_suppression.detections) == 2
    assert len(with_suppression.detections) == 1
    assert with_suppression.detections[0].y >= 35

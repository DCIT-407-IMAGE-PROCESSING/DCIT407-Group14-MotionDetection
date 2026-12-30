"""Custom FastAPI web studio for DCIT 407 Group 14 Motion Detection."""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from main import generate_synthetic_sequence
from src.binarization import otsu_threshold_custom, threshold_custom
from src.evaluation import EvaluationMetrics, evaluate_mask
from src.motion_extraction import background_subtraction_custom
from src.object_detection import Detection, detect_objects, draw_detections
from src.preprocessing import load_frame, to_grayscale_custom
from src.ridge_enhancement import enhance_ridges_custom
from src.smoothing import gaussian_smooth_custom
from src.thinning import (
    morph_close_custom,
    morph_open_custom,
    zhang_suen_thinning_custom,
)

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"

SAMPLE_DATASETS = {
    "highway": {
        "folder": "highway",
        "title": "CDnet 2014 Highway",
        "description": "Outdoor 2-lane traffic surveillance (320x240)",
        "ref_frame": 470,
        "min_frame": 475,
        "max_frame": 1200,
        "default_frame": 530,
    },
    "office": {
        "folder": "office",
        "title": "CDnet 2014 Office",
        "description": "Indoor office surveillance (360x240)",
        "ref_frame": 570,
        "min_frame": 575,
        "max_frame": 2050,
        "default_frame": 650,
    },
    "shade": {
        "folder": "peopleInShade",
        "title": "CDnet 2014 People in Shade",
        "description": "Outdoor pedestrians in shade/shadow (380x244)",
        "ref_frame": 430,
        "min_frame": 435,
        "max_frame": 1199,
        "default_frame": 750,
    },
    "pedestrians": {
        "folder": "pedestrians",
        "title": "CDnet 2014 Pedestrians",
        "description": "Park walkway pedestrians & cyclist (360x240)",
        "ref_frame": 300,
        "min_frame": 305,
        "max_frame": 1099,
        "default_frame": 450,
    },
    "busstation": {
        "folder": "busStation",
        "title": "CDnet 2014 Bus Station",
        "description": "Outdoor bus station commuters & shadows (360x240)",
        "ref_frame": 295,
        "min_frame": 300,
        "max_frame": 1250,
        "default_frame": 550,
    },
    "pets2006": {
        "folder": "PETS2006",
        "title": "CDnet 2014 PETS2006",
        "description": "Indoor train station concourse surveillance (720x576)",
        "ref_frame": 295,
        "min_frame": 300,
        "max_frame": 1200,
        "default_frame": 650,
    },
}


@dataclass
class AnalysisOutput:
    """All intermediate and final outputs from analyzing a reference/current image pair."""

    normalized_gray: np.ndarray
    smoothed: np.ndarray
    ridge_enhanced: np.ndarray
    motion_score: np.ndarray
    binary_mask: np.ndarray
    cleaned_mask: np.ndarray
    thinned_mask: Optional[np.ndarray]
    detections: list[Detection]
    annotated_bgr: np.ndarray
    metrics: Optional[EvaluationMetrics]
    elapsed_ms: float


class SampleAnalyzeRequest(BaseModel):
    dataset: str = "highway"
    frame_num: Optional[int] = None
    ref_frame: Optional[int] = None
    use_otsu: bool = False
    threshold_value: float = 0.10
    ridge_alpha: float = 0.25
    smooth_ksize: int = 5
    smooth_sigma: float = 1.0
    min_area: int = 50
    apply_thinning: bool = True
    normalize_illumination: bool = True
    suppress_shadows: bool = True


def decode_uploaded_image(file_bytes: bytes, grayscale: bool = False) -> np.ndarray:
    """Decode uploaded image bytes into a BGR or grayscale NumPy array."""
    buffer = np.frombuffer(file_bytes, dtype=np.uint8)
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imdecode(buffer, flag)
    if image is None:
        raise ValueError("Could not decode uploaded image. Use JPG, PNG, or BMP.")
    return image


def resize_to_match(image: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Resize image spatially if its height/width differ from target_shape."""
    th, tw = target_shape[:2]
    if image.shape[:2] == (th, tw):
        return image
    interp = cv2.INTER_NEAREST if image.ndim == 2 else cv2.INTER_LINEAR
    return cv2.resize(image, (tw, th), interpolation=interp)


def _compute_chromaticity_diff(
    reference_bgr: np.ndarray,
    current_bgr: np.ndarray,
    smooth_ksize: int = 5,
    smooth_sigma: float = 1.0,
) -> Optional[np.ndarray]:
    """Compute smoothed normalized-RGB chromaticity difference for shadow suppression."""
    if reference_bgr.ndim != 3 or current_bgr.ndim != 3:
        return None
    if reference_bgr.shape[2] < 3 or current_bgr.shape[2] < 3:
        return None

    ref_f = reference_bgr[:, :, :3].astype(np.float32) / 255.0
    curr_f = current_bgr[:, :, :3].astype(np.float32) / 255.0
    ref_chr = ref_f / (np.sum(ref_f, axis=2, keepdims=True) + 0.08)
    curr_chr = curr_f / (np.sum(curr_f, axis=2, keepdims=True) + 0.08)
    raw_diff = np.max(np.abs(ref_chr - curr_chr), axis=2).astype(np.float32)
    if float(np.max(raw_diff)) <= 0.04:
        return None
    return gaussian_smooth_custom(raw_diff, ksize=smooth_ksize, sigma=smooth_sigma)


def analyze_frame_pair(
    reference_frame: np.ndarray,
    current_frame: np.ndarray,
    groundtruth_mask: Optional[np.ndarray] = None,
    use_smoothing: bool = True,
    smooth_ksize: int = 5,
    smooth_sigma: float = 1.0,
    ridge_alpha: float = 0.25,
    use_otsu: bool = False,
    threshold_value: float = 0.10,
    use_morphology: bool = True,
    apply_thinning: bool = True,
    min_area: int = 50,
    normalize_illumination: bool = True,
    suppress_shadows: bool = True,
) -> AnalysisOutput:
    """Run the configurable motion-detection pipeline on a reference and current frame."""
    t0 = time.perf_counter()

    ref = resize_to_match(reference_frame, current_frame.shape)
    # Scale both frames on a shared [0, 1] intensity range so entering objects do not shift road brightness.
    ref_norm = np.clip(to_grayscale_custom(ref) / 255.0, 0.0, 1.0).astype(np.float32)
    curr_norm = np.clip(to_grayscale_custom(current_frame) / 255.0, 0.0, 1.0).astype(np.float32)

    if normalize_illumination:
        # Match global exposure gain using median pixel ratio so static walls don't trigger under auto-exposure.
        gain = float(np.median((curr_norm + 0.02) / (ref_norm + 0.02)))
        ref_norm = np.clip(ref_norm * gain, 0.0, 1.0).astype(np.float32)

    if use_smoothing:
        ref_proc = gaussian_smooth_custom(ref_norm, ksize=smooth_ksize, sigma=smooth_sigma)
        curr_proc = gaussian_smooth_custom(curr_norm, ksize=smooth_ksize, sigma=smooth_sigma)
    else:
        ref_proc = ref_norm
        curr_proc = curr_norm

    if ridge_alpha > 0.0:
        ref_ridge = enhance_ridges_custom(ref_proc, alpha=ridge_alpha)
        curr_ridge = enhance_ridges_custom(curr_proc, alpha=ridge_alpha)
    else:
        ref_ridge = ref_proc
        curr_ridge = curr_proc

    motion_score = background_subtraction_custom(curr_ridge, ref_ridge)

    if use_otsu:
        _, binary = otsu_threshold_custom(motion_score)
    else:
        binary = threshold_custom(motion_score, thresh=threshold_value)

    cleaned = (
        morph_close_custom(morph_open_custom(binary, ksize=3), ksize=3)
        if use_morphology
        else binary
    )
    if suppress_shadows and not use_otsu:
        chroma_diff = _compute_chromaticity_diff(
            ref, current_frame, smooth_ksize=smooth_ksize, smooth_sigma=smooth_sigma
        )
        if chroma_diff is not None:
            lum_diff = np.abs(curr_proc - ref_proc)
            is_shadow_or_sunlight = (chroma_diff < 0.022) & (lum_diff < 0.30)
            cleaned = np.where(is_shadow_or_sunlight, np.uint8(0), cleaned)
            if use_morphology:
                cleaned = morph_close_custom(morph_open_custom(cleaned, ksize=3), ksize=3)
    thinned = zhang_suen_thinning_custom(cleaned) if apply_thinning else None
    detections = detect_objects(cleaned, min_area=min_area, connectivity=8)

    base_bgr = (
        cv2.cvtColor(current_frame, cv2.COLOR_GRAY2BGR)
        if current_frame.ndim == 2
        else current_frame
    )
    annotated = draw_detections(base_bgr, detections)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    metrics = None
    if groundtruth_mask is not None:
        gt_resized = resize_to_match(groundtruth_mask, cleaned.shape)
        metrics = evaluate_mask(cleaned, gt_resized, elapsed_ms=elapsed_ms)

    return AnalysisOutput(
        normalized_gray=curr_norm,
        smoothed=curr_proc,
        ridge_enhanced=curr_ridge,
        motion_score=motion_score,
        binary_mask=binary,
        cleaned_mask=cleaned,
        thinned_mask=thinned,
        detections=detections,
        annotated_bgr=annotated,
        metrics=metrics,
        elapsed_ms=elapsed_ms,
    )


def _load_sample_pair(
    dataset_key: str = "highway",
    frame_num: Optional[int] = None,
    ref_frame: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], str]:
    if dataset_key not in SAMPLE_DATASETS:
        raise KeyError(f"Unknown sample dataset: {dataset_key}")
    cfg = SAMPLE_DATASETS[dataset_key]
    selected_frame = cfg["default_frame"] if frame_num is None else frame_num
    selected_ref = cfg["ref_frame"] if ref_frame is None else ref_frame
    seq_dir = BASE_DIR / "datasets" / cfg["folder"]
    ref_path = seq_dir / "input" / f"in{selected_ref:06d}.jpg"
    curr_path = seq_dir / "input" / f"in{selected_frame:06d}.jpg"
    gt_path = seq_dir / "groundtruth" / f"gt{selected_frame:06d}.png"

    if ref_path.is_file() and curr_path.is_file():
        ref = load_frame(ref_path)
        curr = load_frame(curr_path)
        gt = load_frame(gt_path, grayscale=True) if gt_path.is_file() else None
        return ref, curr, gt, f"{cfg['title']} · Ref #{selected_ref} vs Frame #{selected_frame}"
    if (seq_dir / "input").is_dir():
        raise ValueError(
            f"Frame #{selected_frame} or Reference #{selected_ref} was not found in {cfg['title']}."
        )

    # Fallback to lightweight tracked sample pairs under samples/ for fresh clones
    sample_dir = BASE_DIR / "samples" / cfg["folder"]
    sample_inputs = sorted((sample_dir / "input").glob("*.jpg")) if (sample_dir / "input").is_dir() else []
    if len(sample_inputs) >= 2:
        s_ref_path, s_curr_path = sample_inputs[0], sample_inputs[-1]
        s_gt_name = s_curr_path.name.replace("in", "gt").replace(".jpg", ".png")
        s_gt_path = sample_dir / "groundtruth" / s_gt_name
        ref = load_frame(s_ref_path)
        curr = load_frame(s_curr_path)
        gt = load_frame(s_gt_path, grayscale=True) if s_gt_path.is_file() else None
        return (
            ref,
            curr,
            gt,
            f"{cfg['title']} (Bundled Sample · {s_ref_path.stem} vs {s_curr_path.stem})",
        )

    frames, masks = generate_synthetic_sequence(num_frames=6)
    ref = np.full_like(frames[0], 60)
    ref[45:75, :, :] = 90
    return ref, frames[3], masks[3], f"{cfg['title']} (Synthetic Fallback — dataset not found locally)"


def _encode_png_data_url(image: np.ndarray) -> str:
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr * 255.0 if float(np.max(arr)) <= 1.0 else arr), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _serialize_metrics(metrics: Optional[EvaluationMetrics]) -> Optional[dict]:
    if metrics is None:
        return None
    return {
        "tp": metrics.tp,
        "fp": metrics.fp,
        "fn": metrics.fn,
        "tn": metrics.tn,
        "iou": round(metrics.iou, 4),
        "precision": round(metrics.precision, 4),
        "recall": round(metrics.recall, 4),
        "f1": round(metrics.f1, 4),
        "accuracy": round(metrics.accuracy, 4),
    }


def _build_comparison_payload(
    ref_frame: np.ndarray,
    curr_frame: np.ndarray,
    gt_mask: Optional[np.ndarray],
    source_label: str,
    use_otsu: bool,
    threshold_value: float,
    ridge_alpha: float,
    smooth_ksize: int,
    smooth_sigma: float,
    min_area: int,
    apply_thinning: bool,
    normalize_illumination: bool = True,
    suppress_shadows: bool = True,
) -> dict:
    if smooth_ksize not in (3, 5, 7):
        raise ValueError("smooth_ksize must be 3, 5, or 7")
    if min_area <= 0:
        raise ValueError("min_area must be greater than zero")

    basic_out = analyze_frame_pair(
        reference_frame=ref_frame,
        current_frame=curr_frame,
        groundtruth_mask=gt_mask,
        use_smoothing=False,
        ridge_alpha=0.0,
        use_otsu=use_otsu,
        threshold_value=threshold_value,
        use_morphology=False,
        apply_thinning=False,
        min_area=min_area,
        normalize_illumination=False,
        suppress_shadows=False,
    )
    final_out = analyze_frame_pair(
        reference_frame=ref_frame,
        current_frame=curr_frame,
        groundtruth_mask=gt_mask,
        use_smoothing=True,
        smooth_ksize=smooth_ksize,
        smooth_sigma=smooth_sigma,
        ridge_alpha=ridge_alpha,
        use_otsu=use_otsu,
        threshold_value=threshold_value,
        use_morphology=True,
        apply_thinning=apply_thinning,
        min_area=min_area,
        normalize_illumination=normalize_illumination,
        suppress_shadows=suppress_shadows,
    )

    stage5_img = final_out.thinned_mask if final_out.thinned_mask is not None else final_out.motion_score
    stage5_label = "5. Zhang-Suen Thinned Skeleton" if final_out.thinned_mask is not None else "5. Motion Score Map"

    return {
        "source_label": source_label,
        "resolution": f"{curr_frame.shape[1]}x{curr_frame.shape[0]}",
        "has_groundtruth": gt_mask is not None,
        "images": {
            "reference": _encode_png_data_url(ref_frame),
            "current": _encode_png_data_url(curr_frame),
            "groundtruth": _encode_png_data_url(gt_mask) if gt_mask is not None else None,
            "smoothed": _encode_png_data_url(final_out.smoothed),
            "ridge": _encode_png_data_url(final_out.ridge_enhanced),
            "stage5": _encode_png_data_url(stage5_img),
            "stage5_label": stage5_label,
            "basic_mask": _encode_png_data_url(basic_out.cleaned_mask),
            "basic_annotated": _encode_png_data_url(basic_out.annotated_bgr),
            "final_mask": _encode_png_data_url(final_out.cleaned_mask),
            "final_annotated": _encode_png_data_url(final_out.annotated_bgr),
        },
        "basic": {
            "object_count": len(basic_out.detections),
            "elapsed_ms": round(basic_out.elapsed_ms, 2),
            "metrics": _serialize_metrics(basic_out.metrics),
        },
        "final": {
            "object_count": len(final_out.detections),
            "elapsed_ms": round(final_out.elapsed_ms, 2),
            "metrics": _serialize_metrics(final_out.metrics),
            "detections": [
                {
                    "id": idx,
                    "x": d.x,
                    "y": d.y,
                    "width": d.width,
                    "height": d.height,
                    "area": d.area,
                }
                for idx, d in enumerate(final_out.detections, start=1)
            ],
        },
    }


api = FastAPI(title="DCIT 407 Motion Detection Studio")
if WEB_DIR.is_dir():
    api.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@api.get("/")
def serve_index() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend assets not found")
    return FileResponse(index_path)


@api.get("/health")
def health_check() -> dict:
    return {"status": "ok"}


@api.get("/api/datasets")
def list_datasets() -> dict:
    datasets = {}
    for key, cfg in SAMPLE_DATASETS.items():
        seq_dir = BASE_DIR / "datasets" / cfg["folder"]
        sample_dir = BASE_DIR / "samples" / cfg["folder"]
        available = (seq_dir / "input").is_dir() or (sample_dir / "input").is_dir()
        datasets[key] = {**cfg, "available": available}
    return {"datasets": datasets}


@api.post("/api/analyze-sample")
def analyze_sample(req: SampleAnalyzeRequest) -> dict:
    if req.dataset not in SAMPLE_DATASETS:
        raise HTTPException(status_code=400, detail=f"Unknown dataset '{req.dataset}'")
    try:
        ref_frame, curr_frame, gt_mask, source_label = _load_sample_pair(
            dataset_key=req.dataset,
            frame_num=req.frame_num,
            ref_frame=req.ref_frame,
        )
        return _build_comparison_payload(
            ref_frame=ref_frame,
            curr_frame=curr_frame,
            gt_mask=gt_mask,
            source_label=source_label,
            use_otsu=req.use_otsu,
            threshold_value=req.threshold_value,
            ridge_alpha=req.ridge_alpha,
            smooth_ksize=req.smooth_ksize,
            smooth_sigma=req.smooth_sigma,
            min_area=req.min_area,
            apply_thinning=req.apply_thinning,
            normalize_illumination=req.normalize_illumination,
            suppress_shadows=req.suppress_shadows,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api.post("/api/analyze-upload")
async def analyze_upload(
    reference: UploadFile = File(...),
    current: UploadFile = File(...),
    groundtruth: Optional[UploadFile] = File(None),
    use_otsu: bool = Form(False),
    threshold_value: float = Form(0.10),
    ridge_alpha: float = Form(0.25),
    smooth_ksize: int = Form(5),
    smooth_sigma: float = Form(1.0),
    min_area: int = Form(50),
    apply_thinning: bool = Form(True),
    normalize_illumination: bool = Form(True),
    suppress_shadows: bool = Form(True),
) -> dict:
    try:
        ref_bytes = await reference.read()
        curr_bytes = await current.read()
        ref_frame = decode_uploaded_image(ref_bytes, grayscale=False)
        curr_frame = decode_uploaded_image(curr_bytes, grayscale=False)
        gt_mask = None
        if groundtruth is not None:
            gt_bytes = await groundtruth.read()
            if gt_bytes:
                gt_mask = decode_uploaded_image(gt_bytes, grayscale=True)

        source_label = f"Uploaded · {reference.filename or 'reference'} vs {current.filename or 'current'}"
        return _build_comparison_payload(
            ref_frame=ref_frame,
            curr_frame=curr_frame,
            gt_mask=gt_mask,
            source_label=source_label,
            use_otsu=use_otsu,
            threshold_value=threshold_value,
            ridge_alpha=ridge_alpha,
            smooth_ksize=smooth_ksize,
            smooth_sigma=smooth_sigma,
            min_area=min_area,
            apply_thinning=apply_thinning,
            normalize_illumination=normalize_illumination,
            suppress_shadows=suppress_shadows,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if __name__ == "__main__":
    uvicorn.run(api, host="127.0.0.1", port=8501)

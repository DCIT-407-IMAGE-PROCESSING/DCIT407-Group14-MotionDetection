"""Interactive Streamlit web demo for DCIT 407 Group 14 Motion Detection."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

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
) -> AnalysisOutput:
    """Run the configurable motion-detection pipeline on a reference and current frame."""
    t0 = time.perf_counter()

    ref = resize_to_match(reference_frame, current_frame.shape)
    # Scale both frames on a shared [0, 1] intensity range so entering objects do not shift road brightness.
    ref_norm = np.clip(to_grayscale_custom(ref) / 255.0, 0.0, 1.0).astype(np.float32)
    curr_norm = np.clip(to_grayscale_custom(current_frame) / 255.0, 0.0, 1.0).astype(np.float32)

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


def _to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


SAMPLE_DATASETS = {
    "CDnet Highway Sample": {
        "folder": "highway",
        "title": "CDnet 2014 Highway",
        "ref_frame": 470,
        "min_frame": 475,
        "max_frame": 1200,
        "default_frame": 530,
    },
    "CDnet Office Sample": {
        "folder": "office",
        "title": "CDnet 2014 Office",
        "ref_frame": 570,
        "min_frame": 575,
        "max_frame": 2050,
        "default_frame": 650,
    },
}


def _load_sample_pair(
    dataset_key: str = "CDnet Highway Sample",
    frame_num: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], str]:
    cfg = SAMPLE_DATASETS[dataset_key]
    selected_frame = cfg["default_frame"] if frame_num is None else frame_num
    seq_dir = Path(__file__).resolve().parent / "datasets" / cfg["folder"]
    ref_path = seq_dir / "input" / f"in{cfg['ref_frame']:06d}.jpg"
    curr_path = seq_dir / "input" / f"in{selected_frame:06d}.jpg"
    gt_path = seq_dir / "groundtruth" / f"gt{selected_frame:06d}.png"

    if ref_path.is_file() and curr_path.is_file():
        ref = load_frame(ref_path)
        curr = load_frame(curr_path)
        gt = load_frame(gt_path, grayscale=True) if gt_path.is_file() else None
        return ref, curr, gt, f"{cfg['title']} (Ref #{cfg['ref_frame']} vs Frame #{selected_frame})"

    frames, masks = generate_synthetic_sequence(num_frames=6)
    return frames[0], frames[3], masks[3], "Synthetic Traffic Demo (no local dataset found)"


def run_streamlit_app() -> None:
    import pandas as pd
    import streamlit as st

    st.set_page_config(
        page_title="DCIT 407 Motion Detection Demo",
        layout="wide",
    )
    st.title("DCIT 407 Group 14 — Surveillance Motion Detection Demo")
    st.caption(
        "Upload a reference/background frame and a current frame (or test with CDnet 2014 Highway / Office) "
        "to compare the Basic vs. Final 9-stage image-processing pipeline."
    )

    with st.sidebar:
        st.header("1. Image Source")
        source_mode = st.radio(
            "Choose input source",
            ("Upload Your Images", "CDnet Highway Sample", "CDnet Office Sample"),
        )

        ref_file = None
        curr_file = None
        gt_file = None
        sample_frame_num = None

        if source_mode == "Upload Your Images":
            ref_file = st.file_uploader(
                "Reference / Background (or Previous) Frame",
                type=["jpg", "jpeg", "png", "bmp"],
            )
            curr_file = st.file_uploader(
                "Current Frame to Analyze",
                type=["jpg", "jpeg", "png", "bmp"],
            )
            gt_file = st.file_uploader(
                "Optional Ground-Truth Mask (for IoU / F1)",
                type=["png", "bmp", "jpg", "jpeg"],
            )
        else:
            cfg = SAMPLE_DATASETS[source_mode]
            sample_frame_num = st.slider(
                f"{cfg['title']} Frame (vs. Background #{cfg['ref_frame']})",
                min_value=cfg["min_frame"],
                max_value=cfg["max_frame"],
                value=cfg["default_frame"],
                step=1,
            )

        st.header("2. Pipeline Parameters")
        use_otsu = st.checkbox("Use Otsu Auto-Threshold", value=False)
        threshold_val = st.slider(
            "Fixed Threshold",
            min_value=0.02,
            max_value=0.40,
            value=0.10,
            step=0.01,
            disabled=use_otsu,
        )
        ridge_alpha = st.slider(
            "Ridge Enhancement Weight (alpha)",
            min_value=0.0,
            max_value=0.60,
            value=0.25,
            step=0.05,
        )
        smooth_ksize = st.select_slider("Gaussian Kernel Size", options=[3, 5, 7], value=5)
        smooth_sigma = st.slider("Gaussian Sigma", min_value=0.5, max_value=2.5, value=1.0, step=0.25)
        min_area = st.slider("Minimum Object Area (pixels)", min_value=10, max_value=300, value=50, step=5)
        apply_thinning = st.checkbox("Apply Zhang-Suen Thinning", value=True)

    if source_mode == "Upload Your Images":
        if ref_file is None or curr_file is None:
            st.info(
                "Upload both a **Reference / Background** image and a **Current** image in the sidebar "
                "(or switch to **CDnet Highway Sample** / **CDnet Office Sample** to test immediately)."
            )
            return
        ref_frame = decode_uploaded_image(ref_file.getvalue(), grayscale=False)
        curr_frame = decode_uploaded_image(curr_file.getvalue(), grayscale=False)
        gt_mask = decode_uploaded_image(gt_file.getvalue(), grayscale=True) if gt_file else None
        source_label = f"Uploaded Images ({ref_file.name} vs {curr_file.name})"
    else:
        ref_frame, curr_frame, gt_mask, source_label = _load_sample_pair(
            dataset_key=source_mode, frame_num=sample_frame_num
        )

    st.subheader(f"Active Input: {source_label}")

    basic_out = analyze_frame_pair(
        reference_frame=ref_frame,
        current_frame=curr_frame,
        groundtruth_mask=gt_mask,
        use_smoothing=False,
        ridge_alpha=0.0,
        use_otsu=use_otsu,
        threshold_value=threshold_val,
        use_morphology=False,
        apply_thinning=False,
        min_area=min_area,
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
        threshold_value=threshold_val,
        use_morphology=True,
        apply_thinning=apply_thinning,
        min_area=min_area,
    )

    tab_final, tab_stages, tab_compare = st.tabs(
        ["Final Detection", "Stage-by-Stage Progression", "Basic vs. Final Comparison"]
    )

    with tab_final:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Detected Objects", len(final_out.detections))
        m2.metric("Processing Time", f"{final_out.elapsed_ms:.1f} ms")
        if final_out.metrics is not None:
            m3.metric("IoU", f"{final_out.metrics.iou:.4f}")
            m4.metric("F1-Score", f"{final_out.metrics.f1:.4f}")
        else:
            m3.metric("Resolution", f"{curr_frame.shape[1]}x{curr_frame.shape[0]}")
            m4.metric("Ridge Alpha", f"{ridge_alpha:.2f}")

        c1, c2, c3 = st.columns(3)
        c1.image(_to_rgb(curr_frame), caption="Current Frame", use_container_width=True)
        c2.image(final_out.cleaned_mask, caption="Final Cleaned Motion Mask", use_container_width=True)
        c3.image(
            _to_rgb(final_out.annotated_bgr),
            caption=f"Detected Objects ({len(final_out.detections)})",
            use_container_width=True,
        )

        if final_out.detections:
            det_rows = [
                {"Object #": idx, "x": d.x, "y": d.y, "Width": d.width, "Height": d.height, "Area (px)": d.area}
                for idx, d in enumerate(final_out.detections, start=1)
            ]
            st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)

    with tab_stages:
        r1c1, r1c2, r1c3 = st.columns(3)
        r1c1.image(_to_rgb(curr_frame), caption="1. Original Frame", use_container_width=True)
        r1c2.image(final_out.smoothed, caption="2. Normalized + Smoothed", clamp=True, use_container_width=True)
        r1c3.image(final_out.ridge_enhanced, caption="3. Ridge Enhanced", clamp=True, use_container_width=True)

        r2c1, r2c2, r2c3 = st.columns(3)
        r2c1.image(final_out.cleaned_mask, caption="4. Cleaned Binary Mask", use_container_width=True)
        if final_out.thinned_mask is not None:
            r2c2.image(final_out.thinned_mask, caption="5. Zhang-Suen Thinned", use_container_width=True)
        else:
            r2c2.image(final_out.motion_score, caption="5. Motion Score Map", clamp=True, use_container_width=True)
        r2c3.image(
            _to_rgb(final_out.annotated_bgr),
            caption=f"6. Final Detections ({len(final_out.detections)})",
            use_container_width=True,
        )

    with tab_compare:
        bcol, fcol = st.columns(2)
        bcol.markdown("### Basic Approach (Raw Diff + Threshold)")
        bcol.image(basic_out.cleaned_mask, caption="Basic Mask", use_container_width=True)
        bcol.image(
            _to_rgb(basic_out.annotated_bgr),
            caption=f"Basic Detections ({len(basic_out.detections)})",
            use_container_width=True,
        )

        fcol.markdown("### Final Pipeline (Smooth + Ridge + Morphology)")
        fcol.image(final_out.cleaned_mask, caption="Final Mask", use_container_width=True)
        fcol.image(
            _to_rgb(final_out.annotated_bgr),
            caption=f"Final Detections ({len(final_out.detections)})",
            use_container_width=True,
        )

        rows = [
            {
                "Pipeline": "Basic (No Smooth / Ridge / Morph)",
                "Objects": len(basic_out.detections),
                "Time (ms)": round(basic_out.elapsed_ms, 2),
                "IoU": round(basic_out.metrics.iou, 4) if basic_out.metrics else "-",
                "Precision": round(basic_out.metrics.precision, 4) if basic_out.metrics else "-",
                "Recall": round(basic_out.metrics.recall, 4) if basic_out.metrics else "-",
                "F1": round(basic_out.metrics.f1, 4) if basic_out.metrics else "-",
            },
            {
                "Pipeline": f"Final (Smooth + Ridge alpha={ridge_alpha:.2f} + Morph)",
                "Objects": len(final_out.detections),
                "Time (ms)": round(final_out.elapsed_ms, 2),
                "IoU": round(final_out.metrics.iou, 4) if final_out.metrics else "-",
                "Precision": round(final_out.metrics.precision, 4) if final_out.metrics else "-",
                "Recall": round(final_out.metrics.recall, 4) if final_out.metrics else "-",
                "F1": round(final_out.metrics.f1, 4) if final_out.metrics else "-",
            },
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    run_streamlit_app()

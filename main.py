"""End-to-end motion detection pipeline runner for DCIT 407 Group 14."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

from src.binarization import otsu_threshold_custom, threshold_custom
from src.evaluation import EvaluationMetrics, evaluate_mask, save_comparison_figure
from src.motion_extraction import (
    background_subtraction_custom,
    build_background_model_custom,
    frame_difference_custom,
)
from src.normalization import minmax_normalize_custom
from src.object_detection import Detection, detect_objects, draw_detections
from src.preprocessing import (
    load_frame,
    load_roi_mask,
    load_sequence_paths,
    to_grayscale_custom,
)
from src.ridge_enhancement import enhance_ridges_custom
from src.smoothing import gaussian_smooth_custom
from src.thinning import morph_close_custom, morph_open_custom, zhang_suen_thinning_custom


@dataclass
class FrameResult:
    """Pipeline outputs for a single frame."""

    frame_index: int
    motion_mask: np.ndarray
    thinned_mask: Optional[np.ndarray]
    detections: list[Detection]
    annotated_frame: np.ndarray
    metrics: Optional[EvaluationMetrics]
    elapsed_ms: float


def preprocess_frame(
    frame: np.ndarray,
    ksize: int = 5,
    sigma: float = 1.0,
    ridge_alpha: float = 0.0,
) -> np.ndarray:
    """Convert frame to grayscale, normalize to [0, 1], smooth, and optionally enhance ridges."""
    gray = to_grayscale_custom(frame)
    norm = minmax_normalize_custom(gray, 0.0, 1.0)
    smoothed = gaussian_smooth_custom(norm, ksize=ksize, sigma=sigma)
    if ridge_alpha > 0.0:
        return enhance_ridges_custom(smoothed, alpha=ridge_alpha)
    return smoothed


def run_pipeline(
    frames: Sequence[np.ndarray],
    groundtruths: Optional[Sequence[Optional[np.ndarray]]] = None,
    roi_mask: Optional[np.ndarray] = None,
    motion_method: str = "background",
    threshold_value: Optional[float] = 0.15,
    min_area: int = 25,
    ridge_alpha: float = 0.0,
    apply_thinning: bool = False,
) -> list[FrameResult]:
    """Execute the full custom motion detection pipeline on an in-memory frame sequence."""
    if not frames:
        return []
    if motion_method not in ("background", "frame_diff"):
        raise ValueError("motion_method must be 'background' or 'frame_diff'")

    preprocessed = [
        preprocess_frame(frame, ridge_alpha=ridge_alpha) for frame in frames
    ]
    background = (
        build_background_model_custom(preprocessed, method="median")
        if motion_method == "background"
        else None
    )

    results: list[FrameResult] = []
    gt_list = list(groundtruths) if groundtruths is not None else [None] * len(frames)

    for idx, (raw_frame, proc_frame, gt) in enumerate(zip(frames, preprocessed, gt_list)):
        t0 = time.perf_counter()

        if motion_method == "background":
            motion_score = background_subtraction_custom(proc_frame, background)
        else:
            prev_frame = preprocessed[idx - 1] if idx > 0 else proc_frame
            motion_score = frame_difference_custom(proc_frame, prev_frame)

        if threshold_value is None:
            _, binary = otsu_threshold_custom(motion_score)
        else:
            binary = threshold_custom(motion_score, thresh=threshold_value)

        cleaned = morph_close_custom(morph_open_custom(binary, ksize=3), ksize=3)
        if roi_mask is not None:
            cleaned = np.where(roi_mask, cleaned, np.uint8(0))

        thinned = zhang_suen_thinning_custom(cleaned) if apply_thinning else None
        detections = detect_objects(cleaned, min_area=min_area, connectivity=8)
        annotated = draw_detections(raw_frame, detections)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        metrics = (
            evaluate_mask(cleaned, gt, roi_mask=roi_mask, elapsed_ms=elapsed_ms)
            if gt is not None
            else None
        )

        results.append(
            FrameResult(
                frame_index=idx,
                motion_mask=cleaned,
                thinned_mask=thinned,
                detections=detections,
                annotated_frame=annotated,
                metrics=metrics,
                elapsed_ms=elapsed_ms,
            )
        )

    return results


def generate_synthetic_sequence(
    num_frames: int = 8,
    height: int = 120,
    width: int = 160,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Create a simple synthetic traffic sequence and ground-truth masks for demos/tests."""
    frames: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    background = np.full((height, width, 3), 60, dtype=np.uint8)
    background[45:75, :, :] = 90  # road strip

    for idx in range(num_frames):
        frame = background.copy()
        gt = np.zeros((height, width), dtype=np.uint8)

        x1 = 10 + idx * 14
        cv2.rectangle(frame, (x1, 50), (x1 + 22, 68), (220, 220, 220), -1)
        cv2.rectangle(gt, (x1, 50), (x1 + 22, 68), 255, -1)

        if idx >= 2:
            x2 = max(120 - idx * 12, 5)
            cv2.rectangle(frame, (x2, 82), (x2 + 18, 98), (40, 180, 240), -1)
            cv2.rectangle(gt, (x2, 82), (x2 + 18, 98), 255, -1)

        frames.append(frame)
        masks.append(gt)

    return frames, masks


def save_stage_progression_figure(
    raw_frame: np.ndarray,
    result: FrameResult,
    output_path: Path,
    ridge_alpha: float = 0.25,
) -> Path:
    """Save a 6-panel Basic-to-Final stage progression figure for one frame."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    output_path.parent.mkdir(parents=True, exist_ok=True)
    norm_smooth = preprocess_frame(raw_frame, ridge_alpha=0.0)
    ridge = enhance_ridges_custom(norm_smooth, alpha=ridge_alpha if ridge_alpha > 0 else 0.25)
    thinned = (
        result.thinned_mask
        if result.thinned_mask is not None
        else zhang_suen_thinning_custom(result.motion_mask)
    )

    panels = [
        ("1. Original", cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB) if raw_frame.ndim == 3 else raw_frame, None),
        ("2. Normalized + Smoothed", norm_smooth, "gray"),
        ("3. Ridge Enhanced", ridge, "gray"),
        ("4. Motion Mask", result.motion_mask, "gray"),
        ("5. Zhang-Suen Thinned", thinned, "gray"),
        (f"6. Detections ({len(result.detections)})",
         cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB)
         if result.annotated_frame.ndim == 3 else result.annotated_frame, None),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (title, img, cmap) in zip(axes.ravel(), panels):
        ax.set_title(title)
        ax.imshow(img, cmap=cmap)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DCIT 407 Motion Detection Pipeline")
    parser.add_argument("--input-dir", type=Path, help="Directory of input video frames")
    parser.add_argument("--gt-dir", type=Path, help="Optional directory of ground-truth masks")
    parser.add_argument("--roi", type=Path, help="Optional ROI.bmp mask path")
    parser.add_argument("--start-frame", type=int, default=0, help="0-based starting frame index")
    parser.add_argument("--max-frames", type=int, default=30, help="Maximum frames to load")
    parser.add_argument(
        "--method",
        choices=("background", "frame_diff"),
        default="background",
        help="Motion extraction method",
    )
    parser.add_argument("--threshold", type=float, default=0.15, help="Binary threshold in [0, 1]")
    parser.add_argument("--otsu", action="store_true", help="Use Otsu thresholding instead of fixed")
    parser.add_argument("--min-area", type=int, default=25, help="Minimum detected object area")
    parser.add_argument("--ridge-alpha", type=float, default=0.0, help="Ridge enhancement blend weight")
    parser.add_argument("--thin", action="store_true", help="Also run Zhang-Suen thinning")
    parser.add_argument("--save-vis", type=Path, help="Optional path to save comparison figure")
    parser.add_argument("--save-stages", type=Path, help="Optional path to save 6-panel stage progression")
    parser.add_argument("--demo", action="store_true", help="Run on a synthetic demo sequence")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)

    if args.demo or args.input_dir is None:
        frames, gt_masks = generate_synthetic_sequence()
        roi_mask = None
    else:
        frame_paths, gt_paths = load_sequence_paths(
            args.input_dir, args.gt_dir, limit=args.max_frames, start_index=args.start_frame
        )
        frames = [load_frame(path) for path in frame_paths]
        gt_masks = [load_frame(path, grayscale=True) if path else None for path in gt_paths]
        roi_mask = load_roi_mask(args.roi)

    results = run_pipeline(
        frames=frames,
        groundtruths=gt_masks,
        roi_mask=roi_mask,
        motion_method=args.method,
        threshold_value=None if args.otsu else args.threshold,
        min_area=args.min_area,
        ridge_alpha=args.ridge_alpha,
        apply_thinning=args.thin,
    )

    for res in results:
        if res.metrics is not None:
            print(
                f"Frame {res.frame_index:03d} | objects={len(res.detections)} | "
                f"IoU={res.metrics.iou:.3f} F1={res.metrics.f1:.3f} "
                f"time={res.elapsed_ms:.1f}ms"
            )
        else:
            print(
                f"Frame {res.frame_index:03d} | objects={len(res.detections)} | "
                f"time={res.elapsed_ms:.1f}ms"
            )

    if results:
        mid = results[len(results) // 2]
        if args.save_vis:
            gt_mid = gt_masks[mid.frame_index] if gt_masks else None
            saved = save_comparison_figure(
                frames[mid.frame_index],
                mid.motion_mask,
                mid.annotated_frame,
                args.save_vis,
                groundtruth_mask=gt_mid,
            )
            print(f"Saved comparison figure to {saved}")

        if args.save_stages:
            saved_stages = save_stage_progression_figure(
                frames[mid.frame_index],
                mid,
                args.save_stages,
                ridge_alpha=args.ridge_alpha,
            )
            print(f"Saved stage progression figure to {saved_stages}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

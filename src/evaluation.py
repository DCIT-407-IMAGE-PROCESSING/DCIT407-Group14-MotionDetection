"""Performance evaluation metrics and visualization utilities (DCIT 407, Group 14)."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import matplotlib
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.motion_binarization import binary_threshold  # noqa: E402
from src.motion_extraction import (  # noqa: E402
    adaptive_background_subtraction,
    background_subtraction,
    frame_differencing,
)
from src.motion_morphology import morphological_opening  # noqa: E402
from src.preprocessing import parse_cdnet_groundtruth  # noqa: E402

matplotlib.use("Agg")  # save pictures without opening a window
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class EvaluationMetrics:
    """Quantitative pixel-level evaluation metrics for binary motion masks."""

    tp: int
    fp: int
    fn: int
    tn: int
    iou: float
    precision: float
    recall: float
    f1: float
    accuracy: float
    elapsed_ms: float = 0.0


def compute_confusion_counts(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
) -> Tuple[int, int, int, int]:
    """Compute (TP, FP, FN, TN) over valid pixels (respecting CDnet labels and ROI)."""
    pred = np.asarray(pred_mask) != 0
    gt_fg, valid = parse_cdnet_groundtruth(gt_mask)

    if pred.shape != gt_fg.shape:
        raise ValueError(f"Mask shape mismatch: {pred.shape} vs {gt_fg.shape}")
    if roi_mask is not None:
        roi = np.asarray(roi_mask) != 0
        if roi.shape != pred.shape:
            raise ValueError(f"ROI shape mismatch: {roi.shape} vs {pred.shape}")
        valid = valid & roi

    pred_v = pred[valid]
    gt_v = gt_fg[valid]

    tp = int(np.sum(pred_v & gt_v))
    fp = int(np.sum(pred_v & ~gt_v))
    fn = int(np.sum(~pred_v & gt_v))
    tn = int(np.sum(~pred_v & ~gt_v))
    return tp, fp, fn, tn


def evaluate_mask(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
    elapsed_ms: float = 0.0,
) -> EvaluationMetrics:
    """Compute IoU, precision, recall, F1-score, and pixel accuracy."""
    tp, fp, fn, tn = compute_confusion_counts(pred_mask, gt_mask, roi_mask=roi_mask)
    total = tp + fp + fn + tn

    union = tp + fp + fn
    iou = tp / union if union > 0 else (1.0 if tn > 0 else 0.0)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0

    return EvaluationMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        iou=iou,
        precision=precision,
        recall=recall,
        f1=f1,
        accuracy=accuracy,
        elapsed_ms=elapsed_ms,
    )


def save_comparison_figure(
    original_frame: np.ndarray,
    motion_mask: np.ndarray,
    annotated_frame: np.ndarray,
    output_path: str | Path,
    groundtruth_mask: Optional[np.ndarray] = None,
) -> Path:
    """Save a side-by-side visualization of the pipeline outputs."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    panels = [
        ("Original Frame", cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB)
         if original_frame.ndim == 3 else original_frame, None),
        ("Predicted Mask", motion_mask, "gray"),
        ("Detections", cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
         if annotated_frame.ndim == 3 else annotated_frame, None),
    ]
    if groundtruth_mask is not None:
        panels.insert(2, ("Ground Truth", groundtruth_mask, "gray"))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4))
    for ax, (title, img, cmap) in zip(axes, panels):
        ax.set_title(title)
        ax.imshow(img, cmap=cmap)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def read_grey(data_dir: Path, folder: str, name: str) -> np.ndarray:
    """Read a grayscale frame from a CDnet sequence folder."""
    picture = cv2.imread(str(data_dir / folder / name), cv2.IMREAD_GRAYSCALE)
    if picture is None:
        raise FileNotFoundError("Could not read " + str(data_dir / folder / name))
    return picture


def run_highway_evaluation(data_dir: Optional[str | Path] = None) -> None:
    """Score the three motion methods on frames 521 to 570 of the highway video."""
    data = Path(data_dir) if data_dir is not None else (_PROJECT_ROOT / "datasets" / "highway")

    names = ["Frame diff", "Fixed", "Adaptive"]
    limits = [10, 25, 15]          # thresholds chosen in the motion report
    tp = [0, 0, 0]
    fp = [0, 0, 0]
    fn = [0, 0, 0]
    total_time = [0.0, 0.0, 0.0]

    background = read_grey(data, "input", "in000470.jpg")

    # let the adaptive background learn from frames 471 to 520
    model = background.astype(np.float32)
    for number in range(471, 521):
        old = read_grey(data, "input", f"in{number:06d}.jpg")
        _, model = adaptive_background_subtraction(old, model, 0.05)

    picture_frame = None
    picture_answer = None
    picture_masks = []

    # mark frames 521 to 570
    for number in range(521, 571):
        current = read_grey(data, "input", f"in{number:06d}.jpg")
        before = read_grey(data, "input", f"in{number - 1:06d}.jpg")
        answer = read_grey(data, "groundtruth", f"gt{number:06d}.png")

        masks = []
        for i in range(3):
            start = time.perf_counter()
            if i == 0:
                difference = frame_differencing(before, current)
            elif i == 1:
                difference = background_subtraction(current, background)
            else:
                difference, model = adaptive_background_subtraction(current, model, 0.05)
            mask = morphological_opening(binary_threshold(difference, limits[i]), 3)
            total_time[i] += time.perf_counter() - start
            masks.append(mask)

            # count correct finds, false alarms and misses (grey pixels are skipped)
            tp[i] += int(np.sum((mask == 255) & (answer == 255)))
            fp[i] += int(np.sum((mask == 255) & (answer == 0)))
            fn[i] += int(np.sum((mask == 0) & (answer == 255)))

        # keep frame 530 for the picture
        if number == 530:
            picture_frame = current
            picture_answer = answer
            picture_masks = masks

    # print the scores
    for i in range(3):
        precision = tp[i] / (tp[i] + fp[i]) if tp[i] + fp[i] > 0 else 0
        recall = tp[i] / (tp[i] + fn[i]) if tp[i] + fn[i] > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
        iou = tp[i] / (tp[i] + fp[i] + fn[i]) if tp[i] + fp[i] + fn[i] > 0 else 0

        print(names[i])
        print("  Precision:", round(float(precision), 4))
        print("  Recall:", round(float(recall), 4))
        print("  F1:", round(float(f1), 4))
        print("  IoU:", round(float(iou), 4))
        print("  Time per frame:", round(total_time[i] / 50 * 1000, 3), "ms")

    # comparison picture: green = correct, red = false alarm, blue = missed
    if picture_frame is not None and picture_answer is not None:
        plt.figure(figsize=(15, 5))
        for i in range(3):
            mask = picture_masks[i]
            colour = cv2.cvtColor(picture_frame, cv2.COLOR_GRAY2RGB)
            colour[(mask == 255) & (picture_answer == 255)] = [0, 255, 0]
            colour[(mask == 255) & (picture_answer == 0)] = [255, 0, 0]
            colour[(mask == 0) & (picture_answer == 255)] = [0, 0, 255]

            plt.subplot(1, 3, i + 1)
            plt.imshow(colour)
            plt.title(names[i])
            plt.axis("off")

        (_PROJECT_ROOT / "docs").mkdir(exist_ok=True)
        plt.savefig(_PROJECT_ROOT / "docs" / "comparison_530.png", dpi=200, bbox_inches="tight")
        print("Picture saved in the docs folder")


if __name__ == "__main__":
    data_arg = sys.argv[1] if len(sys.argv) > 1 else None
    run_highway_evaluation(data_arg)
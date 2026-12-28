"""Performance evaluation metrics and visualization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import matplotlib
import numpy as np

from src.preprocessing import parse_cdnet_groundtruth

matplotlib.use("Agg")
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

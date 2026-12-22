
from pathlib import Path

import cv2
import numpy as np

from motion_extraction import (
    frame_differencing,
    background_subtraction,
    adaptive_background_subtraction
)

from motion_binarization import binary_threshold
from motion_morphology import morphological_opening


def calculate_counts(predicted, ground_truth):
    """Calculate TP, FP, FN and TN, excluding unknown pixels."""

    valid = (ground_truth == 0) | (ground_truth == 255)

    predicted = predicted[valid] == 255
    actual = ground_truth[valid] == 255

    tp = np.count_nonzero(predicted & actual)
    fp = np.count_nonzero(predicted & ~actual)
    fn = np.count_nonzero(~predicted & actual)
    tn = np.count_nonzero(~predicted & ~actual)

    return np.array([tp, fp, fn, tn], dtype=np.int64)


def calculate_metrics(counts):

    tp, fp, fn, tn = counts

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    iou = tp / (tp + fp + fn) if tp + fp + fn else 0

    return precision, recall, f1, iou


def main():

    project_dir = Path(__file__).resolve().parents[1]

    input_dir = project_dir / "datasets" / "highway" / "input"
    groundtruth_dir = project_dir / "datasets" / "highway" / "groundtruth"

    validation_start = 471
    validation_end = 520

    test_start = 521
    test_end = 570

    thresholds = [10, 15, 20, 25, 30, 40]

    methods = [
        "Frame Differencing",
        "Fixed Background Subtraction",
        "Adaptive Background Subtraction"
    ]

    background = cv2.imread(
        str(input_dir / "in000470.jpg"),
        cv2.IMREAD_GRAYSCALE
    )

    if background is None:
        raise FileNotFoundError("Could not load initial background frame.")

    adaptive_background = background.astype(np.float32)

    # Store validation and test counts separately.
    validation_totals = {
        (method, threshold): np.zeros(4, dtype=np.int64)
        for method in methods
        for threshold in thresholds
    }

    test_totals = {
        (method, threshold): np.zeros(4, dtype=np.int64)
        for method in methods
        for threshold in thresholds
    }

    validation_frames = 0
    test_frames = 0

    # Process frames in sequence so the adaptive model
    # continues updating across the validation/test boundary.
    for frame_number in range(validation_start, test_end + 1):

        current = cv2.imread(
            str(input_dir / f"in{frame_number:06d}.jpg"),
            cv2.IMREAD_GRAYSCALE
        )

        previous = cv2.imread(
            str(input_dir / f"in{frame_number - 1:06d}.jpg"),
            cv2.IMREAD_GRAYSCALE
        )

        ground_truth = cv2.imread(
            str(groundtruth_dir / f"gt{frame_number:06d}.png"),
            cv2.IMREAD_GRAYSCALE
        )

        if current is None or previous is None or ground_truth is None:
            print(f"Skipping frame {frame_number}: missing image.")
            continue

        frame_diff = frame_differencing(previous, current)

        fixed_diff = background_subtraction(
            current, background
        )

        adaptive_diff, adaptive_background = (
            adaptive_background_subtraction(
                current, adaptive_background, alpha=0.05
            )
        )

        differences = {
            "Frame Differencing": frame_diff,
            "Fixed Background Subtraction": fixed_diff,
            "Adaptive Background Subtraction": adaptive_diff
        }

        # Determine which dataset portion this frame belongs to.
        if frame_number <= validation_end:
            totals = validation_totals
            validation_frames += 1
        else:
            totals = test_totals
            test_frames += 1

        for method, difference in differences.items():

            for threshold in thresholds:

                mask = binary_threshold(difference, threshold)

                cleaned_mask = morphological_opening(
                    mask, kernel_size=3
                )

                counts = calculate_counts(
                    cleaned_mask, ground_truth
                )

                totals[(method, threshold)] += counts

        processed = frame_number - validation_start + 1

        if processed % 10 == 0:
            print(f"Processed {processed} frames...")

    print("\nHELD-OUT MOTION DETECTION EVALUATION")
    print("=" * 75)

    print(f"Validation frames: {validation_frames}")
    print(f"Test frames: {test_frames}")

    if validation_frames == 0 or test_frames == 0:
        raise RuntimeError("Insufficient frames for validation or testing.")

    # Select the best threshold using validation F1-score only.
    selected_thresholds = {}

    print("\nVALIDATION RESULTS AND SELECTED THRESHOLDS")
    print("-" * 75)

    for method in methods:

        best_threshold = None
        best_f1 = -1

        for threshold in thresholds:

            metrics = calculate_metrics(
                validation_totals[(method, threshold)]
            )

            precision, recall, f1, iou = metrics

            print(
                f"{method} | Threshold {threshold} | "
                f"F1: {f1:.4f} | IoU: {iou:.4f}"
            )

            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold

        selected_thresholds[method] = best_threshold

    # Evaluate selected thresholds on the unseen test frames.
    print("\nFINAL TEST RESULTS")
    print("=" * 75)

    print(
        f"{'Method':<38}"
        f"{'Threshold':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1-score':<12}"
        f"{'IoU':<12}"
    )

    for method in methods:

        threshold = selected_thresholds[method]

        metrics = calculate_metrics(
            test_totals[(method, threshold)]
        )

        precision, recall, f1, iou = metrics

        print(
            f"{method:<38}"
            f"{threshold:<12}"
            f"{precision:<12.4f}"
            f"{recall:<12.4f}"
            f"{f1:<12.4f}"
            f"{iou:<12.4f}"
        )

    print("\nSelected thresholds:", selected_thresholds)
    print("Held-out evaluation completed.")


if __name__ == "__main__":
    main()

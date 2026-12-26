# Performance Evaluation and Visualization (DCIT 407, Group 14)
# Scores the three motion methods on frames 521 to 570 of the highway video.
# The motion, threshold and opening functions are the group's own modules.

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")      # save pictures without opening a window
import matplotlib.pyplot as plt

from motion_extraction import (frame_differencing, background_subtraction,
                               adaptive_background_subtraction)
from motion_binarization import binary_threshold
from motion_morphology import morphological_opening

# where the files are
project = Path(__file__).resolve().parent.parent
data = project / "datasets" / "highway"
if len(sys.argv) > 1:          # or give the highway folder when running
    data = Path(sys.argv[1])


def read_grey(folder, name):
    picture = cv2.imread(str(data / folder / name), cv2.IMREAD_GRAYSCALE)
    if picture is None:
        raise FileNotFoundError("Could not read " + str(data / folder / name))
    return picture


names = ["Frame diff", "Fixed", "Adaptive"]
limits = [10, 25, 15]          # thresholds chosen in the motion report
tp = [0, 0, 0]
fp = [0, 0, 0]
fn = [0, 0, 0]
total_time = [0, 0, 0]

background = read_grey("input", "in000470.jpg")

# let the adaptive background learn from frames 471 to 520
model = background.astype(np.float32)
for number in range(471, 521):
    old = read_grey("input", f"in{number:06d}.jpg")
    difference, model = adaptive_background_subtraction(old, model, 0.05)

# mark frames 521 to 570
for number in range(521, 571):
    current = read_grey("input", f"in{number:06d}.jpg")
    before = read_grey("input", f"in{number - 1:06d}.jpg")
    answer = read_grey("groundtruth", f"gt{number:06d}.png")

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
        total_time[i] = total_time[i] + time.perf_counter() - start
        masks.append(mask)

        # count correct finds, false alarms and misses (grey pixels are skipped)
        tp[i] = tp[i] + np.sum((mask == 255) & (answer == 255))
        fp[i] = fp[i] + np.sum((mask == 255) & (answer == 0))
        fn[i] = fn[i] + np.sum((mask == 0) & (answer == 255))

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

(project / "docs").mkdir(exist_ok=True)
plt.savefig(project / "docs" / "comparison_530.png", dpi=200, bbox_inches="tight")
print("Picture saved in the docs folder")

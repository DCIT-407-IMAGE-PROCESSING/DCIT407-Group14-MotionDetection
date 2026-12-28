
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "datasets" / "highway" / "input"
GT_DIR = BASE_DIR / "datasets" / "highway" / "groundtruth"
OUTPUT_DIR = BASE_DIR / "results" / "motion_experiment"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Frame numbers
BACKGROUND_FRAME = 470
PREVIOUS_FRAME = 529
CURRENT_FRAME = 530

# Selected thresholds
FRAME_DIFF_THRESHOLD = 10
FIXED_THRESHOLD = 25
ADAPTIVE_THRESHOLD = 15

# Adaptive background learning rate
ALPHA = 0.05

def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    return image

def clean_mask(difference, threshold):
    _, mask = cv2.threshold(
        difference,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    kernel = np.ones((3, 3), dtype=np.uint8)

    return cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

# Load video frames
previous_frame = read_image(
    INPUT_DIR / f"in{PREVIOUS_FRAME:06d}.jpg"
)

current_frame = read_image(
    INPUT_DIR / f"in{CURRENT_FRAME:06d}.jpg"
)

background_frame = read_image(
    INPUT_DIR / f"in{BACKGROUND_FRAME:06d}.jpg"
)

# 1. Frame differencing
frame_difference = cv2.absdiff(
    previous_frame,
    current_frame
)

frame_mask = clean_mask(
    frame_difference,
    FRAME_DIFF_THRESHOLD
)

# 2. Fixed background subtraction
fixed_difference = cv2.absdiff(
    current_frame,
    background_frame
)

fixed_mask = clean_mask(
    fixed_difference,
    FIXED_THRESHOLD
)

# 3. Adaptive background subtraction
adaptive_background = background_frame.astype(np.float32)

# Update background sequentially from frame 471 to 529
for frame_number in range(BACKGROUND_FRAME + 1, CURRENT_FRAME):
    frame = read_image(
        INPUT_DIR / f"in{frame_number:06d}.jpg"
    )

    adaptive_difference = cv2.absdiff(
        frame.astype(np.float32),
        adaptive_background
    )

    cv2.accumulateWeighted(
        frame.astype(np.float32),
        adaptive_background,
        ALPHA
    )

# Calculate frame 530 difference before updating the model
adaptive_difference = cv2.absdiff(
    current_frame.astype(np.float32),
    adaptive_background
)

adaptive_difference = np.clip(
    adaptive_difference,
    0,
    255
).astype(np.uint8)

adaptive_mask = clean_mask(
    adaptive_difference,
    ADAPTIVE_THRESHOLD
)

# Load ground truth
ground_truth = read_image(
    GT_DIR / f"gt{CURRENT_FRAME:06d}.png"
)

# Display unknown pixels (170) separately
ground_truth_display = np.zeros_like(ground_truth)
ground_truth_display[ground_truth == 255] = 255
ground_truth_display[ground_truth == 170] = 127

# Create five-panel comparison
images = [
    current_frame,
    ground_truth_display,
    frame_mask,
    fixed_mask,
    adaptive_mask
]

titles = [
    "Original Frame 530",
    "Ground Truth (Unknown = Gray)",
    "Frame Differencing (Threshold 10)",
    "Fixed Background (Threshold 25)",
    "Adaptive Background (Threshold 15)"
]

fig, axes = plt.subplots(1, 5, figsize=(20, 5))

for axis, image, title in zip(axes, images, titles):
    axis.imshow(image, cmap="gray", vmin=0, vmax=255)
    axis.set_title(title, fontsize=9)
    axis.axis("off")

fig.suptitle(
    "Motion Extraction Comparison - CDnet Highway Frame 530",
    fontsize=14
)

plt.tight_layout()

output_path = OUTPUT_DIR / "motion_comparison_frame530.png"

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print(f"\nComparison saved successfully to: {output_path}")
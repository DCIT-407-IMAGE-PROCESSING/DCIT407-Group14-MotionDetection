
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from motion_extraction import (
    frame_differencing,
    background_subtraction,
    adaptive_background_subtraction,
)

from motion_binarization import binary_threshold
from motion_morphology import morphological_opening

from object_detection import detect_objects, draw_detections


# --------------------------------------------------
# 1. Set up project directories
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "datasets" / "highway" / "input"
OUTPUT_DIR = BASE_DIR / "results" / "integrated_pipeline"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load the required video frames
# --------------------------------------------------

def load_frame(frame_number):
    image_path = INPUT_DIR / f"in{frame_number:06d}.jpg"

    frame = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if frame is None:
        raise FileNotFoundError(
            f"Could not load frame: {image_path}"
        )

    return frame


background_frame = load_frame(470)
previous_frame = load_frame(529)
current_frame = load_frame(530)

print("Video frames loaded successfully.")


# --------------------------------------------------
# 3. Extract motion using three methods
# --------------------------------------------------

# Frame differencing
frame_difference = frame_differencing(
    previous_frame,
    current_frame
)

# Fixed background subtraction
fixed_difference = background_subtraction(
    current_frame,
    background_frame
)

# Adaptive background subtraction
background_model = background_frame.astype(np.float32)

for frame_number in range(471, 530):
    frame = load_frame(frame_number)

    _, background_model = adaptive_background_subtraction(
        frame,
        background_model,
        alpha=0.05
    )

adaptive_difference, updated_background = (
    adaptive_background_subtraction(
        current_frame,
        background_model,
        alpha=0.05
    )
)

print("Motion extraction completed.")


# --------------------------------------------------
# 4. Connect all methods to the detection pipeline
# --------------------------------------------------

methods = {
    "Frame Differencing": (frame_difference, 10),
    "Fixed Background": (fixed_difference, 25),
    "Adaptive Background": (adaptive_difference, 15),
}

annotated_images = {}
detection_counts = {}

original_color = cv2.cvtColor(
    current_frame,
    cv2.COLOR_GRAY2BGR
)

for method_name, (difference_image, threshold) in methods.items():

    # Convert motion response into a binary mask
    binary_mask = binary_threshold(
        difference_image,
        threshold=threshold
    )

    # Remove small noise
    cleaned_mask = morphological_opening(
        binary_mask,
        kernel_size=3
    )

    # Detect objects from the cleaned mask
    detections = detect_objects(
        cleaned_mask,
        min_area=25
    )

    # Draw bounding boxes around detected objects
    annotated_image = draw_detections(
        original_color.copy(),
        detections
    )

    # Store results
    annotated_images[method_name] = annotated_image
    detection_counts[method_name] = len(detections)

    # Save the annotated image
    filename = method_name.lower().replace(" ", "_")
    output_path = OUTPUT_DIR / f"{filename}_detections.png"

    cv2.imwrite(str(output_path), annotated_image)

    # Save the cleaned binary mask
    mask_path = OUTPUT_DIR / f"{filename}_mask.png"

    cv2.imwrite(str(mask_path), cleaned_mask)

    print(f"{method_name}: {len(detections)} objects detected.")
    print(f"Saved: {output_path}")


# --------------------------------------------------
# 5. Create a visual comparison
# --------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for axis, (method_name, image) in zip(
    axes,
    annotated_images.items()
):
    axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axis.set_title(
        f"{method_name}\nObjects detected: {detection_counts[method_name]}"
    )
    axis.axis("off")

plt.tight_layout()

comparison_path = OUTPUT_DIR / "integrated_pipeline_frame530.png"

plt.savefig(
    comparison_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("\nIntegrated pipeline completed successfully.")
print(f"Comparison image saved to: {comparison_path}")
print(f"All results saved in: {OUTPUT_DIR}")

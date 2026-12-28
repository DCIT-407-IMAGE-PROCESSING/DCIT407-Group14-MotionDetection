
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
def main():
   
    project_dir = Path(__file__).resolve().parents[1]

   
    input_dir = project_dir / "datasets" / "highway" / "input"

    
    previous_path = input_dir / "in000001.jpg"
    current_path = input_dir / "in000002.jpg"

    previous_frame = cv2.imread(
        str(previous_path), cv2.IMREAD_GRAYSCALE
    )

    current_frame = cv2.imread(
        str(current_path), cv2.IMREAD_GRAYSCALE
    )

    
    if previous_frame is None or current_frame is None:
        raise FileNotFoundError("Could not load the Highway frames.")

    if previous_frame.shape != current_frame.shape:
        raise ValueError("The two frames have different dimensions.")

   
    output_dir = project_dir / "results" / "motion_experiment"
    output_dir.mkdir(parents=True, exist_ok=True)

  
    frame_difference = frame_differencing(
        previous_frame, current_frame
    )

 
    background_difference = background_subtraction(
        current_frame, previous_frame
    )

    
    adaptive_difference, updated_background = (
        adaptive_background_subtraction(
            current_frame,
            previous_frame,
            alpha=0.05
        )
    )
#    Convert motion-response images into binary masks.
    threshold = 25

    frame_mask = binary_threshold(
    frame_difference, threshold
    )

    background_mask = binary_threshold(
    background_difference, threshold
    )

    adaptive_mask = binary_threshold(
    adaptive_difference, threshold
    )
        # Remove small noise from binary masks.
    frame_cleaned = morphological_opening(
        frame_mask, kernel_size=3
    )

    background_cleaned = morphological_opening(
        background_mask, kernel_size=3
    )

    adaptive_cleaned = morphological_opening(
        adaptive_mask, kernel_size=3
    )
    cv2.imwrite(
        str(output_dir / "previous_frame.jpg"),
        previous_frame
    )

    cv2.imwrite(
        str(output_dir / "current_frame.jpg"),
        current_frame 
    )

    cv2.imwrite(
        str(output_dir / "frame_difference.png"),
        frame_difference
    )

    cv2.imwrite(
        str(output_dir / "background_subtraction.png"),
        background_difference
    )

    cv2.imwrite(
        str(output_dir / "adaptive_background.png"),
        adaptive_difference
    )

    
    updated_background_image = np.clip(
        updated_background, 0, 255
    ).astype(np.uint8)

    cv2.imwrite(
        str(output_dir / "updated_background.png"),
        updated_background_image
    )
        
    cv2.imwrite(
        str(output_dir / "frame_difference_mask.png"),
        frame_mask
    )

    cv2.imwrite(
        str(output_dir / "background_subtraction_mask.png"),
        background_mask
    )

    cv2.imwrite(
        str(output_dir / "adaptive_background_mask.png"),
        adaptive_mask
    )
        # Save cleaned foreground masks.
    cv2.imwrite(
        str(output_dir / "frame_difference_cleaned.png"),
        frame_cleaned
    )

    cv2.imwrite(
        str(output_dir / "background_subtraction_cleaned.png"),
        background_cleaned
    )

    cv2.imwrite(
        str(output_dir / "adaptive_background_cleaned.png"),
        adaptive_cleaned
    )
    print("HIGHWAY MOTION EXTRACTION EXPERIMENT")
    print("------------------------------------")
    print("Frames processed: 2")
    print("Image dimensions:", previous_frame.shape)
    print("Frame difference saved.")
    print("Background subtraction saved.")
    print("Adaptive background subtraction saved.")
    print("Updated background saved.")
    print("Results directory:", output_dir)
    print("Experiment completed successfully!")


if __name__ == "__main__":
    main()

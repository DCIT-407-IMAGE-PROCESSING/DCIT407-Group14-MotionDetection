
import cv2
import numpy as np

from motion_extraction import (
    frame_differencing,
    background_subtraction,
    adaptive_background_subtraction
)

def main():
    # Create two sample grayscale frames.
    previous = np.array(
        [[100, 50], [20, 80]], dtype=np.uint8
    )

    current = np.array(
        [[180, 50], [10, 100]], dtype=np.uint8
    )

    print("1. FRAME DIFFERENCING")

    # Custom NumPy implementation.
    numpy_difference = frame_differencing(previous, current)

    # OpenCV implementation.
    opencv_difference = cv2.absdiff(previous, current)

    print("NumPy result:")
    print(numpy_difference)

    print("OpenCV result:")
    print(opencv_difference)

    print(
        "Results match:",
        np.array_equal(numpy_difference, opencv_difference)
    )

    print("\n2. FIXED BACKGROUND SUBTRACTION")

    # Custom NumPy implementation.
    numpy_background = background_subtraction(
        current, previous
    )

    # OpenCV implementation.
    opencv_background = cv2.absdiff(current, previous)

    print("NumPy result:")
    print(numpy_background)

    print("OpenCV result:")
    print(opencv_background)

    print(
        "Results match:",
        np.array_equal(numpy_background, opencv_background)
    )

    print("\n3. ADAPTIVE BACKGROUND SUBTRACTION")

    alpha = 0.05

    # Custom NumPy implementation.
    numpy_motion, numpy_updated = adaptive_background_subtraction(
        current, previous, alpha
    )

    # OpenCV implementation.
    opencv_updated = previous.astype(np.float32)

    opencv_motion = np.abs(
        current.astype(np.float32) - opencv_updated
    )

    cv2.accumulateWeighted(
        current.astype(np.float32),
        opencv_updated,
        alpha
    )

    opencv_motion = np.clip(
        opencv_motion, 0, 255
    ).astype(np.uint8)

    print("NumPy motion result:")
    print(numpy_motion)

    print("OpenCV motion result:")
    print(opencv_motion)

    print(
        "Motion results match:",
        np.array_equal(numpy_motion, opencv_motion)
    )

    print("\nNumPy updated background:")
    print(numpy_updated)

    print("OpenCV updated background:")
    print(opencv_updated)

    print(
        "Background results match:",
        np.allclose(numpy_updated, opencv_updated)
    )

if __name__ == "__main__":
    main()
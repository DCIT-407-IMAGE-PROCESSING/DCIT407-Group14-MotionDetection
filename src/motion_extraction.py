
import numpy as np

def _validate_frames(frame_a, frame_b):
    """
    Validate two grayscale image frames.
    Both frames must have the same dimensions.
    """

    frame_a = np.asarray(frame_a)
    frame_b = np.asarray(frame_b)

    if frame_a.ndim != 2 or frame_b.ndim != 2:
        raise ValueError("Both frames must be grayscale (2D arrays).")

    if frame_a.shape != frame_b.shape:
        raise ValueError("Both frames must have the same dimensions.")

    if frame_a.size == 0 or frame_b.size == 0:
        raise ValueError("Frames cannot be empty.")

    if not np.issubdtype(frame_a.dtype, np.number):
        raise TypeError("Frames must contain numeric pixel values.")

    if not np.issubdtype(frame_b.dtype, np.number):
        raise TypeError("Frames must contain numeric pixel values.")

    return frame_a, frame_b

def frame_differencing(previous_frame, current_frame):
    """
    Detect changes between two consecutive grayscale frames.

    Uses NumPy to calculate the absolute difference
    between corresponding pixels.

    Returns:
        A uint8 difference image.
    """

    previous, current = _validate_frames(
        previous_frame, current_frame
    )

    
    previous = previous.astype(np.int16)
    current = current.astype(np.int16)

    
    difference = np.abs(current - previous)

    
    difference = np.clip(difference, 0, 255)

    return difference.astype(np.uint8)

def background_subtraction(current_frame, background_frame):
    """
    Detect foreground changes by comparing the current
    frame with a fixed background image.

    Returns:
        A uint8 difference image.
    """

    return frame_differencing(background_frame, current_frame)

def adaptive_background_subtraction(
    current_frame,
    background_model,
    alpha=0.05
):
    """
    Perform background subtraction using an adaptive
    running-average background model.

    alpha controls how quickly the background updates.

    Returns:
        difference_image: Motion response image.
        updated_background: Updated float32 background.
    """

    current = np.asarray(current_frame)
    background = np.asarray(background_model)

    if current.ndim != 2 or background.ndim != 2:
        raise ValueError("Frames must be grayscale (2D arrays).")

    if current.shape != background.shape:
        raise ValueError("Current frame and background must have the same dimensions.")

    if not np.issubdtype(current.dtype, np.number):
        raise TypeError("Current frame must contain numeric values.")

    if not np.issubdtype(background.dtype, np.number):
        raise TypeError("Background must contain numeric values.")

    if current.size == 0:
        raise ValueError("Frames cannot be empty.")

    if not 0 < alpha <= 1:
        raise ValueError("Alpha must be greater than 0 and at most 1.")

  
    current_float = current.astype(np.float32)
    background_float = background.astype(np.float32)

    difference = np.abs(current_float - background_float)

    difference = np.clip(difference, 0, 255).astype(np.uint8)

    
    updated_background = (
        (1 - alpha) * background_float
        + alpha * current_float
    )

    return difference, updated_background
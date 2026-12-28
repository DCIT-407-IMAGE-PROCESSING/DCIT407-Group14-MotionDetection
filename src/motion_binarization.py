
import numpy as np


def binary_threshold(difference_image, threshold=25):
    """
    Convert a grayscale motion-response image into
    a binary foreground/background mask.

    Pixels greater than or equal to the threshold
    become 255 (foreground).

    Other pixels become 0 (background).
    """

    image = np.asarray(difference_image)

    if image.ndim != 2:
        raise ValueError("Input must be a grayscale 2D image.")

    if image.size == 0:
        raise ValueError("Input image cannot be empty.")

    if not np.issubdtype(image.dtype, np.number):
        raise TypeError("Input image must contain numeric values.")

    if not np.all(np.isfinite(image)):
        raise ValueError("Input image must contain finite values.")

    if not 0 <= threshold <= 255:
        raise ValueError("Threshold must be between 0 and 255.")

    mask = np.where(image >= threshold, 255, 0)

    return mask.astype(np.uint8)

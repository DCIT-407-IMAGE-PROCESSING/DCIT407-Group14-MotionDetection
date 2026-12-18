
import numpy as np


def _validate_mask(mask):
    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError("Mask must be a grayscale 2D array.")

    if mask.size == 0:
        raise ValueError("Mask cannot be empty.")

    if not np.all(np.isfinite(mask)):
        raise ValueError("Mask must contain finite values.")

    if not np.all(np.isin(mask, [0, 255])):
        raise ValueError("Mask must contain only 0 and 255.")

    return mask.astype(np.uint8)



def erosion(mask, kernel_size=3):
    """Shrink foreground regions using a square kernel."""

    mask = _validate_mask(mask)

    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd number.")

    radius = kernel_size // 2
    height, width = mask.shape

    padded = np.pad(
        mask, radius, mode="constant", constant_values=0
    )

    result = np.ones((height, width), dtype=bool)

    for y in range(kernel_size):
        for x in range(kernel_size):
            region = padded[
                y:y + height,
                x:x + width
            ]

            result &= (region == 255)

    return result.astype(np.uint8) * 255




def dilation(mask, kernel_size=3):
    """Expand foreground regions using a square kernel."""

    mask = _validate_mask(mask)

    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd number.")

    radius = kernel_size // 2
    height, width = mask.shape

    padded = np.pad(
        mask, radius, mode="constant", constant_values=0
    )

    result = np.zeros((height, width), dtype=bool)

    for y in range(kernel_size):
        for x in range(kernel_size):
            region = padded[
                y:y + height,
                x:x + width
            ]

            result |= (region == 255)

    return result.astype(np.uint8) * 255



def morphological_opening(mask, kernel_size=3):
    """Remove small noise using erosion followed by dilation."""

    eroded = erosion(mask, kernel_size)
    opened = dilation(eroded, kernel_size)

    return opened

"""DCIT 407 Motion Detection package."""

from src.binarization import otsu_threshold_custom, threshold_custom, threshold_opencv
from src.evaluation import EvaluationMetrics, evaluate_mask, save_comparison_figure
from src.motion_extraction import (
    adaptive_background_subtraction,
    background_subtraction,
    background_subtraction_custom,
    background_subtraction_opencv,
    build_background_model_custom,
    frame_difference_custom,
    frame_difference_opencv,
    frame_differencing,
)
from src.normalization import (
    minmax_normalize_custom,
    minmax_normalize_opencv,
    zscore_normalize_custom,
)
from src.object_detection import (
    Detection,
    connected_components_custom,
    count_objects,
    detect_objects,
    draw_detections,
    opencv_detect_objects,
)
from src.preprocessing import (
    load_frame,
    load_roi_mask,
    load_sequence_paths,
    parse_cdnet_groundtruth,
    to_grayscale_custom,
    to_grayscale_opencv,
)
from src.ridge_enhancement import (
    enhance_ridges_custom,
    enhance_ridges_opencv,
    sobel_gradients_custom,
)
from src.smoothing import (
    convolve2d_custom,
    gaussian_kernel_2d,
    gaussian_smooth_custom,
    gaussian_smooth_opencv,
)
from src.thinning import (
    dilate_custom,
    erode_custom,
    morph_close_custom,
    morph_open_custom,
    morph_opencv,
    zhang_suen_thinning_custom,
)

__all__ = [
    "Detection",
    "EvaluationMetrics",
    "adaptive_background_subtraction",
    "background_subtraction",
    "background_subtraction_custom",
    "background_subtraction_opencv",
    "build_background_model_custom",
    "connected_components_custom",
    "convolve2d_custom",
    "count_objects",
    "detect_objects",
    "dilate_custom",
    "draw_detections",
    "enhance_ridges_custom",
    "enhance_ridges_opencv",
    "erode_custom",
    "evaluate_mask",
    "frame_difference_custom",
    "frame_difference_opencv",
    "frame_differencing",
    "gaussian_kernel_2d",
    "gaussian_smooth_custom",
    "gaussian_smooth_opencv",
    "load_frame",
    "load_roi_mask",
    "load_sequence_paths",
    "minmax_normalize_custom",
    "minmax_normalize_opencv",
    "morph_close_custom",
    "morph_open_custom",
    "morph_opencv",
    "opencv_detect_objects",
    "otsu_threshold_custom",
    "parse_cdnet_groundtruth",
    "save_comparison_figure",
    "sobel_gradients_custom",
    "threshold_custom",
    "threshold_opencv",
    "to_grayscale_custom",
    "to_grayscale_opencv",
    "zhang_suen_thinning_custom",
    "zscore_normalize_custom",
]

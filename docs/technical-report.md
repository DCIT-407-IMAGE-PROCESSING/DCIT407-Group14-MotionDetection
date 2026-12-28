# DCIT 407 Technical Project Report — Motion Detection for Surveillance

**Course:** DCIT 407 — Image Processing (University of Ghana)  
**Group:** Group 14  
**Main Group Leader:** Christian Agyapong (`22054189`)  
**Dataset:** CDnet 2014 Change Detection Dataset (`baseline/highway`)

---

## 1. Executive Summary

This project implements a modular, first-principles image-processing pipeline for surveillance motion detection and moving-object counting in Python and NumPy, benchmarked against equivalent OpenCV routines. Deep learning and pretrained detectors were excluded by design so that each fundamental stage—grayscale conversion, normalization, Gaussian smoothing, ridge enhancement, motion extraction, binarization, morphological filtering, Zhang-Suen thinning, connected-component labeling, and quantitative evaluation—could be studied mathematically, implemented from scratch, and measured quantitatively.

Evaluated on the **CDnet 2014 Highway** sequence (frames `470–570`, `240 × 320` resolution, respecting `ROI.bmp` and ignoring unknown boundary labels `85`/`170`), the full integrated pipeline achieved its strongest performance when combining median background subtraction with normalization, Gaussian smoothing, and Sobel/Laplacian ridge enhancement (`alpha = 0.25`):

- **Mean IoU:** `0.6337` (up from `0.5283` without ridge enhancement)
- **Mean Precision:** `0.8279`
- **Mean Recall:** `0.7326`
- **Mean F1-score:** `0.7624` (up from `0.6733`)
- **Processing speed:** `12.59 ms/frame`

---

## 2. Dataset & Ground-Truth Conventions

Experiments use the **CDnet 2014 `baseline/highway`** traffic-surveillance sequence:
- **Resolution:** `240 × 320` RGB input frames (`in000470.jpg` – `in000570.jpg` for the main evaluation window)
- **Region of Interest:** `ROI.bmp` restricts evaluation to the monitored roadway region
- **Ground-truth mask conventions** (handled by `parse_cdnet_groundtruth` in `src/preprocessing.py`):
  - `0`: Static background
  - `50`: Hard shadow (treated as non-foreground in binary mask evaluation)
  - `85`: Outside ROI (excluded from scoring)
  - `170`: Unknown motion boundary (excluded from scoring)
  - `255`: Moving foreground object

Because the full CDnet 2014 archive is multi-gigabyte, raw datasets and generated output dumps are excluded from Git via `.gitignore`, while full-sequence experiments are executed reproducibly in Kaggle (`notebooks/full_pipeline_kaggle.ipynb`).

---

## 3. System Architecture & First-Principles Implementations

All pipeline stages are implemented as modular Python functions in `src/` and orchestrated end-to-end by `run_pipeline` in `main.py`:

| Stage | Module | Custom NumPy Implementation | OpenCV Comparison |
|---|---|---|---|
| 1. Acquisition & Grayscale | `src/preprocessing.py` | `to_grayscale_custom` (ITU-R BT.601: $0.299R + 0.587G + 0.114B$) | `to_grayscale_opencv` (`cv2.cvtColor`) |
| 2. Normalization | `src/normalization.py` | `minmax_normalize_custom`, `zscore_normalize_custom` | `minmax_normalize_opencv` (`cv2.normalize`) |
| 3. Smoothing | `src/smoothing.py` | `gaussian_kernel_2d`, `convolve2d_custom`, `gaussian_smooth_custom` | `gaussian_smooth_opencv` (`cv2.GaussianBlur`) |
| 4. Ridge Enhancement | `src/ridge_enhancement.py` | `sobel_gradients_custom`, `enhance_ridges_custom` (Sobel + Laplacian blend) | `enhance_ridges_opencv` (`cv2.Sobel`, `cv2.Laplacian`) |
| 5. Motion Extraction | `src/motion_extraction.py` | `frame_differencing`, `background_subtraction`, `adaptive_background_subtraction`, `build_background_model_custom` (median/mean) | `frame_difference_opencv`, `background_subtraction_opencv` (`cv2.absdiff`, `cv2.accumulateWeighted`) |
| 6. Binarization | `src/binarization.py`, `src/motion_binarization.py` | `threshold_custom`, `binary_threshold`, `otsu_threshold_custom` (between-class variance maximization) | `threshold_opencv` (`cv2.threshold` / `THRESH_OTSU`) |
| 7. Morphology & Thinning | `src/thinning.py`, `src/motion_morphology.py` | `erode_custom`, `dilate_custom`, `morph_open_custom`, `morph_close_custom`, `zhang_suen_thinning_custom` | `morph_opencv` (`cv2.morphologyEx`) |
| 8. Object Detection & Counting | `src/object_detection.py` | `connected_components_custom` (BFS flood-fill, 4/8-connectivity), `detect_objects`, `count_objects`, `draw_detections` | `opencv_detect_objects` (`cv2.connectedComponentsWithStats`) |
| 9. Evaluation & Visuals | `src/evaluation.py` | `compute_confusion_counts`, `evaluate_mask`, `save_comparison_figure`, `run_highway_evaluation` | Verified against `scikit-learn` & pixel confusion counts |

---

## 4. Experimental Results

### 4.1 Motion Extraction Baseline (Frames 521–570, Motion-Only Stage)

Evaluated in `MOTION_EXTRACTION_REPORT.md` and `docs/performance-evaluation.md` (with 3×3 morphological opening and thresholds tuned on validation frames `471–520`):

| Method | Threshold | Precision | Recall | F1-score | IoU | Time/frame |
|---|---:|---:|---:|---:|---:|---:|
| Frame Differencing | 10 | 0.8232 | 0.1012 | 0.1802 | 0.0990 | 1.53 ms |
| Fixed Background Subtraction | 25 | 0.5200 | 0.8734 | 0.6519 | 0.4835 | 1.18 ms |
| Adaptive Background (`alpha=0.05`) | 15 | 0.5101 | 0.6812 | 0.5833 | 0.4118 | 1.33 ms |

![Comparison of the three motion methods on Frame 530](comparison_530.png)

*Figure 1: Pixel error comparison on Highway Frame 530 (`docs/comparison_530.png` — green: true positive, red: false positive, blue: false negative).*

**Observations:**
- Frame differencing misses vehicle interiors and slow-moving regions (`Recall = 0.1012`), leaving mostly leading/trailing edges.
- Fixed background subtraction captures full vehicle silhouettes (`Recall = 0.8734`) at the cost of shadow and foliage false alarms (`Precision = 0.5200`).

---

### 4.2 Full 9-Stage Integrated Pipeline on Kaggle (Frames 470–570)

Executed in `notebooks/full_pipeline_kaggle.ipynb` across frames `470–570` (`ROI.bmp` applied, `min_area = 50`, `3×3` opening + closing):

| Configuration | Mean IoU | Mean Precision | Mean Recall | Mean F1 | Avg Objects/Frame | Avg Time (ms/frame) |
|---|---:|---:|---:|---:|---:|---:|
| Background + Fixed (`t=0.10`) | 0.5283 | 0.6923 | 0.7065 | 0.6733 | 1.52 | 20.95 |
| Background + Otsu | 0.5074 | 0.7967 | 0.6047 | 0.6582 | 1.34 | 13.47 |
| **Background + Ridge (`0.25`) + Fixed (`t=0.10`)** | **0.6337** | **0.8279** | **0.7326** | **0.7624** | **1.55** | **12.59** |
| Frame Diff + Otsu | 0.0410 | 0.1900 | 0.6526 | 0.0722 | 47.96 | 76.24 |

![Stage-by-stage progression on Highway Frame 530](kaggle_stage_progression_530.png)

*Figure 2: Six-stage visual progression on Highway Frame 530 (`docs/kaggle_stage_progression_530.png`): (1) Original frame, (2) Normalized & smoothed, (3) Ridge enhanced, (4) Cleaned binary motion mask, (5) Zhang-Suen thinned skeleton, and (6) Connected-component bounding box detection (`1` vehicle).*

**Key Findings:**
1. **Preprocessing + Ridge Enhancement substantially improve accuracy:** Adding min-max normalization, `5×5` Gaussian smoothing, and Sobel/Laplacian ridge enhancement (`alpha = 0.25`) increased **Mean F1 from `0.6733` to `0.7624` (+0.0891)** and **Mean IoU from `0.5283` to `0.6337` (+0.1054)** while raising Precision to `0.8279`.
2. **Why `Frame Diff + Otsu` fails (`F1 = 0.0722`, `47.96` objects/frame):** Otsu's global thresholding always partitions pixel intensities into two classes. On low-motion or near-empty frame differences, Otsu splits camera/compression noise across the road, producing dozens of small false-positive regions.

---

### 4.3 Custom NumPy vs. OpenCV Parity & Runtime Benchmark (Frame 530)

Measured in Kaggle (`notebooks/full_pipeline_kaggle.ipynb`) on Highway Frame 530 (`240 × 320`):

| Stage | Custom (ms) | OpenCV (ms) | Difference vs. OpenCV |
|---|---:|---:|---|
| Normalization | 0.46 | 0.23 | `0.000000` (max abs diff) |
| Gaussian Smoothing (`5×5`, `sigma=1.0`) | 3.23 | 1.99 | `0.183720` (edge vs. reflect-101 border handling) |
| Ridge Enhancement (`alpha=0.25`) | 3.14 | 0.75 | `0.074098` (gradient boundary scaling) |
| Frame Differencing | 0.21 | 0.13 | `0.000000` (max abs diff) |
| Otsu Thresholding | 0.78 | 0.32 | `0` differing pixels |
| Morphological Opening (`3×3`) | 0.69 | 0.24 | `0` differing pixels |
| Object Detection (8-connected, `min_area=50`) | 12.44 | 1.69 | `0` object count difference |

Custom NumPy implementations match OpenCV outputs identically on discrete/exact stages (normalization, frame differencing, Otsu, morphology, connected-component counts) while remaining fast enough for offline surveillance evaluation; C++-backed OpenCV kernels provide a ~2×–7× speedup on per-pixel loops such as flood-fill connected components.

---

## 5. Quality Assurance & Automated Testing

The repository includes `48` automated tests (`python -m pytest -v`) spanning all modules:
- `tests/test_motion_extraction.py` (`10` tests): Frame differencing, fixed & adaptive background subtraction, input validation.
- `tests/test_motion_binarization.py` (`6` tests): Threshold bounds, uint8 output masks, type/dimension checks.
- `tests/test_motion_morphology.py` (`7` tests): Erosion, dilation, opening, invalid kernels, binary mask validation.
- `tests/test_object_detection.py` (`16` tests): 4/8-connectivity, min/max area filtering, border components, exact parity with `cv2.connectedComponentsWithStats` (seed `407`), non-mutating annotation rendering.
- `tests/test_pipeline.py` (`9` tests): Custom-vs-OpenCV checks for grayscale, normalization, Gaussian smoothing, ridge enhancement, Otsu, morphology + Zhang-Suen thinning, CDnet `85`/`170` label masking, and full end-to-end synthetic pipeline execution.

---

## 6. Limitations & Future Work

1. **Shadows & gradual illumination shifts:** Hard shadows (`CDnet` label `50`) connected to vehicles can slightly enlarge bounding boxes; adding HSV chromaticity shadow suppression would further boost Precision/IoU.
2. **Sparse-motion Otsu thresholding:** Global Otsu should be gated by a minimum difference-energy check so empty frames do not amplify background noise.
3. **Moving cameras (PTZ):** Static median or fixed background models assume a stationary camera; moving-camera sequences such as CDnet `PTZ/continuousPan` require frame alignment (homography/optical-flow stabilization) prior to background subtraction.
4. **Multi-object tracking:** Assigning persistent IDs across frames (e.g., centroid/IoU association) would extend per-frame counting into trajectory tracking.

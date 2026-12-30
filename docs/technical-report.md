# DCIT 407 Technical Project Report — Motion Detection for Surveillance

**Course:** DCIT 407 — Image Processing (Department of Computer Science, University of Ghana)  
**Group:** Group 14 (11 Members)  
**Main Group Leader:** Christian Agyapong (Student ID: `22054189`)  
**Repository:** `DCIT407-Group14-MotionDetection`  
**Primary Benchmark Dataset:** CDnet 2014 Change Detection Dataset (`highway`, `office`, `peopleInShade`, `pedestrians`, `busStation`, `PETS2006`)  
**Date:** December 2026

---

## Abstract

This report presents the design, mathematical formulation, first-principles implementation, experimental evaluation, and interactive deployment of a classical image-processing motion detection and object-counting system for surveillance video. In accordance with DCIT 407 guidelines, deep learning and pretrained neural detectors were deliberately excluded. Instead, every stage of the 9-stage pipeline—grayscale conversion, intensity normalization and auto-exposure compensation, Gaussian smoothing, Sobel–Laplacian ridge enhancement, motion extraction (frame differencing, fixed, median, and adaptive background subtraction), binarization (fixed and Otsu thresholding), chromaticity shadow suppression, morphological filtering, Zhang–Suen skeletonization, connected-component labeling, and quantitative evaluation—was implemented from scratch using Python and NumPy and benchmarked against equivalent OpenCV routines.

Evaluated quantitatively on **101 frames** of **CDnet 2014 Highway** (`470–570`) in Kaggle, combining median background modeling with normalization, Gaussian smoothing, and ridge enhancement (`alpha = 0.25`) achieved **Mean IoU `0.6337`**, **Mean Precision `0.8279`**, **Mean Recall `0.7326`**, and **Mean F1 `0.7624`** at **`12.59 ms/frame`**, outperforming the unenhanced baseline (`Mean F1 = 0.6733`). Across **6 diverse CDnet 2014 scenes** in our custom FastAPI web studio, adding median exposure-gain normalization and normalized-RGB chromaticity shadow suppression eliminated global lighting drift and outdoor sunlight-shift artefacts—raising **Highway (`#470 → #530`)** from `F1 = 0.2258` to **`0.7902`**, **Office (`#570 → #1050`)** from `0.3559` (`13` detections) to **`0.9503`** (`3` detections on the person), and **People in Shade (`#250 → #450`)** from `0.6394` (`0.4797` before shadow suppression) to **`0.7270`** (`1` clean detection). Custom NumPy stages matched OpenCV with **exact zero difference** on normalization, frame differencing, Otsu thresholding, morphological opening, and connected-component object counts, and all **`70` automated tests** pass.

---

## Table of Contents

1. Introduction
2. Theory & Mathematical Background
3. Methodology & System Architecture
4. Dataset, Sources & Ethical Considerations
5. Results & Quantitative Evaluation
6. Discussion, Failure Cases & Real-World Applications
7. Quality Assurance & Software Verification
8. Conclusion & Future Work
9. References
10. Appendix A: Group Member Task Allocation

---

## 1. Introduction

### 1.1 Background and Motivation

Automated motion detection is the foundational layer of intelligent video surveillance, traffic monitoring, crowd analysis, and perimeter security. Given a sequence of frames captured by a stationary camera, a motion detection system aims to separate **moving foreground objects** (such as vehicles and pedestrians) from the **static background** (such as roads, walls, trees, and furniture), producing clean binary motion masks from which individual objects can be localized and counted.

Although modern computer vision systems frequently rely on large deep-learning detectors, classical image-processing pipelines remain highly valuable for several reasons:

1. **Interpretability:** Every threshold, kernel, and morphological operation corresponds directly to a transparent mathematical rule whose effect can be inspected visually.
2. **Low Computational Footprint:** Classical algorithms run efficiently on standard CPUs without GPUs, large model weights, or labelled training sets.
3. **Educational Foundations:** Building each algorithm from first principles in NumPy develops a deep understanding of spatial filtering, histogram statistics, binary morphology, and graph traversal.

### 1.2 Problem Statement

Naive motion detection—subtracting one video frame directly from another—performs poorly on real surveillance footage because real-world scenes contain:

- **Sensor and compression noise** that produces scattered false-positive pixels.
- **Dynamic background clutter** such as swaying tree branches and rippling shadows.
- **Auto-exposure drift** where an indoor camera globally brightens or dims between frames.
- **Cast shadows and shifting sunlight** that alter pixel intensity without changing underlying surface color.
- **Sparse motion frames** where global automatic thresholding amplifiers noise into dozens of false detections.

### 1.3 Project Objectives

The objectives of DCIT 407 Group 14 were to:

1. Design and implement a modular 9-stage motion detection and object-counting pipeline in Python and NumPy from first principles.
2. Compare custom NumPy implementations directly against equivalent OpenCV functions for both numerical accuracy and runtime.
3. Investigate the impact of normalization, Gaussian smoothing, ridge enhancement, thresholding strategies, exposure-gain compensation, chromaticity shadow suppression, morphology, and Zhang–Suen thinning on detection quality.
4. Evaluate the system quantitatively on publicly available **CDnet 2014** surveillance sequences using **IoU, Precision, Recall, F1-score, Accuracy, object counts, and processing time**.
5. Deliver a reproducible repository (`README.md`, `requirements.txt`, bundled `samples/`, Kaggle notebooks, `70` automated tests) and an interactive web studio for live demonstration and image upload analysis.

### 1.4 Scope

This project intentionally excludes deep learning and pretrained models from the core pipeline. All experiments target stationary-camera surveillance sequences from CDnet 2014. Moving-camera sequences (such as PTZ panning) are discussed as limitations and future work.

---

## 2. Theory & Mathematical Background

Each stage in our pipeline rests on established digital image processing principles. This section summarizes the exact mathematical formulations implemented in `src/` and `app.py`.

### 2.1 Grayscale Conversion (`src/preprocessing.py`)

A 3-channel color image $I(x, y) = (B, G, R)$ (OpenCV BGR channel order) is converted into a single luminance intensity image $Y(x, y)$ using the **ITU-R BT.601** perceptual luminance weights, which reflect human sensitivity to green light over red and blue:

$$Y(x, y) = 0.299\,R(x, y) + 0.587\,G(x, y) + 0.114\,B(x, y)$$

### 2.2 Image Normalization & Auto-Exposure Compensation (`src/normalization.py`, `app.py`)

#### Min–Max Normalization

Linearly rescales intensity values from $[I_{\min}, I_{\max}]$ to a target range $[a, b]$ (typically $[0, 1]$):

$$I_{\text{norm}}(x, y) = a + \frac{I(x, y) - I_{\min}}{I_{\max} - I_{\min} + \varepsilon}(b - a)$$

When $I_{\max} - I_{\min} < 10^{-8}$ (a constant image), all pixels map safely to $a$ to prevent division by zero.

#### Z-Score Standardization

Centers the image to zero mean $\mu$ and unit standard deviation $\sigma$:

$$I_z(x, y) = \frac{I(x, y) - \mu}{\sigma + \varepsilon}, \quad \mu = \frac{1}{HW}\sum_{x,y} I(x,y), \quad \sigma = \sqrt{\frac{1}{HW}\sum_{x,y}(I(x,y) - \mu)^2}$$

#### Median Auto-Exposure Gain Compensation

When evaluating a single reference frame $I_{\text{ref}}$ against a later frame $I_{\text{curr}}$ from an auto-exposing camera, global brightness scales approximately multiplicatively: $I_{\text{curr}} \approx g \cdot I_{\text{ref}}$. Because moving foreground objects occupy a minority of pixels, the **median** intensity ratio estimates the global camera gain $g$ robustly without being biased by vehicles or people:

$$g = \operatorname{median}_{x,y}\!\left(\frac{I_{\text{curr}}(x,y) + c}{I_{\text{ref}}(x,y) + c}\right), \qquad \tilde{I}_{\text{ref}}(x,y) = \operatorname{clip}\!\left(g \cdot I_{\text{ref}}(x,y),\, 0,\, 1\right)$$

with stabilization constant $c = 0.02$ to avoid amplifying dark-pixel noise.

### 2.3 Gaussian Smoothing & 2-D Spatial Convolution (`src/smoothing.py`)

To suppress high-frequency camera noise and minor texture jitter before computing gradients or differences, each frame is convolved with a normalized 2-D Gaussian kernel of odd size $k \times k$ (radius $r = \lfloor k / 2 \rfloor$) and standard deviation $\sigma > 0$:

$$G(u, v) = \frac{1}{Z} \exp\!\left(-\frac{u^2 + v^2}{2\sigma^2}\right), \qquad Z = \sum_{u=-r}^{r}\sum_{v=-r}^{r} \exp\!\left(-\frac{u^2 + v^2}{2\sigma^2}\right)$$

Spatial filtering with edge-replicated padding produces:

$$I_{\text{smooth}}(x, y) = \sum_{u=-r}^{r}\sum_{v=-r}^{r} G(u, v)\, I(x + u, y + v)$$

Notice that larger $k$ or $\sigma$ increases noise suppression at the expense of slightly softening narrow object boundaries.

### 2.4 Ridge & Structural Edge Enhancement (`src/ridge_enhancement.py`)

We enhance structural object boundaries by blending first-order (**Sobel**) gradient magnitude and second-order (**Laplacian**) curvature response back into the smoothed image. The discrete $3 \times 3$ convolution kernels are:

$$S_x = \begin{bmatrix}-1 & 0 & 1\\-2 & 0 & 2\\-1 & 0 & 1\end{bmatrix}, \quad S_y = \begin{bmatrix}-1 & -2 & -1\\0 & 0 & 0\\1 & 2 & 1\end{bmatrix}, \quad L = \begin{bmatrix}0 & 1 & 0\\1 & -4 & 1\\0 & 1 & 0\end{bmatrix}$$

Let $G_x = I * S_x$, $G_y = I * S_y$, gradient magnitude $M = \sqrt{G_x^2 + G_y^2}$, and normalized ridge response:

$$R = \operatorname{MinMax}_{[0,1]}\!\left(0.5\,M + 0.5\,|I * L|\right)$$

The ridge-enhanced image with blending weight $\alpha \ge 0$ (default $\alpha = 0.25$) is:

$$I_{\text{enh}}(x, y) = \operatorname{clip}\!\left(I(x, y) + \alpha\,R(x, y),\, 0,\, 1\right)$$

### 2.5 Motion Extraction (`src/motion_extraction.py`)

Three complementary motion-extraction methods are implemented:

1. **Consecutive Frame Differencing:** Measures change between adjacent frames $I_{t-1}$ and $I_t$:
   $$D_t(x, y) = |I_t(x, y) - I_{t-1}(x, y)|$$
   Fast and immune to long-term lighting drift, but produces hollow silhouettes ("double-edge" effect) and misses slow-moving interiors.

2. **Fixed / Temporal Median Background Subtraction:** Compares frame $I_t$ against a reference background model $B(x, y)$. For a sequence of $N$ frames, the pixel-wise temporal median is resistant to moving foreground outliers:
   $$B_{\text{med}}(x, y) = \operatorname{median}_{t \in \{1,\dots,N\}} I_t(x, y), \qquad D_t(x, y) = |I_t(x, y) - B_{\text{med}}(x, y)|$$

3. **Adaptive Running-Average Background Subtraction:** Updates the background model continuously at learning rate $\alpha \in (0, 1]$ (default $\alpha = 0.05$):
   $$D_t(x, y) = |I_t(x, y) - B_{t-1}(x, y)|, \qquad B_t(x, y) = (1 - \alpha)\,B_{t-1}(x, y) + \alpha\,I_t(x, y)$$

### 2.6 Binarization & Otsu's Thresholding (`src/binarization.py`, `src/motion_binarization.py`)

#### Fixed Thresholding

Classifies each pixel in motion score map $D(x, y)$ as foreground (`255`) or background (`0`) given threshold $T$:

$$M(x, y) = \begin{cases} 255 & \text{if } D(x, y) \ge T \\ 0 & \text{otherwise} \end{cases}$$

#### Otsu's Optimal Global Thresholding

From the normalized intensity histogram $p_i = h_i / (HW)$ ($i = 0, \dots, 255$), Otsu's method searches for the threshold $k^*$ maximizing the **between-class variance** $\sigma_B^2(k)$:

$$\omega_0(k) = \sum_{i=0}^{k} p_i, \quad \mu(k) = \sum_{i=0}^{k} i\,p_i, \quad \mu_T = \sum_{i=0}^{255} i\,p_i$$

$$\sigma_B^2(k) = \frac{\left(\mu_T\,\omega_0(k) - \mu(k)\right)^2}{\omega_0(k)\left(1 - \omega_0(k)\right)}, \qquad k^* = \arg\max_{0 \le k \le 255} \sigma_B^2(k)$$

### 2.7 Chromaticity-Based Shadow & Sunlight-Shift Suppression (`app.py`)

Cast shadows and shifting outdoor sunlight primarily alter **brightness** while preserving **color proportions** (chromaticity). We compute stabilized normalized RGB chromaticity for both frames:

$$c_k(x, y) = \frac{I_k(x, y)}{\sum_{j \in \{B,G,R\}} I_j(x, y) + 0.08}, \qquad \Delta c(x, y) = \max_{k \in \{B,G,R\}} \left|c_k^{\text{ref}}(x, y) - c_k^{\text{curr}}(x, y)\right|$$

After Gaussian smoothing $\widetilde{\Delta c}$, a pixel flagged as foreground is suppressed if it exhibits negligible color change ($\widetilde{\Delta c} < 0.022$) together with moderate luminance change ($|I_{\text{curr}}^{\text{smooth}} - I_{\text{ref}}^{\text{smooth}}| < 0.30$). This removes shifting sunlight seams and mild shadows while preserving colored or high-contrast moving objects.

### 2.8 Morphological Processing & Zhang–Suen Thinning (`src/thinning.py`, `src/motion_morphology.py`)

Using a square structuring element $B_k$ of odd size $k \times k$ (default $3 \times 3$):

- **Erosion:** $(M \ominus B_k)(x, y) = 1 \iff \forall (u,v) \in B_k,\; M(x+u, y+v) = 1$ (shrinks blobs, removes isolated noise).
- **Dilation:** $(M \oplus B_k)(x, y) = 1 \iff \exists (u,v) \in B_k,\; M(x+u, y+v) = 1$ (expands blobs, bridges narrow gaps).
- **Opening:** $M \circ B_k = (M \ominus B_k) \oplus B_k$ (eliminates small speckles while preserving object scale).
- **Closing:** $M \bullet B_k = (M \oplus B_k) \ominus B_k$ (fills small interior holes inside foreground silhouettes).

#### Zhang–Suen Thinning

Iteratively reduces foreground silhouettes to 1-pixel-wide skeletons preserving topology and connectivity. For each foreground pixel $P_1$ and its 8-connected clockwise neighbors $P_2, P_3, \dots, P_9$:

- $N(P_1) = \sum_{i=2}^{9} P_i$ (number of foreground neighbors),
- $T(P_1)$ = number of `0 → 1` transitions in the circular sequence $(P_2, P_3, \dots, P_9, P_2)$.

A pixel is deleted in Sub-iteration 1 when $2 \le N(P_1) \le 6$, $T(P_1) = 1$, $P_2 P_4 P_6 = 0$, and $P_4 P_6 P_8 = 0$. Sub-iteration 2 replaces the product conditions with $P_2 P_4 P_8 = 0$ and $P_2 P_6 P_8 = 0$. The loop terminates when no pixels are deleted or `max_iters` is reached.

### 2.9 Connected-Component Object Detection & Counting (`src/object_detection.py`)

Binary masks are segmented into discrete moving objects using **Breadth-First Search (BFS) flood-fill** with either 4-connectivity (cardinal neighbors) or 8-connectivity (including diagonals). Each connected region yields:

- Bounding box $(x, y, w, h) = (x_{\min}, y_{\min}, x_{\max} - x_{\min} + 1, y_{\max} - y_{\min} + 1)$,
- Pixel area $A$ (number of pixels in the component).

Regions failing $A_{\min} \le A \le A_{\max}$ (default $A_{\min} = 50$ px in studio/Kaggle experiments, `25` px default helper) are rejected as residual noise. Surviving objects are sorted deterministically by $(y, x)$ and numbered for annotation.

### 2.10 Evaluation Metrics (`src/evaluation.py`)

Let $TP, FP, FN, TN$ denote pixel counts evaluated **only over valid ROI pixels** (excluding CDnet labels `85` and `170`):

$$\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}$$

$$\text{F1-score} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2\,TP}{2\,TP + FP + FN}$$

$$\text{IoU} = \frac{TP}{TP + FP + FN}, \qquad \text{Accuracy} = \frac{TP + TN}{TP + FP + FN + TN}$$

Per-frame latency (ms/frame) is measured using `time.perf_counter()`.

---

## 3. Methodology & System Architecture

### 3.1 Modular Pipeline Design

The project follows a strict modular architecture where each stage resides in `src/` and exposes both a **custom NumPy implementation** and an **OpenCV reference function** sharing a unified NumPy array contract (`float32` normalized images in `[0, 1]` $\to$ `uint8 {0, 255}` binary masks $\to$ immutable `Detection` objects):

```text
Input Frame(s) / Reference Background
        │
        ▼
1. Acquisition & Grayscale (src/preprocessing.py)
        │
        ▼
2. Normalization & Exposure-Gain Fix (src/normalization.py, app.py)
        │
        ▼
3. 2-D Gaussian Smoothing (src/smoothing.py)
        │
        ▼
4. Sobel + Laplacian Ridge Enhancement (src/ridge_enhancement.py)
        │
        ▼
5. Motion Extraction (src/motion_extraction.py)
   [Frame Diff | Fixed / Median BG | Adaptive Running Average]
        │
        ▼
6. Binarization / Thresholding (src/binarization.py, src/motion_binarization.py)
   [Fixed Threshold | Custom Otsu]
        │
        ▼
7. Shadow Suppression, Morphology & Thinning (src/thinning.py, src/motion_morphology.py, app.py)
   [Opening -> Closing -> Chromaticity Filter -> Zhang-Suen Thinning]
        │
        ▼
8. Connected-Component Object Detection & Counting (src/object_detection.py)
        │
        ▼
9. Evaluation & Side-by-Side Visualization (src/evaluation.py)
```

### 3.2 Execution Entry Points

| Entry Point | Purpose |
|---|---|
| `main.py` | End-to-end CLI running on any frame directory (`--input-dir`, `--gt-dir`, `--roi`, `--start-frame`, `--max-frames`, `--save-vis`, `--save-stages`) or synthetic `--demo`. |
| `app.py` + `web/` | Custom **FastAPI + HTML/CSS/JS** interactive studio (**Surveillance Motion Detection Studio**) supporting 6 CDnet scenes, custom reference/current frame pickers, parameter presets, **Auto-Exposure Compensation**, **Chromaticity Shadow Suppression**, **Basic vs. Final** comparison, manual-trigger **Upload Images** mode, PNG download, and click-to-enlarge **lightbox previews**. |
| `notebooks/full_pipeline_kaggle.ipynb` | Executed Kaggle notebook benchmarking 4 full-pipeline configurations, 6-panel Frame 530 visualization, and 7-stage Custom-vs-OpenCV parity across 101 Highway frames. |
| `notebooks/performance_evaluation.ipynb` | Executed Kaggle evaluation notebook verifying motion-only metrics against `scikit-learn` and generating `docs/comparison_530.png`. |
| `notebooks/object_detection_counting.ipynb` | Kaggle experiment demonstrating custom BFS flood-fill counting vs. `cv2.connectedComponentsWithStats`. |

### 3.3 Module-to-OpenCV Reference Mapping

| Stage | Module | Custom NumPy Functions | OpenCV Equivalent |
|---|---|---|---|
| 1. Grayscale | `src/preprocessing.py` | `to_grayscale_custom` | `to_grayscale_opencv` (`cv2.cvtColor`) |
| 2. Normalization | `src/normalization.py` | `minmax_normalize_custom`, `zscore_normalize_custom` | `minmax_normalize_opencv` (`cv2.normalize`) |
| 3. Smoothing | `src/smoothing.py` | `gaussian_kernel_2d`, `convolve2d_custom`, `gaussian_smooth_custom` | `gaussian_smooth_opencv` (`cv2.GaussianBlur`) |
| 4. Ridge Enhancement | `src/ridge_enhancement.py` | `sobel_gradients_custom`, `enhance_ridges_custom` | `enhance_ridges_opencv` (`cv2.Sobel`, `cv2.Laplacian`) |
| 5. Motion Extraction | `src/motion_extraction.py` | `frame_differencing`, `background_subtraction`, `adaptive_background_subtraction`, `build_background_model_custom` | `frame_difference_opencv`, `background_subtraction_opencv` (`cv2.absdiff`, `cv2.accumulateWeighted`) |
| 6. Binarization | `src/binarization.py`, `src/motion_binarization.py` | `threshold_custom`, `binary_threshold`, `otsu_threshold_custom` | `threshold_opencv` (`cv2.threshold`) |
| 7. Morphology & Thinning | `src/thinning.py`, `src/motion_morphology.py` | `erode_custom`, `dilate_custom`, `morph_open_custom`, `morph_close_custom`, `zhang_suen_thinning_custom` | `morph_opencv` (`cv2.morphologyEx`) |
| 8. Object Detection | `src/object_detection.py` | `connected_components_custom`, `detect_objects`, `count_objects`, `draw_detections` | `opencv_detect_objects` (`cv2.connectedComponentsWithStats`) |
| 9. Evaluation | `src/evaluation.py` | `compute_confusion_counts`, `evaluate_mask`, `save_comparison_figure`, `run_highway_evaluation` | Cross-checked vs. `scikit-learn` |

---

## 4. Dataset, Sources & Ethical Considerations

### 4.1 CDnet 2014 Benchmark Dataset

We evaluate on **6 sequences** from the publicly available **CDnet 2014 Change Detection Benchmark Dataset** (Wang et al., 2014), chosen to cover outdoor traffic, indoor lighting drift, heavy cast shadows, multi-person scenes, and higher-resolution concourse surveillance:

| Sequence | Category | Resolution | Frames | Temporal ROI | Primary Challenge |
|---|---|---|---:|---|---|
| `highway` | baseline | `320 × 240` | 1,700 | `470–1700` | Multi-lane vehicles, swaying tree foliage |
| `office` | baseline | `360 × 240` | 2,050 | `570–2050` | Indoor camera auto-exposure drift (~+17%) |
| `peopleInShade` | shadow | `380 × 244` | 1,199 | `250–1199` | Shifting outdoor sunlight seams & cast shadows |
| `pedestrians` | baseline | `360 × 240` | 1,099 | `300–1099` | Multiple pedestrians & cyclists outdoors |
| `busStation` | shadow | `360 × 240` | 1,250 | `300–1250` | Commuters near reflective doors & shadows |
| `PETS2006` | baseline | `720 × 576` | 1,200 | `300–1200` | Higher-resolution station concourse, moving train |

### 4.2 Ground-Truth Conventions

Handled automatically by `parse_cdnet_groundtruth` in `src/preprocessing.py`:

- `0`: Static background (scored as `0`).
- `50`: Hard shadow (scored as `0` in binary foreground evaluation).
- `85`: Outside spatial ROI (excluded from evaluation).
- `170`: Unknown motion boundary (excluded from evaluation).
- `255`: Moving foreground object (scored as `1`).

### 4.3 Sources, Licence & Reproducibility

- **Official Benchmark:** https://www.changedetection.net/
- **Kaggle Mirror:** https://www.kaggle.com/datasets?search=CDnet+2014
- **Hugging Face Mirrors:** `haiduonghuynhle/changedetection-2012-highway` (`highway`, `office`, `peopleInShade`) and `tauseefakhund/D2-CDNet` (`pedestrians`, `busStation`, `PETS2006`).
- **Licence & Ethics:** CDnet 2014 is publicly distributed for **non-commercial academic and research use** with proper citation. No private or unconsented photographs of individuals were captured by the team. Large raw sequences are excluded via `.gitignore`, while a lightweight **`samples/`** directory (`~157 KB`, 5 real frame pairs + ground-truth masks) is committed directly so anyone cloning the repository can reproduce live detections immediately.

---

## 5. Results & Quantitative Evaluation

### 5.1 Motion Extraction Baseline (Highway Frames `521–570`, Motion-Only Stage)

From `MOTION_EXTRACTION_REPORT.md` and `docs/performance-evaluation.md`, thresholds were tuned on validation frames `471–520` and evaluated on held-out test frames `521–570` with `3×3` morphological opening (without preprocessing or ridge enhancement):

| Method | Threshold | Precision | Recall | F1-score | IoU | Time/frame |
|---|---:|---:|---:|---:|---:|---:|
| Frame Differencing | 10 | 0.8232 | 0.1012 | 0.1802 | 0.0990 | 1.53 ms |
| Fixed Background Subtraction | 25 | 0.5200 | 0.8734 | **0.6519** | **0.4835** | 1.18 ms |
| Adaptive Background (`alpha=0.05`) | 15 | 0.5101 | 0.6812 | 0.5833 | 0.4118 | 1.33 ms |

![Comparison of the three motion methods on Frame 530](comparison_530.png)

*Figure 1: Pixel-level error map on CDnet Highway Frame 530 (`docs/comparison_530.png` — green: true positive, red: false positive, blue: false negative).*

### 5.2 Full 9-Stage Kaggle Benchmark (Highway Frames `470–570`, 101 Frames)

Executed reproducibly in `notebooks/full_pipeline_kaggle.ipynb` (`ROI.bmp` applied, `min_area = 50`, `3×3` opening + closing, temporal median background model):

| Pipeline Configuration | Mean IoU | Mean Precision | Mean Recall | Mean F1 | Avg Objects/Frame | Avg Time (ms/frame) |
|---|---:|---:|---:|---:|---:|---:|
| Background + Fixed (`t=0.10`) | 0.5283 | 0.6923 | 0.7065 | 0.6733 | 1.52 | 20.95 |
| Background + Otsu | 0.5074 | 0.7967 | 0.6047 | 0.6582 | 1.34 | 13.47 |
| **Background + Ridge (`0.25`) + Fixed (`t=0.10`)** | **0.6337** | **0.8279** | **0.7326** | **0.7624** | **1.55** | **12.59** |
| Frame Diff + Otsu | 0.0410 | 0.1900 | 0.6526 | 0.0722 | 47.96 | 76.24 |

![Stage-by-stage progression on Highway Frame 530](kaggle_stage_progression_530.png)

*Figure 2: Six-stage visual progression on Highway Frame 530 (`docs/kaggle_stage_progression_530.png`): (1) Original frame, (2) Normalized & smoothed, (3) Ridge enhanced, (4) Cleaned binary motion mask, (5) Zhang–Suen thinned skeleton, and (6) Bounding-box object detection (`1` vehicle).*

### 5.3 Multi-Scene Evaluation & Error-Fix Ablation (All 6 CDnet Sequences)

Measured directly using `analyze_frame_pair` in `app.py` (single reference vs. current frame pair, `min_area = 50`, `t = 0.10`, `ridge_alpha = 0.25`, `k = 5`, `sigma = 1.0`):

| Scene (`Ref → Current`) | Res. | Basic Dets | Basic IoU | Basic F1 | Final Dets | Final IoU | Final Prec. | Final Rec. | Final F1 | Final ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `highway` (`#470 → #530`) | `320×240` | 4 | 0.1273 | 0.2258 | **2** | **0.6532** | 0.6879 | 0.9282 | **0.7902** | 102.6 |
| `office` (`#570 → #1050`) | `360×240` | 13 | 0.2164 | 0.3559 | **3** | **0.9054** | 0.9426 | 0.9582 | **0.9503** | 201.8 |
| `peopleInShade` (`#250 → #450`) | `380×244` | 2 | 0.4700 | 0.6394 | **1** | **0.5711** | 0.5768 | 0.9830 | **0.7270** | 276.6 |
| `peopleInShade` (`#430 → #750`) | `380×244` | 5 | 0.7116 | 0.8315 | **2** | **0.7417** | 0.7761 | 0.9436 | **0.8517** | 357.5 |
| `pedestrians` (`#300 → #450`) | `360×240` | 2 | 0.8717 | 0.9314 | **2** | 0.8645 | **1.0000** | 0.8645 | 0.9273 | 120.3 |
| `busStation` (`#295 → #550`) | `360×240` | 2 | 0.5465 | 0.7067 | 3 | 0.5419 | 0.6424 | 0.7760 | 0.7029 | 182.9 |
| `PETS2006` (`#295 → #650`) | `720×576` | 11 | 0.6704 | 0.8027 | **7** | **0.7133** | 0.7906 | 0.8796 | **0.8327** | 1498.3 |

#### Targeted Illumination & Shadow-Suppression Ablations

| Error Scenario | Before Fix | After Fix |
|---|---|---|
| **Office `#1050` auto-exposure drift** (+17% room brightness) | `11` boxes (walls, whiteboard, paper, phone), `IoU = 0.2439`, `F1 = 0.3922` | **`3` boxes (person + legs below desk), `IoU = 0.9012`, `F1 = 0.9480`** (gain norm.) / **`0.9503`** (+ shadow filter) |
| **People in Shade `#250 → #450` shifted sunlight stripe** | `12` boxes (person + diagonal sunlit seam + speckles), `IoU = 0.3155`, `F1 = 0.4797` | **`1` box (person only), `IoU = 0.5711`, `F1 = 0.7270`** |

### 5.4 Custom NumPy vs. OpenCV Parity & Runtime Benchmark (Highway Frame 530)

Measured in Kaggle (`notebooks/full_pipeline_kaggle.ipynb`) on `240 × 320` Highway Frame 530:

| Stage | Custom NumPy (ms) | OpenCV (ms) | Max Difference vs. OpenCV |
|---|---:|---:|---|
| Normalization (`minmax`) | 0.46 | 0.23 | `0.000000` (exact match) |
| Gaussian Smoothing (`5×5`, `sigma=1.0`) | 3.23 | 1.99 | `0.183720` (edge vs. reflect-101 border) |
| Ridge Enhancement (`alpha=0.25`) | 3.14 | 0.75 | `0.074098` (border gradient handling) |
| Frame Differencing | 0.21 | 0.13 | `0.000000` (exact match) |
| Otsu Thresholding | 0.78 | 0.32 | `0` differing pixels |
| Morphological Opening (`3×3`) | 0.69 | 0.24 | `0` differing pixels |
| Object Detection (8-conn., `min_area=50`) | 12.44 | 1.69 | `0` object count difference |

---

## 6. Discussion, Failure Cases & Real-World Applications

### 6.1 Interpretation of Results

1. **Ridge enhancement & smoothing deliver measurable gains:** On the 101-frame Highway benchmark, adding normalization, Gaussian smoothing, and Sobel/Laplacian ridge enhancement (`alpha = 0.25`) lifted **Mean F1 by `+0.0891`** (`0.6733 → 0.7624`) and **Mean IoU by `+0.1054`** (`0.5283 → 0.6337`) while raising Precision to `0.8279`.
2. **Temporal median vs. single-frame subtraction:** Multi-frame median modeling is resilient to transient foreground noise and cast-shadow variance. Single-frame differencing benefits substantially from our exposure-gain and chromaticity filters (`Highway #530` jumps from `F1 = 0.2258` → **`0.7902`**).
3. **NumPy transparency vs. OpenCV speed:** Exact zero differences across five of seven benchmarked stages confirm that our first-principles implementations faithfully reproduce standard image-processing mathematics. OpenCV's C++ kernels execute roughly `2×–7×` faster—most visibly on graph-traversal BFS flood-fill (`1.69 ms` vs. `12.44 ms`) and high-resolution frames (`PETS2006` at `720×576`).

### 6.2 Observed Failure Cases & Limitations

1. **Global Otsu on Sparse Frame Differences (`F1 = 0.0722`, `47.96` objects/frame):** Because Otsu always partitions intensities into two classes, frames with negligible motion split camera grain and JPEG compression noise across the road into dozens of false blobs.
2. **Occluded & Dark Cast Shadows:** Heavy umbra shadows connected directly to a pedestrian (`peopleInShade #250 → #450`, `Recall = 0.9830`, `Precision = 0.5768`) can remain attached to the main bounding box even after chromaticity filtering when shadow darkness drops near black.
3. **Unrelated Image Pairs:** Pixel subtraction requires both frames to share the same stationary camera viewpoint; comparing two unrelated photographs causes the entire frame to exceed threshold.
4. **Moving / Panning Cameras (PTZ):** Static background models fail under camera rotation or zoom (`CDnet PTZ/continuousPan`), requiring frame stabilization (homography/optical flow) prior to subtraction.
5. **Fragmented Bodies Behind Furniture / Railings:** Partial occlusion (e.g., the desk in `Office` splitting the lower legs from the torso, or the glass railing in `PETS2006`) produces multiple bounding boxes per person until higher-level grouping or tracking is added.

### 6.3 Strengths of the Implementation

- **Zero deep-learning dependency** and fully transparent mathematics.
- **Strong generalization across 6 diverse scenes** (outdoor traffic, indoor rooms, courtyard shadows, park walkways, bus stations, train stations).
- **Automatic handling of real-world camera artefacts** (auto-exposure drift and shifting sunlight seams).
- **Interactive web studio & CLI** enabling rapid parameter exploration, manual image upload, zoomed inspection, and immediate reproducibility from `samples/`.

### 6.4 Real-World Applications

- **Smart Traffic Monitoring:** Vehicle presence detection, lane occupancy estimation, and congestion alerts on fixed highway CCTV cameras.
- **Indoor Security & Energy Management:** Intrusion detection in restricted offices/warehouses after hours and automatic lighting/HVAC control based on room occupancy.
- **Public Transit & Pedestrian Analytics:** Counting footfall at bus stops, walkways, and train station concourses to inform safety and scheduling.
- **Edge / Low-Power Embedded Surveillance:** Deploying lightweight classical pipelines on low-cost devices (e.g., Raspberry Pi) where GPU inference is impractical or overly costly.

---

## 7. Quality Assurance & Software Verification

The repository includes **`70` automated `pytest` checks** (`python -m pytest -v`), all passing:

| Test File | Tests | Coverage |
|---|---:|---|
| `tests/test_motion_extraction.py` | 10 | Frame diff, fixed & adaptive background subtraction, input validation |
| `tests/test_motion_binarization.py` | 6 | Fixed threshold bounds, `uint8` output, invalid inputs |
| `tests/test_motion_morphology.py` | 7 | Erosion, dilation, opening, odd kernels, binary validation |
| `tests/test_object_detection.py` | 16 | 4/8-connectivity, area bounds, border boxes, exact OpenCV parity (seed `407`), non-mutating drawing |
| `tests/test_pipeline.py` | 10 | Custom-vs-OpenCV parity across preprocessing, normalization, smoothing, ridge, Otsu, morphology, Zhang–Suen thinning, CDnet `85`/`170` masking, `start_index`, synthetic E2E |
| `tests/test_app.py` | 21 | Upload decode/error handling, resizing, all 6 CDnet scene loaders & FastAPI endpoints, exposure-gain compensation, custom `ref_frame`, chromaticity shadow suppression |

---

## 8. Conclusion & Future Work

Group 14 successfully designed, implemented, benchmarked, and deployed a complete 9-stage classical image-processing motion detection system using Python and NumPy from first principles. Through systematic experiments on **CDnet 2014**, we demonstrated quantitatively that preprocessing (normalization, exposure-gain compensation, Gaussian smoothing), Sobel–Laplacian ridge enhancement, chromaticity shadow suppression, morphological cleanup, and connected-component filtering significantly improve accuracy and robustness—reaching **`F1 = 0.7624`** across 101 Highway frames and **`F1 = 0.70–0.95`** across 6 real surveillance scenes—while matching OpenCV outputs exactly on discrete core stages and passing **`70/70`** automated tests.

**Recommended Future Work:**

1. **Energy-gated Otsu thresholding:** Suppress global Otsu splits when total frame-difference variance falls below a minimum motion energy floor.
2. **Camera motion compensation:** Register frames using feature matching and homography estimation to support PTZ/panning sequences.
3. **Multi-object tracking:** Associate detections across consecutive frames (centroid/IoU Hungarian matching or Kalman filtering) to count unique trajectories rather than per-frame boxes.
4. **Vectorized / Cython CCL:** Replace the pure-Python BFS queue loop with scanline/union-find optimizations to approach OpenCV's `1.69 ms` latency.

---

## 9. References

1. Y. Wang, P.-M. Jodoin, F. Porikli, J. Konrad, Y. Benezeth, and P. Ishwar, *"CDnet 2014: An Expanded Change Detection Benchmark Dataset,"* Proc. IEEE Conf. on Computer Vision and Pattern Recognition Workshops (CVPRW), 2014, pp. 387–394. Available: https://www.changedetection.net/
2. N. Otsu, *"A Threshold Selection Method from Gray-Level Histograms,"* IEEE Trans. Systems, Man, and Cybernetics, vol. 9, no. 1, pp. 62–66, 1979.
3. T. Y. Zhang and C. Y. Suen, *"A Fast Parallel Algorithm for Thinning Digital Patterns,"* Communications of the ACM, vol. 27, no. 3, pp. 236–239, 1984.
4. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2018.
5. A. Prati, I. Mikic, M. M. Trivedi, and R. Cucchiara, *"Detecting Moving Shadows: Algorithms and Evaluation,"* IEEE Trans. Pattern Analysis and Machine Intelligence, vol. 25, no. 7, pp. 918–923, 2003.
6. G. Bradski, *"The OpenCV Library,"* Dr. Dobb's Journal of Software Tools, 2000. https://docs.opencv.org/
7. C. R. Harris et al., *"Array Programming with NumPy,"* Nature, vol. 585, pp. 357–362, 2020. https://numpy.org/doc/
8. CDnet 2014 Hugging Face community mirrors: https://huggingface.co/datasets/haiduonghuynhle/changedetection-2012-highway and https://huggingface.co/datasets/tauseefakhund/D2-CDNet

---

## Appendix A: Group Member Task Allocation

| No. | GitHub Username | Full Name | Student ID | Assigned Responsibility |
|---:|---|---|---|---|
| 1 | `ChristianAgyapong` | Christian Agyapong | 22054189 | Group Leader, System Architecture, Integration, Web Studio & Final Delivery |
| 2 | `nanak32` | Nana Kwasi Agyiri | 22136496 | Dataset Acquisition & Exploration |
| 3 | `Fauziyaadjeley` | Fauziya Adjeley Adjei | 22153370 | Image Normalization |
| 4 | `Joel-on10` | Asuako Joel Kwadwo Peprah | 22185885 | Image Smoothing |
| 5 | `FFSELLIOT` | Elliot Elorm Nutsuakor | 22170217 | Ridge Enhancement |
| 6 | `Project-manager421` | Sangeerth Shyjith | 22033894 | Motion Extraction |
| 7 | `Miz-Data06` | Eyram Mami Araba Kumah | 22047897 | Binarization & Thresholding |
| 8 | `shadyOg` | Shadrack Dorkenoo | 22027811 | Morphological Processing & Thinning |
| 9 | `Beaidan5` | Aidan Be-ir | 22034367 | Object Detection & Counting |
| 10 | `akosuaamponsah` | Emerald Aryee | 22032619 | Performance Evaluation & Visualization |
| 11 | `Nemesis05-nkay` | Nathaniel Edem Aguze | 22024807 | Testing, Documentation & Quality Assurance |

# DCIT 407 Group 14 — Presentation Outline

**Title:** Motion Detection for Surveillance Using First-Principles Image Processing  
**Group:** Group 14 (11 Members) | **Leader:** Christian Agyapong  
**Dataset:** CDnet 2014 (`baseline/highway`)

---

## Slide 1 — Title & Team
- Project title, course (`DCIT 407 — Image Processing`), University of Ghana.
- Group 14 members and modular role breakdown (Dataset, Normalization, Smoothing, Ridge Enhancement, Motion Extraction, Binarization, Morphology & Thinning, Object Detection, Evaluation, QA, Integration).

## Slide 2 — Problem Statement & Objectives
- Why classical image-processing motion detection matters for lightweight, interpretable surveillance without deep learning.
- Objectives: build each stage from first principles in NumPy, benchmark against OpenCV, evaluate quantitatively on CDnet 2014, and count moving vehicles.

## Slide 3 — Dataset & Evaluation Protocol (CDnet 2014 Highway)
- `240 × 320` traffic footage (`frames 470–570`), `ROI.bmp`, and ground-truth labels (`0` background, `50` shadow, `85` outside ROI, `170` unknown boundary, `255` foreground).
- Explain why labels `85` and `170` are masked out during IoU / Precision / Recall / F1 scoring.

## Slide 4 — 9-Stage System Architecture
- Flowchart: Frame Acquisition → Grayscale → Min-Max Normalization → Gaussian Smoothing → Ridge Enhancement → Motion Extraction → Binarization → Morphology & Thinning → Connected-Component Detection & Counting → Evaluation.
- Highlight shared NumPy array contract (`float32` normalized images → `uint8 {0, 255}` masks → `Detection` bounding boxes).

## Slide 5 — Preprocessing, Normalization, Smoothing & Ridge Enhancement
- ITU-R BT.601 grayscale formula, `[0, 1]` min-max scaling, custom `5×5` Gaussian kernel (`sigma=1.0`), and Sobel + Laplacian ridge enhancement (`alpha=0.25`).
- Visual: Panels 1–3 of `docs/kaggle_stage_progression_530.png` showing noise reduction followed by sharper vehicle boundaries.

## Slide 6 — Motion Extraction, Binarization & Morphology/Thinning
- Compare Frame Differencing, Fixed Background, Median Background, and Adaptive Running Average (`alpha=0.05`).
- Fixed vs. Otsu thresholding, `3×3` morphological opening/closing, and Zhang-Suen 1-pixel skeletonization (Panels 4–5 of `docs/kaggle_stage_progression_530.png`).

## Slide 7 — Object Detection & Counting
- Custom 4/8-connected BFS flood-fill (`src/object_detection.py`) with `min_area` / `max_area` noise filtering and bounding-box overlay (Panel 6 of `docs/kaggle_stage_progression_530.png`).

## Slide 8 — Quantitative Results: Motion Methods vs. Full Pipeline (Kaggle)
- Present the Experiment 1 table (`Background + Fixed`: F1 `0.6733`, `Background + Ridge (0.25) + Fixed`: **IoU `0.6337`, F1 `0.7624`**, `Frame Diff + Otsu`: F1 `0.0722`).
- Embed `docs/comparison_530.png` (TP/FP/FN color map) and `docs/kaggle_stage_progression_530.png`.
- Explain why Ridge Enhancement + Smoothing boosted F1 by `+0.089` and why Otsu fails on sparse frame differences.

## Slide 9 — Custom NumPy vs. OpenCV Parity & Speed Benchmark
- Show Experiment 3 table: `0` difference on Normalization, Frame Diff, Otsu, Morph Open, and Object Count; slight border difference on Gaussian (`0.1837`) and Ridge (`0.0741`).
- Discuss C++ OpenCV speed advantage (`1.69 ms` vs `12.44 ms` on flood-fill CCL) vs. educational transparency of NumPy implementations.

## Slide 10 — Quality Assurance, Limitations & Live Demo
- QA: `48/48` automated `pytest` checks passing across all modules.
- Limitations: shadow sensitivity, sparse-frame Otsu noise, static-camera assumption (PTZ requires stabilization).
- **Live Demo:**
  1. Run `python -m pytest -v` and `python main.py --demo --thin --save-vis outputs/demo_comparison.png`.
  2. Walk through executed Kaggle run in `notebooks/full_pipeline_kaggle.ipynb`.

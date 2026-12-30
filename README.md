# DCIT 407 – Motion Detection for Surveillance

## Project Overview

This project focuses on developing an image-processing-based motion detection system for surveillance and traffic monitoring. The system will process video frames to identify moving objects, separate foreground objects from the background, and generate motion masks for further analysis.

The project applies fundamental image processing techniques, including normalization, smoothing, ridge enhancement, binarization, and thinning, to investigate how image processing can support motion detection.

The implementation will primarily use Python, NumPy, and OpenCV, with custom algorithms developed from first principles and compared against equivalent OpenCV functions.

## Project Objectives

The main objectives are to:

- Develop a motion detection system using image processing techniques.
- Apply normalization and smoothing to improve image quality.
- Investigate ridge enhancement and its relevance to the processing pipeline.
- Implement binarization and thinning for image segmentation and processing.
- Identify and detect moving objects in surveillance footage.
- Evaluate the performance of the implemented algorithms using suitable metrics.
- Compare custom implementations with equivalent OpenCV functions.
- Document the strengths, limitations, and practical applications of the system.

## Project Scope

The project will focus on:

1. Acquiring and preparing surveillance video frames.
2. Converting images into grayscale where necessary.
3. Applying image normalization.
4. Performing image smoothing and noise reduction.
5. Applying ridge enhancement.
6. Extracting motion through frame differencing or background subtraction.
7. Applying thresholding and binarization.
8. Performing morphological processing and thinning.
9. Detecting and counting moving objects where feasible.
10. Evaluating the results against available ground-truth masks.

## Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Mathematical operations and custom algorithm implementation |
| OpenCV | Image processing and comparison with custom implementations |
| Matplotlib | Image visualization and graphical analysis |
| Pandas | Organizing experimental results |
| SciPy | Supporting scientific and image-processing operations |
| scikit-image | Additional image-processing utilities |
| Jupyter Notebook | Experimental analysis and visualization |
| Git & GitHub | Version control and team collaboration |
| Visual Studio Code | Primary development environment |

## Dataset, Sources & Licence

This project uses the **CDnet 2014 Change Detection Benchmark Dataset** across **6 real surveillance sequences**: `highway`, `office`, `peopleInShade`, `pedestrians`, `busStation`, and `PETS2006`.

- **Official website:** https://www.changedetection.net/
- **Kaggle mirror:** https://www.kaggle.com/datasets?search=CDnet+2014
- **Hugging Face mirrors (individual sequences):**
  - `highway`, `office`, `peopleInShade`: https://huggingface.co/datasets/haiduonghuynhle/changedetection-2012-highway
  - `pedestrians`, `busStation`, `PETS2006`: https://huggingface.co/datasets/tauseefakhund/D2-CDNet
- **Citation:** Y. Wang, P.-M. Jodoin, F. Porikli, J. Konrad, Y. Benezeth, and P. Ishwar, *"CDnet 2014: An Expanded Change Detection Benchmark Dataset,"* IEEE CVPR Workshops, 2014, pp. 387–394.
- **Licence & ethics:** CDnet 2014 is publicly available for **non-commercial academic and research use** with proper citation. Raw sequences are excluded from Git via `.gitignore`; a compact `samples/` folder (`~157 KB`, 5 real frame pairs + ground-truth masks) is committed directly so the app runs on any computer immediately after cloning. See [datasets/READ.md](datasets/READ.md) and [samples/README.md](samples/README.md).

## System Architecture

The proposed processing pipeline consists of the following stages:

```text
Surveillance Video / Image Frames
                |
                v
       Frame Acquisition
                |
                v
       Grayscale Conversion
                |
                v
       Image Normalization
                |
                v
         Image Smoothing
                |
                v
       Ridge Enhancement
                |
                v
        Motion Extraction
                |
                v
      Binarization / Thresholding
                |
                v
     Morphological Processing
                |
                v
             Thinning
                |
                v
       Moving Object Detection
                |
                v
       Performance Evaluation
                |
                v
        Results and Visualization
```

*Note: The relevance and effect of each assigned technique will be examined during implementation. The final pipeline may be adjusted based on experimental findings.*

## Group Members and Task Allocation

**Total Group Members:** 11

**Main Group Leader:** Christian Agyapong

The following table presents the assigned responsibilities of each group member.

| No. | GitHub Username | Full Name | Student ID | Assigned Responsibility |
|---:|---|---|---|---|
| 1 | `ChristianAgyapong` | Christian Agyapong | 22054189 | **Main Group Leader & Project Coordination:** Overall project supervision, system architecture, module integration, code review, quality control and final delivery. |
| 2 | `nanak32` | Nana Kwasi Agyiri | 22136496 | **Dataset Acquisition & Exploration:** Dataset acquisition, frame organization, ground-truth masks, dataset inspection and documentation. |
| 3 | `Fauziyaadjeley` | Fauziya Adjeley Adjei | 22153370 | **Image Normalization:** Normalization algorithms, NumPy implementation, OpenCV comparison and mathematical documentation. |
| 4 | `Joel-on10` | Asuako Joel Kwadwo Peprah | 22185885 | **Image Smoothing:** Gaussian smoothing, noise reduction, NumPy implementation and OpenCV comparison. |
| 5 | `FFSELLIOT` | Elliot Elorm Nutsuakor | 22170217 | **Ridge Enhancement:** Research, implementation, enhancement techniques and analysis of results. |
| 6 | `Project-manager421` | Sangeerth Shyjith | 22033894 | **Motion Extraction:** Frame differencing, background subtraction and foreground-background separation. |
| 7 | `Miz-Data06` | Eyram Mami Araba Kumah | 22047897 | **Binarization & Thresholding:** Binary segmentation, threshold selection and motion mask generation. |
| 8 | `shadyOg` | Shadrack Dorkenoo | 22027811 | **Morphological Processing & Thinning:** Morphological operations, thinning, skeletonization and binary image processing. |
| 9 | `Beaidan5` | Aidan Be-ir | 22034367 | **Object Detection & Counting:** Contour detection, connected components, bounding boxes and object counting. |
| 10 | `akosuaamponsah` | Emerald Aryee | 22032619 | **Performance Evaluation & Visualization:** IoU, precision, recall, F1-score, processing time and result visualization. |
| 11 | `Nemesis05-nkay` | Nathaniel Edem Aguze | 22024807 | **Testing, Documentation & Quality Assurance:** Algorithm testing, error identification, technical documentation and report preparation support. |

### Shared Responsibilities

Every group member is expected to:

1. Understand the theory and mathematical principles behind their assigned module.
2. Implement the assigned algorithms using NumPy or Python where required.
3. Compare custom implementations with equivalent OpenCV functions where applicable.
4. Document the implementation process and experimental results.
5. Push contributions using their individual GitHub accounts.
6. Collaborate with other members to ensure their modules integrate correctly.
7. Participate in testing, evaluation and project presentation.

## Development Approach

The project will follow a modular development approach.

Each group member will work on an assigned component, implement the relevant algorithm, test the implementation and submit the results for integration.

**Implementation requirements:**

- Core algorithms must be implemented from first principles using NumPy or plain Python loops.
- Equivalent OpenCV functions will be used for comparison.
- Results should be visualized using original and processed images side by side.
- Different methods or parameter settings should be compared.
- Deep learning and pretrained models will not form the core implementation of this project.

## Repository Structure

```text
DCIT407-Group14-MotionDetection/
│
├── samples/                           # Lightweight bundled CDnet 2014 sample pairs (~157 KB)
│   ├── README.md
│   ├── highway/
│   ├── office/
│   ├── peopleInShade/
│   ├── pedestrians/
│   └── busStation/
│
├── datasets/                          # Full local dataset folder (gitignored)
│   └── READ.md
│
├── notebooks/
│   ├── full_pipeline_kaggle.ipynb     # End-to-end 9-stage Kaggle experiment & OpenCV parity benchmark
│   ├── object_detection_counting.ipynb
│   └── performance_evaluation.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py               # Grayscale conversion, CDnet label parsing, frame/ROI loading
│   ├── normalization.py               # Min-max and z-score normalization (NumPy + OpenCV)
│   ├── smoothing.py                   # 2-D Gaussian kernel & spatial convolution (NumPy + OpenCV)
│   ├── ridge_enhancement.py           # Sobel + Laplacian ridge enhancement (NumPy + OpenCV)
│   ├── motion_extraction.py           # Frame differencing, fixed & adaptive background subtraction
│   ├── binarization.py                # Fixed & Otsu thresholding (NumPy + OpenCV)
│   ├── motion_binarization.py         # Motion-response binary thresholding helper
│   ├── thinning.py                    # Erosion, dilation, opening, closing & Zhang-Suen thinning
│   ├── motion_morphology.py           # Binary morphological helpers
│   ├── object_detection.py            # Custom flood-fill connected components, filtering & drawing
│   ├── evaluation.py                  # IoU, precision, recall, F1, visualization & Highway benchmark
│   ├── compare_motion_opencv.py       # Motion extraction NumPy vs. OpenCV comparison script
│   ├── evaluate_motion.py             # Motion extraction validation & held-out evaluation script
│   ├── run_integrated_pipeline.py     # Integrated motion + binarization + morphology + detection runner
│   ├── run_motion_experiment.py       # Motion experiment runner
│   └── visualize_motion_results.py    # 5-panel motion comparison generator
│
├── outputs/                           # Generated figures & CSV metrics (gitignored)
│   └── READ.md
│
├── tests/
│   ├── test_app.py
│   ├── test_motion_binarization.py
│   ├── test_motion_extraction.py
│   ├── test_motion_morphology.py
│   ├── test_object_detection.py
│   └── test_pipeline.py               # Unit & end-to-end tests across all 9 pipeline stages
│
├── docs/
│   ├── technical-report.md            # Full project technical report
│   ├── performance-evaluation.md      # Motion-stage evaluation summary
│   ├── object-detection.md            # Object detection usage & Kaggle notes
│   ├── comparison_530.png             # TP/FP/FN visual comparison on Highway frame 530
│   └── kaggle_stage_progression_530.png
│
├── presentations/
│   └── presentation-outline.md        # Slide-by-slide presentation structure
│
├── web/
│   ├── index.html                     # Custom surveillance motion-detection web UI
│   ├── styles.css
│   └── app.js
│
├── app.py                             # FastAPI + Uvicorn server for the interactive web studio
├── main.py                            # End-to-end CLI & pipeline runner (CDnet or synthetic --demo)
├── pyproject.toml                     # Pytest configuration
├── requirements.txt
└── .gitignore
```

## Quick Start & Usage

1. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Run the automated test suite (`70` tests):**

   ```bash
   python -m pytest -v
   ```

3. **Launch the interactive web studio (works immediately via `samples/` or full `datasets/`):**

   ```bash
   python app.py
   ```
   Then open `http://127.0.0.1:8501` in your browser to test **Highway**, **Office**, **People in Shade**, **Pedestrians**, **Bus Station**, **PETS2006**, or upload your own matching image pair.

4. **Run the CLI on bundled sample images or a full local sequence:**

   ```bash
   python main.py --input-dir samples/highway/input --gt-dir samples/highway/groundtruth --method background --ridge-alpha 0.25 --thin --save-vis outputs/sample_highway.png --save-stages outputs/sample_highway_stages.png
   ```
   Or run the synthetic demo:
   ```bash
   python main.py --demo --thin --save-vis outputs/demo_comparison.png
   ```

5. **Run on CDnet 2014 Highway frames locally:**

   ```bash
   python main.py --input-dir datasets/highway/input --gt-dir datasets/highway/groundtruth --roi datasets/highway/ROI.bmp --ridge-alpha 0.25 --thin --save-vis outputs/highway_comparison.png
   ```

6. **Run on Kaggle:** Open [notebooks/full_pipeline_kaggle.ipynb](notebooks/full_pipeline_kaggle.ipynb), attach a CDnet 2014 dataset (`highway/input`, `highway/groundtruth`, `ROI.bmp`), enable Internet for `git clone`, and click **Run All**.

## Performance Evaluation

The system will be evaluated using suitable quantitative and qualitative methods.

| Evaluation Metric | Purpose |
|---|---|
| Intersection over Union (IoU) | Measures overlap between predicted and ground-truth motion masks. |
| Precision | Measures the proportion of predicted foreground pixels that are correct. |
| Recall | Measures the proportion of actual foreground pixels correctly detected. |
| F1-score | Provides a balance between precision and recall. |
| Processing Time | Measures the time required to process video frames. |
| Visual Comparison | Examines differences between original frames, processed images and ground-truth masks. |

At least two methods or parameter settings will be compared during the experiments.

## GitHub Contribution Guidelines

To maintain proper collaboration and accountability:

- Each member must contribute using their assigned GitHub account.
- Members should work on their assigned modules.
- Changes should be committed regularly.
- Commit messages should clearly describe the changes made.
- Members should test their code before submitting changes.
- Code should be reviewed before integration into the main branch.
- Large datasets should not be uploaded directly to the repository. Instead, provide dataset download instructions and links.

### Suggested Commit Message Format

```text
feat: implement image normalization
fix: resolve motion extraction issue
test: add smoothing algorithm tests
docs: update project documentation
refactor: improve image preprocessing module
```

## Expected Deliverables

The completed project is expected to include:

1. A functional motion detection system.
2. Custom image-processing algorithm implementations.
3. Comparisons with equivalent OpenCV functions.
4. Original and processed image visualizations.
5. Quantitative performance evaluation.
6. A technical project report.
7. Presentation slides.
8. A properly documented GitHub repository.
9. A live demonstration of the implemented system.

## Experimental Results Summary

### 1. Full 9-Stage Kaggle Benchmark (CDnet 2014 Highway, Frames `470–570`)

Evaluated in Kaggle ([notebooks/full_pipeline_kaggle.ipynb](notebooks/full_pipeline_kaggle.ipynb)) using median background modeling, `ROI.bmp`, and CDnet ground-truth labels:

| Pipeline Configuration | Mean IoU | Mean Precision | Mean Recall | Mean F1 | Avg Objects/Frame | Avg Time (ms/frame) |
|---|---:|---:|---:|---:|---:|---:|
| Background + Fixed (`t=0.10`) | 0.5283 | 0.6923 | 0.7065 | 0.6733 | 1.52 | 20.95 |
| Background + Otsu | 0.5074 | 0.7967 | 0.6047 | 0.6582 | 1.34 | 13.47 |
| **Background + Ridge (`0.25`) + Fixed (`t=0.10`)** | **0.6337** | **0.8279** | **0.7326** | **0.7624** | **1.55** | **12.59** |
| Frame Diff + Otsu | 0.0410 | 0.1900 | 0.6526 | 0.0722 | 47.96 | 76.24 |

### 2. Multi-Scene Studio Evaluation (6 Real CDnet 2014 Sequences)

Single-pair comparison (`app.py`: exposure-gain normalization + Gaussian smoothing + ridge enhancement + chromaticity shadow suppression + morphology):

| Scene (Ref → Current) | Resolution | Basic F1 | Final F1 | Final IoU | Final Detections |
|---|---|---:|---:|---:|---:|
| Highway (`#470 → #530`) | `320 × 240` | 0.2258 | **0.7902** | **0.6532** | 2 |
| Office (`#570 → #1050`) | `360 × 240` | 0.3559 | **0.9503** | **0.9054** | 3 |
| People in Shade (`#250 → #450`) | `380 × 244` | 0.6394 | **0.7270** | **0.5711** | 1 |
| People in Shade (`#430 → #750`) | `380 × 244` | 0.8315 | **0.8517** | **0.7417** | 2 |
| Pedestrians (`#300 → #450`) | `360 × 240` | 0.9314 | **0.9273** | **0.8645** | 2 |
| Bus Station (`#295 → #550`) | `360 × 240` | 0.7067 | **0.7029** | **0.5419** | 3 |
| PETS2006 (`#295 → #650`) | `720 × 576` | 0.8027 | **0.8327** | **0.7133** | 7 |

See [docs/technical-report.md](docs/technical-report.md) for the full theory, equations, Custom NumPy vs. OpenCV parity table, discussion, real-world applications, and references.

## Project Status

**Current Stage:** Implemented, Integrated & Evaluated across 6 CDnet 2014 Scenes

All 9 image-processing stages, exposure-gain normalization, chromaticity shadow suppression, interactive FastAPI web studio, bundled `samples/`, `70` passing unit/API tests, Kaggle benchmark, and full technical report are complete on `main`.

## Acknowledgements

This project is undertaken as part of the DCIT 407 Image Processing course at the University of Ghana.

**Project Team:** DCIT 407 Group Project – Motion Detection for Surveillance.

**Main Group Leader:** Christian Agyapong.

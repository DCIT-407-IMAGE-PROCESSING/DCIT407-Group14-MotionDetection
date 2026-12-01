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

## Dataset

The project will use the **CDnet 2014 Change Detection Dataset**, particularly the Highway sequence, as an initial traffic-surveillance dataset.

Dataset source:

- Official website: https://www.changedetection.net/dataset2014/
- Kaggle datasets: https://www.kaggle.com/datasets?search=CDnet+2014

The dataset provides surveillance video frames and corresponding ground-truth information for evaluating motion detection performance.

The team will inspect the dataset structure, image formats, and ground-truth mask conventions before implementing the evaluation process.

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

## Proposed Repository Structure

```text
DCIT407-Motion-Detection/
│
├── datasets/
│   ├── highway/
│   │   ├── input/
│   │   ├── groundtruth/
│   │   └── ROI.bmp
│   └── README.md
│
├── notebooks/
│   └── experiments.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── normalization.py
│   ├── smoothing.py
│   ├── ridge_enhancement.py
│   ├── motion_extraction.py
│   ├── binarization.py
│   ├── thinning.py
│   ├── object_detection.py
│   └── evaluation.py
│
├── outputs/
│   ├── frames/
│   ├── masks/
│   ├── comparisons/
│   └── metrics/
│
├── tests/
│   └── test_algorithms.py
│
├── docs/
│   ├── project-proposal.md
│   └── system-architecture.md
│
├── presentation/
│
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

*The repository structure may be updated as the implementation progresses.*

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

## Project Status

**Current Stage:** Project Planning and Repository Setup

The team will proceed with dataset acquisition, module implementation, individual testing, integration, performance evaluation and final documentation.

## Acknowledgements

This project is undertaken as part of the DCIT 407 Image Processing course at the University of Ghana.

**Project Team:** DCIT 407 Group Project – Motion Detection for Surveillance.

**Main Group Leader:** Christian Agyapong.
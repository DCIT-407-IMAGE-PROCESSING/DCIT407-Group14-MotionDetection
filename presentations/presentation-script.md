# DCIT 407 Group 14 — Presentation Structure & Speaker Script

**Project Title:** Motion Detection for Surveillance Using First-Principles Image Processing  
**Course:** DCIT 407 — Image Processing (University of Ghana)  
**Target Duration:** 12–15 minutes (8–10 min slides + 4–5 min live demo)

---

## Flow Overview at a Glance

| Time | Section | Presenter Focus | Core Takeaway |
|---:|---|---|---|
| `0:00 – 1:00` | **1. Introduction & Team** | Group Leader (Christian) | Problem, no-deep-learning constraint, 11-member modular architecture |
| `1:00 – 2:00` | **2. Dataset & Ground Truth** | Dataset Lead (Nana Kwasi) | CDnet 2014 scenes (`highway`, `office`, `peopleInShade`, `pedestrians`) & label masking |
| `2:00 – 4:30` | **3. Pipeline: Preprocessing to Motion** | Fauziya, Joel, Elliot, Sangeerth | Grayscale, normalization, Gaussian smoothing, ridge enhancement, motion extraction |
| `4:30 – 6:30` | **4. Segmentation, Thinning & Counting** | Eyram, Shadrack, Aidan | Thresholding/Otsu, morphology, Zhang-Suen thinning, flood-fill object counting |
| `6:30 – 8:30` | **5. Quantitative & OpenCV Results** | Emerald & Nathaniel (QA) | Kaggle benchmarks (`IoU = 0.6337`, `F1 = 0.7624`), OpenCV parity, `65/65` tests |
| `8:30 – 13:00` | **6. Live Interactive Demo** | Group Leader / Integration | Live FastAPI Web Studio (`Highway`, `Office`, `Shade`, `Walkers`, `Upload`) + Kaggle notebook |
| `13:00 – 14:00` | **7. Limitations & Conclusion** | Group Leader | Shadows, sparse Otsu, PTZ camera motion, key lessons learned |

---

## Detailed Slide-by-Slide Script & Transitions

### Slide 1 — Title & Group Overview (~30s)
- **What to say:**  
  *"Good day. We are Group 14, and our DCIT 407 project is a surveillance motion detection and object-counting system built from first principles using Python and NumPy, and benchmarked directly against OpenCV."*
- **Key point:** Every stage is modular, mathematically transparent, and integrated end-to-end without relying on pretrained deep-learning detectors.

---

### Slide 2 — Problem Statement & Objectives (~45s)
- **Transition:** *"To understand why we built this pipeline, let's look at the challenge we set out to solve."*
- **What to say:**  
  *"Raw frame subtraction in surveillance cameras fails quickly—sensor noise, swaying trees, shadows, and camera exposure changes all create false alarms. Our goal was to design a classical image-processing pipeline where each stage—from normalization and smoothing to morphology and connected-component labeling—was implemented from scratch in NumPy, verified against OpenCV, and measured quantitatively."*

---

### Slide 3 — Dataset & Evaluation Protocol (~1 min)
- **Speaker:** Nana Kwasi Agyiri (`nanak32`)
- **Transition:** *"To test our system fairly under real surveillance conditions, we evaluated it on the CDnet 2014 benchmark dataset."*
- **What to say:**  
  *"We used four sequences from CDnet 2014: **Highway** for outdoor traffic, **Office** for indoor surveillance with exposure drift, **People in Shade** for strong outdoor shadows, and **Pedestrians** for multi-person park scenes. Every frame includes pixel-level ground truth and a Region of Interest mask (`ROI.bmp`). In CDnet ground truth, `255` marks moving foreground, `0` is static background, `50` represents hard shadows, and `85` and `170` represent out-of-ROI or unknown boundary pixels, which our evaluation module (`parse_cdnet_groundtruth`) cleanly excludes from scoring."*

---

### Slide 4 — End-to-End 9-Stage Architecture (~45s)
- **Speaker:** Christian Agyapong (`ChristianAgyapong`)
- **Transition:** *"Once the frames are loaded, each image flows through a standardized 9-stage pipeline."*
- **What to say:**  
  *"All 11 modules communicate through a clean NumPy array contract: raw BGR frames are converted to normalized `float32` grayscale arrays in `[0, 1]`, filtered and enhanced, converted into `uint8 {0, 255}` binary motion masks, and finally passed into our connected-component detector and evaluation engine."*

---

### Slide 5 — Image Enhancement Stages (Normalization, Smoothing, Ridge Enhancement) (~1.5 min)
- **Speakers:** Fauziya Adjeley Adjei (`Fauziyaadjeley`), Asuako Joel Kwadwo Peprah (`Joel-on10`), Elliot Elorm Nutsuakor (`FFSELLIOT`)
- **Transition:** *"Before extracting motion, we first prepare and enhance each frame across three stages."*
- **What to say:**
  1. **Grayscale & Normalization (Fauziya):** *"We convert BGR frames to luminance using ITU-R BT.601 weights and apply min-max and z-score normalization in NumPy (`src/normalization.py`). In our interactive studio, we also added median exposure-gain compensation so gradual indoor camera brightness changes don't trigger static walls."*
  2. **Gaussian Smoothing (Joel):** *"We construct a normalized 2-D Gaussian kernel (`5×5`, `sigma=1.0`) from first principles and convolve it over edge-padded frames (`src/smoothing.py`) to suppress camera grain and minor foliage jitter."*
  3. **Ridge Enhancement (Elliot):** *"Using custom 3×3 Sobel gradients and a Laplacian filter (`src/ridge_enhancement.py`), we blend structural edge responses back into the smoothed frame (`alpha = 0.25`) so moving vehicle and pedestrian boundaries stand out crisply against asphalt and indoor walls."*
- **Visual cue:** Point to **Panels 1–3** of `docs/kaggle_stage_progression_530.png`.

---

### Slide 6 — Motion Extraction, Binarization, Morphology & Thinning (~1.5 min)
- **Speakers:** Sangeerth Shyjith (`Project-manager421`), Eyram Mami Araba Kumah (`Miz-Data06`), Shadrack Dorkenoo (`shadyOg`)
- **Transition:** *"With enhanced frames ready, we separate moving objects from the background and clean up the resulting masks."*
- **What to say:**
  1. **Motion Extraction (Sangeerth):** *"We implemented three methods in `src/motion_extraction.py`: consecutive frame differencing, fixed/median background subtraction, and adaptive running-average background subtraction (`alpha = 0.05`). On static cameras, median and fixed background models preserve full object silhouettes much better than consecutive frame differencing."*
  2. **Binarization (Eyram):** *"Motion intensity maps are converted into binary masks (`src/binarization.py`, `src/motion_binarization.py`) using either fixed thresholding or custom Otsu thresholding, which maximizes between-class variance without OpenCV."*
  3. **Morphology & Thinning (Shadrack):** *"In `src/thinning.py` and `src/motion_morphology.py`, we apply custom `3×3` erosion and dilation (morphological opening to erase isolated pixel noise, closing to fill interior holes) followed by iterative Zhang-Suen thinning to extract 1-pixel structural skeletons."*
- **Visual cue:** Point to **Panels 4–5** of `docs/kaggle_stage_progression_530.png`.

---

### Slide 7 — Object Detection & Counting (~45s)
- **Speaker:** Aidan Be-ir (`Beaidan5`)
- **Transition:** *"Next, we turn the cleaned binary mask into countable objects."*
- **What to say:**  
  *"In `src/object_detection.py`, we implemented Breadth-First Search flood-fill connected-component labeling in NumPy supporting both 4- and 8-connectivity. By filtering regions with `min_area` (e.g., `50` pixels) and optional `max_area`, small residual speckles are discarded, and each remaining object receives a bounding box, area measurement, and sequential object ID."*
- **Visual cue:** Point to **Panel 6** of `docs/kaggle_stage_progression_530.png`.

---

### Slide 8 — Quantitative Results on CDnet 2014 Highway (~1 min)
- **Speaker:** Emerald Aryee (`akosuaamponsah`)
- **Transition:** *"To measure whether each stage actually improves performance, we benchmarked the system on Kaggle across 101 CDnet Highway frames (`470–570`) using IoU, Precision, Recall, and F1-score."*
- **What to say:**
  - *"On the motion-only baseline (`frames 521–570`), Fixed Background Subtraction achieved `F1 = 0.6519` (`IoU = 0.4835`), outperforming Adaptive Background (`F1 = 0.5833`) and Frame Differencing (`F1 = 0.1802`), because frame differencing misses slow or interior object pixels (`Recall = 0.1012`)."*
  - *"When we ran the **full 9-stage pipeline** in `notebooks/full_pipeline_kaggle.ipynb`, adding normalization, Gaussian smoothing, and ridge enhancement (`alpha = 0.25`) raised **Mean F1 from `0.6733` to `0.7624`** and **Mean IoU from `0.5283` to `0.6337`**, with **`0.8279` Precision** at `12.59 ms/frame`."*
  - *"We also saw why global Otsu thresholding breaks down on sparse consecutive frame differences (`F1 = 0.0722`, `47.96` false detections/frame): when almost no pixels move, Otsu forces a bimodal split across background noise."*
- **Visual cue:** Show `docs/comparison_530.png` (green = TP, red = FP, blue = FN) alongside the Kaggle metrics table.

---

### Slide 9 — Custom NumPy vs. OpenCV Parity & QA (~1 min)
- **Speaker:** Nathaniel Edem Aguze (`Nemesis05-nkay`)
- **Transition:** *"Beyond accuracy, we verified every custom NumPy implementation against OpenCV and automated tests."*
- **What to say:**
  - *"On Highway Frame 530, our custom NumPy implementations achieved **exact zero difference** against OpenCV on Normalization, Frame Differencing, Otsu Thresholding, Morphological Opening, and Connected-Component Object Counts."*
  - *"Gaussian Smoothing (`0.1837`) and Ridge Enhancement (`0.0741`) show minor expected differences due to edge vs. reflect-101 border padding. As expected, C++-backed OpenCV runs roughly `2×–7×` faster (e.g., `1.69 ms` vs. `12.44 ms` for connected components), while our NumPy code remains fast enough for real-time-scale analysis and fully transparent."*
  - *"All modules are backed by **`65` automated `pytest` tests** covering edge cases, invalid inputs, OpenCV parity, and API endpoints."*

---

### Slide 10 — Live Interactive Demo (~4–5 min)
- **Presenter:** Christian Agyapong (with quick commentary from relevant module owners)
- **Transition:** *"Now we'll demonstrate the system live—first verifying our automated tests, then running our custom FastAPI studio across multiple real-world scenes."*

1. **Step 1 — Verify QA Suite (`15s`):**
   ```powershell
   python -m pytest -q
   ```
   Point out **`65 passed`** in seconds.

2. **Step 2 — Launch Studio (`python app.py` → `http://127.0.0.1:8501`):**
   - **Scene 1 (`Highway`, Frame `#530` vs `#470`):**
     - Open **Basic vs. Final Comparison** tab: show how Basic leaves tree-leaf & guardrail speckles (`IoU = 0.225`, `F1 = 0.368`) while Final removes background clutter and nearly doubles IoU & Precision (`F1 ≈ 0.59` single-frame; `0.76` with median background).
     - Click **Shadow-Safe** preset to show how threshold tuning reduces shadow halos.
   - **Scene 2 (`Office`, Frame `#1050` vs `#570`):**
     - Show clean person detection (`3` boxes, `IoU = 0.9012`, `F1 = 0.9480`).
     - Toggle **Auto-Exposure Compensation** OFF (`11` false wall/whiteboard/paper boxes, `IoU = 0.2439`) → ON (`3` clean boxes, `IoU = 0.9012`) to demonstrate illumination invariance live.
   - **Scene 3 (`People in Shade`, Frame `#750` vs `#430`):**
     - Explain outdoor cast-shadow challenges (`F1 = 0.8512`) and demonstrate **Stage-by-Stage Progression** tab.
   - **Scene 4 (`Pedestrians`, Frame `#450` vs `#300`):**
     - Show `F1 = 0.9676` on multiple pedestrians and click **Play** to animate frames live.
   - **Upload Mode + Lightbox:**
     - Switch to **Upload Images**, pick a Reference + Current + Ground-Truth file, click **Analyze Pair**, and click any image card to open the enlarged lightbox view (`←`/`→`).

3. **Step 3 — Full-Sequence Kaggle Proof (`30s`):**
   - Briefly display `notebooks/full_pipeline_kaggle.ipynb` showing the 101-frame Highway benchmark outputs saved from Kaggle.

---

### Slide 11 — Limitations, Future Work & Conclusion (~45s)
- **Speaker:** Christian Agyapong
- **What to say:**  
  *"To conclude, while classical image processing performs strongly on stationary cameras—reaching `0.76` F1 on Highway and `0.90–0.97` F1 on Office and Pedestrians—our experiments highlighted three clear limitations: cast shadows attached to objects, global Otsu thresholding on empty frame differences, and camera-motion sensitivity on PTZ cameras. Adding HSV chromaticity shadow removal, homography alignment for moving cameras, and multi-frame object tracking are natural next steps. Thank you, and we welcome your questions."*

---

## Anticipated Q&A (Quick Cheat Sheet)

1. **"Why did you implement everything in NumPy if OpenCV already has these functions?"**  
   *Answer:* Course requirement and engineering understanding—building from first principles let us verify the math (kernels, Otsu variance, BFS flood-fill, Zhang-Suen thinning) and prove exact numerical parity (`0` diff on 5 of 7 stages) while quantifying OpenCV's C++ speed advantage.
2. **"Why did `Frame Diff + Otsu` score `0.0722` F1 on Kaggle?"**  
   *Answer:* Otsu assumes a bimodal histogram. When consecutive frames have very small motion, almost all pixels are near zero, so Otsu splits faint camera/compression noise across the road into dozens of false blobs (`47.96` objects/frame).
3. **"Why did `Office` have false boxes at frame 1050 until you enabled Auto-Exposure Compensation?"**  
   *Answer:* The indoor camera's auto-exposure raised room brightness by ~17% between frame 570 and 1050. Scaling the reference frame by the median intensity ratio canceled the global lighting drift, lifting `F1` from `0.39` to `0.95`.
4. **"Why is the Kaggle Highway F1 (`0.7624`) higher than the single-frame UI (`~0.59`)?"**  
   *Answer:* The full pipeline (`main.py` / Kaggle) builds a temporal **median background model** across 101 frames, whereas the interactive UI compares a single chosen reference frame (`#470`) so users can upload just two images.

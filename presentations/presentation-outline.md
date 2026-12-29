# DCIT 407 Group 14 — Simple Presentation Outline

**Title:** Spotting and Counting Moving Objects in Surveillance Videos  
**Course:** DCIT 407 — Image Processing (University of Ghana)  
**Group:** Group 14 (11 Members) | **Leader:** Christian Agyapong

---

## Slide 1 — Title & Team
- **Main idea:** A system that watches CCTV footage, spots what is moving, draws boxes around it, and counts it.
- Built step by step in Python (without AI/deep learning) and compared with OpenCV.
- Introduce all 11 members and the one clear job each person owns.

## Slide 2 — The Problem & Our Goal
- **Why not just subtract two video frames?**
  - Wind blowing trees, camera grain, shadows, and room lights changing all trick a simple system into seeing "fake movement."
- **Our goal:** Clean up the image step by step so we detect **real moving people and cars**, count them accurately, and prove how well it works.

## Slide 3 — The Real Videos We Tested (`6` CDnet 2014 Scenes)
- Show what each test video challenges:
  1. **Highway** — Cars on a busy road with swaying trees.
  2. **Office** — A person indoors while the camera brightness shifts.
  3. **People in Shade** — Pedestrians walking through strong sunlight and shadows.
  4. **Pedestrians** — People walking in a park.
  5. **Bus Station** — Commuters moving past doorways and shadows.
  6. **PETS2006** — People walking inside a train station.
- **How we grade our work:** Every video comes with an "answer sheet" (white = moving object, black = background, gray = ignore/unsure).

## Slide 4 — How Our System Works (Simple Step-by-Step Flow)
1. **Load & turn black-and-white** (color isn't needed for basic movement).
2. **Even out brightness** (so lighting changes don't look like motion).
3. **Smooth away tiny speckles** (ignore camera grain and leaf flicker).
4. **Sharpen edges** (make cars and people stand out clearer).
5. **Spot what changed** (compare current frame with the empty background).
6. **Turn changes into a black-and-white mask** (white = moving, black = still).
7. **Clean holes & outline shapes** (remove leftover dots, fill gaps, trace thin outlines).
8. **Draw boxes & count objects** (group touching white pixels into one box per object).
9. **Score accuracy & speed** (compare our boxes against the answer sheet).

## Slide 5 — Step 1–4: Preparing & Cleaning the Image
- **Plain-English meaning:**
  - *Grayscale & Normalization* = putting both frames on the same brightness scale.
  - *Brightness Fix* = matching room brightness if the camera brightens up on its own.
  - *Gaussian Smoothing* = gently blurring out camera static so it doesn't look like motion.
  - *Ridge Enhancement* = tracing and boosting object edges so moving shapes stay clear.
- **Visual:** Panels 1–3 of `docs/kaggle_stage_progression_530.png`.

## Slide 6 — Step 5–7: Finding Motion & Cleaning the Mask
- **Three ways we tried to spot motion:**
  - *Frame-to-frame difference* (last frame vs. now) — only catches edges, misses slow objects.
  - *Fixed / Median background* (empty road vs. now) — catches the **whole** car or person.
  - *Adaptive background* (slowly updates over time) — good balance, learns gradual changes.
- **Cleaning up:** Turn differences into black/white, drop pixels that only changed brightness without changing color (**shadow cleanup**), remove tiny dots, fill gaps, and draw a thin 1-pixel outline (**thinning**).
- **Visual:** Panels 4–5 of `docs/kaggle_stage_progression_530.png`.

## Slide 7 — Step 8: Grouping & Counting Objects
- Walk through how our flood-fill algorithm checks neighboring white pixels:
  - Pixels touching each other belong to the **same object**.
  - Tiny blobs smaller than a chosen size are ignored as noise.
  - Each real object gets a **green box, a number, and a row in the count table**.
- **Visual:** Panel 6 of `docs/kaggle_stage_progression_530.png`.

## Slide 8 — Our Results (Did the Extra Steps Actually Help?)
- **Highway (101 frames tested on Kaggle):**
  - Simple background subtraction: **67% F1** (53% overlap).
  - Adding smoothing + edge sharpening: **76% F1** (**63% overlap**, **83% of detections correct**).
  - Why "auto threshold" failed on frame-to-frame diff: when almost nothing moves, it tries to split tiny noise into dozens of fake objects (**48 fake boxes/frame**).
- **Fixing real-world errors in our web app:**
  - *Office brightness shift (`#1050`):* `11` boxes (**39% F1**) → **`3` boxes on the person (`95% F1`)**.
  - *People in Shade sunlight shift (`#250 → #450`):* `12` boxes (**48% F1**) → **`1` box on the person (`73% F1`)**.
  - *Pedestrians (`#450`):* **92–97% F1**. *PETS2006 (`#650`):* **83% F1**.
- **Visual:** `docs/comparison_530.png` (green = right, red = false alarm, blue = missed) + `docs/kaggle_stage_progression_530.png`.

## Slide 9 — Our Code vs. OpenCV & Testing
- **Did our own math match OpenCV?**
  - **Yes** — exact `0` difference on brightness scaling, frame difference, auto-thresholding, dot cleanup, and object counting.
  - Only tiny edge differences on smoothing and edge sharpening.
- **Speed:** OpenCV is faster (e.g., `1.7 ms` vs `12.4 ms` to count objects) because it runs in C++, while our Python code is easy to read and learn from.
- **Testing:** **`70 / 70` automated tests pass** (`pytest`).

## Slide 10 — Live Demo (Interactive Web Studio)
- Run `python -m pytest -q` → show **`70 passed`**.
- Open `python app.py` at `http://127.0.0.1:8501`:
  1. **Highway** — compare Basic vs. Final side by side (less noise, better score).
  2. **Office** — switch **Auto-Exposure Compensation** off and on (watch fake wall boxes vanish!).
  3. **People in Shade** — switch **Chromaticity Shadow Suppression** off and on (watch the fake sunlit stripe vanish!).
  4. **Pedestrians / Bus Station / PETS2006** — press **Play** to watch live tracking.
  5. **Upload Images** — pick any two matching photos, click **Analyze Pair**, and click any image to zoom in.
- Briefly show `notebooks/full_pipeline_kaggle.ipynb` as proof of the full Kaggle test run.

## Slide 11 — Challenges, Future Ideas & Conclusion
- **What still challenges us:** dark shadows attached to objects, auto-threshold on empty frames, and **moving cameras** (our system assumes the camera stays still).
- **What we would add next:** better shadow removal, camera-shake alignment, and tracking the same person/car across frames with a permanent ID.
- **Closing:** A complete, tested, plain-Python surveillance system—ready for questions!

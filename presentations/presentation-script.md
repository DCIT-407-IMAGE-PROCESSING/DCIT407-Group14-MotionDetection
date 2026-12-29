# DCIT 407 Group 14 — Simplified Presentation Script

**Title:** Spotting and Counting Moving Objects in Surveillance Videos  
**Course:** DCIT 407 — Image Processing (University of Ghana)  
**Target Time:** 12–14 minutes (8–9 min slides + 4–5 min live demo)

> **Presenter tip:** Speak as if you are explaining the project to a smart friend who has never taken an image-processing class. Show the **picture first**, then explain the **idea**, and only mention a technical term if you immediately explain what it means in plain words.

---

## Quick Timing Guide

| Time | Slide / Section | Speaker | What the Audience Should Remember |
|---:|---|---|---|
| `0:00 – 0:45` | **1–2. Intro & Problem** | Christian | Raw video subtraction gets tricked by noise, shadows, and lighting |
| `0:45 – 1:45` | **3. Test Videos** | Nana Kwasi | We tested on 6 real CCTV scenes, each with an "answer sheet" |
| `1:45 – 3:45` | **4–5. Cleaning the Image** | Christian, Fauziya, Joel, Elliot | Make brightness fair, blur out noise, sharpen edges |
| `3:45 – 5:45` | **6–7. Finding & Counting** | Sangeerth, Eyram, Shadrack, Aidan | Compare to empty background, drop shadows/dots, box & count |
| `5:45 – 7:45` | **8–9. Results & Tests** | Emerald & Nathaniel | Extra steps boosted accuracy from 67% → 76% (up to 95% on Office); 70/70 tests pass |
| `7:45 – 12:30` | **10. Live Web Demo** | Christian | Show the fixes working live in our web app |
| `12:30 – 13:30` | **11. Wrap-Up & Q&A** | Christian | What worked, what's still tricky, what comes next |

---

## Slide-by-Slide Plain-English Script

### Slide 1 — Title & Team (~30s)
*"Good day everyone. We are Group 14. For DCIT 407, we built a system that watches surveillance video, spots moving cars and people, draws boxes around them, and counts them. Instead of using AI or pretrained models, we wrote every step ourselves in Python so we truly understand how the computer sees motion. All 11 of us owned a specific piece of the system."*

---

### Slide 2 — The Problem & Our Goal (~30s)
*"At first, detecting motion sounds easy: just subtract the last picture from the new picture and see what changed. In real life, that breaks right away. Blowing leaves, camera static, shadows, and changing room lights all look like movement to a computer. Our goal was to build a step-by-step cleanup pipeline that ignores those distractions and only boxes the real moving objects."*

---

### Slide 3 — The 6 Real Videos We Tested (~1 min)
**Speaker:** Nana Kwasi Agyiri (`nanak32`)  
*"We tested our work on **6 real CCTV videos** from the CDnet 2014 dataset:*
- ***Highway*** — cars moving on a road with swaying trees.
- ***Office*** — a person walking indoors while the camera adjusts brightness.
- ***People in Shade*** — pedestrians walking through strong sunlight and shadows.
- ***Pedestrians*** — people walking in a park.
- ***Bus Station*** — commuters near doorways and shadows.
- ***PETS2006*** — people inside a busy train station.

*Each video comes with a hand-drawn 'answer sheet' mask: white means something really moved, black means background, and gray means 'ignore this edge or shadow.' That lets us grade our system fairly, pixel by pixel."*

---

### Slide 4 — Our System in One Picture (~45s)
**Speaker:** Christian Agyapong (`ChristianAgyapong`)  
*"Think of our pipeline like a clean assembly line with 9 steps. A color frame goes in, gets turned black-and-white, gets cleaned up, gets compared to the empty background, turns into a clean black-and-white cutout of the moving object, and finally gets boxed, counted, and graded against the answer sheet."*

---

### Slide 5 — Preparing & Cleaning the Image (~1.5 min)
**Speakers:** Fauziya (`Fauziyaadjeley`), Joel (`Joel-on10`), Elliot (`FFSELLIOT`)
- **Grayscale & Normalization (Fauziya):**  
  *"First, we turn the image black-and-white because brightness tells us most of what moved, and we stretch the brightness to a clean 0-to-1 scale. We also added a **brightness-matching step**: if an indoor camera makes the whole room 17% brighter, we adjust our reference photo to match—otherwise the white walls look like giant moving objects."*
- **Smoothing (Joel):**  
  *"Next, we apply a gentle blur—called **Gaussian smoothing**—using a 5×5 grid of numbers we calculated ourselves. Think of it like slightly squinting at a noisy photo: tiny camera speckles and flickering leaves disappear, while real cars and people stay clear."*
- **Edge Sharpening / Ridge Enhancement (Elliot):**  
  *"After smoothing, we gently boost the edges of objects using our own edge-finding filters (**Sobel and Laplacian**). This keeps the outline of a car or person sharp so we don't lose it against the road or wall."*
- **Visual cue:** Point to Panels 1, 2, and 3 of `docs/kaggle_stage_progression_530.png`.

---

### Slide 6 — Spotting Motion & Cleaning the Mask (~1.5 min)
**Speakers:** Sangeerth (`Project-manager421`), Eyram (`Miz-Data06`), Shadrack (`shadyOg`)
- **Finding What Moved (Sangeerth):**  
  *"We compared three ways to find motion. Comparing **last frame to now** only catches the edges of a moving car and misses the middle. Comparing **now to an empty background** catches the whole car. We also built an **adaptive background** that slowly learns gradual lighting changes over time."*
- **Black-and-White Decision / Thresholding (Eyram):**  
  *"Next, we decide which pixel changes are big enough to count as movement—white for moving, black for still. We built both a manual cutoff slider and **Otsu auto-threshold**, which tries to pick the cutoff automatically. We also added a **shadow filter**: shadows make a surface darker without changing its color, so ignoring color-unchanged areas removes fake shadow lines."*
- **Cleanup & Thinning (Shadrack):**  
  *"Then we use two simple shape filters called **opening and closing**—shrinking white blobs slightly erases lone dust dots, and expanding them back fills tiny holes inside a car. Finally, **thinning** shaves the blob down to a neat 1-pixel outline so we can inspect its shape."*
- **Visual cue:** Point to Panels 4 and 5 of `docs/kaggle_stage_progression_530.png`.

---

### Slide 7 — Drawing Boxes & Counting (~45s)
**Speaker:** Aidan Be-ir (`Beaidan5`)  
*"Once we have a clean white cutout of what moved, our counter works like the paint-bucket tool in Paint: it clicks a white pixel and collects every white pixel touching it into one group. We throw away tiny groups smaller than our minimum size, draw a green box around each real group, give it a number, and list its position and size."*
- **Visual cue:** Point to Panel 6 of `docs/kaggle_stage_progression_530.png`.

---

### Slide 8 — Did Our Extra Steps Actually Help? (~1 min)
**Speaker:** Emerald Aryee (`akosuaamponsah`)  
*"Yes—the numbers proved it on **101 real Highway frames** run on Kaggle:*
- *Basic background subtraction got a **67% F1 score** (a balanced grade between catching real cars and avoiding false alarms).*
- *When we added our smoothing and edge sharpening, F1 jumped to **76%**, overlap (IoU) jumped from **53% to 63%**, and **83%** of our detected pixels were actually cars.*
- *We also learned an important failure case: combining frame-to-frame difference with auto-threshold collapsed to **7% F1** with **48 fake boxes per frame**, because when almost nothing moves, auto-threshold splits tiny noise into fake objects.*

*And in our web app, adding the **brightness fix** and **shadow filter** solved real errors:*
- ***Office (`#1050`):*** dropped from **11 boxes (39% F1)** to **3 boxes on the person (95% F1)**.*
- ***People in Shade (`#250 → #450`):*** dropped from **12 boxes (48% F1)** to **1 box on the person (73% F1)**.*
- ***Pedestrians (`#450`):*** **92–97% F1**. ***PETS2006 (`#650`):*** **83% F1**."*
- **Visual cue:** Show `docs/comparison_530.png` (green = got it right, red = false alarm, blue = missed).

---

### Slide 9 — Does Our Code Match OpenCV? & Testing (~1 min)
**Speaker:** Nathaniel Edem Aguze (`Nemesis05-nkay`)  
*"To be sure our from-scratch math was actually right, we compared every stage against OpenCV—the industry-standard library:*
- *We got **zero difference** on brightness scaling, frame difference, auto-thresholding, dot cleanup, and object counts.*
- *Smoothing and edge sharpening differed slightly only along the very outer border of the image.*
- *As expected, OpenCV runs faster—for example, counting objects took **1.7 ms** in OpenCV versus **12.4 ms** in our Python code—because OpenCV is written in C++.*
- *Finally, we wrote **70 automated tests** (`pytest`), and all **70 pass**."*

---

### Slide 10 — Live Interactive Demo (~4–5 min)
**Presenter:** Christian Agyapong  
*"Let's see it working live!"*

1. **Quick test check (15s):** Run `python -m pytest -q` → show **`70 passed`**.
2. **Open our custom Web Studio (`python app.py` → `http://127.0.0.1:8501`):**
   - **Highway (`#530` vs `#470`):** Click **Basic vs. Final Comparison** → *"Notice how Basic leaves white speckles in the trees; Final wipes them out and nearly doubles our accuracy score."*
   - **Office (`#1050` vs `#570`):** Toggle **Auto-Exposure Compensation** OFF → *"Look at all the fake boxes on the bright walls and whiteboard."* Toggle ON → *"Instant cleanup: only the person is boxed (`95%` F1)."*
   - **People in Shade (`#250` → `#450`):** Toggle **Chromaticity Shadow Suppression** OFF → ON → *"Notice how the moving diagonal sunlight stripe disappears while the walking person stays boxed."*
   - **Pedestrians / Bus Station / PETS2006:** Switch scene in the dropdown and press **Play** so the audience sees real indoor and outdoor scenes working smoothly.
   - **Upload Images:** Pick a Reference + Current + Ground-Truth image, click **Analyze Pair** (show it waits for your click), and click any thumbnail or output image to enlarge it with the lightbox popup.
3. **Kaggle Proof (30s):** Open `notebooks/full_pipeline_kaggle.ipynb` to confirm the full 101-frame benchmark.

---

### Slide 11 — Challenges, Next Steps & Conclusion (~45s)
**Speaker:** Christian Agyapong  
*"To wrap up, classical image processing works remarkably well when a camera stays still—reaching **76% F1** on Highway and up to **95–97% F1** on indoor and walking scenes. Three honest challenges remain: heavy shadows directly touching an object, auto-thresholding on nearly empty frames, and moving/panning cameras. Next steps would be stronger shadow handling, image alignment for moving cameras, and keeping track of each object's ID from frame to frame. Thank you—we're happy to take your questions!"*

---

## Simple Answers for Likely Questions

1. **"What does IoU mean?"**  
   *Plain answer:* *"How much our white shape overlaps with the real answer sheet—100% means a perfect match, 0% means no overlap."*
2. **"What is the difference between Precision, Recall, and F1?"**  
   *Plain answer:* *"Precision asks 'when we say something moved, were we right?' Recall asks 'of everything that really moved, how much did we catch?' F1 combines both into one single grade."*
3. **"Why write everything in NumPy instead of just calling OpenCV?"**  
   *Plain answer:* *"Both to learn the math properly and to verify our code directly against OpenCV—which matched to zero difference on five of our seven checked steps."*
4. **"Why doesn't the app work if I upload two totally different photos?"**  
   *Plain answer:* *"Because our system looks for what **changed** inside the same camera view. If the whole background is different, every pixel looks like it moved."*
5. **"Why was Highway higher on Kaggle (`76%`) than single-frame mode in the app (`~59%`)?"**  
   *Plain answer:* *"Kaggle builds a cleaner average background from 101 frames, whereas the app lets you compare any single reference photo to any current photo."*

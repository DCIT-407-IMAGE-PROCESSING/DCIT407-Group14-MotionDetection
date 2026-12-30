# CDnet 2014 Dataset Guide

Large raw video sequences are excluded from Git via `.gitignore`. A tiny set of real test frame pairs (`~157 KB`) is bundled in [`samples/`](../samples/README.md) so the project runs immediately on any computer.

## Official Source & Licence

- **Dataset:** CDnet 2014 Change Detection Benchmark Dataset
- **Official website:** https://www.changedetection.net/
- **Paper:** Y. Wang, P.-M. Jodoin, F. Porikli, J. Konrad, Y. Benezeth, and P. Ishwar, *"CDnet 2014: An Expanded Change Detection Benchmark Dataset,"* IEEE CVPR Workshops, 2014, pp. 387–394.
- **Licence / Terms:** Publicly available for **non-commercial academic and research use** with proper citation of the authors and changedetection.net. All human subjects in CDnet 2014 are from public benchmark surveillance footage.

## Mirrors Used for Full Sequences

- **Kaggle (full CDnet 2014):** https://www.kaggle.com/datasets?search=CDnet+2014
- **Hugging Face (individual zips — `highway`, `office`, `peopleInShade`):** https://huggingface.co/datasets/haiduonghuynhle/changedetection-2012-highway
- **Hugging Face (`baseline.tar`, `shadow.tar` — `pedestrians`, `busStation`, `PETS2006`):** https://huggingface.co/datasets/tauseefakhund/D2-CDNet

## Sequences Evaluated by Group 14

| Sequence | Category | Resolution | Total Frames | Temporal ROI | Default Ref → Sample |
|---|---|---|---:|---|---|
| `highway` | baseline | `320 × 240` | 1,700 | `470 – 1700` | `#470 → #530` |
| `office` | baseline | `360 × 240` | 2,050 | `570 – 2050` | `#570 → #1050` |
| `peopleInShade` | shadow | `380 × 244` | 1,199 | `250 – 1199` | `#430 → #750` (`#250 → #450` in `samples/`) |
| `pedestrians` | baseline | `360 × 240` | 1,099 | `300 – 1099` | `#300 → #450` |
| `busStation` | shadow | `360 × 240` | 1,250 | `300 – 1250` | `#295 → #550` |
| `PETS2006` | baseline | `720 × 576` | 1,200 | `300 – 1200` | `#295 → #650` |

## Expected Folder Layout

Place full extracted sequences under `datasets/` (gitignored):

```text
datasets/
├── highway/
│   ├── input/            # in000001.jpg ...
│   ├── groundtruth/      # gt000001.png ...
│   ├── ROI.bmp
│   └── temporalROI.txt
├── office/
├── peopleInShade/
├── pedestrians/
├── busStation/
└── PETS2006/
```

## Ground-Truth Mask Labels

| Pixel Value | Meaning | Evaluation Handling |
|---:|---|---|
| `0` | Static background | Background (`0`) |
| `50` | Hard shadow | Background (`0`) |
| `85` | Outside ROI | Ignored |
| `170` | Unknown motion boundary | Ignored |
| `255` | Moving foreground object | Foreground (`1`) |

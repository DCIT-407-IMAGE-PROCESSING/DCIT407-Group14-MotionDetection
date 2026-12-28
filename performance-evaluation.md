# Performance Evaluation and Visualization

Prepared by: Emerald Aryee

## OVERVIEW
I reviewed the three motion methods Sangeerth used on frames 521 to 570 of the Change Detection Net 2014 highway video. For each method, I compared the mask to the ground truth mask pixel by pixel and calculated the precision, recall, F1-score, IoU, and processing time.

## RESULTS

| Method | Threshold | Precision | Recall | F1 | IoU | Time per frame |
|---|---:|---:|---:|---:|---:|---:|
| Frame differencing | 10 | 0.8232 | 0.1012 | 0.1802 | 0.0990 | 1.53 ms |
| Fixed background | 25 | 0.5200 | 0.8734 | 0.6519 | 0.4835 | 1.18 ms |
| Adaptive background | 15 | 0.5101 | 0.6812 | 0.5833 | 0.4118 | 1.33 ms |

## OUTCOMES
- Fixed background subtraction performed best, with the highest F1-score and IoU.
- It found most of the moving pixels, but it also gave false alarms.
- Frame differencing was usually right when it detected movement, but it missed most of it.
- All three methods took only a few milliseconds or less per frame. Times change from run to run, so small differences between methods are not important.

## TESTS
My scores matched the motion extraction report. I also compared my scoring with scikit-learn (in my notebook) and the results matched.

## VISUAL COMPARISON (frame 530)
Green is correct, red is a false alarm, and blue is a miss.

![Comparison of the three methods on frame 530](comparison_530.png)

## LIMITATIONS
- We used only one video and 50 test frames.
- Grey pixels in the ground truth, including shadows, were not scored.
- Only the motion step was evaluated. We did not include normalization, smoothing, ridge enhancement, or thinning yet.

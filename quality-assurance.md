# Quality Assurance Report

## Scope

This report covers the object-detection and counting module in `src/object_detection.py`. It focuses on correctness, boundary behavior, input validation, consistency with the OpenCV reference implementation, and non-mutating visualization behavior.

## Verification approach

The detector is tested at three levels:

1. **Unit checks:** hand-constructed masks verify connected components, areas, bounding boxes, ordering, filtering, and empty input behavior.
2. **Reference comparison:** a deterministic pseudo-random binary mask is processed by both the custom NumPy flood-fill implementation and OpenCV for 4- and 8-connectivity. The resulting `Detection` records must match exactly.
3. **Visualization safety:** `draw_detections` must return an annotated copy and leave the source image unchanged.

## Acceptance criteria

A build is considered acceptable when:

- all tests in `tests/test_object_detection.py` pass;
- invalid connectivity and invalid area ranges raise `ValueError`;
- custom and OpenCV detections agree for the supported connectivity values;
- detections touching the image boundary retain correct coordinates and dimensions;
- filtering does not include components outside the configured area range.

## Reproducible execution

```bash
python -m pip install -r requirements.txt
pytest -q
```

The randomized comparison is deterministic because it uses NumPy generator seed `407`.

## Known limitations

The tests use synthetic binary masks and do not replace evaluation on the CDnet Highway sequence. Dataset-level evaluation should additionally report IoU, precision, recall, F1-score, false positives, false negatives, and processing time using the project’s performance-evaluation module. The object detector assumes a 2-D mask; color frames must be converted to a binary foreground mask before calling it.

# Object Detection and Counting Experiment

## Assigned responsibility

Aidan Be-ir (`Beaidan5`) is responsible for detecting foreground objects, drawing
bounding boxes, and reporting object counts from binary motion masks.

## Implementation

- `src/object_detection.py`: custom 4/8-connected flood-fill component labeling,
  filtering, bounding-box extraction, drawing, and OpenCV comparison.
- `tests/test_object_detection.py`: unit tests for components, counting, filtering,
  and validation.
- `notebooks/object_detection_counting.ipynb`: Kaggle-ready experiment using CDnet
  Highway ground-truth motion masks.
- `docs/object-detection.md`: usage and dataset instructions.

## Run

```bash
pip install -r requirements.txt
pytest -q
```

## Kaggle

1. Upload a Kaggle dataset containing `highway/input`, `highway/groundtruth`, and
   `highway/ROI.bmp`.
2. Add the dataset to a Kaggle Notebook.
3. Upload or open `object_detection_counting.ipynb`.
4. Set `DATASET_DIR` to the `/kaggle/input/<dataset-name>` path, or edit the
   default CDnet path if needed.
5. Run all cells.

The notebook currently demonstrates object detection using ground-truth masks.
For a complete motion pipeline, pass the binary output from the team's motion
extraction and thresholding modules into the detector.

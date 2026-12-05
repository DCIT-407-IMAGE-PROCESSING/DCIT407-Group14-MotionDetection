# Object Detection and Counting

This module detects and counts moving objects from a binary foreground/motion mask.

## Usage

```python
from src.object_detection import detect_objects, count_objects, draw_detections

binary_mask = motion_mask.astype("uint8")
objects = detect_objects(binary_mask, min_area=50, connectivity=8)
print("Object count:", len(objects))
annotated = draw_detections(frame, objects)
```

A detected object is a connected foreground region. The module rejects small regions
with `min_area` and optional `max_area`, and supports 4- or 8-pixel connectivity.

## Dataset

Use the CDnet 2014 **highway** sequence:

1. Download it from https://www.changedetection.net/dataset2014/ or Kaggle.
2. Put input frames in `datasets/highway/input/`.
3. Put ground-truth masks in `datasets/highway/groundtruth/`.
4. Put `ROI.bmp` in `datasets/highway/`.
5. Keep frame/mask filename pairs aligned.

For Kaggle, upload the dataset as a Kaggle Dataset, then add it to the notebook.
Example input path: `/kaggle/input/<dataset-name>/highway/input`.

## Methods

- **Custom:** flood-fill connected-component labeling in NumPy.
- **OpenCV comparison:** `cv2.connectedComponentsWithStats`.
- **Bounding boxes:** one box per filtered connected region.

## Tests

```bash
pip install -r requirements.txt
pytest -q
```

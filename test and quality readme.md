# Testing and Quality Assurance

This directory contains the automated verification for the motion object detector. The test suite is maintained as part of Nathaniel Edem Aguze’s **Testing, Documentation & Quality Assurance** responsibility.

## Coverage

The suite verifies:

- connected-component labels, bounding boxes, and pixel areas;
- both 4-connected and 8-connected foreground definitions;
- empty masks and components touching image borders;
- minimum-area and maximum-area filtering;
- validation of invalid connectivity and area bounds;
- deterministic equivalence between the NumPy flood-fill implementation and OpenCV’s `connectedComponentsWithStats`;
- drawing behavior, including preserving the input image.

## Run the tests

From the repository root:

```bash
python -m pip install -r requirements.txt
pytest -q
```

The OpenCV comparison tests intentionally use a fixed random seed (`407`) so failures are reproducible. A change is accepted only when all tests pass and the custom detector agrees with OpenCV on bounding boxes and component areas for both supported connectivity modes.

## Defect-reporting checklist

When a test fails, record the input mask or frame, connectivity, `min_area`, `max_area`, expected result, actual result, and the software versions reported by `python --version` and `pip show numpy opencv-python pytest`. This makes algorithm errors distinguishable from environment or dependency errors.

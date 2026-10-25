# Pothole Detection Models

Place your trained YOLOv8 weights here as `best.pt`.

## How to obtain weights

**Option 1 — Train on the included dataset:**
```bash
python scripts/train_yolov8.py
```
After training, copy `runs/detect/pothole_yolov8/weights/best.pt` to this directory.

**Option 2 — Use a pre-trained pothole model:**
Download a publicly available pothole-specific checkpoint, verify its class names and license,
and rename/copy the file to `models/best.pt`.

## Required class names

The model must output class ID `0` as `pothole` (or a single-class detection model).
Verify in your `data.yaml`:
```yaml
names:
  0: pothole
```

## Updating the model path

Edit `config/config.yaml`:
```yaml
model:
  path: models/best.pt
```

The application will display a warning if the weights file is not found.

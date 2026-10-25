# Model Migration Strategy: YOLOv8 to YOLOv11

This document outlines the architectural steps required to migrate the pothole detection backend from **YOLOv8** to **YOLOv11** without modifying the Streamlit user interface, core detection service, severity classifier, or annotation modules.

---

## 1. Architectural Guarantee

The application enforces strict separation of concerns through:
- **Abstract Interface (`BaseDetector`)**: All detectors inherit from `BaseDetector` (`src/detection/base_detector.py`), implementing standard methods (`load_model`, `detect`, `get_metadata`).
- **Normalized Schemas (`DetectionResult`, `Detection`, `BoundingBox`)**: Model-specific raw output tensors are parsed and mapped into standard application-level schemas inside the detector adapter.
- **Factory Pattern (`DetectorFactory`)**: Detectors are instantiated dynamically based on configuration.

---

## 2. Step-by-Step Migration Guide

### Step 1: Implement the YOLOv11 Adapter
Create a new adapter file at `src/detection/yolov11_detector.py`:

```python
from __future__ import annotations
import numpy as np
from ultralytics import YOLO
from src.detection.base_detector import BaseDetector
from src.detection.schemas import DetectionResult, Detection, BoundingBox, NormalizedBoundingBox

class Yolov11Detector(BaseDetector):
    def __init__(self, config: dict) -> None:
        self.model_path = config.get("model_path", "models/best_v11.pt")
        self.conf = config.get("confidence_threshold", 0.35)
        self.iou = config.get("iou_threshold", 0.45)
        self.imgsz = config.get("image_size", 640)
        self.device = config.get("device", "auto")
        self.model = None

    def load_model(self) -> None:
        # Load YOLOv11 model via Ultralytics
        self.model = YOLO(self.model_path)
        if self.device != "auto":
            self.model.to(self.device)

    def detect(self, image: np.ndarray) -> DetectionResult:
        if self.model is None:
            self.load_model()
        
        start_time = time.time()
        results = self.model(image, conf=self.conf, iou=self.iou, imgsz=self.imgsz, verbose=False)
        inference_time = (time.time() - start_time) * 1000.0
        
        # Parse results into DetectionResult schema...
        # (similar to UltralyticsDetector implementation)
        ...
```

### Step 2: Register the New Backend
In `src/detection/detector_factory.py`, import and register `Yolov11Detector`:

```python
from src.detection.yolov11_detector import Yolov11Detector
register_detector("yolov11", Yolov11Detector)
```

### Step 3: Update Configuration
Modify `config/config.yaml`:

```yaml
model:
  backend: yolov11
  path: models/best_v11.pt
  confidence_threshold: 0.35
  iou_threshold: 0.45
  image_size: 640
  device: auto
```

### Step 4: Run Test Suite & Verify
Run the automated test suite to ensure schema compliance:
```bash
pytest
```
Verify class names, bounding box scaling, severity classification, and inference latency on the evaluation dataset.

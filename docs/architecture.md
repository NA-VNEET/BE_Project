# System Architecture & UML Documentation
# AI-Driven Vision-Based Pothole Detection for Improved Road Safety

---

## 1. Executive Summary

The **AI-Driven Vision-Based Pothole Detection** application is engineered following enterprise software design principles and clean architecture standards. It provides real-time object detection and severity classification for road safety assessment using modular components, decoupled inference adapters, strict data validation, and a reactive Streamlit dashboard.

---

## 2. System Architecture Overview

The system is structured into clear, decoupled layers ensuring maintainability, testability, and future extensibility (such as migrating from YOLOv8 to YOLOv11).

```
┌─────────────────────────────────────────────────────────────────┐
│                     Streamlit UI (app.py)                       │
│    - Sidebar Configs (Confidence, IoU, Device, Image Size)      │
│    - File Uploader / Camera Stream                              │
│    - Side-by-Side Image Rendering & Download                    │
│    - Interactive Metrics & Results Table                        │
└────────────────────────────────┬────────────────────────────────┘
                                 │ consumes / coordinates
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                 Detection Service Layer                         │
│             (src/services/detection_service.py)                 │
│    - Image Validation & EXIF Correction                         │
│    - Orchestrates Inference, Severity, & Annotation             │
│    - Performance Latency Tracking                               │
└──────────────┬──────────────────────────────────┬───────────────┘
               │                                  │
               ▼                                  ▼
┌──────────────────────────────┐  ┌───────────────────────────────┐
│     Detection Subsystem      │  │      Processing Subsystem     │
│  - BaseDetector (ABC)        │  │  - ImageProcessor (PIL/CV2)   │
│  - UltralyticsDetector (YOLO)│  │  - SeverityClassifier (Heuri) │
│  - DetectorFactory           │  │  - AnnotationEngine (Colors)  │
│  - Pydantic Schemas          │  │  - MetricsService             │
└──────────────────────────────┘  └───────────────────────────────┘
```

---

## 3. High-Level Component Interaction (Sequence Diagram)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Streamlit UI (app.py)
    participant Service as DetectionService
    participant Processor as ImageProcessor
    participant Detector as UltralyticsDetector
    participant Severity as SeverityClassifier
    participant Annotator as Annotation Engine

    User->>UI: Upload Road Image & Click "Detect Potholes"
    UI->>Service: process_image_bytes(image_bytes, config)
    
    Service->>Processor: validate_and_load_image(image_bytes)
    Processor-->>Service: PIL Image (RGB, EXIF corrected)
    
    Service->>Detector: detect(image_np)
    Detector->>Detector: Run YOLOv8 Inference
    Detector-->>Service: List[Detection] (Raw BBoxes & Confidences)
    
    loop For each Detection
        Service->>Severity: classify(box, image_width, image_height)
        Severity-->>Service: Severity Label (LOW / MEDIUM / HIGH)
    end
    
    Service->>Annotator: annotate_image(image, detections)
    Annotator-->>Service: Annotated NumPy Image
    
    Service-->>UI: InferenceResult (Detections, Annotated Image, Metrics)
    UI->>User: Display Side-by-Side Images, Stats, & Download Button
```

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class BaseDetector {
        <<interface>>
        +load_model() void
        +detect(image: np.ndarray) DetectionResult
        +get_metadata() dict
        +is_loaded() bool
    }

    class UltralyticsDetector {
        -model_path: Path
        -confidence_threshold: float
        -iou_threshold: float
        -image_size: int
        -device: str
        -model: Any
        +load_model() void
        +detect(image: np.ndarray) DetectionResult
        +get_metadata() dict
    }

    class DetectorFactory {
        <<factory>>
        +_REGISTRY: dict
        +register(name: str, cls: type) void
        +create_detector(backend: str, config: dict) BaseDetector
    }

    class BoundingBox {
        +x1: float
        +y1: float
        +x2: float
        +y2: float
        +width() float
        +height() float
        +area() float
    }

    class NormalizedBoundingBox {
        +x1_norm: float
        +y1_norm: float
        +x2_norm: float
        +y2_norm: float
        +normalized_area: float
    }

    class Detection {
        +class_id: int
        +class_name: str
        +confidence: float
        +bbox: BoundingBox
        +normalized_bbox: NormalizedBoundingBox
        +severity: str
    }

    class DetectionResult {
        +detections: List[Detection]
        +inference_time_ms: float
        +model_name: str
        +device: str
    }

    class SeverityClassifier {
        -low_threshold: float
        -medium_threshold: float
        +classify(normalized_area: float) str
    }

    class ImageProcessor {
        +load_image_from_bytes(data: bytes) PIL.Image
        +pil_to_numpy_rgb(img: PIL.Image) np.ndarray
        +validate_image_bytes(data: bytes) void
    }

    class AnnotationEngine {
        +annotate_image(image: np.ndarray, result: DetectionResult) np.ndarray
    }

    class DetectionService {
        -detector: BaseDetector
        -severity_classifier: SeverityClassifier
        +process_image(image_bytes: bytes) InferenceResult
    }

    BaseDetector <|.. UltralyticsDetector : implements
    DetectorFactory ..> BaseDetector : creates
    DetectionResult *-- Detection : contains
    Detection *-- BoundingBox : has
    Detection *-- NormalizedBoundingBox : has
    DetectionService --> BaseDetector : uses
    DetectionService --> SeverityClassifier : uses
    DetectionService --> ImageProcessor : uses
    DetectionService --> AnnotationEngine : uses
```

---

## 5. Directory & Package Structure

```
pothole-detection/
├── app.py                      # Streamlit dashboard entry point
├── requirements.txt            # Python dependencies
├── README.md                   # User guide and setup instructions
├── pytest.ini                  # Pytest configuration
├── config/
│   ├── config.yaml             # Runtime thresholds and model settings
│   └── model_config.py         # Pydantic configuration loader
├── models/
│   ├── README.md               # Instructions for model weights
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── detection/              # Detection subsystem
│   │   ├── __init__.py
│   │   ├── base_detector.py    # Abstract detector interface
│   │   ├── ultralytics_detector.py # YOLOv8 adapter
│   │   ├── detector_factory.py # Factory pattern registry
│   │   └── schemas.py          # Pydantic data models & bounding boxes
│   ├── severity/               # Severity classification
│   │   ├── __init__.py
│   │   └── severity_classifier.py # Area-ratio heuristic classifier
│   ├── processing/             # Image handling and drawing
│   │   ├── __init__.py
│   │   ├── image_processor.py  # EXIF correction, loading, validation
│   │   └── annotation.py       # Bounding box & label rendering
│   ├── services/               # Business logic orchestration
│   │   ├── __init__.py
│   │   ├── detection_service.py # Core pipeline coordinator
│   │   └── metrics_service.py  # Summary stats & results table generator
│   └── utils/                  # Utilities
│       ├── __init__.py
│       ├── image_utils.py      # Image format conversions
│       └── logging_config.py   # Structured logging
├── tests/                      # Automated unit and integration tests
├── outputs/                    # Generated downloads
└── docs/
    └── architecture.md         # This architecture document
```

---

## 6. Future Model Migration (YOLOv8 to YOLOv11)

To upgrade the inference engine to YOLOv11 without altering UI or core business logic:
1. Implement `Yolov11Detector` in `src/detection/yolov11_detector.py` inheriting from `BaseDetector`.
2. Register the new class in `DetectorFactory` (`src/detection/detector_factory.py`).
3. Update `config/config.yaml` setting `model.backend: yolov11` and `model.path: models/best_v11.pt`.
4. Run the automated test suite (`pytest`) to verify output schema compliance.

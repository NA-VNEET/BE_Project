# Comprehensive System Architecture Specification
# Project: AI-Driven Vision-Based Pothole Detection for Improved Road Safety
# Author: Senior Software Engineer & Principal System Architect

---

## 1. Architectural Vision & Core Principles

The **AI-Driven Vision-Based Pothole Detection** system is engineered following enterprise software design patterns, Clean Architecture principles, and strict modularity. It is designed to bridge the gap between advanced deep learning computer vision models (Ultralytics YOLOv8/YOLOv11) and an interactive, user-friendly academic demonstration dashboard (Streamlit).

### Key Architectural Tenets:
1. **Strict Separation of Concerns (SoC)**: The User Interface layer has zero knowledge of Ultralytics tensors or internal ML structures. It communicates solely through strongly typed Pydantic application schemas (`DetectionResult`, `Detection`, `BoundingBox`).
2. **Dependency Inversion & Open/Closed Principle**: The inference subsystem is built around an abstract base interface (`BaseDetector`), allowing new model backends (e.g., YOLOv11, TensorRT, ONNX) to be plugged in seamlessly via a Factory pattern without modifying existing business logic.
3. **Deterministic & Testable Pipeline**: Core business services, image validation, and heuristic severity classifiers are fully unit-tested with mocked components requiring no external GPU or weight downloads.

---

## 2. High-Level System Context & Component Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                        PRESENTATION TIER (Streamlit)                   │
│  - Reactive Dashboard (app.py)                                         │
│  - Sidebar Config Panel (Confidence, IoU, Device, Image Size)          │
│  - File Uploader & Session State Manager                               │
│  - Side-by-Side Image Comparison & Download Center                     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ consumes / commands
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                    BUSINESS ORCHESTRATION TIER                         │
│  - DetectionService (src/services/detection_service.py)                │
│    • Coordinates Validation -> Inference -> Severity -> Annotation     │
│  - MetricsService (src/services/metrics_service.py)                    │
│    • Computes Summary Metrics, Confidence, & Tabular Data              │
└───────────┬────────────────────────────────────────┬───────────────────┘
            │                                        │
            ▼                                        ▼
┌──────────────────────────┐            ┌──────────────────────────┐
│   INFERENCE SUBSYSTEM    │            │ PROCESSING & ANNOTATION  │
│  - BaseDetector (ABC)    │            │  - ImageProcessor        │
│  - UltralyticsDetector   │            │    (EXIF, RGB/BGR, Size) │
│  - DetectorFactory       │            │  - SeverityClassifier    │
│  - Pydantic Schemas      │            │    (Area-Ratio Heuristic)│
│    (Detection, BBox)     │            │  - AnnotationEngine      │
│                          │            │    (OpenCV Drawing)      │
└──────────────────────────┘            └──────────────────────────┘
```

---

## 3. Data Flow & Sequence Diagram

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
    Processor->>Processor: EXIF Orientation Transpose & RGB Conversion
    Processor-->>Service: Validated NumPy RGB Array
    
    Service->>Detector: detect(image_np, conf, iou, imgsz)
    Detector->>Detector: Run YOLOv8 Inference Forward Pass
    Detector-->>Service: Raw DetectionResult (BBoxes & Confidences)
    
    loop For each Detected Pothole
        Service->>Severity: classify(normalized_area)
        Severity-->>Service: Severity Label (LOW / MEDIUM / HIGH)
    end
    
    Service->>Annotator: annotate_image(image, detections)
    Annotator->>Annotator: Draw Color-Coded BBoxes & Labels
    Annotator-->>Service: Annotated NumPy RGB Array
    
    Service-->>UI: InferenceResult (Original, Annotated, Detections, Latency)
    UI->>User: Render Side-by-Side Images, Stats, & Download Button
```

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class BaseDetector {
        <<interface>>
        +load() void
        +detect(image: np.ndarray, conf: float, iou: float, imgsz: int) DetectionResult
        +is_loaded() bool
        +model_name() str
        +device() str
        +weights_path() Path
    }

    class UltralyticsDetector {
        -_weights_path: Path
        -_device: str
        -_conf: float
        -_iou: float
        -_imgsz: int
        -_model: Any
        +load() void
        +detect(image: np.ndarray, conf: float, iou: float, imgsz: int) DetectionResult
        +is_loaded() bool
        +model_name() str
        +device() str
        +weights_path() Path
    }

    class DetectorFactory {
        <<factory>>
        +_REGISTRY: dict
        +create_detector(backend: str, weights_path: Path, device: str) BaseDetector
    }

    class BoundingBox {
        +x1: float
        +y1: float
        +x2: float
        +y2: float
        +width: float
        +height: float
        +area: float
        +clamp(w: float, h: float) BoundingBox
    }

    class NormalizedBoundingBox {
        +x1: float
        +y1: float
        +x2: float
        +y2: float
        +area: float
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
        +image_width: int
        +image_height: int
        +inference_time_ms: float
        +model_name: str
        +device: str
        +count: int
        +severity_counts() dict
        +average_confidence() float
    }

    class SeverityClassifier {
        -low_threshold: float
        -medium_threshold: float
        +classify(normalized_area: float) str
        +assign(detection: Detection) Detection
    }

    class ImageProcessor {
        +validate_image_bytes(data: bytes) void
        +load_image_from_bytes(data: bytes) np.ndarray
        +pil_to_numpy_rgb(img: PIL.Image) np.ndarray
    }

    class AnnotationEngine {
        +annotate_image(image: np.ndarray, result: DetectionResult) np.ndarray
    }

    class DetectionService {
        -config: AppConfig
        -detector: BaseDetector
        -severity_classifier: SeverityClassifier
        +initialize_detector() void
        +process_image_bytes(data: bytes) InferenceResult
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

## 5. Subsystem Component Breakdown

### A. Presentation Tier (`app.py`)
- **Framework**: Streamlit 1.50+
- **Responsibilities**: Renders the responsive academic dashboard. Manages session state to prevent reloading models on every user interaction or slider adjustment.
- **UI Components**: Sidebar controls (confidence slider, IoU slider, device selection), file uploader (supports JPG, PNG, WEBP), side-by-side image display, summary metric cards, interactive results dataframe, and download button.

### B. Business Services Tier (`src/services/`)
- **`DetectionService`**: Acts as the single entry point coordinating the end-to-end inference transaction. Implements lazy singleton model loading so weights are loaded into memory once and reused across requests.
- **`MetricsService`**: Aggregates statistical indicators (total potholes, severity distribution counts, average confidence, inference latency) and transforms detection records into structured tabular dictionaries for the UI.

### C. Inference Subsystem (`src/detection/`)
- **`BaseDetector`**: Abstract Base Class (`ABC`) defining the contract for all object detection backends.
- **`UltralyticsDetector`**: Concrete adapter implementing YOLOv8 via Ultralytics. Handles tensor slicing, confidence filtering, non-max suppression (IoU), and normalization.
- **`DetectorFactory`**: Dynamic registry allowing backends to be instantiated from YAML configuration strings (`model.backend: yolov8`).

### D. Severity Classification Tier (`src/severity/`)
- **`SeverityClassifier`**: Implements a scientifically documented apparent-area heuristic:
  $$\text{Normalized Area} = \frac{\text{Bounding Box Area}}{\text{Image Area}}$$
  - **LOW**: $\text{Normalized Area} < 0.01$ (Green)
  - **MEDIUM**: $0.01 \le \text{Normalized Area} < 0.04$ (Orange/Yellow)
  - **HIGH**: $\text{Normalized Area} \ge 0.04$ (Red)

### E. Processing & Annotation Subsystem (`src/processing/`)
- **`ImageProcessor`**: Handles robust decoding, EXIF orientation correction (preventing rotated mobile uploads), RGBA/Grayscale conversion to RGB, and dimension safety checks ($2 \times 2$ up to $16000 \times 16000$ pixels).
- **`AnnotationEngine`**: Renders bounding boxes and label cards using OpenCV with dynamic text scaling and clamping to prevent out-of-bounds drawing.

---

## 6. Future Extensibility & YOLOv11 Migration Strategy

Migrating to **YOLOv11** requires zero modifications to the UI or business services:
1. Implement `Yolov11Detector` inheriting from `BaseDetector` (`src/detection/yolov11_detector.py`).
2. Register the backend in `DetectorFactory`.
3. Update `config/config.yaml`:
   ```yaml
   model:
     backend: yolov11
     path: models/best_v11.pt
   ```
4. Run the automated test suite (`pytest`) to guarantee contract compliance.

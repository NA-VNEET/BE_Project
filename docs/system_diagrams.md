# Comprehensive System Diagrams & Specifications
# Project: AI-Driven Vision-Based Pothole Detection for Improved Road Safety
# Author: Senior Software Engineer & Principal System Architect

---

## 1. Use Case Diagram

The Use Case Diagram illustrates the interactions between system actors (Road Inspector / End-User, System Administrator / ML Engineer) and the core functionalities of the pothole detection application.

```mermaid
graph TD
    subgraph Actors
        User[Road Inspector / End-User]
        Admin[System Administrator / ML Engineer]
    end

    subgraph Pothole Detection System
        UC1[Upload Road Image / Video Frame]
        UC2[Adjust Detection Thresholds<br/>Confidence & IoU]
        UC3[Select Computing Device<br/>CPU / CUDA]
        UC4[Execute Pothole Detection &<br/>Severity Classification]
        UC5[View Side-by-Side Comparison<br/>& Summary Metrics]
        UC6[Download Annotated Image<br/>& Detection CSV Report]
        UC7[Configure Model Backend<br/>YOLOv8 / YOLOv11]
        UC8[Train / Fine-Tune Model Weights<br/>train_yolov8.py]
        UC9[Run Automated Unit Test Suite<br/>pytest]
    end

    User --> UC1
    User --> UC2
    User --> UC3
    User --> UC4
    User --> UC5
    User --> UC6

    Admin --> UC7
    Admin --> UC8
    Admin --> UC9
```

---

## 2. System Architecture Diagram

The System Architecture defines the layered enterprise structure, maintaining strict separation of concerns between the Presentation Tier, Business Services, Inference Subsystem, and Utilities.

```mermaid
graph TB
    subgraph Presentation Tier [Streamlit Web Application - app.py]
        UI[Reactive Dashboard UI]
        State[Session State Manager]
        Sidebar[Sidebar Configuration Panel]
    end

    subgraph Business Orchestration Tier [src/services/]
        DS[DetectionService<br/>Orchestrates Pipeline]
        MS[MetricsService<br/>Computes Stats & Tables]
    end

    subgraph Inference Subsystem [src/detection/]
        Factory[DetectorFactory<br/>Registry Pattern]
        Base[BaseDetector<br/>Abstract Interface]
        YOLO[UltralyticsDetector<br/>YOLOv8 Adapter]
        Schema[Pydantic Schemas<br/>Detection / BBox]
    end

    subgraph Processing & Annotation Tier [src/processing/ & src/severity/]
        ImageProc[ImageProcessor<br/>EXIF & Validation]
        Severity[SeverityClassifier<br/>Area-Ratio Heuristic]
        Annotator[AnnotationEngine<br/>OpenCV Rendering]
    end

    subgraph Data & Storage Tier [config/ & models/]
        Yaml[config.yaml<br/>Thresholds & Settings]
        Weights[models/best.pt<br/>Trained YOLOv8 Weights]
    end

    UI --> DS
    Sidebar --> DS
    DS --> ImageProc
    DS --> YOLO
    DS --> Severity
    DS --> Annotator
    DS --> MS
    MS --> UI
    
    YOLO -. implements .-> Base
    Factory --> YOLO
    Yaml --> DS
    Weights --> YOLO
```

---

## 3. System Deployment & Component Diagram

This diagram maps the software components to their runtime deployment environment, highlighting hardware-software boundaries and external dependencies.

```mermaid
graph TD
    subgraph Client Machine / Browser
        Browser[Web Browser<br/>Chrome / Firefox / Safari]
    end

    subgraph Application Server Host (Linux / Ubuntu)
        subgraph Python Runtime Environment (Virtual Environment)
            StreamlitApp[Streamlit Server<br/>Port 8501]
            CoreApp[Application Logic<br/>src/ services & processing]
            MLFramework[Ultralytics YOLOv8<br/>PyTorch Engine]
            CVFramework[OpenCV & Pillow<br/>Image Processing]
        end

        subgraph Local File System Storage
            ConfigDir[config/config.yaml]
            ModelsDir[models/best.pt<br/>Trained Weights]
            OutputsDir[outputs/ / Generated Files]
            DatasetDir[Data/ / Training Images]
        end
    end

    subgraph Hardware Acceleration
        CPU[(Multi-Core CPU)]
        GPU[(NVIDIA GPU / CUDA)]
    end

    Browser -- "HTTP / WebSocket<br/>localhost:8501" --> StreamlitApp
    StreamlitApp --> CoreApp
    CoreApp --> MLFramework
    CoreApp --> CVFramework
    MLFramework --> Weights
    MLFramework --> CPU
    MLFramework --> GPU
    CoreApp --> ConfigDir
    CoreApp --> OutputsDir
```

---

## 4. Activity Diagram

The Activity Diagram models the step-by-step procedural workflow executed when an end-user uploads an image and initiates pothole detection.

```mermaid
flowchart TD
    Start([Start: User opens dashboard]) --> LoadConfig[Load config.yaml settings]
    LoadConfig --> CheckWeights{Check if models/best.pt exists}
    
    CheckWeights -- No --> ShowWarning[Display Unconfigured Warning Banner]
    ShowWarning --> WaitInput([Wait for User Action])
    
    CheckWeights -- Yes --> InitDetector[Lazy Initialize UltralyticsDetector]
    InitDetector --> WaitInput
    
    WaitInput --> UploadImage[User uploads image file]
    UploadImage --> ClickDetect{User clicks Detect Potholes?}
    
    ClickDetect -- No --> WaitInput
    ClickDetect -- Yes --> ReadBytes[Read uploaded image bytes]
    
    ReadBytes --> ValidateImg[ImageProcessor: Validate bytes & EXIF orientation]
    ValidateImg --> IsValid{Valid Image?}
    
    IsValid -- No --> HandleError[Catch ValidationError & Show Streamlit Error]
    HandleError --> WaitInput
    
    IsValid -- Yes --> RunInference[UltralyticsDetector: Run YOLOv8 Forward Pass]
    RunInference --> ExtractDetections[Extract Raw Bounding Boxes & Confidences]
    
    ExtractDetections --> LoopDetections{For each detected box}
    LoopDetections --> CalcArea[Compute Normalized Area: Area_box / Area_image]
    CalcArea --> ClassifySeverity[SeverityClassifier: Assign LOW / MEDIUM / HIGH]
    ClassifySeverity --> LoopDetections
    
    LoopDetections -- All Processed --> AnnotateImage[AnnotationEngine: Draw Color-Coded BBoxes & Labels]
    AnnotateImage --> ComputeMetrics[MetricsService: Compute Counts, Avg Confidence, Latency]
    
    ComputeMetrics --> RenderUI[Render Side-by-Side Comparison, Metrics Cards, & Results Table]
    RenderUI --> EnableDownload[Enable CSV & Annotated Image Download]
    EnableDownload --> WaitInput
```

---

## 5. Sequence Diagram

The Sequence Diagram details the exact chronological message exchanges and method calls between system objects during an inference transaction.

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
    participant Metrics as MetricsService

    User->>UI: Upload Image & Click "Detect Potholes"
    UI->>Service: process_image_bytes(image_bytes, config)
    
    Service->>Processor: validate_image_bytes(image_bytes)
    Processor-->>Service: Validation Passed
    
    Service->>Processor: load_image_from_bytes(image_bytes)
    Processor->>Processor: EXIF Transpose & RGB Conversion
    Processor-->>Service: NumPy RGB Image Array (H, W, 3)
    
    Service->>Detector: detect(image_np, conf, iou, imgsz)
    Detector->>Detector: Ultralytics YOLOv8 Forward Pass
    Detector-->>Service: DetectionResult (Raw BBoxes, Confidences)
    
    loop For each Detection
        Service->>Severity: classify(normalized_area)
        Severity-->>Service: Severity String (LOW / MEDIUM / HIGH)
    end
    
    Service->>Annotator: annotate_image(image_np, detection_result)
    Annotator->>Annotator: Draw BBoxes (Green/Orange/Red) & Labels
    Annotator-->>Service: Annotated NumPy RGB Array
    
    Service->>Metrics: compute_summary(detection_result)
    Metrics-->>Service: Summary Metrics & Tabular Records
    
    Service-->>UI: InferenceResult + Annotated Image + Metrics
    UI->>User: Render Side-by-Side Images, Metric Cards, & Download Button
```

---

## 6. State Diagram

The State Diagram models the lifecycle states of the `UltralyticsDetector` and `DetectionService` components during application execution.

```mermaid
stateDiagram-v2
    [*] --> Uninitialized : Application Startup
    
    state Uninitialized {
        [*] --> CheckingWeights
        CheckingWeights --> WeightsMissing : models/best.pt not found
        CheckingWeights --> WeightsFound : models/best.pt present
    }
    
    WeightsMissing --> DegradedMode : App starts in warning mode
    WeightsFound --> Ready : Detector instantiated & weights loaded into memory
    
    DegradedMode --> Ready : User places weights & reloads
    
    state Ready {
        [*] --> Idle
        Idle --> Processing : User triggers detection
        Processing --> Annotating : Inference complete
        Annotating --> Idle : Results rendered & metrics computed
    }
    
    Ready --> Error : Out of Memory / Corrupt Tensor
    Error --> Ready : Exception caught & user notified
    
    Ready --> [*] : Application Shutdown
    DegradedMode --> [*] : Application Shutdown
```

---

## Summary of Diagram Artifacts
- **Use Case**: Maps all user and admin interactions.
- **System Architecture**: High-level decoupled enterprise layers.
- **System Deployment**: Maps software to server runtime and hardware accelerators.
- **Activity**: End-to-end procedural execution flow.
- **Sequence**: Chronological object interactions during inference.
- **State**: Component lifecycle and transition states.

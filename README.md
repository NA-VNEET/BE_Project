# AI-Driven Vision-Based Pothole Detection for Improved Road Safety & Comparative Architecture Analysis

An enterprise-grade, modular computer vision application and experimental research framework designed for real-time pothole detection, severity classification, and comparative performance analysis between **YOLOv8** (CNN-based) and **Deformable DETR** (Vision Transformer-based) architectures. Developed as an academic final-year engineering project.

---

## 🚀 Key Features

- **Dual-Model Architecture Support**:
  - **YOLOv8**: State-of-the-art CNN-based single-stage object detector optimized for real-time edge performance and high small-object recall.
  - **Deformable DETR**: Advanced Vision Transformer-based detector utilizing deformable attention mechanisms and bipartite matching.
- **Unified Detector Interface & Factory**: Modular abstraction (`BaseDetector`, `DetectorFactory`) allowing seamless swapping between CNN and Transformer backends without modifying application or UI logic.
- **Rigorous Dataset Validation & Statistics**: Automated validation of training, validation, and test splits (checking missing labels, corrupt images, invalid bounding boxes) with statistical reporting (`results/dataset_statistics.json`).
- **Performance Benchmarking**: Standardized benchmarking measuring inference latency, median latency, 95th percentile latency, throughput (FPS), model file size, and parameters (`results/performance_comparison.csv`).
- **Small, Medium & Large Pothole Analysis**: Size-based recall evaluation based on normalized bounding box area.
- **Configurable Severity Classification**: Rule-based apparent area heuristic categorizing potholes into **LOW**, **MEDIUM**, and **HIGH** severity.
- **Polished Streamlit Dashboard**: Intuitive web interface supporting model selection, threshold adjustment, side-by-side comparisons, detection tables, and annotated image downloads.
- **Robust Automated Testing**: Comprehensive unit and integration test suite using `pytest`.
- **Comprehensive Research Report**: Fully generated final comparative analysis report (`results/reports/final_comparative_analysis.md`).

---

## 📁 Project Directory Structure

```
pothole-detection/
├── app.py                      # Main Streamlit dashboard (supports YOLOv8 & Deformable DETR)
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── pytest.ini                  # Pytest configuration
├── config/
│   ├── config.yaml             # Runtime thresholds & settings
│   └── model_config.py         # Pydantic configuration loader
├── models/
│   ├── yolov8/                 # YOLOv8 weights storage
│   └── deformable_detr/        # Deformable DETR weights storage
├── src/
│   ├── detection/              # Detector interface, YOLOv8, Deformable DETR adapters, factory, schemas
│   ├── severity/               # Severity classification module
│   ├── processing/             # Image loading, validation, and annotation
│   ├── evaluation/             # Evaluator, metrics, benchmarking, comparison
│   ├── services/               # Detection service & metrics coordinator
│   └── utils/                  # Logging, hardware info, and image utilities
├── tests/                      # Automated unit and integration tests
├── scripts/
│   ├── train_yolov8.py         # YOLOv8 training pipeline
│   ├── train_deformable_detr.py# Deformable DETR fine-tuning pipeline
│   ├── validate_dataset.py     # Dataset validation & statistics generator
│   ├── benchmark_models.py     # Model latency & throughput benchmarking
│   └── evaluate_models.py      # Comparative evaluation script
├── results/
│   ├── dataset_statistics.json # Dataset inspection metrics
│   ├── environment_report.json # Hardware inspection report
│   ├── performance_comparison.csv # Latency & throughput results
│   ├── graphs/                 # Publication-quality charts
│   └── reports/                # Final comparative research report (Markdown)
└── docs/
    ├── architecture.md         # System architecture & UML diagrams
    └── training_guide.md       # Training and fine-tuning guide
```

---

## 🛠️ Prerequisites & Environment Setup

- Python 3.10 or 3.11
- PyTorch 2.0+
- Ultralytics YOLOv8, Hugging Face Transformers (`timm`), OpenCV, Streamlit, Pytest

### Installation (Linux / Ubuntu)

1. **Navigate to the project directory**:
   ```bash
   cd /home/navneet/Desktop/Pothole_project
   ```

2. **Install dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   pip install timm
   ```

---

## 🔬 Reproducible Execution Workflow

### 1. Hardware Inspection
```bash
PYTHONPATH=. python3 src/utils/hardware_info.py
```

### 2. Dataset Validation & Statistics
```bash
PYTHONPATH=. python3 scripts/validate_dataset.py
```

### 3. Model Training / Fine-Tuning
- **Train YOLOv8**:
  ```bash
  PYTHONPATH=. python3 scripts/train_yolov8.py --model yolov8n.pt --data Data/data.yaml --epochs 50 --batch 16
  ```
- **Train Deformable DETR**:
  ```bash
  PYTHONPATH=. python3 scripts/train_deformable_detr.py --data_dir Data --epochs 5 --batch_size 2
  ```

### 4. Performance Benchmarking
```bash
PYTHONPATH=. python3 scripts/benchmark_models.py
```

### 5. Comparative Evaluation
```bash
PYTHONPATH=. python3 scripts/evaluate_models.py
```

---

## 🚀 Running the Streamlit Dashboard

Start the Streamlit web application:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`. You can select between **YOLOv8** and **Deformable DETR**, adjust thresholds, upload images, and analyze comparative performance.

---

## 🧪 Running Automated Tests

Run the automated test suite with pytest:
```bash
PYTHONPATH=. pytest
```

---

## 📝 License & Attribution
Developed as an academic final-year engineering project for AI-driven road safety enhancement and architectural comparative analysis.

## frame extraction 
frame extraction files are in scripts/programs/

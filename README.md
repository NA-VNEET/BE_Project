# AI-Driven Vision-Based Pothole Detection for Improved Road Safety

An enterprise-grade, modular computer vision application designed for real-time pothole detection and severity classification. Developed as an academic final-year engineering project.

---

## 🚀 Features

- **YOLOv8 Object Detection**: High-accuracy pothole detection with adjustable confidence and IoU thresholds.
- **Configurable Severity Classification**: Rule-based apparent area heuristic categorizing potholes into **LOW**, **MEDIUM**, and **HIGH** severity.
- **Modular Architecture**: Clean separation of concerns with an abstract detector interface (`BaseDetector`), factory pattern (`DetectorFactory`), and decoupled image processing.
- **Future-Proof Migration**: Designed to support seamless migration from YOLOv8 to YOLOv11 without rewriting UI or business logic.
- **Polished Streamlit Dashboard**: Intuitive web interface featuring side-by-side image comparison, summary metrics, detection results table, and annotated image downloads.
- **Robust Automated Testing**: Comprehensive unit test suite using `pytest` with full model mocking.

---

## 📁 Project Directory Structure

```
pothole-detection/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── pytest.ini                  # Pytest configuration
├── config/
│   ├── config.yaml             # Runtime thresholds & settings
│   └── model_config.py         # Pydantic configuration loader
├── models/
│   ├── README.md               # Weights instructions
│   └── best.pt                 # Place trained weights here
├── src/
│   ├── detection/              # Detector interface, YOLOv8 adapter, factory, schemas
│   ├── severity/               # Severity classification module
│   ├── processing/             # Image loading, validation, and annotation
│   ├── services/               # Detection service & metrics coordinator
│   └── utils/                  # Logging and image utilities
├── tests/                      # Automated unit tests
├── scripts/
│   └── train_yolov8.py         # Optional YOLOv8 fine-tuning script
├── outputs/                    # Generated downloads
└── docs/
    ├── architecture.md         # System architecture & UML diagrams
    └── model_migration.md      # YOLOv11 migration guide
```

---

## 🛠️ Prerequisites

- Python 3.10 or 3.11
- pip and virtualenv

---

## ⚙️ Installation & Setup (Linux / Ubuntu)

1. **Clone or navigate to the project directory**:
   ```bash
   cd /home/navneet/Desktop/Pothole_project_claude
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## 📦 Model Weights Configuration

The application requires trained YOLOv8 weights to perform pothole detection.
1. Place your trained weights file as `models/best.pt`.
2. If no weights are present, the application will display a graceful warning banner indicating an unconfigured state.
3. To train your own model using the included dataset:
   ```bash
   python scripts/train_yolov8.py --epochs 20
   ```

---

## 🚀 Running the Application

Start the Streamlit dashboard:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Running Tests

Run the automated test suite with pytest:
```bash
pytest
```

---

## 📝 License & Attribution
Developed as an academic final-year engineering project for road safety enhancement.

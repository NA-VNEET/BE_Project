# Testing and Quality Assurance Documentation

This document describes the automated testing suite and quality assurance practices for the **AI-Driven Vision-Based Pothole Detection** project.

---

## 1. Test Suite Overview

The project uses `pytest` for robust automated testing. Tests are located in the `tests/` directory and cover:
- **Image Validation & Processing**: Verifying valid RGB, RGBA, grayscale images, corrupt files, unsupported formats, and dimensions.
- **Severity Classification**: Verifying correct assignment of LOW, MEDIUM, and HIGH severity based on normalized bounding box area thresholds and boundary conditions.
- **Detection Service**: Verifying inference pipelines using mocked detectors (handling multiple detections, no detections, confidence filtering, and annotation output).
- **Detector Factory**: Verifying correct backend instantiation, unsupported backend handling, and missing weights management.

---

## 2. Running Tests

### Prerequisites
Activate your virtual environment and install test dependencies:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Execution Command
Run all unit tests:
```bash
pytest
```

Run with verbose output:
```bash
pytest -v
```

---

## 3. Design Principles for Testing
- **No External Downloads**: Unit tests do not require downloading large model weights or datasets.
- **No GPU Required**: All unit tests run seamlessly on CPU environments.
- **Mocking**: External model inference is mocked using `unittest.mock` to ensure deterministic execution and fast test cycles.

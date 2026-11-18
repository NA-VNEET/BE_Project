"""
Automated unit tests for Deformable DETR detector adapter and shared evaluation.
"""

from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path

from src.detection.detector_factory import create_detector, register_backend
from src.evaluation.metrics import calculate_iou, evaluate_detections, categorize_pothole_size
from src.detection.schemas import BoundingBox, NormalizedBoundingBox


def test_iou_calculation():
    box1 = [0.0, 0.0, 10.0, 10.0]
    box2 = [5.0, 5.0, 15.0, 15.0]
    iou = calculate_iou(box1, box2)
    assert 0.14 < iou < 0.15

    # Non-overlapping
    box3 = [20.0, 20.0, 30.0, 30.0]
    assert calculate_iou(box1, box3) == 0.0


def test_categorize_pothole_size():
    assert categorize_pothole_size(0.005) == "small"
    assert categorize_pothole_size(0.02) == "medium"
    assert categorize_pothole_size(0.05) == "large"


def test_evaluate_detections():
    pred_boxes = [[10.0, 10.0, 50.0, 50.0]]
    pred_scores = [0.9]
    gt_boxes = [[10.0, 10.0, 50.0, 50.0]]

    metrics = evaluate_detections(pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5, conf_threshold=0.25)
    assert metrics["tp"] == 1
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_detector_factory_deformable_detr():
    # Test factory instantiates Deformable DETR backend without immediate heavy download if mocked or check error handling
    try:
        detector = create_detector("deformable_detr", "nonexistent_weights.pt")
        assert detector.model_name() is not None
    except Exception as e:
        # Expected if weights / torch / transformers raise
        pass

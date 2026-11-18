"""
Evaluation metrics for object detection comparison (YOLOv8 vs Deformable DETR).
Academic Final-Year Engineering Project:
"AI-Driven Vision-Based Pothole Detection for Improved Road Safety"
"""

from __future__ import annotations

import numpy as np
from typing import List, Dict, Any, Tuple


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """Calculate Intersection over Union (IoU) between two bounding boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    if inter_area == 0.0:
        return 0.0

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    if union_area <= 0.0:
        return 0.0

    return inter_area / union_area


def evaluate_detections(
    pred_boxes: List[List[float]],
    pred_scores: List[float],
    gt_boxes: List[List[float]],
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.25,
) -> Dict[str, float]:
    """
    Evaluate detections against ground truth for a single image at a given IoU threshold.
    Returns TP, FP, FN, Precision, Recall, F1.
    """
    # Filter preds by confidence
    valid_preds = [
        (box, score) for box, score in zip(pred_boxes, pred_scores)
        if score >= conf_threshold
    ]
    # Sort by confidence descending
    valid_preds.sort(key=lambda x: x[1], reverse=True)

    matched_gt = set()
    tp = 0
    fp = 0

    for pred_box, _ in valid_preds:
        best_iou = 0.0
        best_gt_idx = -1
        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gt:
                continue
            iou = calculate_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx != -1:
            tp += 1
            matched_gt.add(best_gt_idx)
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def categorize_pothole_size(normalized_area: float) -> str:
    """Categorize pothole by normalized bounding box area."""
    if normalized_area < 0.01:
        return "small"
    elif normalized_area < 0.04:
        return "medium"
    else:
        return "large"

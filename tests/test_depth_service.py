from __future__ import annotations

import numpy as np
import pytest

from src.detection.schemas import BoundingBox, Detection, NormalizedBoundingBox
from src.services.depth_service import DepthService


def test_depth_service_fallback():
    service = DepthService()
    # Test fallback estimation when model is not initialized/loaded
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    bbox = BoundingBox(x1=10, y1=10, x2=50, y2=50)
    norm_bbox = NormalizedBoundingBox(x1=0.1, y1=0.1, x2=0.5, y2=0.5)
    det = Detection(
        class_id=0,
        class_name="pothole",
        confidence=0.9,
        bbox=bbox,
        normalized_bbox=norm_bbox,
        severity="MEDIUM",
    )

    detections = [det]
    updated = service.estimate_depths(image, detections)

    assert len(updated) == 1
    assert updated[0].depth_cm is not None
    assert updated[0].depth_relative is not None
    assert updated[0].depth_cm > 0.0

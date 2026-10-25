from __future__ import annotations

import pytest
import numpy as np
from PIL import Image
from pathlib import Path
from unittest.mock import patch

from src.services.detection_service import DetectionService, InferenceResult
from src.detection.base_detector import BaseDetector
from src.detection.schemas import DetectionResult, Detection, BoundingBox, NormalizedBoundingBox
from src.utils.image_utils import pil_to_bytes


class MockDetector(BaseDetector):
    def __init__(self, weights_path: Path = Path("mock.pt"), device: str = "cpu", mock_detections=None) -> None:
        self.mock_detections = mock_detections or []
        self._loaded = True
        self._weights_path = weights_path
        self._device = device

    def load(self) -> None:
        self._loaded = True

    def detect(self, image: np.ndarray, confidence_threshold: float = 0.35, iou_threshold: float = 0.45, image_size: int = 640) -> DetectionResult:
        h, w = image.shape[:2]
        return DetectionResult(
            detections=self.mock_detections,
            image_width=w,
            image_height=h,
            inference_time_ms=12.5,
            model_name="mock_model",
            device=self._device
        )

    def is_loaded(self) -> bool:
        return self._loaded

    def model_name(self) -> str:
        return "mock_model"

    def device(self) -> str:
        return self._device

    def weights_path(self) -> Path:
        return self._weights_path


@patch("src.services.detection_service.create_detector")
def test_detection_service_with_mock(mock_create):
    bbox = BoundingBox(x1=10, y1=10, x2=50, y2=50)
    norm_bbox = NormalizedBoundingBox(x1=0.1, y1=0.1, x2=0.5, y2=0.5)
    det = Detection(
        class_id=0,
        class_name="pothole",
        confidence=0.92,
        bbox=bbox,
        normalized_bbox=norm_bbox,
        severity=""
    )

    mock_detector = MockDetector(mock_detections=[det])
    mock_create.return_value = mock_detector

    service = DetectionService()
    service.initialize_detector()

    img = Image.new("RGB", (100, 100), color="gray")
    img_bytes = pil_to_bytes(img, fmt="JPEG")

    result = service.process_image_bytes(img_bytes)

    assert isinstance(result, InferenceResult)
    assert len(result.detection_result.detections) == 1
    assert result.detection_result.detections[0].severity == "HIGH"  # area 0.16 >= 0.04 -> HIGH
    assert result.detection_result.inference_time_ms == 12.5
    assert result.annotated_image is not None

from __future__ import annotations

import pytest
from pathlib import Path

from src.detection.detector_factory import create_detector, _REGISTRY
from src.detection.base_detector import BaseDetector
from src.detection.schemas import DetectionResult


class DummyDetector(BaseDetector):
    def __init__(self, weights_path: Path, device: str = "auto") -> None:
        self._weights_path = weights_path
        self._device = device
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def detect(self, image, confidence_threshold=0.35, iou_threshold=0.45, image_size=640) -> DetectionResult:
        return DetectionResult(detections=[], image_width=100, image_height=100, inference_time_ms=1.0, model_name="dummy", device=self._device)

    def is_loaded(self) -> bool:
        return self._loaded

    def model_name(self) -> str:
        return "DummyModel"

    def device(self) -> str:
        return self._device

    def weights_path(self) -> Path:
        return self._weights_path


def test_detector_factory_registration():
    _REGISTRY["dummy"] = DummyDetector
    detector = create_detector("dummy", Path("dummy.pt"), device="cpu")
    assert isinstance(detector, DummyDetector)


def test_detector_factory_unsupported():
    with pytest.raises(ValueError):
        create_detector("nonexistent_backend", Path("dummy.pt"))

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from src.detection.schemas import DetectionResult


class BaseDetector(ABC):
    """Abstract interface for all object detection backends."""

    @abstractmethod
    def load(self) -> None:
        """Load or initialize the model. Must be idempotent."""

    @abstractmethod
    def detect(self, image: np.ndarray, confidence_threshold: float, iou_threshold: float, image_size: int) -> DetectionResult:
        """
        Run inference on a BGR numpy image.
        Returns a normalized DetectionResult (severity not yet assigned here).
        """

    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True if the model has been loaded successfully."""

    @abstractmethod
    def model_name(self) -> str:
        """Human-readable model identifier."""

    @abstractmethod
    def device(self) -> str:
        """Return the active inference device string."""

    @abstractmethod
    def weights_path(self) -> Path:
        """Return the path to the model weights file."""

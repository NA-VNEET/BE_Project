from __future__ import annotations

import logging

from src.detection.schemas import Detection, NormalizedBoundingBox

logger = logging.getLogger(__name__)

# Severity labels
LOW = "LOW"
MEDIUM = "MEDIUM"
HIGH = "HIGH"


class SeverityClassifier:
    """
    Classifies pothole severity by apparent bounding-box area relative to image area.

    This is a documented baseline heuristic. It does not measure physical depth, volume,
    or real-world dimensions. Accuracy depends heavily on camera distance, angle, and
    image resolution. It should not be used as a certified road-safety assessment.
    """

    def __init__(self, low_threshold: float = 0.01, medium_threshold: float = 0.04) -> None:
        if not (0.0 <= low_threshold < medium_threshold <= 1.0):
            raise ValueError(
                f"Thresholds must satisfy 0 <= low ({low_threshold}) < medium ({medium_threshold}) <= 1"
            )
        self.low_threshold = low_threshold
        self.medium_threshold = medium_threshold

    def classify(self, normalized_area: float) -> str:
        """
        Map a normalized bounding-box area to a severity label.

        Args:
            normalized_area: bbox area / image area, in [0, 1].

        Returns:
            'LOW', 'MEDIUM', or 'HIGH'.
        """
        if normalized_area < 0:
            logger.warning("Negative normalized_area %.4f; treating as LOW", normalized_area)
            return LOW
        if normalized_area < self.low_threshold:
            return LOW
        if normalized_area < self.medium_threshold:
            return MEDIUM
        return HIGH

    def assign(self, detection: Detection) -> Detection:
        """Return a copy of the detection with the severity field populated."""
        area = detection.normalized_bbox.area
        severity = self.classify(area)
        return detection.model_copy(update={"severity": severity})

    @classmethod
    def from_config(cls, config) -> "SeverityClassifier":
        """Construct from an AppConfig.severity object."""
        return cls(
            low_threshold=config.low_threshold,
            medium_threshold=config.medium_threshold,
        )

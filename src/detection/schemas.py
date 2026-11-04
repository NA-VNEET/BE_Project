from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field, model_validator


class BoundingBox(BaseModel):
    """Pixel-coordinate bounding box (x1, y1, x2, y2)."""
    x1: float
    y1: float
    x2: float
    y2: float

    @model_validator(mode="after")
    def check_coords(self) -> "BoundingBox":
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("x2 must be > x1 and y2 must be > y1")
        return self

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    def clamp(self, img_w: float, img_h: float) -> "BoundingBox":
        return BoundingBox(
            x1=max(0.0, self.x1),
            y1=max(0.0, self.y1),
            x2=min(img_w, self.x2),
            y2=min(img_h, self.y2),
        )


class NormalizedBoundingBox(BaseModel):
    """Bounding box normalized to [0, 1] relative to image dimensions."""
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


class Detection(BaseModel):
    """A single detection result from the detector."""
    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    normalized_bbox: NormalizedBoundingBox
    severity: str = "UNKNOWN"  # LOW | MEDIUM | HIGH | UNKNOWN
    depth_cm: Optional[float] = None
    depth_relative: Optional[float] = None


class DetectionResult(BaseModel):
    """Aggregate result for one image inference pass."""
    detections: List[Detection] = []
    image_width: int
    image_height: int
    inference_time_ms: float
    model_name: str
    device: str

    @property
    def count(self) -> int:
        return len(self.detections)

    def severity_counts(self) -> dict[str, int]:
        counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "UNKNOWN": 0}
        for d in self.detections:
            counts[d.severity] = counts.get(d.severity, 0) + 1
        return counts

    def average_confidence(self) -> Optional[float]:
        if not self.detections:
            return None
        return sum(d.confidence for d in self.detections) / len(self.detections)

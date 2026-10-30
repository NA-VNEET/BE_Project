from __future__ import annotations

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import patch
import cv2

from src.services.detection_service import DetectionService
from src.services.video_service import VideoService, VideoProcessingResult
from src.detection.base_detector import BaseDetector
from src.detection.schemas import DetectionResult, Detection, BoundingBox, NormalizedBoundingBox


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
            inference_time_ms=10.0,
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


def create_sample_video_bytes() -> bytes:
    """Helper to create a tiny temporary mp4 video and return its bytes."""
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        path = tmp.name

    width, height = 64, 64
    fps = 15.0
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))

    for _ in range(5):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()

    video_bytes = Path(path).read_bytes()
    Path(path).unlink(missing_ok=True)
    return video_bytes


@patch("src.services.detection_service.create_detector")
def test_video_service_processing(mock_create):
    bbox = BoundingBox(x1=10, y1=10, x2=20, y2=20)
    norm_bbox = NormalizedBoundingBox(x1=0.1, y1=0.1, x2=0.15, y2=0.15)  # area = 0.0025 < 0.01 -> LOW
    det = Detection(
        class_id=0,
        class_name="pothole",
        confidence=0.88,
        bbox=bbox,
        normalized_bbox=norm_bbox,
        severity="LOW"
    )

    mock_detector = MockDetector(mock_detections=[det])
    mock_create.return_value = mock_detector

    det_service = DetectionService()
    det_service.initialize_detector()

    video_service = VideoService(det_service)
    video_bytes = create_sample_video_bytes()

    progress_calls = []
    def progress_cb(curr, total):
        progress_calls.append((curr, total))

    result = video_service.process_video_bytes(
        video_bytes=video_bytes,
        confidence_threshold=0.35,
        frame_skip=1,
        progress_callback=progress_cb
    )

    assert isinstance(result, VideoProcessingResult)
    assert result.total_frames == 5
    assert result.processed_frames == 5
    assert result.total_potholes == 1  # Tracked across 5 frames as 1 unique pothole (no double counting)
    assert result.severity_counts["LOW"] == 1
    assert result.average_confidence == pytest.approx(0.88)
    assert Path(result.output_path).exists()

    # Clean up output file
    Path(result.output_path).unlink(missing_ok=True)
    assert len(progress_calls) == 5


def test_pothole_tracker_deduplication():
    from src.services.video_tracker import PotholeTracker
    tracker = PotholeTracker(iou_threshold=0.3)
    bbox1 = BoundingBox(x1=10, y1=10, x2=30, y2=30)
    norm_bbox1 = NormalizedBoundingBox(x1=0.1, y1=0.1, x2=0.3, y2=0.3)
    det1 = Detection(class_id=0, class_name="pothole", confidence=0.9, bbox=bbox1, normalized_bbox=norm_bbox1, severity="MEDIUM")

    # Frame 1: pothole detected
    res1 = tracker.update([det1])
    assert len(res1) == 1
    assert res1[0][0] == 1  # track_id 1
    assert tracker.total_unique_potholes == 1

    # Frame 2: same pothole detected slightly shifted (high IoU)
    bbox2 = BoundingBox(x1=12, y1=12, x2=32, y2=32)
    norm_bbox2 = NormalizedBoundingBox(x1=0.12, y1=0.12, x2=0.32, y2=0.32)
    det2 = Detection(class_id=0, class_name="pothole", confidence=0.95, bbox=bbox2, normalized_bbox=norm_bbox2, severity="MEDIUM")

    res2 = tracker.update([det2])
    assert len(res2) == 1
    assert res2[0][0] == 1  # Still track_id 1
    assert tracker.total_unique_potholes == 1  # Still only 1 unique pothole (no double counting)
    assert tracker.get_unique_severity_counts()["MEDIUM"] == 1


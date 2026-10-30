from __future__ import annotations

import logging
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from src.services.detection_service import DetectionService
from src.services.video_tracker import PotholeTracker
from src.processing.annotation import annotate_image

logger = logging.getLogger(__name__)


@dataclass
class VideoProcessingResult:
    """Aggregated results and output path after video processing."""
    output_path: str
    total_frames: int
    processed_frames: int
    total_potholes: int  # Unique potholes tracked
    severity_counts: dict[str, int] = field(default_factory=lambda: {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "UNKNOWN": 0})
    average_confidence: Optional[float] = None
    processing_time_sec: float = 0.0
    processing_fps: float = 0.0


class VideoService:
    """Orchestrates video frame extraction, detection, tracking, severity classification, and annotation."""

    def __init__(self, detection_service: DetectionService) -> None:
        self.detection_service = detection_service

    def process_video_bytes(
        self,
        video_bytes: bytes,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        image_size: int | None = None,
        frame_skip: int = 1,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> VideoProcessingResult:
        """
        Process uploaded video bytes frame-by-frame, track unique potholes to prevent duplicate counting,
        annotate potholes with track IDs, and write output video.

        Args:
            video_bytes: Raw video file bytes.
            confidence_threshold: Optional detection confidence threshold.
            iou_threshold: Optional NMS IoU threshold.
            image_size: Optional inference image size.
            frame_skip: Process every N-th frame (1 = every frame).
            progress_callback: Optional callable receiving (current_frame, total_frames).
        """
        if not self.detection_service.is_ready:
            raise RuntimeError("Detection service model is not loaded.")

        # Save input bytes to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_in:
            temp_in.write(video_bytes)
            input_path = temp_in.name

        # Create temporary output file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_out:
            output_path = temp_out.name

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            Path(input_path).unlink(missing_ok=True)
            Path(output_path).unlink(missing_ok=True)
            raise ValueError("Could not open input video file. Ensure format is valid (MP4, AVI, MOV).")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 30.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        if not writer.isOpened():
            cap.release()
            Path(input_path).unlink(missing_ok=True)
            Path(output_path).unlink(missing_ok=True)
            raise RuntimeError("Could not initialize video writer for output.")

        tracker = PotholeTracker(iou_threshold=0.3, max_age=5)

        frame_idx = 0
        processed_frames = 0
        start_time = time.time()

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % frame_skip == 0:
                    # Process frame (expects BGR frame, returns InferenceResult with RGB annotated image)
                    inference_res = self.detection_service.process_frame(
                        frame_bgr=frame,
                        confidence_threshold=confidence_threshold,
                        iou_threshold=iou_threshold,
                        image_size=image_size,
                    )

                    # Track unique potholes across frames to prevent duplicate counting
                    raw_detections = inference_res.detection_result.detections
                    tracked_results = tracker.update(raw_detections)

                    # Build annotated frame with track IDs
                    tracked_detections = []
                    for track_id, det in tracked_results:
                        updated_det = det.model_copy(update={"class_name": f"Pothole #{track_id}"})
                        tracked_detections.append(updated_det)

                    tracked_det_result = inference_res.detection_result.model_copy(
                        update={"detections": tracked_detections}
                    )

                    rgb_image = frame[:, :, ::-1].copy()
                    annotated = annotate_image(
                        image_rgb=rgb_image,
                        result=tracked_det_result,
                        box_thickness=self.detection_service.config.annotation.box_thickness,
                        font_scale=self.detection_service.config.annotation.font_scale,
                        font_thickness=self.detection_service.config.annotation.font_thickness,
                    )

                    annotated_bgr = annotated[:, :, ::-1].copy()
                    writer.write(annotated_bgr)
                    processed_frames += 1
                else:
                    # For skipped frames, write original frame to keep video timeline intact
                    writer.write(frame)

                frame_idx += 1
                if progress_callback and total_frames > 0:
                    progress_callback(frame_idx, max(total_frames, frame_idx))

        except Exception as exc:
            logger.error("Error during video frame processing: %s", exc, exc_info=True)
            raise
        finally:
            cap.release()
            writer.release()
            Path(input_path).unlink(missing_ok=True)

        elapsed = time.time() - start_time
        processing_fps = processed_frames / elapsed if elapsed > 0 else 0.0

        total_unique_potholes = tracker.total_unique_potholes
        unique_severity_counts = tracker.get_unique_severity_counts()
        avg_confidence = tracker.get_average_confidence()

        logger.info(
            "Video processing complete: %d/%d frames processed in %.2fs (%.1f fps), %d unique potholes tracked",
            processed_frames,
            frame_idx,
            elapsed,
            processing_fps,
            total_unique_potholes,
        )

        return VideoProcessingResult(
            output_path=output_path,
            total_frames=frame_idx,
            processed_frames=processed_frames,
            total_potholes=total_unique_potholes,
            severity_counts=unique_severity_counts,
            average_confidence=avg_confidence,
            processing_time_sec=round(elapsed, 2),
            processing_fps=round(processing_fps, 2),
        )

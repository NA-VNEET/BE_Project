from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from config.model_config import AppConfig, get_config
from src.detection.base_detector import BaseDetector
from src.detection.detector_factory import create_detector
from src.detection.schemas import Detection, DetectionResult
from src.processing.annotation import annotate_image
from src.processing.image_processor import (
    ImageValidationError,
    load_image_from_bytes,
    numpy_to_pil,
    validate_image_bytes,
)
from src.severity.severity_classifier import SeverityClassifier
from src.services.depth_service import DepthService

logger = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    """Everything the UI needs after one detection pass."""
    original_image: np.ndarray          # RGB
    annotated_image: np.ndarray         # RGB
    detection_result: DetectionResult
    annotated_pil: Image.Image          # for download

    @property
    def count(self) -> int:
        return self.detection_result.count

    def severity_counts(self) -> dict[str, int]:
        return self.detection_result.severity_counts()

    def average_confidence(self) -> Optional[float]:
        return self.detection_result.average_confidence()


class DetectionService:
    """
    Orchestrates image validation, inference, severity classification, and annotation.
    Holds a singleton detector instance to avoid model reloading on every request.
    """

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or get_config()
        self._detector: BaseDetector | None = None
        self._severity_classifier = SeverityClassifier.from_config(self.config.severity)
        self._depth_service = DepthService()
        self._model_load_error: str | None = None

    # ------------------------------------------------------------------ #
    # Model management
    # ------------------------------------------------------------------ #

    def initialize_detector(self) -> None:
        """Load the detector. Logs and stores any error rather than crashing the app."""
        if self._detector is not None and self._detector.is_loaded():
            return

        weights_path = Path(self.config.model.path)
        try:
            detector = create_detector(
                backend=self.config.model.backend,
                weights_path=weights_path,
                device=self.config.model.device,
            )
            detector.load()
            self._detector = detector
            self._model_load_error = None
            logger.info("Detector ready: %s on %s", detector.model_name(), detector.device())
        except FileNotFoundError as exc:
            self._model_load_error = str(exc)
            logger.warning("Model weights not found: %s", exc)
        except ImportError as exc:
            self._model_load_error = str(exc)
            logger.error("Import error loading model: %s", exc)
        except Exception as exc:
            self._model_load_error = f"Model loading failed: {exc}"
            logger.error("Model loading failed: %s", exc, exc_info=True)

    @property
    def is_ready(self) -> bool:
        return self._detector is not None and self._detector.is_loaded()

    @property
    def model_load_error(self) -> str | None:
        return self._model_load_error

    @property
    def model_info(self) -> dict:
        if self._detector and self._detector.is_loaded():
            return {
                "name": self._detector.model_name(),
                "device": self._detector.device(),
                "backend": self.config.model.backend,
            }
        return {"name": "Not loaded", "device": "N/A", "backend": self.config.model.backend}

    # ------------------------------------------------------------------ #
    # Core inference
    # ------------------------------------------------------------------ #

    def process_image_bytes(
        self,
        data: bytes,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        image_size: int | None = None,
    ) -> InferenceResult:
        """Full pipeline: validate → decode → detect → classify severity → annotate."""
        if not self.is_ready:
            raise RuntimeError(
                self._model_load_error
                or "Model is not loaded. Check model weights path in config."
            )

        conf = confidence_threshold if confidence_threshold is not None else self.config.model.confidence_threshold
        iou = iou_threshold if iou_threshold is not None else self.config.model.iou_threshold
        imgsz = image_size if image_size is not None else self.config.model.image_size

        # 1. Validate upload size
        validate_image_bytes(data, max_size_mb=self.config.image.max_upload_size_mb)

        # 2. Decode to RGB numpy
        rgb_image = load_image_from_bytes(data)

        # 3. Detect (model expects BGR internally via ultralytics)
        raw_result = self._detector.detect(
            image=rgb_image[:, :, ::-1].copy(),  # RGB → BGR for detection
            confidence_threshold=conf,
            iou_threshold=iou,
            image_size=imgsz,
        )

        # 4. Assign severity to each detection
        with_severity = raw_result.model_copy(
            update={"detections": [self._severity_classifier.assign(d) for d in raw_result.detections]}
        )

        # 4.5. Estimate depth for each detection
        self._depth_service.estimate_depths(rgb_image, with_severity.detections)

        # 5. Annotate
        annotated = annotate_image(
            image_rgb=rgb_image,
            result=with_severity,
            box_thickness=self.config.annotation.box_thickness,
            font_scale=self.config.annotation.font_scale,
            font_thickness=self.config.annotation.font_thickness,
        )

        annotated_pil = numpy_to_pil(annotated)

        logger.info(
            "Detection complete: %d pothole(s) in %.1f ms",
            with_severity.count,
            with_severity.inference_time_ms,
        )

        return InferenceResult(
            original_image=rgb_image,
            annotated_image=annotated,
            detection_result=with_severity,
            annotated_pil=annotated_pil,
        )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        image_size: int | None = None,
    ) -> InferenceResult:
        """Process a single BGR frame (e.g. from webcam). Returns annotated RGB."""
        if not self.is_ready:
            raise RuntimeError("Model is not loaded.")

        conf = confidence_threshold if confidence_threshold is not None else self.config.model.confidence_threshold
        iou = iou_threshold if iou_threshold is not None else self.config.model.iou_threshold
        imgsz = image_size if image_size is not None else self.config.model.image_size

        rgb_image = frame_bgr[:, :, ::-1].copy()
        raw_result = self._detector.detect(frame_bgr, conf, iou, imgsz)
        with_severity = raw_result.model_copy(
            update={"detections": [self._severity_classifier.assign(d) for d in raw_result.detections]}
        )
        self._depth_service.estimate_depths(rgb_image, with_severity.detections)
        annotated = annotate_image(
            image_rgb=rgb_image,
            result=with_severity,
            box_thickness=self.config.annotation.box_thickness,
            font_scale=self.config.annotation.font_scale,
            font_thickness=self.config.annotation.font_thickness,
        )
        return InferenceResult(
            original_image=rgb_image,
            annotated_image=annotated,
            detection_result=with_severity,
            annotated_pil=numpy_to_pil(annotated),
        )

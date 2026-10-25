from __future__ import annotations

import time
import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.detection.base_detector import BaseDetector
from src.detection.schemas import (
    BoundingBox,
    Detection,
    DetectionResult,
    NormalizedBoundingBox,
)

logger = logging.getLogger(__name__)


class UltralyticsDetector(BaseDetector):
    """YOLOv8 detector adapter using the Ultralytics library."""

    def __init__(self, weights_path: Path | str, device: str = "auto") -> None:
        self._weights_path = Path(weights_path)
        self._requested_device = device
        self._model: Any = None
        self._active_device: str = "cpu"
        self._model_name: str = ""

    def load(self) -> None:
        if self._model is not None:
            return

        if not self._weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found: {self._weights_path}\n"
                "Train a model first with: python scripts/train_yolov8.py\n"
                "or place a pretrained best.pt in the models/ directory."
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is not installed. Run: pip install ultralytics"
            ) from exc

        logger.info("Loading YOLOv8 model from %s", self._weights_path)
        t0 = time.perf_counter()

        device_str = self._resolve_device(self._requested_device)
        self._model = YOLO(str(self._weights_path))
        self._model.to(device_str)
        self._active_device = device_str
        self._model_name = f"YOLOv8 ({self._weights_path.name})"

        elapsed = (time.perf_counter() - t0) * 1000
        logger.info("Model loaded in %.1f ms on device: %s", elapsed, device_str)

    def detect(
        self,
        image: np.ndarray,
        confidence_threshold: float,
        iou_threshold: float,
        image_size: int,
    ) -> DetectionResult:
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        img_h, img_w = image.shape[:2]
        t0 = time.perf_counter()

        results = self._model.predict(
            source=image,
            conf=confidence_threshold,
            iou=iou_threshold,
            imgsz=image_size,
            device=self._active_device,
            verbose=False,
        )

        inference_ms = (time.perf_counter() - t0) * 1000
        detections = self._parse_results(results, img_w, img_h)

        return DetectionResult(
            detections=detections,
            image_width=img_w,
            image_height=img_h,
            inference_time_ms=inference_ms,
            model_name=self._model_name,
            device=self._active_device,
        )

    def is_loaded(self) -> bool:
        return self._model is not None

    def model_name(self) -> str:
        return self._model_name or f"YOLOv8 ({self._weights_path.name})"

    def device(self) -> str:
        return self._active_device

    def weights_path(self) -> Path:
        return self._weights_path

    def _parse_results(self, results: Any, img_w: int, img_h: int) -> list[Detection]:
        detections: list[Detection] = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            names = result.names  # dict {class_id: class_name}

            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())
                cls_name = names.get(cls_id, f"class_{cls_id}")

                raw_bbox = BoundingBox(
                    x1=float(xyxy[0]),
                    y1=float(xyxy[1]),
                    x2=float(xyxy[2]),
                    y2=float(xyxy[3]),
                )
                bbox = raw_bbox.clamp(img_w, img_h)

                # Guard against degenerate boxes after clamping
                if bbox.area <= 0:
                    continue

                norm_bbox = NormalizedBoundingBox(
                    x1=max(0.0, min(1.0, bbox.x1 / img_w)),
                    y1=max(0.0, min(1.0, bbox.y1 / img_h)),
                    x2=max(0.0, min(1.0, bbox.x2 / img_w)),
                    y2=max(0.0, min(1.0, bbox.y2 / img_h)),
                )

                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf,
                        bbox=bbox,
                        normalized_bbox=norm_bbox,
                    )
                )

        return detections

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            if torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

"""
Deformable DETR detector adapter using Hugging Face Transformers.
Academic Final-Year Engineering Project:
"AI-Driven Vision-Based Pothole Detection for Improved Road Safety"
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.detection.base_detector import BaseDetector
from src.detection.detector_factory import register_backend
from src.detection.schemas import (
    BoundingBox,
    Detection,
    DetectionResult,
    NormalizedBoundingBox,
)

logger = logging.getLogger(__name__)


@register_backend("deformable_detr")
@register_backend("detr")
class DeformableDetrDetector(BaseDetector):
    """Deformable DETR object detection adapter using Hugging Face Transformers."""

    def __init__(self, weights_path: Path | str, device: str = "auto") -> None:
        self._weights_path = Path(weights_path)
        self._requested_device = device
        self._model: Any = None
        self._processor: Any = None
        self._active_device: str = "cpu"
        self._model_name: str = ""

    def load(self) -> None:
        if self._model is not None:
            return

        try:
            from transformers import (
                DeformableDetrForObjectDetection,
                DeformableDetrImageProcessor,
            )
        except ImportError as exc:
            raise ImportError(
                "transformers is not installed or missing deformable DETR support. "
                "Run: pip install transformers"
            ) from exc

        logger.info("Loading Deformable DETR from %s", self._weights_path)
        t0 = time.perf_counter()

        self._active_device = self._resolve_device(self._requested_device)

        # Determine if weights_path is a directory (fine-tuned checkpoint) or pretrained model name / file
        if self._weights_path.exists() and self._weights_path.is_dir():
            model_source = str(self._weights_path)
        elif self._weights_path.exists() and self._weights_path.suffix in (".pt", ".bin", ".safetensors"):
            # If a single file or weights path is given, try loading from parent dir or base pretrained with weights
            model_source = str(self._weights_path.parent) if (self._weights_path.parent / "config.json").exists() else "SenseTime/deformable-detr"
        else:
            # Fallback to standard pretrained base model if weights don't exist yet
            model_source = "SenseTime/deformable-detr"
            if not self._weights_path.exists():
                logger.warning(
                    "Weights path %s not found. Falling back to pretrained %s. "
                    "For accurate pothole detection, fine-tune using scripts/train_deformable_detr.py",
                    self._weights_path,
                    model_source,
                )

        try:
            self._processor = DeformableDetrImageProcessor.from_pretrained(model_source)
        except Exception:
            # Fallback processor
            self._processor = DeformableDetrImageProcessor.from_pretrained("SenseTime/deformable-detr")

        try:
            self._model = DeformableDetrForObjectDetection.from_pretrained(
                model_source,
                num_labels=1,
                id2label={0: "pothole"},
                label2id={"pothole": 0},
                ignore_mismatched_sizes=True,
            )
        except Exception as e:
            logger.warning("Could not load from %s directly (%s). Loading base pretrained model.", model_source, e)
            self._model = DeformableDetrForObjectDetection.from_pretrained(
                "SenseTime/deformable-detr",
                num_labels=1,
                id2label={0: "pothole"},
                label2id={"pothole": 0},
                ignore_mismatched_sizes=True,
            )
            if self._weights_path.exists() and self._weights_path.is_file():
                try:
                    state_dict = torch.load(self._weights_path, map_location="cpu")
                    if "model_state_dict" in state_dict:
                        state_dict = state_dict["model_state_dict"]
                    self._model.load_state_dict(state_dict, strict=False)
                    logger.info("Loaded custom weights from %s", self._weights_path)
                except Exception as ex:
                    logger.warning("Failed to load custom weights file: %s", ex)

        self._model.to(self._active_device)
        self._model.eval()
        self._model_name = f"Deformable DETR ({self._weights_path.name or 'pretrained'})"

        elapsed = (time.perf_counter() - t0) * 1000
        logger.info("Deformable DETR loaded in %.1f ms on device: %s", elapsed, self._active_device)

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

        # Convert BGR (OpenCV) to RGB (PIL)
        rgb_image = cv2_to_pil(image)

        inputs = self._processor(images=rgb_image, return_tensors="pt")
        inputs = {k: v.to(self._active_device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)

        # Post-process bounding boxes
        target_sizes = torch.tensor([[img_h, img_w]], device=self._active_device)
        results = self._processor.post_process_object_detection(
            outputs, threshold=confidence_threshold, target_sizes=target_sizes
        )[0]

        inference_ms = (time.perf_counter() - t0) * 1000
        detections = self._parse_results(results, img_w, img_h, confidence_threshold)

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
        return self._model_name or f"Deformable DETR ({self._weights_path.name})"

    def device(self) -> str:
        return self._active_device

    def weights_path(self) -> Path:
        return self._weights_path

    def _parse_results(self, results: dict[str, Any], img_w: int, img_h: int, conf_threshold: float) -> list[Detection]:
        detections: list[Detection] = []
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        labels = results["labels"].detach().cpu().numpy()

        for box, score, label in zip(boxes, scores, labels):
            if score < conf_threshold:
                continue

            x1, y1, x2, y2 = box
            raw_bbox = BoundingBox(
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
            )
            bbox = raw_bbox.clamp(img_w, img_h)
            if bbox.area <= 0:
                continue

            norm_bbox = NormalizedBoundingBox(
                x1=max(0.0, min(1.0, bbox.x1 / img_w)),
                y1=max(0.0, min(1.0, bbox.y1 / img_h)),
                x2=max(0.0, min(1.0, bbox.x2 / img_w)),
                y2=max(0.0, min(1.0, bbox.y2 / img_h)),
            )

            cls_id = int(label)
            cls_name = self._model.config.id2label.get(cls_id, "pothole")

            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=float(score),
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
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"


def cv2_to_pil(image: np.ndarray) -> Image.Image:
    import cv2
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

"""
Depth Estimation Service using Monocular Depth Estimation (Hugging Face transformers DPT/MiDaS).
Estimates pothole depth (in cm and relative units) from RGB images and bounding boxes.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
from PIL import Image

from src.detection.schemas import Detection

logger = logging.getLogger(__name__)


class DepthService:
    """Service for estimating pothole depth using monocular depth estimation models."""

    def __init__(self, model_name: str = "Intel/dpt-swin-tiny") -> None:
        self._model_name = model_name
        self._pipeline: Any = None
        self._load_error: Optional[str] = None
        self._is_initialized = False

    @property
    def is_ready(self) -> bool:
        return self._is_initialized

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def initialize(self) -> None:
        """Lazily load the depth estimation pipeline."""
        if self._is_initialized or self._load_error is not None:
            return

        try:
            from transformers import pipeline
            import torch

            logger.info("Loading monocular depth estimation model: %s", self._model_name)
            device = 0 if torch.cuda.is_available() else -1
            self._pipeline = pipeline("depth-estimation", model=self._model_name, device=device)
            self._is_initialized = True
            logger.info("Depth estimation model loaded successfully.")
        except Exception as exc:
            self._load_error = str(exc)
            logger.warning(
                "Failed to load depth estimation model (%s). Falling back to heuristic depth estimation.",
                exc,
            )

    def estimate_depths(self, image: np.ndarray, detections: List[Detection]) -> List[Detection]:
        """
        Estimate depth for each detected pothole in the image.
        Modifies and returns detections with `depth_cm` and `depth_relative` populated.
        """
        if not detections:
            return detections

        # Ensure model is initialized
        if not self._is_initialized and self._load_error is None:
            self.initialize()

        depth_map = None
        img_h, img_w = image.shape[:2]

        if self._is_initialized and self._pipeline is not None:
            try:
                pil_img = Image.fromarray(image)
                result = self._pipeline(pil_img)
                # result["depth"] is a PIL Image of the depth map
                depth_pil = result["depth"]
                depth_map = np.array(depth_pil)
                # Resize depth map to match original image dimensions if needed
                if depth_map.shape[:2] != (img_h, img_w):
                    depth_pil_resized = depth_pil.resize((img_w, img_h), Image.Resampling.BILINEAR)
                    depth_map = np.array(depth_pil_resized)
            except Exception as exc:
                logger.error("Error during depth map inference: %s", exc)
                depth_map = None

        for det in detections:
            box = det.bbox
            x1, y1, x2, y2 = int(box.x1), int(box.y1), int(box.x2), int(box.y2)

            # Ensure coordinates are within image bounds
            x1 = max(0, min(img_w - 1, x1))
            x2 = max(x1 + 1, min(img_w, x2))
            y1 = max(0, min(img_h - 1, y1))
            y2 = max(y1 + 1, min(img_h, y2))

            if depth_map is not None:
                # Extract bounding box region from depth map
                box_depth = depth_map[y1:y2, x1:x2]
                if box_depth.size > 0:
                    bh, bw = box_depth.shape
                    # Define interior region (center 50% of bounding box)
                    cy1, cy2 = int(bh * 0.25), int(bh * 0.75)
                    cx1, cx2 = int(bw * 0.25), int(bw * 0.75)
                    interior = box_depth[cy1:cy2, cx1:cx2]
                    if interior.size == 0:
                        interior = box_depth

                    # Define rim region (outer border or edges of bounding box)
                    # For depth models (where closer objects have higher values and deeper holes have lower values):
                    # Rim (road surface) should have higher depth value, interior (bottom of pothole) lower depth value.
                    mean_rim = float(np.percentile(box_depth, 85))  # Road surface / rim estimate
                    mean_interior = float(np.percentile(interior, 15))  # Deepest part estimate

                    rel_depth = max(0.0, mean_rim - mean_interior)
                    # Calibration factor to convert relative depth units to centimeters (approximate)
                    # Typical max depth scaling factor
                    scale_factor = 0.15
                    depth_cm = round(rel_depth * scale_factor, 1)
                    # Clamp reasonable pothole depth between 1.0 cm and 30.0 cm
                    depth_cm = max(1.0, min(30.0, depth_cm))

                    det.depth_relative = round(rel_depth, 2)
                    det.depth_cm = depth_cm
                else:
                    det.depth_relative = 0.0
                    det.depth_cm = 5.0
            else:
                # Fallback heuristic based on bounding box size and severity
                box_area_ratio = box.area / (img_w * img_h)
                base_depth = 5.0 + (box_area_ratio * 100.0)
                if det.severity == "HIGH":
                    base_depth = max(base_depth, 12.0)
                elif det.severity == "MEDIUM":
                    base_depth = max(base_depth, 7.0)
                else:
                    base_depth = max(base_depth, 3.0)

                det.depth_relative = round(base_depth * 2.0, 2)
                det.depth_cm = round(min(25.0, base_depth), 1)

        return detections

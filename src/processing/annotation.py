from __future__ import annotations

import logging
from typing import List

import numpy as np

from src.detection.schemas import Detection, DetectionResult

logger = logging.getLogger(__name__)

# BGR colors
_SEVERITY_COLORS = {
    "LOW": (0, 200, 0),
    "MEDIUM": (0, 165, 255),
    "HIGH": (0, 0, 220),
    "UNKNOWN": (128, 128, 128),
}

_DEFAULT_COLOR = (128, 128, 128)


def annotate_image(
    image_rgb: np.ndarray,
    result: DetectionResult,
    box_thickness: int = 2,
    font_scale: float = 0.6,
    font_thickness: int = 2,
    custom_colors: dict | None = None,
) -> np.ndarray:
    """
    Draw bounding boxes and labels on a copy of the image.

    Args:
        image_rgb: HxWx3 RGB numpy array.
        result: DetectionResult with severity already assigned.

    Returns:
        Annotated RGB copy of the image.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("opencv-python is required for annotation. Run: pip install opencv-python") from exc

    colors = {**_SEVERITY_COLORS, **(custom_colors or {})}
    # Work in BGR
    bgr = image_rgb[:, :, ::-1].copy()
    h, w = bgr.shape[:2]

    if not result.detections:
        _draw_no_detection_message(bgr, w, h, font_scale, font_thickness)
        return bgr[:, :, ::-1].copy()

    for det in result.detections:
        color = colors.get(det.severity, _DEFAULT_COLOR)
        x1 = int(det.bbox.x1)
        y1 = int(det.bbox.y1)
        x2 = int(det.bbox.x2)
        y2 = int(det.bbox.y2)

        cv2.rectangle(bgr, (x1, y1), (x2, y2), color, box_thickness)

        depth_str = f" | {det.depth_cm:.1f}cm" if det.depth_cm is not None else ""
        label = f"{det.class_name} {det.confidence:.0%} [{det.severity}]{depth_str}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)

        # Place label above box; clamp to image top
        lx = max(0, x1)
        ly = max(th + baseline + 2, y1 - 4)
        label_y = min(ly, h - 1)

        # Background rectangle for readability
        cv2.rectangle(bgr, (lx, label_y - th - baseline), (lx + tw, label_y + baseline), color, -1)
        text_color = (0, 0, 0) if _is_light(color) else (255, 255, 255)
        cv2.putText(bgr, label, (lx, label_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, font_thickness, cv2.LINE_AA)

    return bgr[:, :, ::-1].copy()  # return RGB


def _draw_no_detection_message(bgr: np.ndarray, w: int, h: int, font_scale: float, font_thickness: int) -> None:
    try:
        import cv2
    except ImportError:
        return
    msg = "No potholes detected"
    (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
    x = max(0, (w - tw) // 2)
    y = max(th + 4, h // 2)
    cv2.putText(bgr, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 200, 0), font_thickness, cv2.LINE_AA)


def _is_light(color_bgr: tuple) -> bool:
    b, g, r = color_bgr
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return luminance > 140

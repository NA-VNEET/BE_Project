from __future__ import annotations

from pathlib import Path
import logging

from src.detection.base_detector import BaseDetector

logger = logging.getLogger(__name__)

_REGISTRY: dict[str, type[BaseDetector]] = {}


def register_backend(name: str):
    """Decorator to register a detector backend by name."""
    def decorator(cls: type[BaseDetector]) -> type[BaseDetector]:
        _REGISTRY[name.lower()] = cls
        return cls
    return decorator


def create_detector(backend: str, weights_path: Path | str, device: str = "auto") -> BaseDetector:
    """Instantiate the appropriate detector for the given backend name."""
    key = backend.lower()

    if key not in _REGISTRY:
        # Auto-import built-in backends
        _auto_import(key)

    if key not in _REGISTRY:
        available = list(_REGISTRY.keys())
        raise ValueError(
            f"Unknown model backend: '{backend}'. Available backends: {available}\n"
            "To add a new backend, implement BaseDetector and register it with @register_backend."
        )

    cls = _REGISTRY[key]
    logger.info("Creating detector: backend=%s, weights=%s, device=%s", backend, weights_path, device)
    return cls(weights_path=Path(weights_path), device=device)


def _auto_import(key: str) -> None:
    """Import built-in adapters on demand to avoid circular imports."""
    if key == "yolov8":
        from src.detection.ultralytics_detector import UltralyticsDetector
        _REGISTRY["yolov8"] = UltralyticsDetector
    elif key in ("deformable_detr", "detr"):
        from src.detection.deformable_detr_detector import DeformableDetrDetector
        _REGISTRY["deformable_detr"] = DeformableDetrDetector
        _REGISTRY["detr"] = DeformableDetrDetector

from __future__ import annotations

from pathlib import Path
from typing import List

import yaml
from pydantic import BaseModel, Field, field_validator


class ModelConfig(BaseModel):
    backend: str = "yolov8"
    path: str = "models/best.pt"
    confidence_threshold: float = Field(0.35, ge=0.0, le=1.0)
    iou_threshold: float = Field(0.45, ge=0.0, le=1.0)
    image_size: int = Field(640, ge=32)
    device: str = "auto"

    @field_validator("device")
    @classmethod
    def validate_device(cls, v: str) -> str:
        allowed = {"auto", "cpu", "cuda", "mps"}
        if v not in allowed:
            raise ValueError(f"device must be one of {allowed}")
        return v


class SeverityConfig(BaseModel):
    low_threshold: float = Field(0.01, ge=0.0, le=1.0)
    medium_threshold: float = Field(0.04, ge=0.0, le=1.0)


class ImageConfig(BaseModel):
    max_upload_size_mb: int = Field(20, ge=1)
    supported_formats: List[str] = ["jpg", "jpeg", "png", "webp"]


class AnnotationColors(BaseModel):
    low: List[int] = [0, 200, 0]
    medium: List[int] = [0, 165, 255]
    high: List[int] = [0, 0, 220]


class AnnotationConfig(BaseModel):
    colors: AnnotationColors = AnnotationColors()
    box_thickness: int = 2
    font_scale: float = 0.6
    font_thickness: int = 2


class AppConfig(BaseModel):
    model: ModelConfig = ModelConfig()
    severity: SeverityConfig = SeverityConfig()
    image: ImageConfig = ImageConfig()
    annotation: AnnotationConfig = AnnotationConfig()


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """Load config from YAML file, falling back to defaults."""
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"

    config_path = Path(config_path)
    if not config_path.exists():
        return AppConfig()

    with config_path.open() as f:
        raw = yaml.safe_load(f) or {}

    return AppConfig.model_validate(raw)


_config: AppConfig | None = None


def get_config() -> AppConfig:
    """Return the singleton application config."""
    global _config
    if _config is None:
        _config = load_config()
    return _config

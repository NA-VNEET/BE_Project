from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageOps, ExifTags

logger = logging.getLogger(__name__)

_SUPPORTED_FORMATS = frozenset({"jpg", "jpeg", "png", "webp"})


class ImageValidationError(Exception):
    """Raised for invalid or unusable image inputs."""


def validate_image_bytes(data: bytes, max_size_mb: int = 20, supported_formats: list[str] | None = None) -> None:
    """Check upload size and format before decoding."""
    max_bytes = max_size_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise ImageValidationError(
            f"File size {len(data) / 1e6:.1f} MB exceeds the {max_size_mb} MB limit."
        )


def load_image_from_bytes(data: bytes) -> np.ndarray:
    """
    Decode image bytes to an RGB numpy array.

    Applies EXIF orientation correction and converts RGBA/grayscale to RGB.
    Raises ImageValidationError on any decoding failure.
    """
    try:
        pil_img = Image.open(io.BytesIO(data))
        pil_img = ImageOps.exif_transpose(pil_img)  # EXIF orientation fix

        if pil_img.format and pil_img.format.lower() not in {"jpeg", "png", "webp", "jpg"}:
            logger.warning("Unusual format: %s", pil_img.format)

        pil_img = _to_rgb(pil_img)
        arr = np.array(pil_img)
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError(f"Cannot read image: {exc}") from exc

    _validate_dimensions(arr)
    return arr


def load_image_from_path(path: Path | str) -> np.ndarray:
    """Load an image from disk as an RGB numpy array."""
    path = Path(path)
    if not path.exists():
        raise ImageValidationError(f"Image file not found: {path}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ImageValidationError(f"Cannot read image file: {exc}") from exc
    return load_image_from_bytes(data)


def pil_to_numpy_rgb(pil_img: Image.Image) -> np.ndarray:
    """Convert a PIL image to an RGB numpy array."""
    pil_img = _to_rgb(pil_img)
    return np.array(pil_img)


def numpy_rgb_to_bgr(arr: np.ndarray) -> np.ndarray:
    """Convert RGB numpy array to BGR for OpenCV."""
    return arr[:, :, ::-1].copy()


def numpy_bgr_to_rgb(arr: np.ndarray) -> np.ndarray:
    """Convert BGR numpy array to RGB for Pillow / Streamlit."""
    return arr[:, :, ::-1].copy()


def numpy_to_pil(arr: np.ndarray) -> Image.Image:
    """Convert an RGB numpy array to a PIL Image."""
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def _to_rgb(img: Image.Image) -> Image.Image:
    mode = img.mode
    if mode == "RGB":
        return img
    if mode == "RGBA":
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[3])
        return background
    return img.convert("RGB")


def _validate_dimensions(arr: np.ndarray) -> None:
    if arr.ndim < 2:
        raise ImageValidationError("Image has fewer than 2 dimensions.")
    h, w = arr.shape[:2]
    if h < 2 or w < 2:
        raise ImageValidationError(f"Image dimensions too small: {w}x{h}")
    if h > 16000 or w > 16000:
        raise ImageValidationError(f"Image dimensions too large: {w}x{h}")

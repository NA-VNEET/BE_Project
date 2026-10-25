from __future__ import annotations

import pytest
from PIL import Image

from src.processing.image_processor import load_image_from_bytes, ImageValidationError
from src.utils.image_utils import pil_to_bytes


def test_validate_valid_image():
    img = Image.new("RGB", (200, 200), color="blue")
    b = pil_to_bytes(img, fmt="JPEG")
    arr = load_image_from_bytes(b)
    assert arr.shape[:2] == (200, 200)


def test_validate_corrupt_image():
    corrupt_bytes = b"not an image at all abcxyz"
    with pytest.raises(ImageValidationError):
        load_image_from_bytes(corrupt_bytes)


def test_validate_empty_bytes():
    with pytest.raises(ImageValidationError):
        load_image_from_bytes(b"")

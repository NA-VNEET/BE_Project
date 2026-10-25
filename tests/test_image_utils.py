from __future__ import annotations

import numpy as np
from PIL import Image

from src.processing.image_processor import (
    load_image_from_bytes,
    numpy_rgb_to_bgr,
    numpy_bgr_to_rgb,
)
from src.utils.image_utils import pil_to_bytes


def test_image_roundtrip_bytes():
    img = Image.new("RGB", (100, 100), color="red")
    img_bytes = pil_to_bytes(img, fmt="PNG")

    arr = load_image_from_bytes(img_bytes)
    assert arr.shape[:2] == (100, 100)
    assert arr.ndim == 3


def test_numpy_color_conversions():
    rgb_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    rgb_arr[:, :, 0] = 255  # Red channel

    bgr_arr = numpy_rgb_to_bgr(rgb_arr)
    assert bgr_arr[0, 0, 2] == 255  # Red is now in BGR index 2

    back_rgb = numpy_bgr_to_rgb(bgr_arr)
    np.testing.assert_array_equal(rgb_arr, back_rgb)

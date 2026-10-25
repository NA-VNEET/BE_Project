from __future__ import annotations

import io

import numpy as np
from PIL import Image


def pil_to_bytes(pil_img: Image.Image, fmt: str = "PNG") -> bytes:
    """Encode a PIL image to bytes in the given format."""
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    return buf.getvalue()


def numpy_to_bytes(arr: np.ndarray, fmt: str = "PNG") -> bytes:
    """Encode an RGB numpy array to bytes."""
    return pil_to_bytes(Image.fromarray(arr.astype(np.uint8), "RGB"), fmt)

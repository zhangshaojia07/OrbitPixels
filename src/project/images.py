"""Image loading shared by the CLI and the server."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from .scene import srgb_to_linear


def load_pair(data1: bytes, data2: bytes, max_res: int = 128):
    """Decode two images and resize both directly to (max_res, max_res)
    (not preserving aspect ratio) using Lanczos resampling.

    Returns linear-light float arrays (max_res, max_res, 3)."""
    size = (max(1, int(max_res)), max(1, int(max_res)))
    a = Image.open(io.BytesIO(data1)).convert("RGB").resize(size, Image.Resampling.LANCZOS)
    b = Image.open(io.BytesIO(data2)).convert("RGB").resize(size, Image.Resampling.LANCZOS)
    f = lambda im: srgb_to_linear(np.asarray(im, dtype=np.float64) / 255.0)  # noqa: E731
    return f(a), f(b)

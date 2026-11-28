"""Image loading shared by the CLI and the server."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from .scene import srgb_to_linear


def load_pair(data1: bytes, data2: bytes, max_res: int = 128):
    """Decode two images, check equal size, downsample so max side <= max_res.

    Returns linear-light float arrays (H, W, 3)."""
    a = Image.open(io.BytesIO(data1)).convert("RGB")
    b = Image.open(io.BytesIO(data2)).convert("RGB")
    if a.size != b.size:
        raise ValueError(f"images must have the same size: {a.size} vs {b.size}")
    w, h = a.size
    scale = min(1.0, max_res / max(w, h))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    if size != a.size:
        a = a.resize(size, Image.Resampling.BOX)
        b = b.resize(size, Image.Resampling.BOX)
    f = lambda im: srgb_to_linear(np.asarray(im, dtype=np.float64) / 255.0)  # noqa: E731
    return f(a), f(b)

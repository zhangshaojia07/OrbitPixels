"""Ordered PNG loading, real-stars N×N Lanczos simulation grid."""
import io
import numpy as np
from PIL import Image, UnidentifiedImageError
from .scene import srgb_to_linear


def load_images(blobs, max_res=128):
    if not 1 <= max_res <= 1024:
        raise ValueError('Resolution must be between 1 and 1024')
    if not blobs:
        raise ValueError('Upload at least one PNG')
    decoded = []
    try:
        for blob in blobs:
            with Image.open(io.BytesIO(blob)) as im:
                if im.format != 'PNG':
                    raise ValueError('Only PNG images are supported')
                rgba = im.convert('RGBA')
                # Transparency is composited on black, consistently in CLI/API.
                bg = Image.new('RGBA', rgba.size, (0, 0, 0, 255))
                decoded.append(Image.alpha_composite(bg, rgba).convert('RGB'))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Invalid or excessively large PNG image') from exc
    size = (max_res, max_res)
    return [srgb_to_linear(np.asarray(im.resize(size, Image.Resampling.LANCZOS),
              dtype=np.float64) / 255) for im in decoded]


def load_pair(data1, data2, max_res=128):
    """Compatibility helper for callers loading the original sample pair."""
    return tuple(load_images([data1, data2], max_res))

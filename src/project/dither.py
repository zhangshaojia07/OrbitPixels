"""Serpentine Floyd-Steinberg error-diffusion dithering over a fixed real-star
spectral mosaic."""

from __future__ import annotations

import numpy as np


def dither_mosaic(img_lin: np.ndarray, star_rgb: np.ndarray, damping: float = 0.96) -> tuple[np.ndarray, float]:
    """Compute per-pixel scalar star brightnesses alpha in [0, 1] so that
    `alpha * star_rgb` reproduces `img_lin` after spatial error diffusion.

    `img_lin`:  (H, W, 3) linear RGB in [0, 1]
    `star_rgb`: (H, W, 3) linear RGB of each pixel's fixed star
    Returns `(alpha[H, W], gamut_scale)`.
    """
    H, W, _ = img_lin.shape
    # Scale image into the mosaic's reachable white balance so hues stay true
    mean_rgb = np.mean(star_rgb.reshape(-1, 3), axis=0)
    gamut_scale = float(np.min(mean_rgb)) * 0.96
    buf = np.clip(img_lin, 0.0, 1.0) * gamut_scale
    buf = buf.astype(np.float64, copy=True)

    denom = np.maximum(np.sum(star_rgb * star_rgb, axis=-1), 1e-12)
    alpha = np.empty((H, W), dtype=np.float64)

    for r in range(H):
        left_to_right = (r & 1) == 0
        cols = range(W) if left_to_right else range(W - 1, -1, -1)
        dc = 1 if left_to_right else -1
        for c in cols:
            y0, y1, y2 = buf[r, c, 0], buf[r, c, 1], buf[r, c, 2]
            # Clamp diffused buffer slightly to prevent runaway ringing
            if y0 < -0.2: y0 = -0.2
            elif y0 > 1.2: y0 = 1.2
            if y1 < -0.2: y1 = -0.2
            elif y1 > 1.2: y1 = 1.2
            if y2 < -0.2: y2 = -0.2
            elif y2 > 1.2: y2 = 1.2

            s0, s1, s2 = star_rgb[r, c, 0], star_rgb[r, c, 1], star_rgb[r, c, 2]
            a = (y0 * s0 + y1 * s1 + y2 * s2) / denom[r, c]
            if a < 0.0: a = 0.0
            elif a > 1.0: a = 1.0
            alpha[r, c] = a

            e0 = (y0 - a * s0) * damping
            e1 = (y1 - a * s1) * damping
            e2 = (y2 - a * s2) * damping

            cn = c + dc
            if 0 <= cn < W:
                buf[r, cn, 0] += e0 * (7.0 / 16.0)
                buf[r, cn, 1] += e1 * (7.0 / 16.0)
                buf[r, cn, 2] += e2 * (7.0 / 16.0)
            if r + 1 < H:
                cp = c - dc
                if 0 <= cp < W:
                    buf[r + 1, cp, 0] += e0 * (3.0 / 16.0)
                    buf[r + 1, cp, 1] += e1 * (3.0 / 16.0)
                    buf[r + 1, cp, 2] += e2 * (3.0 / 16.0)
                buf[r + 1, c, 0] += e0 * (5.0 / 16.0)
                buf[r + 1, c, 1] += e1 * (5.0 / 16.0)
                buf[r + 1, c, 2] += e2 * (5.0 / 16.0)
                if 0 <= cn < W:
                    buf[r + 1, cn, 0] += e0 * (1.0 / 16.0)
                    buf[r + 1, cn, 1] += e1 * (1.0 / 16.0)
                    buf[r + 1, cn, 2] += e2 * (1.0 / 16.0)

    return alpha, gamut_scale

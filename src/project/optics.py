"""Closed-form optics of one planet in one square cell.

Sun: radius 1 at the origin.  Planet: radius rp at (x, 0).  Cell: [-1,1]^2.
"""

from __future__ import annotations

import numpy as np


def lens_area(d, r1, r2):
    """Overlap area of two circles with radii r1, r2 at centre distance d."""
    d = np.abs(np.asarray(d, dtype=np.float64))
    out = np.zeros_like(d)
    full = d <= abs(r1 - r2)
    out[full] = np.pi * min(r1, r2) ** 2
    part = (~full) & (d < r1 + r2)
    dp = d[part]
    a1 = np.clip((dp * dp + r1 * r1 - r2 * r2) / (2 * dp * r1), -1, 1)
    a2 = np.clip((dp * dp + r2 * r2 - r1 * r1) / (2 * dp * r2), -1, 1)
    k = (-dp + r1 + r2) * (dp + r1 - r2) * (dp - r1 + r2) * (dp + r1 + r2)
    out[part] = r1 * r1 * np.arccos(a1) + r2 * r2 * np.arccos(a2) - 0.5 * np.sqrt(np.maximum(k, 0))
    return out


def _G(u, rp):
    """Odd antiderivative of f(u) = min(1, sqrt(rp^2 - u^2)) (0 for |u| > rp)."""
    s = np.sign(u)
    u = np.minimum(np.abs(u), rp)
    q = np.sqrt(max(rp * rp - 1.0, 0.0))

    def K(v):
        return 0.5 * (v * np.sqrt(np.maximum(rp * rp - v * v, 0)) + rp * rp * np.arcsin(np.clip(v / rp, -1, 1)))

    inner = np.minimum(u, q)
    outer = np.where(u > q, K(u) - K(q), 0.0)
    return s * (inner + outer)


def disk_square_area(x, rp):
    """Area of the planet disk (centre (x,0), radius rp) inside the cell."""
    x = np.asarray(x, dtype=np.float64)
    a = np.clip(-1.0 - x, -rp, rp)
    b = np.clip(1.0 - x, -rp, rp)
    return 2.0 * (_G(b, rp) - _G(a, rp))


class ChannelModel:
    """Cell-average (square mode) or sun-disc transmission (disc mode) of one
    channel as a function of its own planet's screen offset x, for a planet
    in front of the sun (or outside the cell).  No other planet glows at the
    solve instants, so this is exact."""

    def __init__(self, rp: float, bg: np.ndarray, mode: str):
        self.rp, self.bg, self.mode = rp, np.asarray(bg, dtype=np.float64), mode
        self.reach = 1.0 + rp
        if mode == "square":
            self.base = (np.pi + (4.0 - np.pi) * self.bg) / 4.0
        elif mode == "disc":
            self.base = np.ones(3)
        else:
            raise ValueError(mode)
        self.hi = self.base.copy()
        self.lo = self.value(np.zeros(3), np.arange(3))

    def value(self, x, ch):
        """Value of channel ch when its planet is in front at offset x."""
        x = np.abs(np.asarray(x, dtype=np.float64))
        lens = lens_area(x, 1.0, self.rp)
        if self.mode == "disc":
            return 1.0 - lens / np.pi
        bg = self.bg[ch]
        u = lens * (1.0 - bg) + disk_square_area(x, self.rp) * bg
        return self.base[ch] - u / 4.0

    def invert(self, v, ch, iters: int = 60):
        """|x| in [0, reach] with value(|x|) = v (value increases with |x|)."""
        v = np.asarray(v, dtype=np.float64)
        lo = np.zeros_like(v)
        hi = np.full_like(v, self.reach)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            below = self.value(mid, ch) < v
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return 0.5 * (lo + hi)

    def mapping(self):
        """Common scale s and per-channel offsets so target = lo + s * p."""
        s = float(np.min(self.hi - self.lo))
        return self.lo.copy(), s

"""Solar-eclipse perspective optics for real star + real exoplanet systems.

Units are normalised by R_star = 1:
  - Star sphere at (0, 0, 0), radius 1.
  - Planet sphere at (a sin(theta), 0, a cos(theta)), radius r_p = R_p / R_star.
  - Perspective camera at (0, 0, Z_cam) looking along -Z, where
        d = a * r_p / (eclipse_ratio - r_p)     (for r_p < 0.92)
        Z_cam = a + d
        tan(fov / 2) = 1.0 / Z_cam
    so the star fills the inscribed circle of [-1, 1]^2 uniformly, and the
    planet at theta = 0 eclipses 100% of the star (just like a solar eclipse).
"""

from __future__ import annotations

import numpy as np


def lens_area(d, r1, r2):
    """Overlap area of two circles with radii r1, r2 at centre distance d."""
    d = np.abs(np.asarray(d, dtype=np.float64))
    r1 = np.asarray(r1, dtype=np.float64)
    r2 = np.asarray(r2, dtype=np.float64)
    out = np.zeros(np.broadcast(d, r1, r2).shape, dtype=np.float64)
    d, r1, r2 = np.broadcast_arrays(d, r1, r2)
    full = d <= np.abs(r1 - r2)
    out[full] = np.pi * np.minimum(r1[full], r2[full]) ** 2
    part = (~full) & (d < r1 + r2)
    dp, a1r, a2r = d[part], r1[part], r2[part]
    c1 = np.clip((dp * dp + a1r * a1r - a2r * a2r) / (2.0 * dp * a1r), -1.0, 1.0)
    c2 = np.clip((dp * dp + a2r * a2r - a1r * a1r) / (2.0 * dp * a2r), -1.0, 1.0)
    k = (-dp + a1r + a2r) * (dp + a1r - a2r) * (dp - a1r + a2r) * (dp + a1r + a2r)
    out[part] = (
        a1r * a1r * np.arccos(c1)
        + a2r * a2r * np.arccos(c2)
        - 0.5 * np.sqrt(np.maximum(k, 0.0))
    )
    return out


def visual_orbit(a_real, rp_real):
    """NASA Eyes-style smooth log-compressed orbital distance & visual planet
    radius (in units of R_star = 1).

    Strictly preserves inner-to-outer planet ordering in every multi-planet
    system, keeps Z_cam well-conditioned in [4.5, 16], and makes sibling
    planets naturally larger and more visible when transiting the pixel.
    """
    a = np.asarray(a_real, dtype=np.float64)
    rp = np.asarray(rp_real, dtype=np.float64)
    a_vis = 2.6 + 3.2 * np.log1p(np.maximum(a, 0.5) / 4.0)
    rp_vis = np.clip(0.08 + 0.55 * rp, 0.08, 0.52)
    return a_vis, rp_vis


def eclipse_camera(a_over_rs, rp_over_rs, eclipse_ratio: float = 1.05):
    """Return (Z_cam, tan_half_fov) for perspective solar-eclipse framing."""
    a = np.asarray(a_over_rs, dtype=np.float64)
    rp = np.asarray(rp_over_rs, dtype=np.float64)
    denom = np.maximum(eclipse_ratio - rp, 0.13)
    d = np.where(rp < 0.92, a * rp / denom, np.maximum(a * rp / denom, 1.8 * rp))
    z_cam = a + d
    tan_half = 1.0 / z_cam
    return z_cam, tan_half


def eclipse_reach_angle(a_over_rs, rp_over_rs, eclipse_ratio: float = 1.05):
    """Positive angle theta_reach where the planet just leaves the star's edge."""
    a = np.asarray(a_over_rs, dtype=np.float64)
    rp = np.asarray(rp_over_rs, dtype=np.float64)
    z_cam, _ = eclipse_camera(a, rp, eclipse_ratio)
    # Contact condition: a * sin(th) * z_cam / (z_cam - a * cos(th)) = 1 + rp * z_cam / (z_cam - a * cos(th))
    # Rearranging: a * (z_cam * sin(th) + cos(th)) = z_cam * (1 + rp)
    # Solve R_amp * sin(th + phi) = rhs where R_amp = a * sqrt(z_cam^2 + 1)
    # Actually: a * z_cam * sin(th) + a * cos(th) = z_cam + rp * z_cam
    amp = a * np.hypot(z_cam, 1.0)
    phi = np.arctan2(1.0, z_cam)
    rhs = z_cam * (1.0 + rp)
    s = np.clip(rhs / np.maximum(amp, 1e-12), -1.0, 1.0)
    th = np.arcsin(s) - phi
    return np.clip(th, 1e-6, 0.49 * np.pi)


def eclipse_transmission(theta, a_over_rs, rp_over_rs, eclipse_ratio: float = 1.05):
    """Fraction of star disc uncovered (in [0, 1]) at orbital angle `theta`."""
    th = np.asarray(theta, dtype=np.float64)
    a = np.asarray(a_over_rs, dtype=np.float64)
    rp = np.asarray(rp_over_rs, dtype=np.float64)
    z_cam, _ = eclipse_camera(a, rp, eclipse_ratio)

    cos_t = np.cos(th)
    sin_t = np.sin(th)
    dz = np.maximum(z_cam - a * cos_t, 1e-6)
    x_proj = (a * sin_t) * (z_cam / dz)
    r_proj = rp * (z_cam / dz)
    occ = lens_area(x_proj, 1.0, r_proj) / np.pi
    return np.where(cos_t > 0.0, np.clip(1.0 - occ, 0.0, 1.0), 1.0)


def eclipse_invert(alpha, a_over_rs, rp_over_rs, eclipse_ratio: float = 1.05, iters: int = 30):
    """Positive angle theta in [0, theta_reach] with eclipse_transmission(theta) == alpha."""
    alpha = np.clip(np.asarray(alpha, dtype=np.float64), 0.0, 1.0)
    lo = np.zeros_like(alpha)
    hi = eclipse_reach_angle(a_over_rs, rp_over_rs, eclipse_ratio)
    lo, hi = np.broadcast_arrays(lo, hi)
    lo = lo.copy()
    hi = hi.copy()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = eclipse_transmission(mid, a_over_rs, rp_over_rs, eclipse_ratio) < alpha
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)

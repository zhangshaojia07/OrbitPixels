"""Nested orbit lanes that keep the planets disjoint in 3D.

R_k(t) = R0_k * (v0 / omega_k(t))**(2/3).  All orbits are concentric circles in
one plane, so the distance between planets i < j is >= R_j - R_i.  The base
radii are sized for the worst case |omega - v0| <= tau * v0.
"""

from __future__ import annotations

import numpy as np


def lane_radii(tau: float, rp: float, margin: float, rs: float = 1.0) -> np.ndarray:
    grow = (1.0 + tau) ** (2.0 / 3.0)  # fastest planet shrinks by 1/grow
    shrink = (1.0 - tau) ** (-2.0 / 3.0)  # slowest planet grows by this
    R = np.empty(3)
    R[0] = (rs + rp + margin) * grow
    for k in range(1, 3):
        R[k] = (R[k - 1] * shrink + 2.0 * rp + margin) * grow
    return R


def radius(R0, omega, v0):
    return R0 * (v0 / omega) ** (2.0 / 3.0)


def min_gaps(R0, v0, c1, c2, rp, rs: float = 1.0):
    """Conservative minimum clearances using delta in conv{0, c1, c2}.

    Returns (min planet-planet surface gap, min planet-sun surface gap)."""
    lo = np.minimum(0.0, np.minimum(c1, c2))  # (P,3)
    hi = np.maximum(0.0, np.maximum(c1, c2))
    Rmax = radius(R0, v0 + lo, v0)  # slowest -> largest
    Rmin = radius(R0, v0 + hi, v0)
    pp = min(float(np.min(Rmin[:, k + 1] - Rmax[:, k])) for k in range(2)) - 2 * rp
    ps = float(np.min(Rmin[:, 0])) - rs - rp
    return pp, ps

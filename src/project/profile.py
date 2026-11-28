"""Velocity profile.

    delta(t) = (1 - beta(t)) * c1 * S(t/w) + beta(t) * c2,   omega = v0 + delta
    beta(t)  = S((t - t_a)/w),  t_a = t1 - w/2

S is the quintic smoothstep (S(0)=S'(0)=S''(0)=0), so delta starts like k t^3
and the whole profile is C^2.  |delta| <= max(|c1|, |c2|) everywhere, and for
t >= t1 + w/2 delta == c2 forever (constant velocity after t2).
"""

from __future__ import annotations

import numpy as np


def S(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def P(u):
    """Integral of S from 0 to u (S clamped), extended linearly for u > 1."""
    u = np.asarray(u, dtype=np.float64)
    uc = np.clip(u, 0.0, 1.0)
    p = uc**4 * (2.5 - 3.0 * uc + uc * uc)
    return p + np.maximum(u - 1.0, 0.0)


class Profile:
    def __init__(self, ramp: float, t1: float = 15.0, t2: float = 30.0):
        if not (0 < ramp <= (t1 - ramp / 2)):
            raise ValueError("ramp too large")
        self.w, self.t1, self.t2 = ramp, t1, t2
        self.ta = t1 - ramp / 2
        A1, B1 = self.integrals(t1)
        A2, B2 = self.integrals(t2)
        self.M = np.array([[A1, B1], [A2 - A1, B2 - B1]], dtype=np.float64)
        self.Minv = np.linalg.inv(self.M)

    # basis values of delta: delta = c1 * s1 + c2 * beta
    def basis(self, t):
        t = np.asarray(t, dtype=np.float64)
        beta = S((t - self.ta) / self.w)
        s1 = (1.0 - beta) * S(t / self.w)
        return s1, beta

    # integrals of the basis from 0 to t: theta = v0 t + c1 * A + c2 * B
    def integrals(self, t):
        t = np.asarray(t, dtype=np.float64)
        w, ta = self.w, self.ta
        A_ta = w * P(ta / w)
        u = (t - ta) / w
        A = np.where(t <= ta, w * P(t / w), A_ta + (t - ta) - w * P(u))
        B = w * P(u)
        return A, B

    def delta(self, t, c1, c2):
        s1, beta = self.basis(t)
        return c1 * s1 + c2 * beta

    def theta(self, t, c1, c2, v0):
        A, B = self.integrals(t)
        return v0 * t + c1 * A + c2 * B

    def coeffs(self, d1, d2):
        """Solve M [c1, c2] = [d1, d2] (vectorised)."""
        Mi = self.Minv
        return Mi[0, 0] * d1 + Mi[0, 1] * d2, Mi[1, 0] * d1 + Mi[1, 1] * d2

    def uniforms(self, t: float) -> dict:
        s1, beta = self.basis(t)
        A, B = self.integrals(t)
        return dict(s1=float(s1), beta=float(beta), A=float(A), B=float(B))

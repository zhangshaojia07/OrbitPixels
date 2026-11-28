"""Solver: per-planet velocity coefficients (c1, c2) that assemble image 1 at
t1 and image 2 at t2 while minimising tol = max |omega - v0|."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lanes import lane_radii, min_gaps, radius
from .optics import ChannelModel
from .profile import Profile
from .scene import Params

TWO_PI = 2.0 * np.pi
N_ARC = 12  # samples per white arc


def wrap(a):
    return (a + np.pi) % TWO_PI - np.pi


@dataclass
class Result:
    params: Params
    shape: tuple[int, int]
    c1: np.ndarray  # (H, W, 3) rad/s
    c2: np.ndarray
    R0: np.ndarray  # (3,)
    tol: float
    lower_bound: float
    lo: np.ndarray  # (3,) mapping offsets
    scale: float  # mapping scale
    target1: np.ndarray  # (H, W, 3) mapped linear targets
    target2: np.ndarray
    gap_pp: float
    gap_ps: float

    def report(self) -> dict:
        p = self.params
        return dict(
            v0=p.v0,
            tol=self.tol,
            tol_rel=self.tol / p.v0,
            lower_bound=self.lower_bound,
            R0=self.R0.tolist(),
            gap_planets=self.gap_pp,
            gap_sun=self.gap_ps,
            mode=p.mode,
            shape=list(self.shape),
        )


def _precompute_x(model: ChannelModel, target):
    """Precompute screen offset x*(target) and white mask (P, 3)."""
    P = target.shape[0]
    x = np.empty((P, 3))
    white = np.empty((P, 3), dtype=bool)
    for ch in range(3):
        v = target[:, ch]
        white[:, ch] = v >= model.hi[ch] - 1e-12
        x[:, ch] = model.invert(np.minimum(v, model.hi[ch]), ch)
    return x, white


def _white_arcs(reach, r, v0t):
    """Candidate angles (M, 2*N_ARC + 1) for white planets with orbit radius r."""
    M = r.shape[0]
    a = np.arcsin(np.clip(reach / r, -1.0, 1.0))
    f = np.linspace(0.0, 1.0, N_ARC)
    span = (np.pi - 2.0 * a)[:, None]
    arc1 = a[:, None] + f[None, :] * span
    arc2 = np.pi + a[:, None] + f[None, :] * span
    nat = np.full(M, v0t % TWO_PI)
    in1 = (nat >= a) & (nat <= np.pi - a)
    in2 = (nat >= np.pi + a) & (nat <= TWO_PI - a)
    ends = np.stack([a, np.pi - a, np.pi + a, TWO_PI - a], 1)
    nearest = ends[np.arange(M), np.argmin(np.abs(wrap(ends - nat[:, None])), 1)]
    nat = np.where(in1 | in2, nat, nearest)
    return np.concatenate([arc1, arc2, nat[:, None]], 1)


def _choose_fast(x1, w1, x2, w2, R1, R2, reach, prof: Profile, v0, idx=None):
    """Pick optimal candidate angles per planet minimising max(|c1|, |c2|).

    Splits non-white/non-white planets (2x2 combinations) from white-involved
    planets (up to KxK combinations) for speed."""
    P = x1.shape[0]
    t1, t2 = prof.t1, prof.t2
    th1_base = np.arcsin(np.clip(x1 / R1, -1.0, 1.0))  # (P, 3)
    th2_base = np.arcsin(np.clip(x2 / R2, -1.0, 1.0))  # (P, 3)

    # Flatten (P, 3) -> N = 3*P independent planets
    N = P * 3
    th1_f = th1_base.ravel()
    th2_f = th2_base.ravel()
    w1_f = w1.ravel()
    w2_f = w2.ravel()
    R1_f = R1.ravel()
    R2_f = R2.ravel()

    c1 = np.empty(N)
    c2 = np.empty(N)
    lb = np.full(N, np.nan)

    has_white = w1_f | w2_f
    regular = ~has_white

    if idx is None:
        idx = np.empty((N, 2), dtype=np.int64)
        # Fast path: non-white at both t1 and t2 -> only 2x2 = 4 pairs
        if np.any(regular):
            t1r = th1_f[regular]
            t2r = th2_f[regular]
            a = np.stack([t1r, -t1r], 1)[:, :, None]  # (M, 2, 1)
            b = np.stack([t2r, -t2r], 1)[:, None, :]  # (M, 1, 2)
            d1 = wrap(a - v0 * t1)
            d2 = wrap(b - (v0 * t1 + d1) - v0 * (t2 - t1))
            k1, k2 = prof.coeffs(d1, d2)
            cost = np.maximum(np.abs(k1), np.abs(k2)).reshape(-1, 4)
            best = np.argmin(cost, 1)
            idx[regular, 0] = best // 2
            idx[regular, 1] = best % 2
            lbc = np.maximum(np.abs(d1), np.abs(d2)).reshape(-1, 4)
            lb[regular] = lbc.min(1) / (t2 - t1)

        # General path: at least one target is white
        if np.any(has_white):
            wh_idx = np.flatnonzero(has_white)
            K = 2 * N_ARC + 1
            chunk = 4096
            for s in range(0, len(wh_idx), chunk):
                sl = wh_idx[s : s + chunk]
                M = len(sl)
                cand1 = np.empty((M, K))
                cand2 = np.empty((M, K))
                m1 = w1_f[sl]
                m2 = w2_f[sl]
                if np.any(~m1):
                    cand1[~m1, 0] = th1_f[sl[~m1]]
                    cand1[~m1, 1:] = -th1_f[sl[~m1]][:, None]
                if np.any(m1):
                    cand1[m1] = _white_arcs(reach, R1_f[sl[m1]], v0 * t1)
                if np.any(~m2):
                    cand2[~m2, 0] = th2_f[sl[~m2]]
                    cand2[~m2, 1:] = -th2_f[sl[~m2]][:, None]
                if np.any(m2):
                    cand2[m2] = _white_arcs(reach, R2_f[sl[m2]], v0 * t2)

                a = cand1[:, :, None]
                b = cand2[:, None, :]
                d1 = wrap(a - v0 * t1)
                d2 = wrap(b - (v0 * t1 + d1) - v0 * (t2 - t1))
                k1, k2 = prof.coeffs(d1, d2)
                cost = np.maximum(np.abs(k1), np.abs(k2)).reshape(M, -1)
                best = np.argmin(cost, 1)
                idx[sl, 0] = best // K
                idx[sl, 1] = best % K
                lbc = np.maximum(np.abs(d1), np.abs(d2)).reshape(M, -1)
                lb[sl] = lbc.min(1) / (t2 - t1)

    # Evaluate selected angles for current R1, R2
    a_sel = np.empty(N)
    b_sel = np.empty(N)
    if np.any(regular):
        a_sel[regular] = np.where(idx[regular, 0] == 0, th1_f[regular], -th1_f[regular])
        b_sel[regular] = np.where(idx[regular, 1] == 0, th2_f[regular], -th2_f[regular])
    if np.any(has_white):
        wh_idx = np.flatnonzero(has_white)
        m1 = w1_f[wh_idx]
        m2 = w2_f[wh_idx]
        a_w = np.empty(len(wh_idx))
        b_w = np.empty(len(wh_idx))
        if np.any(~m1):
            sub = wh_idx[~m1]
            a_w[~m1] = np.where(idx[sub, 0] == 0, th1_f[sub], -th1_f[sub])
        if np.any(m1):
            sub = wh_idx[m1]
            arcs = _white_arcs(reach, R1_f[sub], v0 * t1)
            a_w[m1] = arcs[np.arange(len(sub)), idx[sub, 0]]
        if np.any(~m2):
            sub = wh_idx[~m2]
            b_w[~m2] = np.where(idx[sub, 1] == 0, th2_f[sub], -th2_f[sub])
        if np.any(m2):
            sub = wh_idx[m2]
            arcs = _white_arcs(reach, R2_f[sub], v0 * t2)
            b_w[m2] = arcs[np.arange(len(sub)), idx[sub, 1]]
        a_sel[wh_idx] = a_w
        b_sel[wh_idx] = b_w

    d1 = wrap(a_sel - v0 * t1)
    d2 = wrap(b_sel - (v0 * t1 + d1) - v0 * (t2 - t1))
    c1[:], c2[:] = prof.coeffs(d1, d2)
    return c1.reshape(P, 3), c2.reshape(P, 3), idx, lb.reshape(P, 3)


def map_targets(img_lin, model: ChannelModel):
    lo, s = model.mapping()
    return lo + s * np.clip(img_lin, 0.0, 1.0), lo, s


def solve(img1_lin: np.ndarray, img2_lin: np.ndarray, params: Params) -> Result:
    """img*_lin: (H, W, 3) linear-light images in [0, 1] of equal shape."""
    if img1_lin.shape != img2_lin.shape:
        raise ValueError("images must have the same shape")
    H, W, _ = img1_lin.shape
    v0 = params.v0
    prof = Profile(params.ramp, params.t1, params.t2)
    model = ChannelModel(params.rp, params.bg, params.mode)
    T1, lo, s = map_targets(img1_lin.reshape(-1, 3), model)
    T2, _, _ = map_targets(img2_lin.reshape(-1, 3), model)
    P = T1.shape[0]

    # Precompute screen offsets once (independent of R)
    x1, w1 = _precompute_x(model, T1)
    x2, w2 = _precompute_x(model, T2)

    tau = 0.25
    lb = None
    for _outer in range(12):
        R0 = lane_radii(tau, params.rp, params.margin)
        R1 = np.broadcast_to(R0, (P, 3)).copy()
        R2 = R1.copy()
        idx = None
        for _inner in range(6):
            c1, c2, idx, lb_i = _choose_fast(
                x1, w1, x2, w2, R1, R2, model.reach, prof, v0, idx
            )
            if lb is None or _inner == 0:
                lb = lb_i
            R1n = radius(R0, v0 + prof.delta(prof.t1, c1, c2), v0)
            R2n = radius(R0, v0 + prof.delta(prof.t2, c1, c2), v0)
            change = max(np.max(np.abs(R1n - R1)), np.max(np.abs(R2n - R2)))
            R1, R2 = R1n, R2n
            if change < 1e-12:
                break
        tol = float(max(np.max(np.abs(c1)), np.max(np.abs(c2))))
        tau_new = tol / v0 * 1.001 + 1e-9
        if tau_new >= 0.9:
            raise ValueError(
                f"v0={v0} is too small for these images (tol/v0={tol / v0:.2f}); use a larger v0"
            )
        if tau_new <= tau and tau - tau_new < 1e-4:
            break
        tau = tau_new
    # Recompute exact lower bound at the final converged R1, R2
    _, _, _, lb = _choose_fast(x1, w1, x2, w2, R1, R2, model.reach, prof, v0, idx=None)
    gap_pp, gap_ps = min_gaps(R0, v0, c1, c2, params.rp)
    return Result(
        params=params,
        shape=(H, W),
        c1=c1.reshape(H, W, 3),
        c2=c2.reshape(H, W, 3),
        R0=R0,
        tol=tol,
        lower_bound=float(np.nanmax(lb)),
        lo=lo,
        scale=s,
        target1=T1.reshape(H, W, 3),
        target2=T2.reshape(H, W, 3),
        gap_pp=gap_pp,
        gap_ps=gap_ps,
    )

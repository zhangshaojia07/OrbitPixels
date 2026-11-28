"""CPU reference renderer: identical scene model to the WebGL shader."""

from __future__ import annotations

import numpy as np

from .lanes import radius
from .profile import Profile
from .scene import TRANSMISSION, Params, phase


def state(result, t: float):
    """Per-planet (theta, omega, R, x, Z) at time t, each (H*W, 3)."""
    p = result.params
    prof = Profile(p.ramp, p.t1, p.t2)
    c1 = result.c1.reshape(-1, 3)
    c2 = result.c2.reshape(-1, 3)
    th = prof.theta(t, c1, c2, p.v0)
    om = p.v0 + prof.delta(t, c1, c2)
    R = radius(result.R0, om, p.v0)
    return th, om, R, R * np.sin(th), R * np.cos(th)


def _glow_shape(x, xk, rp):
    u = np.clip((x - xk) / rp, -1.0, 1.0)
    return 0.5 - 0.5 * u * xk / (np.abs(xk) + 0.3)


def shade(px, py, xk, Z, ph, params: Params):
    """Colour at cell points (px, py) for planets (xk, Z, ph) broadcastable.

    px, py: (..., S); xk, Z, ph: (..., 3).  Returns (..., S, 3)."""
    rp, a, bg = params.rp, params.albedo, params.bg
    in_sun = (px * px + py * py) < 1.0
    col = np.where(in_sun[..., None], 1.0, bg)
    order = np.argsort(Z, axis=-1)
    for r in range(3):
        k = order[..., r]
        xr = np.take_along_axis(xk, k[..., None], -1)
        zr = np.take_along_axis(Z, k[..., None], -1)
        pr = np.take_along_axis(ph, k[..., None], -1)
        tk = TRANSMISSION[k][..., None, :]  # (...,1,3)
        cover = ((px - xr) ** 2 + py * py) < rp * rp
        hidden = (zr < 0) & in_sun
        m = (cover & ~hidden)[..., None]
        glow = a * pr[..., None] * _glow_shape(px, xr, rp)[..., None] * tk
        col = np.where(m, col * tk + glow, col)
    return col


def cell_average(xk, Z, ph, params: Params, nx: int = 512, chunk: int = 512):
    """Exact-up-to-quadrature square-average colour, (P,3) for planets (P,3).

    Every body is centred on y = 0, so each column x is a stack of nested,
    symmetric intervals in y: integrate those exactly, then midpoint in x."""
    rp = params.rp
    P = xk.shape[0]
    xs = (np.arange(nx) + 0.5) / nx * 2.0 - 1.0
    out = np.empty((P, 3))
    hs = np.sqrt(np.maximum(0.0, 1.0 - xs * xs))  # (nx,)
    for s in range(0, P, chunk):
        X, Zc, Ph = xk[s : s + chunk], Z[s : s + chunk], ph[s : s + chunk]
        p = X.shape[0]
        hk = np.sqrt(np.maximum(0.0, rp * rp - (xs[None, None, :] - X[..., None]) ** 2))
        hk = np.minimum(hk, 1.0)  # (p,3,nx)
        bps = np.concatenate([np.broadcast_to(hs, (p, 1, nx)), hk], 1)
        bps = np.sort(bps, axis=1)  # (p,4,nx)
        edges = np.concatenate([np.zeros((p, 1, nx)), bps, np.ones((p, 1, nx))], 1)
        lo, hi = edges[:, :-1], edges[:, 1:]  # (p,5,nx)
        mid = 0.5 * (lo + hi)
        length = hi - lo
        px = np.broadcast_to(xs, mid.shape)
        col = shade(
            px.reshape(p, -1),
            mid.reshape(p, -1),
            X,
            Zc,
            Ph,
            params,
        ).reshape(p, 5, nx, 3)
        colint = 2.0 * np.sum(length[..., None] * col, axis=1)  # (p,nx,3) = int dy
        out[s : s + chunk] = colint.mean(axis=1) * 2.0 / 4.0
    return out


def cell_averages_at(result, t: float, nx: int = 512):
    th, _, _, x, Z = state(result, t)
    H, W = result.shape
    return cell_average(x, Z, phase(th), result.params, nx).reshape(H, W, 3)


def disc_transmission_at(result, t: float):
    """Disc mode: transmitted sun light (no background, no glow)."""
    from .optics import lens_area

    _, _, _, x, Z = state(result, t)
    T = np.where(Z > 0, 1.0 - lens_area(x, 1.0, result.params.rp) / np.pi, 1.0)
    return T.reshape(*result.shape, 3)


def displayed_at(result, t: float, nx: int = 256):
    """What the image view shows (linear), per cell."""
    if result.params.mode == "disc":
        return disc_transmission_at(result, t)
    return cell_averages_at(result, t, nx)


def unmap(result, values):
    """Invert the target mapping: displayed linear value -> image value."""
    if result.params.mode == "disc":
        return values
    return (values - result.lo) / result.scale


def render_cells(result, t: float, px_per_cell: int = 8, cells=None):
    """Point-sampled frame (linear RGB) of the grid, for GIF / previews."""
    H, W = result.shape
    n = px_per_cell
    g = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    px, py = np.meshgrid(g, -g)
    th, _, _, x, Z = state(result, t)
    col = shade(
        np.broadcast_to(px.ravel(), (H * W, n * n)),
        np.broadcast_to(py.ravel(), (H * W, n * n)),
        x,
        Z,
        phase(th),
        result.params,
    )  # (P, n*n, 3)
    img = col.reshape(H, W, n, n, 3).transpose(0, 2, 1, 3, 4).reshape(H * n, W * n, 3)
    return img

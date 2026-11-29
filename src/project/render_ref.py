"""CPU reference renderer for Real-Star Exoplanet Orbit Pixels (GIF & tests)."""

from __future__ import annotations

import numpy as np

from .optics import eclipse_transmission, eclipse_camera
from .profile import clock_at
from .solver import Result


def state_at(result,t):
    if not hasattr(result,'epochs'):
        return result.phi+result.omega*t,result.a_rs,result.z_cam
    _,e,u,_=clock_at(result,t)
    theta,_,omega=e.at(u)
    if getattr(e, 'mode', 'kepler_ttv') in ('thruster', 'solar_sail'):
        radius = result.R0
    else:
        radius=result.R0*(result.initial_omega/omega)**(2/3)
    orbit_dir=getattr(result,'orbit_dir',1)
    return theta*orbit_dir,radius,eclipse_camera(radius,result.rp_rs,result.params.eclipse_ratio)[0]


def star_rgb_at(result, t):
    """Return star linear RGB (H, W, 3) at playback time t.

    Stars keep their intrinsic rest-frame colour (beta = 0) during sync and
    slow orbital time-lapse, and show each frame's Doppler-shifted colour cleanly
    at the formed timestamps (and continuously during 30/60 fps video playback)
    with no fade in/out flashing.
    """
    if not hasattr(result, 'image_star_rgb') or not result.image_star_rgb:
        return result.star_rgb
    rest = getattr(result, 'star_rgb_rest', result.star_rgb)
    seg, _, u, _ = clock_at(result, t)
    kind = seg['kind']
    j = int(seg['image'])
    span = max(1e-12, float(seg['end'] - seg['start']))

    is_direct = bool(getattr(result.params, 'direct_video', False))
    if kind == 'sync':
        return rest
    if kind == 'hold' or is_direct or span < 0.25 or (kind == 'reveal' and u >= 1.0 - 1e-6):
        disp_j = max(0, j - 1) if (kind == 'migration' and (is_direct or span < 0.25)) else j
        return result.image_star_rgb[disp_j]
    return rest


def render_cells(result: Result, t: float, px_per_cell: int = 4) -> np.ndarray:
    """Fast perspective solar-eclipse frame (linear RGB) for GIF export & tests."""
    H, W = result.shape
    p = result.params
    n = px_per_cell
    g = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    lx, ly = np.meshgrid(g, -g)  # (n, n)
    lx_f = lx.ravel()[None, :]  # (1, S)
    ly_f = ly.ravel()[None, :]

    P = H * W
    theta,radius,camera = state_at(result,t)
    th = theta.reshape(P, 1)
    a = radius.reshape(P, 1)
    rp = result.rp_rs.reshape(P, 1)
    z_cam = camera.reshape(P, 1)
    srgb = star_rgb_at(result, t).reshape(P, 1, 3)

    # Projected star (radius 1 at origin) with quadratic limb darkening
    r2_star = lx_f * lx_f + ly_f * ly_f
    in_star = r2_star < 1.0
    mu = np.sqrt(np.maximum(0.0, 1.0 - r2_star))
    limb = 1.0 - 0.35 * (1.0 - mu) - 0.18 * (1.0 - mu) ** 2
    col = np.where(in_star[..., None], srgb * limb[..., None], p.bg[None, None, :])

    # Projected planet sphere (perspective)
    cos_t = np.cos(th)
    sin_t = np.sin(th)
    dz = np.maximum(z_cam - a * cos_t, 1e-6)
    x_proj = (a * sin_t) * (z_cam / dz)
    r_proj = rp * (z_cam / dz)
    in_planet = ((lx_f - x_proj) ** 2 + ly_f**2) < (r_proj * r_proj)
    # Opaque pitch-black night side (#000000, darker than dark-blue space!)
    in_front = cos_t > 0.0
    occ = in_planet & (in_front | ~in_star)
    col = np.where(occ[..., None], 0.0, col)

    img = col.reshape(H, W, n, n, 3).transpose(0, 2, 1, 3, 4).reshape(H * n, W * n, 3)
    return img


def brightness_at(result: Result, t: float) -> np.ndarray:
    """Exact eclipse transmission alpha(t) in [0, 1] per pixel."""
    th,radius,_ = state_at(result,t)
    return eclipse_transmission(th, radius, result.rp_rs, result.params.eclipse_ratio)

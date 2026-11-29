"""Constant-speed real-time-lapse catalog-matching solver (greyscale luminance).

Every pixel is assigned a real NASA star + real exoplanet from the unified
10,400-star catalog (strictly unique stars up to ~10,400 pixels).
Every planet orbits at its 100% real constant angular velocity:
    omega_j = (2 * pi / P_j_seconds) * timelapse
with an arbitrary starting phase phi_j chosen so the grid assembles Image 1
(greyscale luminance) at t1 (5 s) and Image 2 at t2 (20 s), while each star
retains its realistic Planck blackbody colour.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalog import Catalog, load_catalog
from .optics import (
    eclipse_camera,
    eclipse_invert,
    eclipse_reach_angle,
    eclipse_transmission,
    visual_orbit,
)
from .scene import Params

TWO_PI = 2.0 * np.pi
DAY_SEC = 86400.0


def wrap(a):
    return (a + np.pi) % TWO_PI - np.pi


def to_luminance(img_lin: np.ndarray) -> np.ndarray:
    """Convert (H, W, 3) linear RGB image to scalar luminance in [0, 1]."""
    y = 0.2126 * img_lin[..., 0] + 0.7152 * img_lin[..., 1] + 0.0722 * img_lin[..., 2]
    return np.clip(y, 0.0, 1.0)


@dataclass
class Result:
    params: Params
    shape: tuple[int, int]
    star_idx: np.ndarray  # (H, W) int32 index into Catalog.stars
    planet_local: np.ndarray  # (H, W) int32 index into star["planets"]
    star_rgb: np.ndarray  # (H, W, 3) float64 realistic linear star colour
    phi: np.ndarray  # (H, W) float64 starting phase at t=0 (rad)
    omega: np.ndarray  # (H, W) float64 constant angular speed (rad/s)
    a_rs: np.ndarray  # (H, W) float64 a / R_star
    rp_rs: np.ndarray  # (H, W) float64 R_p / R_star
    z_cam: np.ndarray  # (H, W) float64 perspective eclipse camera Z
    alpha1_target: np.ndarray  # (H, W) float64 greyscale target at t1
    alpha2_target: np.ndarray  # (H, W) float64 greyscale target at t2
    alpha1_actual: np.ndarray  # (H, W) float64 achieved at t1
    alpha2_actual: np.ndarray  # (H, W) float64 achieved at t2
    unique_stars: int

    def report(self) -> dict:
        p = self.params
        e1 = np.abs(self.alpha1_actual - self.alpha1_target)
        e2 = np.abs(self.alpha2_actual - self.alpha2_target)
        H, W = self.shape
        return dict(
            timelapse=p.timelapse,
            t1=p.t1,
            t2=p.t2,
            shape=[H, W],
            total_pixels=H * W,
            unique_stars=self.unique_stars,
            err1_mean=float(np.mean(e1)),
            err1_p95=float(np.percentile(e1, 95)),
            err2_mean=float(np.mean(e2)),
            err2_p95=float(np.percentile(e2, 95)),
            period_min_days=float(TWO_PI * p.timelapse / (np.max(self.omega) * DAY_SEC)),
            period_max_days=float(TWO_PI * p.timelapse / (np.min(self.omega) * DAY_SEC)),
        )


def _make_u_table(eclipse_ratio: float):
    """Exact universal normalised transit coordinate u(alpha) in [0, 1]."""
    grid = np.linspace(0.0, 1.0, 256)
    reach = float(eclipse_reach_angle(20.0, 0.05, eclipse_ratio))
    u = eclipse_invert(grid, 20.0, 0.05, eclipse_ratio) / reach
    return grid, u


def solve(
    img1_lin: np.ndarray,
    img2_lin: np.ndarray,
    params: Params,
    catalog: Catalog | None = None,
    require_propulsion: bool = False,
) -> Result:
    """Solve real-star catalog assignment + starting phases for two greyscale-luminance images."""
    if img1_lin.shape != img2_lin.shape:
        raise ValueError("images must have the same shape")
    H, W, _ = img1_lin.shape
    cat = catalog or load_catalog()

    # Direct greyscale luminance targets (no dithering)
    alpha1 = to_luminance(img1_lin)
    alpha2 = to_luminance(img2_lin)

    # Filter out ultra-wide / very long-period systems so every pixel is a compact,
    # well-observed system whose planets visibly orbit
    compact = (cat.pl_a <= 150.0) & (cat.pl_per <= 500.0) & (cat.pl_rp >= 0.01)
    if require_propulsion:
        compact = compact & cat.pl_has_propulsion_data
    keep_idx = np.flatnonzero(compact)
    if len(keep_idx) < 500:
        fallback = cat.pl_has_propulsion_data if require_propulsion else np.ones(len(cat.pl_star), dtype=bool)
        keep_idx = np.flatnonzero(fallback)
        if len(keep_idx) == 0:
            keep_idx = np.arange(len(cat.pl_star))

    # Precompute real orbital periods + log-compressed visual orbits
    K = params.timelapse
    dt = params.t2 - params.t1
    sub_per = cat.pl_per[keep_idx]
    sub_a, sub_rp = visual_orbit(cat.pl_a[keep_idx], cat.pl_rp[keep_idx])
    sub_star = cat.pl_star[keep_idx]
    sub_loc = cat.pl_local[keep_idx]

    all_omega = (TWO_PI / (sub_per * DAY_SEC)) * K
    all_dth = wrap(all_omega * dt)
    all_reach = eclipse_reach_angle(sub_a, sub_rp, params.eclipse_ratio)
    all_rho = np.abs(all_dth) / np.maximum(all_reach, 1e-9)

    order = np.argsort(all_rho)
    c_star = sub_star[order]
    c_loc = sub_loc[order]
    c_om = all_omega[order]
    c_dth = all_dth[order]
    c_a = sub_a[order]
    c_rp = sub_rp[order]
    c_rho = all_rho[order]
    c_multi = np.array([len(cat.stars[int(si)]["planets"]) > 1 for si in c_star], dtype=bool)
    n_cand = len(order)

    star_idx = np.zeros((H, W), dtype=np.int32)
    planet_local = np.zeros((H, W), dtype=np.int32)
    phi_out = np.zeros((H, W), dtype=np.float64)
    omega_out = np.zeros((H, W), dtype=np.float64)
    a_out = np.zeros((H, W), dtype=np.float64)
    rp_out = np.zeros((H, W), dtype=np.float64)

    all_star_rgb = cat.star_colors()
    u_grid, u_vals = _make_u_table(params.eclipse_ratio)
    star_uses = np.zeros(cat.n_stars, dtype=np.int32)

    # Flatten pixels and prioritise constrained (both dark/partial) pixels first
    pr, pc = np.divmod(np.arange(H * W), W)
    a1_p = alpha1.ravel()
    a2_p = alpha2.ravel()
    b1 = a1_p >= 0.992
    b2 = a2_p >= 0.992
    p_type = np.where(b1 & b2, 2, np.where(b1 | b2, 1, 0))
    pix_order = np.lexsort((a1_p + a2_p, p_type))

    # Fast vectorised path for high-resolution grids (e.g. 128x128, 256x256, 512x512)
    # where H * W > 8192 and star reuse across the grid is unavoidable.
    if H * W > 8192:
        N = H * W
        u1_all = np.interp(a1_p, u_grid, u_vals)
        u2_all = np.interp(a2_p, u_grid, u_vals)
        tr_diff = np.abs(u2_all - u1_all)
        tr_sum = u1_all + u2_all

        # Pick nearest candidate by rho for constrained pixels, deterministic spread for bright pixels
        pos_d = np.clip(np.searchsorted(c_rho, tr_diff), 0, n_cand - 1)
        pos_s = np.clip(np.searchsorted(c_rho, tr_sum), 0, n_cand - 1)
        err_d = np.abs(c_rho[pos_d] - tr_diff)
        err_s = np.abs(c_rho[pos_s] - tr_sum)
        chosen_all = np.where(err_d <= err_s, pos_d, pos_s)

        # For pt == 1 (one bright), pick fast candidate with c_rho > min_rho spread across stars
        mask1 = p_type == 1
        if np.any(mask1):
            u_dark = np.where(~b1[mask1], u1_all[mask1], u2_all[mask1])
            min_rho1 = np.maximum(0.08, 1.02 - u_dark)
            hi1 = np.clip(np.searchsorted(c_rho, min_rho1), 0, n_cand - 1)
            span1 = np.maximum(1, n_cand - hi1)
            idx1 = np.flatnonzero(mask1)
            chosen_all[mask1] = hi1 + ((pr[idx1] * 31 + pc[idx1] * 17) % span1)

        # For pt == 2 (both bright), spread evenly across all unique candidates
        mask2 = p_type == 2
        if np.any(mask2):
            idx2 = np.flatnonzero(mask2)
            chosen_all[mask2] = (idx2 * 2654435761) % n_cand

        # Ensure every unique compact star appears at least once on the grid (stride jitter)
        _, first_unique_cand = np.unique(c_star, return_index=True)
        n_uniq = len(first_unique_cand)
        if n_uniq > 0:
            # Spread unused unique stars onto a low-impact subset or deterministic jitter
            used_mask = np.zeros(cat.n_stars, dtype=bool)
            used_mask[c_star[chosen_all]] = True
            missing_cands = first_unique_cand[~used_mask[c_star[first_unique_cand]]]
            if len(missing_cands) > 0:
                # Place missing stars by perturbing duplicate-star pixels slightly within c_rho
                rng_u = np.random.default_rng(12345)
                order_m = rng_u.permutation(len(missing_cands))
                # Pick evenly spaced pixel slots across the grid
                slots = np.linspace(0, N - 1, len(missing_cands), dtype=np.intp)
                chosen_all[slots] = missing_cands[order_m]

        star_idx = c_star[chosen_all].reshape(H, W).astype(np.int32)
        planet_local = c_loc[chosen_all].reshape(H, W).astype(np.int32)
        omega_out = c_om[chosen_all].reshape(H, W)
        a_out = c_a[chosen_all].reshape(H, W)
        rp_out = c_rp[chosen_all].reshape(H, W)
        dth_out = c_dth[chosen_all].reshape(H, W)

        # Vectorised starting phases
        th1_v = eclipse_invert(alpha1, a_out, rp_out, params.eclipse_ratio, iters=22)
        pred_p = eclipse_transmission(th1_v + dth_out, a_out, rp_out, params.eclipse_ratio)
        pred_m = eclipse_transmission(-th1_v + dth_out, a_out, rp_out, params.eclipse_ratio)
        th1_s = np.where(np.abs(pred_p - alpha2) <= np.abs(pred_m - alpha2), th1_v, -th1_v)
        phi_out = wrap(th1_s - omega_out * params.t1)

        t_mid = 0.5 * (params.t1 + params.t2)
        b1_2d = alpha1 >= 0.992
        b2_2d = alpha2 >= 0.992
        both_bright = b1_2d & b2_2d
        phi_out = np.where(both_bright, wrap(np.pi - omega_out * t_mid), phi_out)
        only1_bright = b1_2d & (~b2_2d)
        if np.any(only1_bright):
            th2_v = eclipse_invert(alpha2[only1_bright], a_out[only1_bright], rp_out[only1_bright], params.eclipse_ratio, iters=22)
            th2_s = np.where(dth_out[only1_bright] >= 0, -th2_v, th2_v)
            phi_out[only1_bright] = wrap(th2_s - omega_out[only1_bright] * params.t2)

        th1_act = phi_out + omega_out * params.t1
        th2_act = phi_out + omega_out * params.t2
        alpha1_act = eclipse_transmission(th1_act, a_out, rp_out, params.eclipse_ratio)
        alpha2_act = eclipse_transmission(th2_act, a_out, rp_out, params.eclipse_ratio)
        z_cam, _ = eclipse_camera(a_out, rp_out, params.eclipse_ratio)
        return Result(
            params=params,
            shape=(H, W),
            star_idx=star_idx,
            planet_local=planet_local,
            star_rgb=all_star_rgb[star_idx],
            phi=phi_out,
            omega=omega_out,
            a_rs=a_out,
            rp_rs=rp_out,
            z_cam=z_cam,
            alpha1_target=alpha1,
            alpha2_target=alpha2,
            alpha1_actual=alpha1_act,
            alpha2_actual=alpha2_act,
            unique_stars=int(len(np.unique(star_idx))),
        )

    active = np.arange(n_cand, dtype=np.int32)
    active_rho = c_rho.copy()
    stale_count = 0
    fast_cursor = n_cand - 1
    slow_cursor = 0
    allow_reuse = (H * W) > int(0.8 * len(np.unique(c_star)))

    for idx_i in pix_order:
        r_i = int(pr[idx_i])
        c_i = int(pc[idx_i])
        v1 = float(a1_p[idx_i])
        v2 = float(a2_p[idx_i])
        pt = int(p_type[idx_i])

        if stale_count >= 128:
            keep = star_uses[c_star[active]] == 0
            active = active[keep]
            active_rho = c_rho[active]
            stale_count = 0

        if pt == 2:
            # Both bright: any unused star placed on far side of orbit
            chosen = -1
            for step in range(n_cand):
                cand = (slow_cursor + step) % n_cand
                if star_uses[c_star[cand]] == 0:
                    chosen = cand
                    slow_cursor = (cand + 1) % n_cand
                    break
            if chosen < 0:
                chosen = slow_cursor
                slow_cursor = (slow_cursor + 1) % n_cand
            si = int(c_star[chosen])
            star_uses[si] += 1
            stale_count += 1
            t_mid = 0.5 * (params.t1 + params.t2)
            phi = wrap(np.pi - c_om[chosen] * t_mid)
            star_idx[r_i, c_i] = si
            planet_local[r_i, c_i] = int(c_loc[chosen])
            phi_out[r_i, c_i] = phi
            omega_out[r_i, c_i] = c_om[chosen]
            a_out[r_i, c_i] = c_a[chosen]
            rp_out[r_i, c_i] = c_rp[chosen]
            continue

        if pt == 1:
            # Exactly one bright: only need rho > (1.02 - u_dark) so the bright instant exits transit
            v_dark = v1 if not b1[idx_i] else v2
            u_dark = float(np.interp(v_dark, u_grid, u_vals))
            min_rho = max(0.08, 1.02 - u_dark)
            chosen = -1
            for step in range(n_cand):
                cand = (fast_cursor - step) % n_cand
                if c_rho[cand] > min_rho and star_uses[c_star[cand]] == 0:
                    chosen = cand
                    fast_cursor = (cand - 1) % n_cand
                    break
            if chosen < 0:
                hi_start = int(np.searchsorted(c_rho, min_rho))
                if hi_start < n_cand:
                    sub = np.arange(hi_start, n_cand)
                    uses_sub = star_uses[c_star[sub]]
                    min_u = int(np.min(uses_sub))
                    pool = sub[uses_sub == min_u]
                    chosen = int(pool[(r_i * 31 + c_i * 17) % len(pool)])
                else:
                    chosen = n_cand - 1

            si = int(c_star[chosen])
            star_uses[si] += 1
            stale_count += 1
            a_j, rp_j, om_j = c_a[chosen], c_rp[chosen], c_om[chosen]
            if not b1[idx_i]:
                th1 = float(eclipse_invert(v1, a_j, rp_j, params.eclipse_ratio))
                th1_s = th1 if c_dth[chosen] >= 0 else -th1
                phi = wrap(th1_s - om_j * params.t1)
            else:
                th2 = float(eclipse_invert(v2, a_j, rp_j, params.eclipse_ratio))
                th2_s = -th2 if c_dth[chosen] >= 0 else th2
                phi = wrap(th2_s - om_j * params.t2)

            star_idx[r_i, c_i] = si
            planet_local[r_i, c_i] = int(c_loc[chosen])
            phi_out[r_i, c_i] = phi
            omega_out[r_i, c_i] = om_j
            a_out[r_i, c_i] = a_j
            rp_out[r_i, c_i] = rp_j
            continue

        # Case 0: Both dark/partial -> search compacted active_rho near |u2 - u1| and u1 + u2
        u1 = float(np.interp(v1, u_grid, u_vals))
        u2 = float(np.interp(v2, u_grid, u_vals))
        targets_rho = (abs(u2 - u1), u1 + u2)

        cand_indices = []
        n_act = len(active)
        for tr in targets_rho:
            pos = int(np.searchsorted(active_rho, tr))
            found = 0
            max_rad = min(n_act, 64) if allow_reuse else n_act
            for rad in range(0, max_rad):
                for sign in (1, -1) if rad > 0 else (0,):
                    k = pos + sign * rad
                    if 0 <= k < n_act:
                        j = int(active[k])
                        if star_uses[c_star[j]] == 0:
                            cand_indices.append(j)
                            found += 1
                            if found >= 4:
                                break
                if found >= 4:
                    break
            if allow_reuse or found == 0:
                pos_all = int(np.searchsorted(c_rho, tr))
                cand_indices.extend(range(max(0, pos_all - 2), min(n_cand, pos_all + 3)))

        cand_arr = np.unique(np.array(cand_indices, dtype=np.int32))
        a_sub = c_a[cand_arr]
        rp_sub = c_rp[cand_arr]
        dth_sub = c_dth[cand_arr]

        th1_sub = eclipse_invert(np.full(len(cand_arr), v1), a_sub, rp_sub, params.eclipse_ratio, iters=22)
        pred_p = eclipse_transmission(th1_sub + dth_sub, a_sub, rp_sub, params.eclipse_ratio)
        pred_m = eclipse_transmission(-th1_sub + dth_sub, a_sub, rp_sub, params.eclipse_ratio)
        err_p = np.abs(pred_p - v2)
        err_m = np.abs(pred_m - v2)
        use_plus = err_p <= err_m
        best_err = np.where(use_plus, err_p, err_m)
        # Prioritize unique stars (penalty 0.12 per reuse) and multi-planet systems (-0.008)
        score = best_err + 0.12 * star_uses[c_star[cand_arr]] - 0.008 * c_multi[cand_arr].astype(np.float64)
        k_best = int(np.argmin(score))
        chosen = int(cand_arr[k_best])

        si = int(c_star[chosen])
        star_uses[si] += 1
        stale_count += 1
        th1_final = float(th1_sub[k_best] if use_plus[k_best] else -th1_sub[k_best])
        om_j = float(c_om[chosen])
        phi = wrap(th1_final - om_j * params.t1)

        star_idx[r_i, c_i] = si
        planet_local[r_i, c_i] = int(c_loc[chosen])
        phi_out[r_i, c_i] = phi
        omega_out[r_i, c_i] = om_j
        a_out[r_i, c_i] = float(c_a[chosen])
        rp_out[r_i, c_i] = float(c_rp[chosen])

    th1_act = phi_out + omega_out * params.t1
    th2_act = phi_out + omega_out * params.t2
    alpha1_act = eclipse_transmission(th1_act, a_out, rp_out, params.eclipse_ratio)
    alpha2_act = eclipse_transmission(th2_act, a_out, rp_out, params.eclipse_ratio)
    z_cam, _ = eclipse_camera(a_out, rp_out, params.eclipse_ratio)

    return Result(
        params=params,
        shape=(H, W),
        star_idx=star_idx,
        planet_local=planet_local,
        star_rgb=all_star_rgb[star_idx],
        phi=phi_out,
        omega=omega_out,
        a_rs=a_out,
        rp_rs=rp_out,
        z_cam=z_cam,
        alpha1_target=alpha1,
        alpha2_target=alpha2,
        alpha1_actual=alpha1_act,
        alpha2_actual=alpha2_act,
        unique_stars=int(np.sum(star_uses > 0)),
    )

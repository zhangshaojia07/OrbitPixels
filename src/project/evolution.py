"""Vectorised inverse optics + physically constrained satellite propulsion & TTV epoch solver.

Supports:
  - 'thruster': NASA NEXT-C variable-mass gridded ion thruster observation satellites.
  - 'solar_sail': NASA ACS3 reference-calibrated solar sail observation satellites.
  - 'kepler_ttv': Legacy Kepler TTV frequency-extrapolation mode (preserved for tests).

In propulsion modes, real planetary orbital periods remain strictly unchanged.
Each transition's physical timelapse duration emerges directly from the selected
propulsion model's capabilities and the accumulated relative phase required to
form the next image.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .lanes import radius
from .profile import Epoch, TAU, exprel
from .propulsion import (
    ALPHA_OPT_RAD,
    AU_M,
    C_LIGHT,
    DAY_SEC,
    G0_SI,
    L_SUN_W,
    YEAR_SEC,
    d_log1prel,
    log1prel,
    sail_advance,
    sail_angle_from_ratio,
    sail_k_max,
    satellite_orbit_bounds,
    select_thruster_operating_point,
    thruster_advance,
)
from .scene import Params


@dataclass
class Result:
    params: Params
    shape: tuple[int, int]
    R0: np.ndarray
    epochs: list[Epoch]
    timeline: list[dict]
    formation_times: list[float]
    targets: list[np.ndarray]
    lo: np.ndarray
    scale: float
    solve_seconds: float = 0.0
    propulsion_summary: dict = field(default_factory=dict)

    @property
    def duration(self):
        return self.timeline[-1]['end']

    @property
    def initial_omega(self):
        return self.epochs[0].omega


# ---------------------------------------------------------------------------
# Shared timeline pacing helper
# ---------------------------------------------------------------------------

def _step_durations(params: Params, j: int) -> tuple[float, float, float]:
    """Screen durations (transition, reveal, hold) for image index j.

    When params.direct_video is True (e.g. simulator video renders), skips the
    slow accelerating intro and plays directly from frame 0 at params.video_fps.
    Otherwise, Image 0 and Image 1 use full durations and subsequent images
    accelerate geometrically until reaching smooth playback at params.video_fps.
    """
    frame_dt = 1.0 / params.video_fps
    if params.direct_video:
        if j == 0:
            return 0.0, frame_dt, 0.0
        return 0.5 * frame_dt, 0.5 * frame_dt, 0.0
    if j <= 1:
        return params.transition, params.reveal, params.hold
    scale = params.accel_decay ** (j - 1)
    raw_trans = params.transition * scale
    raw_rev = params.reveal * scale
    raw_hold = params.hold * scale
    if raw_trans + raw_rev + raw_hold <= frame_dt * 1.15:
        return 0.5 * frame_dt, 0.5 * frame_dt, 0.0
    hold_d = raw_hold if raw_hold >= 0.06 else 0.0
    motion_total = max(raw_trans + raw_rev, frame_dt)
    trans_frac = params.transition / (params.transition + params.reveal)
    return motion_total * trans_frac, motion_total * (1.0 - trans_frac), hold_d


# ---------------------------------------------------------------------------
# Physically constrained satellite propulsion solver
# ---------------------------------------------------------------------------

def _initial_satellite_orbits(
    alpha0: np.ndarray,
    omega_p: np.ndarray,
    mu: np.ndarray,
    r_min: np.ndarray,
    r_max: np.ndarray,
    omega_s_min: np.ndarray,
    omega_s_max: np.ndarray,
    reveal_s: float,
) -> tuple[np.ndarray, float]:
    """Solve initial satellite frequencies omega_s0 inside [omega_s_min, omega_s_max]
    keeping real planetary frequencies omega_p strictly fixed.

    Returns (omega_s0_rad_s, first_reveal_duration_s).
    """
    # Common image-0 formation time must be long enough that every channel's allowed
    # satellite orbital frequency band spans at least one complete 2*pi relative cycle.
    band = np.maximum(omega_s_max - omega_s_min, 1e-18)
    min_t0 = float(np.max(TAU / band)) * 1.05
    t0_s = max(float(reveal_s), min_t0)

    # Nominal observation orbit comfortably inside [r_min, r_max] so both prograde
    # and retrograde manoeuvres have ample orbital-radius headroom.
    r_nom = np.sqrt(r_min * np.minimum(r_max, 4.0 * r_min))
    w_nom = np.clip(np.sqrt(mu / (r_nom ** 3)), omega_s_min * 1.15, omega_s_max * 0.85)

    best_cost = np.full_like(alpha0, np.inf)
    best_ws = w_nom.copy()
    w_app_nom = omega_p - w_nom

    for sign in (1.0, -1.0):
        angle = sign * alpha0
        nearest = np.rint((w_app_nom * t0_s - angle) / TAU)
        for step in (-2, -1, 0, 1, 2):
            w_app = (angle + TAU * (nearest + step)) / t0_s
            w_s = omega_p - w_app
            valid = (w_s >= omega_s_min) & (w_s <= omega_s_max) & (w_app > 0.0)
            cost = np.where(valid, np.abs(w_s / w_nom - 1.0), np.inf)
            take = cost < best_cost
            best_ws = np.where(take, w_s, best_ws)
            best_cost = np.minimum(cost, best_cost)

    # Fallback clamp if any extreme pixel wasn't covered by +-2 steps
    if not np.all(np.isfinite(best_cost)):
        bad = ~np.isfinite(best_cost)
        w_mid = 0.5 * (omega_s_min[bad] + omega_s_max[bad])
        w_app_m = omega_p[bad] - w_mid
        k_lo = np.ceil(((omega_p[bad] - omega_s_max[bad]) * t0_s - alpha0[bad]) / TAU)
        w_app_fix = (alpha0[bad] + TAU * k_lo) / t0_s
        w_s_fix = np.clip(omega_p[bad] - w_app_fix, omega_s_min[bad], omega_s_max[bad])
        best_ws[bad] = w_s_fix

    return best_ws, t0_s


def _solve_sail_slab(
    w0: np.ndarray,
    b_lo: np.ndarray,
    b_hi: np.ndarray,
    residual: np.ndarray,
    tau: float,
    reveal_s: float,
) -> np.ndarray:
    """Solve exact sail parameter b in [b_lo, b_hi] with active-set safeguarded Newton."""
    shape = w0.shape
    w0_f = w0.ravel()
    lo = b_lo.ravel().copy()
    hi = b_hi.ravel().copy()
    res_f = residual.ravel()

    slope0 = np.maximum(w0_f * w0_f * tau * (0.5 * tau + reveal_s), 1e-30)
    b = np.clip(res_f / slope0, lo, hi)
    wt = w0_f * tau
    active = np.ones(w0_f.shape, dtype=bool)

    for _ in range(24):
        if not np.any(active):
            break
        idx = np.flatnonzero(active)
        wi = w0_f[idx]
        wti = wt[idx]
        bi = b[idx]
        x = np.maximum(bi * wti, -1.0 + 1e-12)
        inv1x = 1.0 / (1.0 + x)
        shift = wti * (1.0 - log1prel(x)) + wi * reveal_s * (1.0 - inv1x)
        f = shift - res_f[idx]
        below = f < 0.0
        lo[idx] = np.where(below, np.maximum(lo[idx], bi), lo[idx])
        hi[idx] = np.where(below, hi[idx], np.minimum(hi[idx], bi))
        done = (np.abs(f) <= 1e-9) | ((hi[idx] - lo[idx]) <= 1e-13 * np.maximum(np.abs(bi), 1e-12))
        df = wti * wti * (-d_log1prel(x)) + wi * reveal_s * wti * (inv1x * inv1x)
        b_new = bi - f / np.maximum(df, 1e-30)
        in_bracket = (b_new > lo[idx]) & (b_new < hi[idx])
        b[idx] = np.where(done, bi, np.where(in_bracket, b_new, 0.5 * (lo[idx] + hi[idx])))
        active[idx[done]] = False
    return b.reshape(shape)


def _solve_thruster_slab(
    w0: np.ndarray,
    mu: np.ndarray,
    m0: np.ndarray,
    sig_lo: np.ndarray,
    sig_hi: np.ndarray,
    residual: np.ndarray,
    thrust_n: float,
    v_exhaust: float,
    dur_s: float,
    reveal_s: float,
) -> np.ndarray:
    """Solve exact signed burn duration sigma in [sig_lo, sig_hi] with active-set Newton."""
    shape = w0.shape
    w0_f = w0.ravel()
    mu_f = mu.ravel()
    m0_f = m0.ravel()
    lo = sig_lo.ravel().copy()
    hi = sig_hi.ravel().copy()
    res_f = residual.ravel()

    v0 = np.cbrt(mu_f * w0_f)
    slope0 = np.maximum((3.0 * v0 * v0 * thrust_n / (mu_f * m0_f)) * (dur_s + reveal_s), 1e-30)
    sig = np.clip(res_f / slope0, lo, hi)
    active = np.ones(w0_f.shape, dtype=bool)

    for _ in range(20):
        if not np.any(active):
            break
        idx = np.flatnonzero(active)
        wi = w0_f[idx]
        mui = mu_f[idx]
        m0i = m0_f[idx]
        si = sig[idx]
        tau = np.minimum(np.abs(si), dur_s)
        dth_burn, w1, m1 = thruster_advance(wi, mui, m0i, thrust_n, v_exhaust, si, tau)
        # Cancellation-free shift: (wi*tau - dth_burn) + (wi - w1)*(dur_s - tau + reveal_s)
        coast_plus_rev = np.maximum(dur_s - tau, 0.0) + reveal_s
        shift = (wi * tau - dth_burn) + (wi - w1) * coast_plus_rev
        f = shift - res_f[idx]
        below = f < 0.0
        lo[idx] = np.where(below, np.maximum(lo[idx], si), lo[idx])
        hi[idx] = np.where(below, hi[idx], np.minimum(hi[idx], si))
        done = (np.abs(f) <= 1e-9) | ((hi[idx] - lo[idx]) <= 1e-11 * np.maximum(np.abs(si), 1.0))
        v1 = np.cbrt(mui * w1)
        lever = np.maximum(coast_plus_rev, 1e-9)
        df = np.maximum((3.0 * v1 * v1 * thrust_n / np.maximum(mui * m1, 1e-30)) * lever, 1e-30)
        sig_new = si - f / df
        in_bracket = (sig_new > lo[idx]) & (sig_new < hi[idx])
        sig[idx] = np.where(done, si, np.where(in_bracket, sig_new, 0.5 * (lo[idx] + hi[idx])))
        active[idx[done]] = False
    return sig.reshape(shape)


def _wrap_residual_in_span(
    theta_goal: np.ndarray,
    natural: np.ndarray,
    neg_span: np.ndarray,
    pos_span: np.ndarray,
) -> np.ndarray:
    """Choose the minimum-|shift| target residual congruent to (theta_goal - natural) mod 2*pi
    that lies inside the physically reachable interval [-neg_span, +pos_span].

    When a satellite is near r_min or r_max, one side shrinks while the opposite side
    remains large; wrapping into [-neg_span, +pos_span] naturally steers away from walls.
    """
    r0 = (theta_goal - natural + np.pi) % TAU - np.pi  # in [-pi, +pi]
    # Try r0, r0 + 2*pi, r0 - 2*pi (and general k for asymmetric spans)
    in0 = (r0 >= -neg_span) & (r0 <= pos_span)
    rp = r0 + TAU
    rm = r0 - TAU
    inp = (rp >= -neg_span) & (rp <= pos_span)
    inm = (rm >= -neg_span) & (rm <= pos_span)
    out = np.where(in0, r0, np.where(inp, rp, np.where(inm, rm, np.clip(r0, -neg_span, pos_span))))
    return out


def _solve_sail_transition(
    alpha_target: np.ndarray,
    phase: np.ndarray,
    omega_p: np.ndarray,
    omega_s: np.ndarray,
    omega_s_min: np.ndarray,
    omega_s_max: np.ndarray,
    mu: np.ndarray,
    l_star_lsun: np.ndarray,
    k_max: np.ndarray,
    reveal_s: float,
    params: Params,
    pool: ThreadPoolExecutor | None,
) -> tuple[float, float, np.ndarray, dict]:
    """Compute minimum shared physical duration D (s) and exact sail parameter b per pixel."""
    prev_angle = (phase + np.pi) % TAU - np.pi
    sign = np.where(np.abs(alpha_target - prev_angle) <= np.abs(-alpha_target - prev_angle), 1.0, -1.0)
    theta_goal = sign * alpha_target

    b_max = (3.0 * k_max) / np.maximum(mu, 1.0)
    if float(np.min(b_max)) <= 1e-30:
        return (
            reveal_s,
            0.0,
            np.zeros_like(omega_s),
            dict(feasible=False, reason="Zero solar sail acceleration (zero sail area or stellar luminosity)"),
        )

    slew_full = (ALPHA_OPT_RAD / math.radians(params.sail_turn_rate_deg_s)) if params.sail_turn_rate_deg_s > 0 else 0.0

    def headroom_subset(D: float, ws, ws_min, ws_max, bm):
        slew = min(slew_full, 0.1 * D)
        tau = max(D - slew, 1e-9)
        wt = ws * tau
        b_lo = np.maximum(-bm, (ws / ws_max - 1.0) / wt)
        b_hi = np.minimum(bm, (ws / ws_min - 1.0) / wt)
        b_lo = np.minimum(np.maximum(b_lo, -0.99 / wt), 0.0)
        b_hi = np.maximum(b_hi, 0.0)
        dth_hi, w_hi = sail_advance(ws, b_hi, D, slew)
        dth_lo, w_lo = sail_advance(ws, b_lo, D, slew)
        base = ws * (D + reveal_s)
        pos_span = np.maximum(base - (dth_hi + w_hi * reveal_s), 0.0)
        neg_span = np.maximum((dth_lo + w_lo * reveal_s) - base, 0.0)
        # Total reachable interval width pos_span + neg_span >= 2*pi covers every angle mod 2*pi
        return float(np.min(pos_span + neg_span)), b_lo, b_hi, slew, neg_span, pos_span

    bw2 = np.maximum(b_max * omega_s * omega_s, 1e-30)
    d_est_arr = -reveal_s + np.sqrt(reveal_s * reveal_s + 2.0 * np.pi / bw2)
    ws_f = omega_s.ravel()
    wmin_f = omega_s_min.ravel()
    wmax_f = omega_s_max.ravel()
    bm_f = b_max.ravel()
    if ws_f.size > 256:
        rad_margin = np.minimum(ws_f / np.maximum(wmin_f, 1e-30) - 1.0, 1.0 - ws_f / np.maximum(wmax_f, 1e-30))
        top_a = np.argpartition(d_est_arr.ravel(), -128)[-128:]
        top_r = np.argpartition(rad_margin, 128)[:128]
        sub = np.unique(np.concatenate([top_a, top_r]))
    else:
        sub = np.arange(ws_f.size)

    d_est = float(np.max(d_est_arr))
    d_lo = max(1.0, 0.25 * d_est)
    d_hi = max(60.0, 1.25 * d_est)
    req_span = TAU + 1e-3
    feasible = True

    for _ in range(40):
        hr, *_ = headroom_subset(d_hi, ws_f[sub], wmin_f[sub], wmax_f[sub], bm_f[sub])
        if hr >= req_span:
            break
        d_hi *= 2.0
        if d_hi > 1e14:
            feasible = False
            break

    if feasible:
        hr_lo, *_ = headroom_subset(d_lo, ws_f[sub], wmin_f[sub], wmax_f[sub], bm_f[sub])
        if hr_lo >= req_span:
            d_hi = d_lo
            d_lo = max(1.0, d_lo * 0.1)
        for _ in range(18):
            mid = 0.5 * (d_lo + d_hi)
            hr_m, *_ = headroom_subset(mid, ws_f[sub], wmin_f[sub], wmax_f[sub], bm_f[sub])
            if hr_m >= req_span:
                d_hi = mid
            else:
                d_lo = mid
        for _ in range(12):
            hr_all, b_lo, b_hi, slew, neg_span, pos_span = headroom_subset(d_hi, omega_s, omega_s_min, omega_s_max, b_max)
            if hr_all >= req_span:
                break
            d_hi *= 1.25
    else:
        _, b_lo, b_hi, slew, neg_span, pos_span = headroom_subset(d_hi, omega_s, omega_s_min, omega_s_max, b_max)

    D = d_hi
    tau = max(D - slew, 1e-9)

    natural = np.remainder(phase + (omega_p - omega_s) * (D + reveal_s), TAU)
    residual = _wrap_residual_in_span(theta_goal, natural, neg_span, pos_span)

    # Solve per-pixel b (parallelised over slabs for large grids)
    H = omega_s.shape[0]
    if pool is not None and omega_s.size >= 16384:
        n_chunks = min(H, max(4, (os.cpu_count() or 4) * 2))
        splits = np.array_split(np.arange(H), n_chunks)
        futs = [
            pool.submit(
                _solve_sail_slab,
                omega_s[s], b_lo[s], b_hi[s], residual[s], tau, reveal_s,
            )
            for s in splits if len(s) > 0
        ]
        b_sol = np.vstack([f.result() for f in futs])
    else:
        b_sol = _solve_sail_slab(omega_s, b_lo, b_hi, residual, tau, reveal_s)

    # Compute rich Solar Sail telemetry
    ratio = np.clip(b_sol / np.maximum(b_max, 1e-30), -1.0, 1.0)
    angles_deg = np.degrees(sail_angle_from_ratio(ratio))
    _, w_end = sail_advance(omega_s, b_sol, D, slew)
    r_start = np.cbrt(mu / (omega_s * omega_s))
    r_end = np.cbrt(mu / (w_end * w_end))
    dr_km = (r_end - r_start) / 1000.0
    dw_pct = (w_end / omega_s - 1.0) * 100.0
    srp_pa = (l_star_lsun * L_SUN_W) / (4.0 * np.pi * r_start * r_start * C_LIGHT)
    k_used = b_sol * mu / 3.0
    a_tan = k_used / (r_start * r_start)
    manoeuvring = np.abs(angles_deg) > 1e-4

    bn_flat = int(np.argmax(np.abs(ratio)))
    telemetry = dict(
        propulsion_mode="solar_sail",
        feasible=feasible,
        duration_s=float(D),
        duration_days=float(D / DAY_SEC),
        duration_years=float(D / YEAR_SEC),
        slew_s=float(slew),
        manoeuvring_count=int(np.sum(manoeuvring)),
        total_satellites=int(omega_s.size),
        max_delta_omega_sat_pct=float(np.max(np.abs(dw_pct))),
        mean_delta_omega_sat_pct=float(np.mean(np.abs(dw_pct))),
        max_sail_angle_deg=float(np.max(np.abs(angles_deg))),
        mean_sail_angle_deg=float(np.mean(np.abs(angles_deg))),
        mean_srp_upa=float(np.mean(srp_pa) * 1e6),
        max_a_tan_mm_s2=float(np.max(np.abs(a_tan)) * 1e3),
        mean_a_tan_mm_s2=float(np.mean(np.abs(a_tan)) * 1e3),
        max_dr_km=float(np.max(np.abs(dr_km))),
        bottleneck_pixel=bn_flat,
    )
    return float(D), float(slew), b_sol, telemetry


def _solve_thruster_transition(
    alpha_target: np.ndarray,
    phase: np.ndarray,
    omega_p: np.ndarray,
    omega_s: np.ndarray,
    omega_s_min: np.ndarray,
    omega_s_max: np.ndarray,
    mu: np.ndarray,
    mass_cur: np.ndarray,
    impulse_used: np.ndarray,
    reveal_s: float,
    params: Params,
    remaining_transitions: int,
    pool: ThreadPoolExecutor | None,
) -> tuple[float, float, float, np.ndarray, dict]:
    """Compute minimum shared physical duration D (s) and signed burn duration sigma per pixel."""
    prev_angle = (phase + np.pi) % TAU - np.pi
    sign = np.where(np.abs(alpha_target - prev_angle) <= np.abs(-alpha_target - prev_angle), 1.0, -1.0)
    theta_goal = sign * alpha_target

    op = select_thruster_operating_point(
        params.thruster_avail_power_kw,
        params.thruster_max_n,
        params.thruster_isp_s,
        params.thruster_power_kw,
    )
    v_exhaust = G0_SI * op.isp_s

    if not op.feasible or op.thrust_n <= 0.0:
        return (
            reveal_s,
            0.0,
            v_exhaust,
            np.zeros_like(omega_s),
            dict(
                propulsion_mode="thruster",
                feasible=False,
                reason=op.label,
                operating_point=op.label,
                thrust_n=0.0,
                power_kw=op.power_kw,
                duration_s=float(reveal_s),
                duration_days=float(reveal_s / DAY_SEC),
                duration_years=float(reveal_s / YEAR_SEC),
            ),
        )

    F = op.thrust_n
    mdot = F / v_exhaust
    m_rem = np.maximum(mass_cur - params.thruster_dry_mass_kg, 0.0)
    j_rem = np.maximum(params.thruster_max_impulse_ns - impulse_used, 0.0)
    tau_fuel = np.minimum(m_rem / mdot, j_rem / F)

    if float(np.min(tau_fuel)) <= 1e-6:
        return (
            reveal_s,
            F,
            v_exhaust,
            np.zeros_like(omega_s),
            dict(
                propulsion_mode="thruster",
                feasible=False,
                reason="Insufficient remaining xenon propellant or lifetime total impulse (refuelling required)",
                operating_point=op.label,
                thrust_n=F,
                power_kw=op.power_kw,
                duration_s=float(reveal_s),
                duration_days=float(reveal_s / DAY_SEC),
                duration_years=float(reveal_s / YEAR_SEC),
                propellant_remaining_min_kg=float(np.min(m_rem)),
            ),
        )

    tau_budget = tau_fuel / max(1, remaining_transitions)

    v0 = np.cbrt(mu * omega_s)
    v_min = np.cbrt(mu * omega_s_min)
    v_max = np.cbrt(mu * omega_s_max)
    dv_pro_max = np.maximum(v0 - v_min, 0.0)
    dv_retro_max = np.maximum(v_max - v0, 0.0)
    tau_pro_rad = (mass_cur / mdot) * (-np.expm1(-dv_pro_max / v_exhaust))
    tau_retro_rad = (mass_cur / mdot) * (-np.expm1(-dv_retro_max / v_exhaust))

    tau_pro_cap = np.minimum(tau_budget, tau_pro_rad)
    tau_retro_cap = np.minimum(tau_budget, tau_retro_rad)

    def headroom_subset(D: float, ws, mui, mi, tpro, tret):
        sig_hi = np.minimum(D, tpro)
        sig_lo = -np.minimum(D, tret)
        dth_hi, w_hi, _ = thruster_advance(ws, mui, mi, F, v_exhaust, sig_hi, D)
        dth_lo, w_lo, _ = thruster_advance(ws, mui, mi, F, v_exhaust, sig_lo, D)
        base = ws * (D + reveal_s)
        pos_span = np.maximum(base - (dth_hi + w_hi * reveal_s), 0.0)
        neg_span = np.maximum((dth_lo + w_lo * reveal_s) - base, 0.0)
        return float(np.min(pos_span + neg_span)), sig_lo, sig_hi, neg_span, pos_span

    wdot0 = np.maximum(3.0 * v0 * v0 * F / np.maximum(mu * mass_cur, 1e-30), 1e-30)
    tau_eff_cap = np.maximum(tau_pro_cap + tau_retro_cap, 1e-9)
    d_burn_lim = TAU / np.maximum(wdot0 * tau_eff_cap, 1e-30) + 0.5 * np.maximum(tau_pro_cap, tau_retro_cap)
    d_time_lim = -reveal_s + np.sqrt(reveal_s * reveal_s + 2.0 * np.pi / wdot0)
    d_est_arr = np.maximum(d_burn_lim, d_time_lim)

    ws_f = omega_s.ravel()
    mu_f = mu.ravel()
    mc_f = mass_cur.ravel()
    tp_f = tau_pro_cap.ravel()
    tr_f = tau_retro_cap.ravel()
    if ws_f.size > 256:
        top_d = np.argpartition(d_est_arr.ravel(), -128)[-128:]
        top_c = np.argpartition(tau_eff_cap.ravel(), 128)[:128]
        sub = np.unique(np.concatenate([top_d, top_c]))
    else:
        sub = np.arange(ws_f.size)

    d_est = float(np.max(d_est_arr))
    d_lo = max(1.0, 0.25 * d_est)
    d_hi = max(60.0, 1.25 * d_est)
    req_span = TAU + 1e-3
    feasible = True
    for _ in range(40):
        hr, *_ = headroom_subset(d_hi, ws_f[sub], mu_f[sub], mc_f[sub], tp_f[sub], tr_f[sub])
        if hr >= req_span:
            break
        d_hi *= 2.0
        if d_hi > 1e14:
            feasible = False
            break

    if feasible:
        hr_lo, *_ = headroom_subset(d_lo, ws_f[sub], mu_f[sub], mc_f[sub], tp_f[sub], tr_f[sub])
        if hr_lo >= req_span:
            d_hi = d_lo
            d_lo = max(1.0, d_lo * 0.1)
        for _ in range(18):
            mid = 0.5 * (d_lo + d_hi)
            hr_m, *_ = headroom_subset(mid, ws_f[sub], mu_f[sub], mc_f[sub], tp_f[sub], tr_f[sub])
            if hr_m >= req_span:
                d_hi = mid
            else:
                d_lo = mid
        for _ in range(12):
            hr_all, sig_lo, sig_hi, neg_span, pos_span = headroom_subset(d_hi, omega_s, mu, mass_cur, tau_pro_cap, tau_retro_cap)
            if hr_all >= req_span:
                break
            d_hi *= 1.25
    else:
        _, sig_lo, sig_hi, neg_span, pos_span = headroom_subset(d_hi, omega_s, mu, mass_cur, tau_pro_cap, tau_retro_cap)

    D = d_hi
    natural = np.remainder(phase + (omega_p - omega_s) * (D + reveal_s), TAU)
    residual = _wrap_residual_in_span(theta_goal, natural, neg_span, pos_span)

    H = omega_s.shape[0]
    if pool is not None and omega_s.size >= 16384:
        n_chunks = min(H, max(4, (os.cpu_count() or 4) * 2))
        splits = np.array_split(np.arange(H), n_chunks)
        futs = [
            pool.submit(
                _solve_thruster_slab,
                omega_s[s], mu[s], mass_cur[s], sig_lo[s], sig_hi[s], residual[s],
                F, v_exhaust, D, reveal_s,
            )
            for s in splits if len(s) > 0
        ]
        sig_sol = np.vstack([f.result() for f in futs])
    else:
        sig_sol = _solve_thruster_slab(
            omega_s, mu, mass_cur, sig_lo, sig_hi, residual, F, v_exhaust, D, reveal_s
        )

    # Compute rich Thruster telemetry
    _, w_end, m_end = thruster_advance(omega_s, mu, mass_cur, F, v_exhaust, sig_sol, D)
    burn_s = np.abs(sig_sol)
    prop_used = mass_cur - m_end
    prop_rem = np.maximum(m_end - params.thruster_dry_mass_kg, 0.0)
    dv_ms = v_exhaust * np.log(mass_cur / np.maximum(m_end, 1e-9))
    impulse_ns = F * burn_s
    dw_pct = (w_end / omega_s - 1.0) * 100.0
    manoeuvring = burn_s > 1e-3
    bn_flat = int(np.argmax(burn_s))

    telemetry = dict(
        propulsion_mode="thruster",
        feasible=feasible,
        operating_point=op.label,
        duration_s=float(D),
        duration_days=float(D / DAY_SEC),
        duration_years=float(D / YEAR_SEC),
        thrust_n=float(F),
        isp_s=float(op.isp_s),
        power_kw=float(op.power_kw),
        manoeuvring_count=int(np.sum(manoeuvring)),
        total_satellites=int(omega_s.size),
        max_delta_omega_sat_pct=float(np.max(np.abs(dw_pct))),
        mean_delta_omega_sat_pct=float(np.mean(np.abs(dw_pct))),
        max_burn_days=float(np.max(burn_s) / DAY_SEC),
        mean_burn_days=float(np.mean(burn_s) / DAY_SEC),
        max_dv_ms=float(np.max(dv_ms)),
        mean_dv_ms=float(np.mean(dv_ms)),
        max_prop_used_kg=float(np.max(prop_used)),
        mean_prop_used_kg=float(np.mean(prop_used)),
        total_prop_used_kg=float(np.sum(prop_used)),
        min_prop_remaining_kg=float(np.min(prop_rem)),
        mean_prop_remaining_kg=float(np.mean(prop_rem)),
        max_impulse_ns=float(np.max(impulse_ns)),
        bottleneck_pixel=bn_flat,
    )
    return float(D), float(F), float(v_exhaust), sig_sol, telemetry


def solve_propulsion_evolution(
    targets: list[np.ndarray],
    params: Params,
    omega_planet_si: np.ndarray,
    R0: np.ndarray,
    mu_si: np.ndarray,
    r_star_si: np.ndarray,
    a_planet_si: np.ndarray,
    l_star_lsun: np.ndarray,
    inverse_angle,
    star_names: list[str] | None = None,
    planet_names: list[str] | None = None,
    progress_cb=None,
) -> Result:
    """Multi-image observation-satellite solver under ACS3 Solar Sail or NEXT-C Thruster constraints."""
    started = time.perf_counter()
    mode = params.propulsion_mode
    shape = targets[0].shape
    n_imgs = len(targets)

    # Precompute optical target angles ONCE per image (planet visual orbit R0 is fixed!)
    n_workers = min(8, os.cpu_count() or 4)
    use_pool = targets[0].size >= 16384 or n_imgs >= 8
    pool = ThreadPoolExecutor(max_workers=n_workers) if use_pool else None

    try:
        if pool is not None and n_imgs > 1:
            alphas = list(pool.map(lambda tgt: inverse_angle(np.clip(tgt, 0.0, 1.0), R0), targets))
        else:
            alphas = [inverse_angle(np.clip(tgt, 0.0, 1.0), R0) for tgt in targets]

        r_min, r_max, omega_s_min, omega_s_max = satellite_orbit_bounds(
            mu_si, r_star_si, a_planet_si, omega_planet_si, l_star_lsun,
            params.sail_area_m2, params.sail_mass_kg,
        )
        k_max, beta_srp = sail_k_max(
            mu_si, l_star_lsun, params.sail_area_m2, params.sail_mass_kg, params.sail_a_char_ref
        )

        reveal_s = params.reveal * params.timelapse
        omega_s, t0_s = _initial_satellite_orbits(
            alphas[0], omega_planet_si, mu_si, r_min, r_max, omega_s_min, omega_s_max, reveal_s
        )
        omega_s_initial = omega_s.copy()

        phase = np.zeros(shape, dtype=np.float64)
        turns = np.zeros(shape, dtype=np.int64)
        mass_init_kg = (
            float(params.thruster_dry_mass_kg + params.thruster_prop_mass_kg)
            if mode == "thruster"
            else float(params.sail_mass_kg)
        )
        mass_cur = np.full(shape, mass_init_kg, dtype=np.float64)
        impulse_used = np.zeros(shape, dtype=np.float64)
        dv_cum = np.zeros(shape, dtype=np.float64)
        years = 0.0
        screen = 0.0
        epochs: list[Epoch] = []
        timeline: list[dict] = []
        formations: list[float] = []
        transitions_telemetry: list[dict] = []
        all_feasible = True
        infeasible_reasons: list[str] = []

        def add_epoch(
            kind: str,
            image: int,
            duration_s: float,
            screen_duration: float,
            prop_param: np.ndarray | None = None,
            slew_s: float = 0.0,
            thrust_n: float = 0.0,
            v_exhaust: float = 0.0,
            telemetry: dict | None = None,
        ):
            nonlocal phase, turns, omega_s, mass_cur, years, screen
            dur_yr = duration_s / YEAR_SEC
            omega_app_start = (omega_planet_si - omega_s) * YEAR_SEC
            ep = Epoch(
                kind=kind,
                image=image,
                years_start=years,
                duration_years=dur_yr,
                phase=phase,
                turns=turns,
                omega=omega_app_start,
                q=np.zeros(shape, dtype=np.float64),
                mode=mode,
                omega_planet=omega_planet_si,
                omega_sat=omega_s,
                mu=mu_si,
                prop_param=prop_param,
                slew_s=slew_s,
                mass_start=mass_cur if mode == "thruster" else None,
                thrust_n=thrust_n,
                v_exhaust=v_exhaust,
                telemetry=telemetry,
            )
            epochs.append(ep)
            timeline.append(dict(
                kind=kind, image=image, epoch=len(epochs) - 1,
                start=screen, end=screen + screen_duration,
            ))
            phase, turns, _, w_s_next, m_next = ep.at_full(1.0)
            omega_s = w_s_next
            if m_next is not None:
                mass_cur = m_next
            years += dur_yr
            screen += screen_duration

        if params.hold > 0 and not params.direct_video:
            timeline.append(dict(kind='sync', image=0, epoch=0, start=screen, end=screen + params.hold))
            screen += params.hold

        for j in range(n_imgs):
            trans_d, rev_d, hold_d = _step_durations(params, j)
            if j > 0:
                rem_trans = max(1, n_imgs - j)
                if mode == "solar_sail":
                    dur_s, slew_s, b_sol, tel = _solve_sail_transition(
                        alphas[j], phase, omega_planet_si, omega_s,
                        omega_s_min, omega_s_max, mu_si, l_star_lsun, k_max,
                        reveal_s, params, pool,
                    )
                    if not tel.get("feasible", True):
                        all_feasible = False
                        infeasible_reasons.append(tel.get("reason", "Solar sail infeasible"))
                    if star_names is not None and "bottleneck_pixel" in tel:
                        bi = tel["bottleneck_pixel"]
                        tel["bottleneck_star"] = star_names[bi]
                        tel["bottleneck_planet"] = planet_names[bi] if planet_names else ""
                    transitions_telemetry.append(tel)
                    add_epoch("migration", j, dur_s, trans_d, prop_param=b_sol, slew_s=slew_s, telemetry=tel)
                else:
                    dur_s, thrust_n, v_ex, sig_sol, tel = _solve_thruster_transition(
                        alphas[j], phase, omega_planet_si, omega_s,
                        omega_s_min, omega_s_max, mu_si, mass_cur, impulse_used,
                        reveal_s, params, rem_trans, pool,
                    )
                    if not tel.get("feasible", True):
                        all_feasible = False
                        infeasible_reasons.append(tel.get("reason", "Thruster infeasible"))
                    if star_names is not None and "bottleneck_pixel" in tel:
                        bi = tel["bottleneck_pixel"]
                        tel["bottleneck_star"] = star_names[bi]
                        tel["bottleneck_planet"] = planet_names[bi] if planet_names else ""
                    burn_abs = np.abs(sig_sol)
                    impulse_used = impulse_used + thrust_n * burn_abs
                    transitions_telemetry.append(tel)
                    m_before = mass_cur
                    add_epoch(
                        "migration", j, dur_s, trans_d,
                        prop_param=sig_sol, thrust_n=thrust_n, v_exhaust=v_ex, telemetry=tel,
                    )
                    if v_ex > 0:
                        dv_cum = dv_cum + v_ex * np.log(m_before / np.maximum(mass_cur, 1e-9))

            rev_phys_s = t0_s if j == 0 else reveal_s
            add_epoch("reveal", j, rev_phys_s, rev_d)
            formations.append(screen)
            if hold_d > 0:
                timeline.append(dict(kind='hold', image=j, epoch=len(epochs) - 1,
                                     start=screen, end=screen + hold_d))
                screen += hold_d
            if progress_cb is not None:
                progress_cb(j + 1, n_imgs)
    finally:
        if pool is not None:
            pool.shutdown(wait=False)

    r_sat_initial = np.cbrt(mu_si / (omega_s_initial * omega_s_initial))
    r_sat_final = np.cbrt(mu_si / (omega_s * omega_s))

    summary = dict(
        mode=mode,
        feasible=all_feasible,
        infeasible_reasons=sorted(set(infeasible_reasons)),
        first_reveal_days=float(t0_s / DAY_SEC),
        first_reveal_years=float(t0_s / YEAR_SEC),
        total_transition_years=float(sum(t.get("duration_years", 0.0) for t in transitions_telemetry)),
        total_transition_days=float(sum(t.get("duration_days", 0.0) for t in transitions_telemetry)),
        total_elapsed_years=float(years),
        transitions=transitions_telemetry,
        beta_srp_max=float(np.max(beta_srp)),
        r_sat_min_au=float(np.min(r_sat_initial) / AU_M),
        r_sat_max_au=float(np.max(r_sat_final) / AU_M),
    )
    if mode == "thruster":
        prop_total_used = mass_init_kg - mass_cur
        prop_rem_final = np.maximum(mass_cur - params.thruster_dry_mass_kg, 0.0)
        summary.update(
            initial_mass_kg=mass_init_kg,
            dry_mass_kg=float(params.thruster_dry_mass_kg),
            initial_propellant_kg=float(params.thruster_prop_mass_kg),
            max_propellant_used_kg=float(np.max(prop_total_used)),
            mean_propellant_used_kg=float(np.mean(prop_total_used)),
            min_propellant_remaining_kg=float(np.min(prop_rem_final)),
            max_cumulative_dv_ms=float(np.max(dv_cum)),
            max_total_impulse_ns=float(np.max(impulse_used)),
        )
    else:
        summary.update(
            sail_area_m2=float(params.sail_area_m2),
            sail_mass_kg=float(params.sail_mass_kg),
            sail_a_char_ref_mm_s2=float(params.sail_a_char_ref * 1e3),
            sail_turn_rate_deg_s=float(params.sail_turn_rate_deg_s),
        )

    res = Result(
        params, shape, R0, epochs, timeline, formations, targets,
        np.array(0.0), 1.0, time.perf_counter() - started, summary,
    )
    res.omega_sat_initial = omega_s_initial
    res.r_sat_initial_m = r_sat_initial
    res.r_sat_final_m = r_sat_final
    res.omega_planet_si = omega_planet_si
    res.mu_si = mu_si
    res.l_star_lsun = l_star_lsun
    res.r_star_si = r_star_si
    res.a_planet_si = a_planet_si
    res.r_sat_min_m = r_min
    res.r_sat_max_m = r_max
    res.mass_final_kg = mass_cur
    res.cumulative_dv_ms = dv_cum
    res.cumulative_impulse_ns = impulse_used
    return res


# ---------------------------------------------------------------------------
# Legacy Kepler TTV solver (preserved for backwards compatibility & tests)
# ---------------------------------------------------------------------------

def initial_periods(alpha, preferred, reveal_years):
    best_cost = np.full_like(alpha, np.inf)
    best = np.zeros_like(alpha)
    for sign in (1, -1):
        angle = sign * alpha
        nearest = np.rint((preferred * reveal_years - angle) / TAU)
        for step in (-1, 0, 1):
            omega = (angle + TAU * (nearest + step)) / reveal_years
            cost = np.where(omega > 0, np.abs(omega / preferred - 1), np.inf)
            take = cost < best_cost
            best = np.where(take, omega, best)
            best_cost = np.minimum(cost, best_cost)
    return best


def timing_parameters(target, phase, omega, initial, R0, reveal, period_fraction,
                      min_cycles, inverse_angle, transmission):
    """Choose a common duration and solve *inside* the measured frequency bounds."""
    center = np.log(initial / omega)
    lower = center - np.log1p(period_fraction)
    upper = center - np.log1p(-period_fraction)
    mean_frequency = omega * exprel(center)
    headroom = np.minimum(mean_frequency - omega * exprel(lower),
                          omega * exprel(upper) - mean_frequency)
    duration = max(float(np.max(TAU / headroom)), min_cycles * TAU / omega.min())
    base = mean_frequency * duration + initial * reveal
    natural = np.remainder(phase + base, TAU)
    alpha = inverse_angle(target, R0)
    prev_angle = (phase + np.pi) % TAU - np.pi
    best = np.zeros_like(omega)
    best_angle_diff = np.full_like(omega, np.inf)
    best_freq_dist = np.full_like(omega, np.inf)
    for sign in (1, -1):
        residual = (natural - sign * alpha + np.pi) % TAU - np.pi
        lo, hi = lower.copy(), upper.copy()
        for _ in range(48):
            mid = (lo + hi) / 2
            final = omega * np.exp(mid)
            shift = duration * (omega * exprel(mid) - mean_frequency) + reveal * (final - initial)
            trial = sign * alpha + residual + shift
            r = radius(R0, final, initial)
            front = np.clip(sign * trial, 0, np.pi / 2)
            light = transmission(front, r)
            below_positive = (sign * trial < 0) | ((sign * trial < np.pi / 2) & (light < target))
            below = below_positive if sign == 1 else ~below_positive
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        q = (lo + hi) / 2
        final = omega * np.exp(q)
        shift = duration * (omega * exprel(q) - mean_frequency) + reveal * (final - initial)
        angle = (sign * alpha + residual + shift + np.pi) % TAU - np.pi
        angle_diff = np.abs(angle - prev_angle)
        freq_dist = np.abs(q - center)
        better = (angle_diff < best_angle_diff - 1e-9) | (
            (np.abs(angle_diff - best_angle_diff) <= 1e-9) & (freq_dist < best_freq_dist)
        )
        best = np.where(better, q, best)
        best_angle_diff = np.where(better, angle_diff, best_angle_diff)
        best_freq_dist = np.where(better, freq_dist, best_freq_dist)
    return duration, best


def solve_evolution(targets, params, preferred, R0, inverse_angle, transmission, period_fraction):
    """Legacy Kepler TTV multi-image epoch algorithm."""
    started = time.perf_counter()
    shape = targets[0].shape
    mapped = targets
    reveal = params.reveal * params.years_per_second
    initial = initial_periods(inverse_angle(mapped[0], R0), preferred, reveal)
    phase = np.zeros(shape)
    turns = np.zeros(shape, dtype=np.int64)
    omega = initial.copy()
    years = screen = 0.0
    epochs, timeline, formations = [], [], []

    def add(kind, image, duration, screen_duration, q):
        nonlocal phase, turns, omega, years, screen
        epoch = Epoch(kind, image, years, duration, phase, turns, omega, q)
        epochs.append(epoch)
        timeline.append(dict(kind=kind, image=image, epoch=len(epochs) - 1,
                             start=screen, end=screen + screen_duration))
        phase, turns, omega = epoch.at(1)
        years += duration
        screen += screen_duration

    if params.hold > 0 and not params.direct_video:
        timeline.append(dict(kind='sync', image=0, epoch=0,
                             start=screen, end=screen + params.hold))
        screen += params.hold

    for j, target in enumerate(mapped):
        trans_d, rev_d, hold_d = _step_durations(params, j)
        if j:
            duration, q = timing_parameters(
                np.clip(target, 1e-12, 1 - 1e-12), phase, omega, initial, R0, reveal,
                period_fraction, params.migration_cycles, inverse_angle, transmission)
            add('migration', j, duration, trans_d, q)
        add('reveal', j, reveal, rev_d, np.zeros(shape))
        formations.append(screen)
        if hold_d > 0:
            timeline.append(dict(kind='hold', image=j, epoch=len(epochs) - 1,
                                 start=screen, end=screen + hold_d))
            screen += hold_d
    return Result(params, shape, R0, epochs, timeline, formations, mapped,
                  np.array(0.0), 1.0, time.perf_counter() - started)

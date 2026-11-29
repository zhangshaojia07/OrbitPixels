"""Physically constrained observation-satellite propulsion models (SI units).

Real planetary orbits stay fixed (omega_planet = 2*pi / P_planet).
Apparent eclipse frequency is produced by an observation satellite orbiting
the same host star in a coplanar near-circular orbit outside the planet:
    mu = G * M_star
    omega_sat = sqrt(mu / r_sat^3)
    omega_apparent = omega_planet - omega_sat
    theta_relative = theta_planet - theta_sat

Supported contemporary reference propulsion technologies:
  1. Solar Sail — NASA ACS3 (Advanced Composite Solar Sail System):
       - Sail area: 80 m^2, spacecraft mass: 16 kg
       - Effective characteristic acceleration at 1 AU: 0.045 mm/s^2
         (already accounts for 0.74 Al-face specular reflectance; not double-counted)
       - Max angular turning rate: 0.5 deg/s
       - Sources: https://www.nasa.gov/mission/acs3/
                  https://ntrs.nasa.gov/citations/20230008378
  2. Thruster — NASA NEXT-C gridded ion thruster (highest-thrust Table 1 point):
       - Max thrust: 235 mN (0.235 N), Isp: 4,155 s, PPU input power: 7.33 kW, xenon
       - Documented lifetime total impulse capability: ~17 MN*s (~410 kg throughput)
       - Hypothetical spacecraft mass reference (DART-scale, explicitly labelled
         hypothetical because DART did not run NEXT-C at 7.33 kW):
         launch mass 610 kg (550 kg dry + 60 kg xenon propellant).
       - Sources: https://ntrs.nasa.gov/citations/20205005689
                  https://www.nasa.gov/solar-system/nasas-dart-prepares-for-launch-in-first-planetary-defense-test-mission/
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# SI constants (IAU 2015 / CODATA)
G_SI = 6.67430e-11          # m^3 kg^-1 s^-2
M_SUN_KG = 1.98847e30       # kg
L_SUN_W = 3.828e26          # W
R_SUN_M = 6.957e8           # m
AU_M = 1.495978707e11       # m
C_LIGHT = 299_792_458.0     # m/s
SIGMA_SB = 5.670374419e-8   # W m^-2 K^-4
G0_SI = 9.80665             # m/s^2
DAY_SEC = 86_400.0
YEAR_SEC = 365.25 * DAY_SEC
TAU = 2.0 * np.pi

# NASA ACS3 documented reference parameters
ACS3_AREA_M2 = 80.0
ACS3_MASS_KG = 16.0
ACS3_A_CHAR_REF = 0.045e-3  # m/s^2 at 1 AU around 1 L_sun
ACS3_REFLECTANCE = 0.74
ACS3_TURN_RATE_DEG_S = 0.5
ALPHA_OPT_RAD = math.asin(1.0 / math.sqrt(3.0))  # ~35.2643897 deg
COS2_SIN_OPT = (math.cos(ALPHA_OPT_RAD) ** 2) * math.sin(ALPHA_OPT_RAD)  # 2 / (3*sqrt(3))

# NASA NEXT-C documented throttle table (Table 1 of NTRS 20205005689):
# (min_ppu_input_power_kw, thrust_n, isp_s, label)
NEXTC_THROTTLE_TABLE: tuple[tuple[float, float, float, str], ...] = (
    (7.33, 0.235, 4155.0, "NEXT-C TL40 (7.33 kW, 235 mN, 4155 s)"),
    (4.70, 0.168, 4060.0, "NEXT-C mid-high throttle (4.70 kW, 168 mN, 4060 s)"),
    (2.35, 0.091, 3400.0, "NEXT-C mid throttle (2.35 kW, 91 mN, 3400 s)"),
    (0.54, 0.0255, 1400.0, "NEXT-C minimum throttle (0.54 kW, 25.5 mN, 1400 s)"),
)
NEXTC_MAX_IMPULSE_NS = 1.7e7  # ~17 MN*s documented lifetime impulse capability

# DART-scale hypothetical spacecraft mass defaults
DART_DRY_MASS_KG = 550.0
DART_PROP_MASS_KG = 60.0


@dataclass(frozen=True)
class OperatingPoint:
    thrust_n: float
    isp_s: float
    power_kw: float
    label: str
    feasible: bool


def select_thruster_operating_point(
    avail_power_kw: float,
    max_thrust_n: float = 0.235,
    isp_s: float = 4155.0,
    req_power_kw: float = 7.33,
) -> OperatingPoint:
    """Return feasible NEXT-C throttle operating point for available PPU power.

    If available power meets req_power_kw, uses the configured (default Table 1 max)
    operating point. Otherwise steps down to the highest documented NEXT-C throttle
    point within available power, or marks infeasible below minimum power (0.54 kW).
    """
    if avail_power_kw <= 0.0 or max_thrust_n <= 0.0 or isp_s <= 0.0:
        return OperatingPoint(0.0, isp_s, req_power_kw, "Infeasible (zero thrust/power)", False)
    if avail_power_kw >= req_power_kw - 1e-9:
        return OperatingPoint(
            float(max_thrust_n),
            float(isp_s),
            float(req_power_kw),
            f"NEXT-C max thrust ({req_power_kw:.2f} kW, {max_thrust_n*1000:.1f} mN, {isp_s:.0f} s)",
            True,
        )
    for p_kw, f_n, isp, lbl in NEXTC_THROTTLE_TABLE:
        if avail_power_kw >= p_kw - 1e-9:
            return OperatingPoint(min(float(max_thrust_n), f_n), isp, p_kw, lbl, True)
    return OperatingPoint(
        0.0,
        isp_s,
        req_power_kw,
        f"Infeasible (available power {avail_power_kw:.2f} kW < 0.54 kW NEXT-C minimum)",
        False,
    )


def log1prel(x):
    """Numerically stable log1p(x) / x with continuous limit 1 at x = 0."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-4
    safe = np.where(small, 1.0, np.maximum(x, -1.0 + 1e-15))
    series = 1.0 + x * (-0.5 + x * (1.0 / 3.0 + x * (-0.25 + x * (0.2 - x / 6.0))))
    return np.where(small, series, np.log1p(safe) / safe)


def d_log1prel(x):
    """Derivative d/dx [log1p(x) / x] = (x / (1+x) - log1p(x)) / x^2, stable at x = 0."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-4
    safe = np.where(small, 1.0, np.maximum(x, -1.0 + 1e-15))
    series = -0.5 + x * (2.0 / 3.0 + x * (-0.75 + x * (0.8 - (5.0 / 6.0) * x)))
    exact = (safe / (1.0 + safe) - np.log1p(safe)) / (safe * safe)
    return np.where(small, series, exact)


def _incomplete_gamma_poly(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact cancellation-free evaluation of I_k(u) = integral_0^u x^k e^{-x} dx for k=0,1,2,3.

    Uses 9-term alternating Taylor series for |u| < 0.05 (full float64 precision)
    and exact closed-form exponential antiderivative for u >= 0.05.
    """
    u = np.asarray(u, dtype=np.float64)
    small = np.abs(u) < 0.05

    # Taylor series: I_k(u) = u^(k+1) * sum_{n=0}^8 (-u)^n / (n! * (n + k + 1))
    u_s = np.where(small, u, 0.0)
    # Precomputed 1/n! for n=0..8
    inv_fact = (1.0, -1.0, 0.5, -1.0 / 6.0, 1.0 / 24.0, -1.0 / 120.0, 1.0 / 720.0, -1.0 / 5040.0, 1.0 / 40320.0)
    s0 = np.zeros_like(u_s)
    s1 = np.zeros_like(u_s)
    s2 = np.zeros_like(u_s)
    s3 = np.zeros_like(u_s)
    p = np.ones_like(u_s)
    for n, c in enumerate(inv_fact):
        term = c * p
        s0 += term / (n + 1)
        s1 += term / (n + 2)
        s2 += term / (n + 3)
        s3 += term / (n + 4)
        p = p * u_s
    u2 = u_s * u_s
    u3 = u2 * u_s
    u4 = u3 * u_s
    i0_s = u_s * s0
    i1_s = u2 * s1
    i2_s = u3 * s2
    i3_s = u4 * s3

    # Exact closed form for u >= 0.05
    u_l = np.where(small, 1.0, u)
    em = np.exp(-u_l)
    ul2 = u_l * u_l
    ul3 = ul2 * u_l
    i0_l = -np.expm1(-u_l)
    i1_l = 1.0 - (1.0 + u_l) * em
    i2_l = 2.0 - (2.0 + 2.0 * u_l + ul2) * em
    i3_l = 6.0 - (6.0 + 6.0 * u_l + 3.0 * ul2 + ul3) * em

    return (
        np.where(small, i0_s, i0_l),
        np.where(small, i1_s, i1_l),
        np.where(small, i2_s, i2_l),
        np.where(small, i3_s, i3_l),
    )


def satellite_orbit_bounds(
    mu: np.ndarray,
    r_star_m: np.ndarray,
    a_planet_m: np.ndarray,
    omega_planet_rad_s: np.ndarray,
    l_star_lsun: np.ndarray | None = None,
    sail_area_m2: float = ACS3_AREA_M2,
    sail_mass_kg: float = ACS3_MASS_KG,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute physical satellite orbital radius & angular velocity bounds.

    Returns (r_min, r_max, omega_sat_min, omega_sat_max) in SI (m, rad/s).
    The observation satellite orbits outside the host star (>= 3 R_star) and outside
    the observed planet (>= 1.40 * a_planet) so it views transits cleanly without
    colliding with the planet, while staying strictly bound (omega_sat < 0.85 * omega_p).
    """
    mu = np.asarray(mu, dtype=np.float64)
    r_star_m = np.asarray(r_star_m, dtype=np.float64)
    a_planet_m = np.asarray(a_planet_m, dtype=np.float64)
    omega_p = np.asarray(omega_planet_rad_s, dtype=np.float64)

    # Clearance from star and planet; also keep omega_sat <= 0.80 * omega_p => r >= a_p / 0.80^(2/3)
    r_min = np.maximum.reduce([
        3.0 * r_star_m,
        1.45 * a_planet_m,
        (mu / ((0.80 * omega_p) ** 2)) ** (1.0 / 3.0),
    ])
    # Outer bound: wide enough for rich orbital evolution, well within Hill/galactic bound
    r_max = np.maximum(15.0 * r_min, 3.0 * AU_M)
    r_max = np.minimum(r_max, 50.0 * AU_M)
    r_max = np.maximum(r_max, 2.0 * r_min)

    omega_sat_max = np.sqrt(mu / (r_min ** 3))
    omega_sat_min = np.sqrt(mu / (r_max ** 3))
    return r_min, r_max, omega_sat_min, omega_sat_max


def sail_k_max(
    mu: np.ndarray,
    l_star_lsun: np.ndarray,
    sail_area_m2: float = ACS3_AREA_M2,
    sail_mass_kg: float = ACS3_MASS_KG,
    a_char_ref: float = ACS3_A_CHAR_REF,
    max_srp_gravity_ratio: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Maximum calibrated tangential sail constant K_max = a_char_1au * AU^2 * cos^2(a_opt)*sin(a_opt)
    and lightness number beta_srp = a_char(r) / (mu / r^2).

    Caps K_max if beta_srp exceeds max_srp_gravity_ratio so the near-circular
    low-thrust approximation remains valid even around luminous giant stars.
    """
    mu = np.asarray(mu, dtype=np.float64)
    l_lsun = np.asarray(l_star_lsun, dtype=np.float64)
    scale = (sail_area_m2 / ACS3_AREA_M2) * (ACS3_MASS_KG / max(sail_mass_kg, 1e-6))
    a_char_1au = a_char_ref * l_lsun * scale  # m/s^2 at 1 AU
    beta_srp = (a_char_1au * (AU_M ** 2)) / np.maximum(mu, 1.0)
    # Near-circular approximation validity clamp: cap effective radial/tangential SRP
    eff_factor = np.where(beta_srp > max_srp_gravity_ratio, max_srp_gravity_ratio / np.maximum(beta_srp, 1e-30), 1.0)
    k_max = a_char_1au * (AU_M ** 2) * COS2_SIN_OPT * eff_factor
    return k_max, beta_srp


def sail_angle_from_ratio(ratio: np.ndarray) -> np.ndarray:
    """Invert cos^2(alpha) * sin(alpha) / COS2_SIN_OPT == ratio for alpha in [-alpha_opt, +alpha_opt]."""
    r = np.clip(np.asarray(ratio, dtype=np.float64), -1.0, 1.0)
    sgn = np.sign(r)
    target = np.abs(r) * COS2_SIN_OPT
    # Solve (1 - s^2) * s = target for s = sin(alpha) in [0, 1/sqrt(3)] via 5 Newton steps
    s = np.clip(target / np.maximum(COS2_SIN_OPT, 1e-12), 0.0, 1.0) / math.sqrt(3.0)
    for _ in range(6):
        f = s - s * s * s - target
        df = np.maximum(1.0 - 3.0 * s * s, 1e-6)
        s = np.clip(s - f / df, 0.0, 1.0 / math.sqrt(3.0))
    return sgn * np.arcsin(s)


def sail_advance(
    omega_sat_0: np.ndarray,
    b: np.ndarray,
    duration_s: float | np.ndarray,
    slew_s: float | np.ndarray = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance satellite under constant-angle solar sail over `duration_s` (SI seconds).

    Coasts at omega_sat_0 for `slew_s` (sail reorientation time), then thrusts with
    parameter b = 3*K/mu for `tau = max(0, duration_s - slew_s)`.
    Returns (delta_theta_sat_rad, omega_sat_end_rad_s).
    """
    w0 = np.asarray(omega_sat_0, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    dur = np.asarray(duration_s, dtype=np.float64)
    slew = np.minimum(np.asarray(slew_s, dtype=np.float64), dur)
    tau = np.maximum(dur - slew, 0.0)
    x = b_arr * w0 * tau
    x_safe = np.maximum(x, -1.0 + 1e-12)
    dth_burn = w0 * tau * log1prel(x_safe)
    dth_slew = w0 * slew
    w_end = w0 / (1.0 + x_safe)
    return dth_slew + dth_burn, w_end


def thruster_advance(
    omega_sat_0: np.ndarray,
    mu: np.ndarray,
    m_0: np.ndarray,
    thrust_n: float | np.ndarray,
    v_exhaust: float,
    signed_burn_s: np.ndarray,
    duration_s: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact variable-mass analytical satellite advance for ion thruster burn + coast.

    Burns for tau = |signed_burn_s| <= duration_s with direction s = sign(signed_burn_s)
    (+1 prograde increases r / lowers omega_sat; -1 retrograde decreases r / raises omega_sat),
    then coasts at omega_sat_end for (duration_s - tau).

    Returns (delta_theta_sat_rad, omega_sat_end_rad_s, m_end_kg).
    """
    w0 = np.asarray(omega_sat_0, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    m0 = np.asarray(m_0, dtype=np.float64)
    F = np.asarray(thrust_n, dtype=np.float64)
    sigma = np.asarray(signed_burn_s, dtype=np.float64)
    dur = np.asarray(duration_s, dtype=np.float64)

    tau = np.minimum(np.abs(sigma), dur)
    sgn = np.where(sigma >= 0.0, 1.0, -1.0)
    mdot = F / max(v_exhaust, 1e-9)

    m_used = np.minimum(mdot * tau, 0.9999 * m0)
    m_end = m0 - m_used
    frac = m_used / np.maximum(m0, 1e-12)
    u = -np.log1p(-frac)  # ln(m0 / m_end) >= 0

    v0 = np.cbrt(mu_arr * w0)
    v1 = np.maximum(v0 - sgn * v_exhaust * u, 1e-6)
    w_end = (v1 * v1 * v1) / mu_arr

    # Exact integral over [0, tau]: (m0 / (mu * mdot)) * int_0^u (v0 - s*ve*x)^3 e^-x dx
    active = (tau > 0.0) & (mdot > 0.0)
    i0, i1, i2, i3 = _incomplete_gamma_poly(np.where(active, u, 0.0))
    ve = float(v_exhaust)
    ve2 = ve * ve
    ve3 = ve2 * ve
    poly_int = (
        (v0 ** 3) * i0
        - 3.0 * sgn * (v0 ** 2) * ve * i1
        + 3.0 * v0 * ve2 * i2
        - sgn * ve3 * i3
    )
    scale = np.where(active, m0 / np.maximum(mu_arr * mdot, 1e-30), 0.0)
    dth_burn = np.where(active, scale * poly_int, 0.0)
    dth_coast = w_end * np.maximum(dur - tau, 0.0)
    return dth_burn + dth_coast, w_end, m_end

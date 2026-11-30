"""Physically constrained NASA ACS3 solar-sail observation-satellite propulsion (SI units).

Real planetary orbits stay fixed (omega_planet = 2*pi / P_planet).
Apparent eclipse frequency is produced by an observation satellite orbiting
the same host star in a coplanar near-circular outer orbit:
    mu = G * M_star
    omega_sat = sqrt(mu / r_sat^3)
    omega_apparent = omega_planet - omega_sat
    theta_relative = theta_planet - theta_sat

Reference propulsion technology — NASA ACS3 (Advanced Composite Solar Sail System):
  - Sail area: 80 m^2, spacecraft mass: 16 kg
  - Effective characteristic acceleration at 1 AU: 0.045 mm/s^2
    (already accounts for 0.74 Al-face specular reflectance; not double-counted)
  - Max angular turning rate: 0.5 deg/s
  - Sources: https://www.nasa.gov/mission/acs3/
             https://ntrs.nasa.gov/citations/20230008378
"""

from __future__ import annotations

import math

import numpy as np

# SI constants (IAU 2015 / CODATA)
G_SI = 6.67430e-11          # m^3 kg^-1 s^-2
M_SUN_KG = 1.98847e30       # kg
L_SUN_W = 3.828e26          # W
R_SUN_M = 6.957e8           # m
AU_M = 1.495978707e11       # m
C_LIGHT = 299_792_458.0     # m/s
SIGMA_SB = 5.670374419e-8   # W m^-2 K^-4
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


def satellite_orbit_bounds(
    mu: np.ndarray,
    r_star_m: np.ndarray,
    a_planet_m: np.ndarray,
    omega_planet_rad_s: np.ndarray,
    l_star_lsun: np.ndarray | None = None,
    sail_area_m2: float = ACS3_AREA_M2,
    sail_mass_kg: float = ACS3_MASS_KG,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute physical satellite orbital radius & angular velocity bounds (SI: m, rad/s)."""
    mu = np.asarray(mu, dtype=np.float64)
    r_star_m = np.asarray(r_star_m, dtype=np.float64)
    a_planet_m = np.asarray(a_planet_m, dtype=np.float64)
    omega_p = np.asarray(omega_planet_rad_s, dtype=np.float64)

    r_min = np.maximum.reduce([
        3.0 * r_star_m,
        1.45 * a_planet_m,
        (mu / ((0.80 * omega_p) ** 2)) ** (1.0 / 3.0),
    ])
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
    """Maximum calibrated tangential sail constant K_max and lightness number beta_srp."""
    mu = np.asarray(mu, dtype=np.float64)
    l_lsun = np.asarray(l_star_lsun, dtype=np.float64)
    scale = (sail_area_m2 / ACS3_AREA_M2) * (ACS3_MASS_KG / max(sail_mass_kg, 1e-6))
    a_char_1au = a_char_ref * l_lsun * scale
    beta_srp = (a_char_1au * (AU_M ** 2)) / np.maximum(mu, 1.0)
    eff_factor = np.where(beta_srp > max_srp_gravity_ratio, max_srp_gravity_ratio / np.maximum(beta_srp, 1e-30), 1.0)
    k_max = a_char_1au * (AU_M ** 2) * COS2_SIN_OPT * eff_factor
    return k_max, beta_srp


def sail_angle_from_ratio(ratio: np.ndarray) -> np.ndarray:
    """Invert cos^2(alpha) * sin(alpha) / COS2_SIN_OPT == ratio for alpha in [-alpha_opt, +alpha_opt]."""
    r = np.clip(np.asarray(ratio, dtype=np.float64), -1.0, 1.0)
    sgn = np.sign(r)
    target = np.abs(r) * COS2_SIN_OPT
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
    """Advance satellite under constant-angle solar sail over `duration_s` (SI seconds)."""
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

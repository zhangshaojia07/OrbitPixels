"""Analytical orbital phase evolution (NASA ACS3 solar sail & legacy TTV), time in Julian years.

In solar_sail mode:
  - Planet orbital angular velocity omega_planet is FIXED to the NASA catalogue value.
  - Observation satellite angular velocity omega_sat(t) evolves under NASA ACS3 solar-sail equations.
  - Relative eclipse phase theta_rel = theta_planet - theta_sat evolves analytically.
  - Apparent eclipse frequency omega_app = omega_planet - omega_sat.

In legacy 'kepler_ttv' mode:
  - omega(t) = omega_start * exp(q * t / D), preserved for backwards compatibility & tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .propulsion import YEAR_SEC, sail_advance

TAU = 2 * np.pi


def exprel(x):
    """expm1(x)/x, including its continuous limit at zero."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-5
    safe = np.where(small, 1.0, x)
    series = 1 + x * (0.5 + x * (1 / 6 + x * (1 / 24 + x / 120)))
    return np.where(small, series, np.expm1(x) / safe)


def advance(phase, turns, omega, q, duration, fraction=1.0):
    """Advance legacy exponential frequency ramp epoch."""
    u = np.clip(fraction, 0.0, 1.0)
    dq = q * u
    displacement = omega * (duration * u) * exprel(dq)
    total = phase + displacement
    laps = np.floor(total / TAU).astype(np.int64)
    return total - laps * TAU, turns + laps, omega * np.exp(dq)


@dataclass
class Epoch:
    kind: str
    image: int
    years_start: float
    duration_years: float
    phase: np.ndarray
    turns: np.ndarray
    omega: np.ndarray  # apparent angular velocity (rad/year) at epoch start
    q: np.ndarray      # legacy log(omega_end / omega_start), or zeros in propulsion modes

    # Solar-sail propulsion fields (mode == 'solar_sail')
    mode: str = "kepler_ttv"
    omega_planet: np.ndarray | None = None  # rad/s (FIXED real planet angular velocity)
    omega_sat: np.ndarray | None = None     # rad/s at epoch start
    mu: np.ndarray | None = None            # m^3/s^2 host star GM
    prop_param: np.ndarray | None = None    # b (1/rad) for solar_sail
    slew_s: float = 0.0                     # sail reorientation coast time (s)
    telemetry: dict | None = None           # transition telemetry summary

    def at_full(self, fraction: float):
        """Return (theta_rel, turns, omega_app_rad_yr, omega_sat_rad_s)."""
        u = float(np.clip(fraction, 0.0, 1.0))
        if self.mode == "kepler_ttv" or self.omega_planet is None or self.omega_sat is None:
            th, tr, om = advance(self.phase, self.turns, self.omega, self.q, self.duration_years, u)
            return th, tr, om, None

        dt_s = u * self.duration_years * YEAR_SEC
        dth_p = self.omega_planet * dt_s

        if self.kind == "reveal" or self.prop_param is None:
            dth_s = self.omega_sat * dt_s
            w_sat_u = self.omega_sat
        elif self.mode == "solar_sail":
            dth_s, w_sat_u = sail_advance(self.omega_sat, self.prop_param, dt_s, self.slew_s)
        else:
            dth_s = self.omega_sat * dt_s
            w_sat_u = self.omega_sat

        total = self.phase + (dth_p - dth_s)
        laps = np.floor(total / TAU).astype(np.int64)
        theta_rel = total - laps * TAU
        omega_app = (self.omega_planet - w_sat_u) * YEAR_SEC
        return theta_rel, self.turns + laps, omega_app, w_sat_u

    def at(self, fraction):
        th, tr, om, _ = self.at_full(fraction)
        return th, tr, om

    @property
    def coefficient(self):
        return 2 * self.q / (3 * self.duration_years)


def clock_at(result, screen_time):
    t = float(np.clip(screen_time, 0, result.duration))
    # Binary search keeps arbitrary-length seeking independent of prior playback.
    ends = [s['end'] for s in result.timeline]
    i = min(int(np.searchsorted(ends, t, side='right')), len(ends) - 1)
    segment = result.timeline[i]
    epoch = result.epochs[segment['epoch']]
    span = max(segment['end'] - segment['start'], 1e-12)
    is_direct = bool(getattr(result.params, 'direct_video', False))
    if segment['kind'] == 'sync':
        u = 0.0
    elif segment['kind'] == 'hold':
        u = 1.0
    elif is_direct or span < 0.25:
        # Video-rate playback: snap directly to the formed frame (no mid-orbit flashing)
        disp_j = max(0, int(segment['image']) - 1) if segment['kind'] == 'migration' else int(segment['image'])
        reveal_idx = min(2 * disp_j, len(result.epochs) - 1)
        epoch = result.epochs[reveal_idx]
        u = 1.0
    else:
        u = (t - segment['start']) / span
    u = float(np.clip(u, 0, 1))
    if segment['kind'] in ('reveal', 'migration') and not is_direct and span >= 0.25:
        u = u**3 * (10 + u * (-15 + 6 * u))
    years = epoch.years_start + u * epoch.duration_years
    return segment, epoch, u, years

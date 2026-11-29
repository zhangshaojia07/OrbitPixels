"""Analytical frequency ramps, with physical time in Julian years.

 omega(t) = omega_start exp(q t / D), with q bounded by Kepler timing data.
 The effective Keplerian radius scales as omega^(-2/3). Local phases are
 wrapped for numerical conditioning and complete turns are carried separately.
"""
from dataclasses import dataclass
import numpy as np

TAU = 2 * np.pi


def exprel(x):
    """expm1(x)/x, including its continuous limit at zero."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-5
    safe = np.where(small, 1.0, x)
    series = 1 + x * (0.5 + x * (1/6 + x * (1/24 + x/120)))
    return np.where(small, series, np.expm1(x) / safe)


def advance(phase, turns, omega, q, duration, fraction=1.0):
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
    omega: np.ndarray  # rad/year
    q: np.ndarray  # log(omega_end / omega_start)

    def at(self, fraction):
        return advance(self.phase, self.turns, self.omega, self.q,
                       self.duration_years, fraction)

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
    if segment['kind'] == 'sync':
        u = 0.0
    elif segment['kind'] == 'hold':
        u = 1.0
    elif span < 0.25:
        # Video-rate playback: snap directly to the formed frame (no mid-orbit flashing)
        disp_j = max(0, int(segment['image']) - 1) if segment['kind'] == 'migration' else int(segment['image'])
        reveal_idx = min(2 * disp_j, len(result.epochs) - 1)
        epoch = result.epochs[reveal_idx]
        u = 1.0
    else:
        u = (t - segment['start']) / span
    u = float(np.clip(u, 0, 1))
    if segment['kind'] == 'migration' and span >= 0.25:
        u = u**3 * (10 + u * (-15 + 6*u))
    years = epoch.years_start + u * epoch.duration_years
    return segment, epoch, u, years

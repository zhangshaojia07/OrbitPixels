"""Vectorised inverse optics + epoch-local tidal phase matching.

The initial periods use the two front-transit phase branches and neighbouring
integer revolution counts. Every later image is solved with an independent
signed tidal coefficient for each persistent planet, using bracketed roots of
an analytical integral INCLUDING the subsequent normal-speed reveal.
"""
from dataclasses import dataclass
import time
import numpy as np
from .lanes import radius
from .profile import Epoch, TAU, exprel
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
    solve_seconds: float = 0

    @property
    def duration(self):
        return self.timeline[-1]['end']

    @property
    def initial_omega(self):
        return self.epochs[0].omega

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


def tidal_parameters(x, phase, omega, initial_omega, R0, duration, reveal, inverse_angle):
    """Solve both front branches; restore close to birth periods to avoid drift.

    q0 is a weak restoring reference, not a constraint on reconstruction. A
    nearby complete revolution supplies a root within O(1/orbit_count).
    A bracket expands if necessary, then 48 bounded bisections solve every
    planet at once. The radius in the inverse optics is evaluated at q.
    """
    q0 = np.log(initial_omega / omega)
    best = None
    best_cost = np.full_like(x, np.inf)
    for sign in (1, -1):
        def angle(q):
            r = radius(R0, omega * np.exp(q), initial_omega)
            return sign * inverse_angle(x, r)

        def travel(q):
            return omega * (duration * exprel(q) + reveal * np.exp(q))

        base = travel(q0)
        target_angle = angle(q0)
        # Work with a small residual instead of subtracting two huge phases.
        residual = (phase + base - target_angle + np.pi) % TAU - np.pi

        def f(q):
            return residual + omega * (duration * (exprel(q) - exprel(q0))
                   + reveal * (np.exp(q) - np.exp(q0))) - (angle(q) - target_angle)

        width = 8 * np.pi / (omega * duration)
        low, high = q0 - width, q0 + width
        for _ in range(20):
            failed = (f(low) > 0) | (f(high) < 0)
            if not np.any(failed):
                break
            width = np.where(failed, width * 2, width)
            low, high = q0 - width, q0 + width
        else:
            raise ValueError('Could not bracket tidal evolution; increase migration_cycles')
        for _ in range(48):
            mid = (low + high) / 2
            negative = f(mid) < 0
            low = np.where(negative, mid, low)
            high = np.where(negative, high, mid)
        q = (low + high) / 2
        r = radius(R0, omega * np.exp(q), initial_omega)
        cost = np.abs(q - q0)
        take = cost < best_cost
        best = q if best is None else np.where(take, q, best)
        best_cost = np.minimum(cost, best_cost)
    if not np.all(np.isfinite(best_cost)):
        raise ValueError('Optical reach exceeded; increase migration_cycles')
    return best


def solve_evolution(targets, params, preferred, R0, inverse_angle):
    """Original multi-image epoch algorithm, with branch-specific inverse optics."""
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
        timeline.append(dict(kind=kind, image=image, epoch=len(epochs)-1,
                             start=screen, end=screen+screen_duration))
        phase, turns, omega = epoch.at(1)
        years += duration
        screen += screen_duration

    for j, target in enumerate(mapped):
        if j:
            # Shared clock: the slowest current planet determines ONE duration.
            # >=100 periods keeps the optical lanes well conditioned even when
            # callers request short migration epochs.
            duration = max(params.migration_cycles, 100) * TAU / float(omega.min())
            q = tidal_parameters(target, phase, omega, initial,
                                 R0, duration, reveal, inverse_angle)
            add('migration', j, duration, params.transition, q)
        add('reveal', j, reveal, params.reveal, np.zeros(shape))
        formations.append(screen)
        if params.hold:
            timeline.append(dict(kind='hold', image=j, epoch=len(epochs)-1,
                                 start=screen, end=screen+params.hold))
            screen += params.hold
    return Result(params, shape, R0, epochs, timeline, formations, mapped,
                  np.array(0.0), 1.0, time.perf_counter()-started)

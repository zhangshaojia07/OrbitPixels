"""Vectorised inverse optics + epoch-local TTV-constrained phase matching.

The initial periods use the two front-transit phase branches and neighbouring
integer revolution counts. Every later image is solved with an independent
bounded log frequency change for each persistent planet, using bracketed roots of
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


def timing_parameters(target, phase, omega, initial, R0, reveal, period_fraction,
                      min_cycles, inverse_angle, transmission):
    """Choose a common duration and solve *inside* the measured frequency bounds.

    P/P_birth lies in [1-h,1+h]. The extrema of the analytic epoch integral
    are attained at the two endpoint frequencies because it increases with q.
    """
    center = np.log(initial / omega)
    lower = center - np.log1p(period_fraction)
    upper = center - np.log1p(-period_fraction)
    mean_frequency = omega * exprel(center)
    headroom = np.minimum(mean_frequency - omega * exprel(lower),
                          omega * exprel(upper) - mean_frequency)
    # A complete turn on either side covers nearest winding and optical-branch
    # motion (front angles stay within π/2), even before the reveal adds travel.
    duration = max(float(np.max(TAU / headroom)), min_cycles * TAU / omega.min())
    base = mean_frequency * duration + initial * reveal
    natural = np.remainder(phase + base, TAU)
    alpha = inverse_angle(target, R0)
    prev_angle = (phase + np.pi) % TAU - np.pi
    best = np.zeros_like(omega)
    best_angle_diff = np.full_like(omega, np.inf)
    best_freq_dist = np.full_like(omega, np.inf)
    for sign in (1, -1):
        # Nearest complete revolution for this front-transit branch.
        residual = (natural - sign * alpha + np.pi) % TAU - np.pi
        lo, hi = lower.copy(), upper.copy()
        for _ in range(48):
            mid = (lo + hi) / 2
            final = omega * np.exp(mid)
            shift = duration * (omega * exprel(mid) - mean_frequency) + reveal * (final - initial)
            trial = sign * alpha + residual + shift
            r = radius(R0, final, initial)
            # Compare the unwrapped trial angle with the optical root directly.
            # One forward transmission replaces a nested 32-step optical inverse.
            front = np.clip(sign * trial, 0, np.pi/2)
            light = transmission(front, r)
            # Use an interior transmission for plateaus at black and white.
            below_positive = (sign * trial < 0) | ((sign * trial < np.pi/2) & (light < target))
            below = below_positive if sign == 1 else ~below_positive
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        q = (lo + hi) / 2
        final = omega * np.exp(q)
        shift = duration * (omega * exprel(q) - mean_frequency) + reveal * (final - initial)
        # Prefer the occlusion branch (left vs right) closest to the previous
        # frame's planet position to avoid left-right wiggling during fast video
        # playback; break ties by smallest frequency change.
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

    def step_durations(j: int) -> tuple[float, float, float]:
        """Screen durations (transition, reveal, hold) for image index j.

        Image 0 and Image 1 use full durations; subsequent images accelerate
        geometrically until reaching smooth video playback at params.video_fps.
        """
        if j <= 1:
            return params.transition, params.reveal, params.hold
        scale = params.accel_decay ** (j - 1)
        frame_dt = 1.0 / params.video_fps
        raw_trans = params.transition * scale
        raw_rev = params.reveal * scale
        raw_hold = params.hold * scale
        if raw_trans + raw_rev + raw_hold <= frame_dt * 1.15:
            # Video-rate regime: seamless 30/60 fps without per-frame hold freezes
            return 0.5 * frame_dt, 0.5 * frame_dt, 0.0
        # Ensure we never drop below frame_dt while decaying smoothly
        hold_d = raw_hold if raw_hold >= 0.06 else 0.0
        motion_total = max(raw_trans + raw_rev, frame_dt)
        trans_frac = params.transition / (params.transition + params.reveal)
        return motion_total * trans_frac, motion_total * (1.0 - trans_frac), hold_d

    if params.hold > 0:
        timeline.append(dict(kind='sync', image=0, epoch=0,
                             start=screen, end=screen + params.hold))
        screen += params.hold

    for j, target in enumerate(mapped):
        trans_d, rev_d, hold_d = step_durations(j)
        if j:
            duration, q = timing_parameters(
                np.clip(target, 1e-12, 1-1e-12), phase, omega, initial, R0, reveal,
                period_fraction, params.migration_cycles, inverse_angle, transmission)
            add('migration', j, duration, trans_d, q)
        add('reveal', j, reveal, rev_d, np.zeros(shape))
        formations.append(screen)
        if hold_d > 0:
            timeline.append(dict(kind='hold', image=j, epoch=len(epochs)-1,
                                 start=screen, end=screen+hold_d))
            screen += hold_d
    return Result(params, shape, R0, epochs, timeline, formations, mapped,
                  np.array(0.0), 1.0, time.perf_counter()-started)

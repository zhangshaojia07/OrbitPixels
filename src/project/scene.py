"""Shared scene constants and colour helpers for Real-Star Exoplanet Orbit Pixels."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


@dataclass
class Params:
    timelapse: float = 80.0  # shared real-time speed-up multiplier K (default: 80x real time)
    eclipse_ratio: float = 1.05  # apparent planet/star angular radius at theta=0
    bg_srgb: tuple[int, int, int] = (10, 16, 48)  # dark-blue universe (planet is #000000, darker!)
    t1: float = 5.0  # Image 1 assembly time (s)
    t2: float = 20.0  # Image 2 assembly time (s)

    reveal: float = 15.0
    transition: float = 5.0
    hold: float = 2.5
    migration_cycles: float = 1.0
    video_fps: float = 30.0
    accel_decay: float = 0.42

    def __post_init__(self):
        for key in ('timelapse', 'reveal', 'transition', 'migration_cycles', 'eclipse_ratio', 'video_fps'):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if not np.isfinite(self.hold) or self.hold < 0:
            raise ValueError('hold must be finite and non-negative')
        if not np.isfinite(self.accel_decay) or not (0.0 < self.accel_decay <= 1.0):
            raise ValueError('accel_decay must be in (0, 1]')

    @property
    def years_per_second(self):
        return self.timelapse / (365.25 * 86400)

    @property
    def bg(self) -> np.ndarray:
        return srgb_to_linear(np.array(self.bg_srgb) / 255.0)

    def to_json(self) -> dict:
        d = asdict(self)
        d["years_per_second"] = self.years_per_second
        d["bg_linear"] = self.bg.tolist()
        return d

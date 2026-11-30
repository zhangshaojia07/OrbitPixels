"""Shared scene constants, solar-sail propulsion parameters and colour helpers for Orbit Pixels."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


VALID_PROPULSION_MODES = ("solar_sail", "kepler_ttv")


@dataclass
class Params:
    timelapse: float = 80.0  # shared real-time speed-up multiplier K (default: 80x real time)
    eclipse_ratio: float = 1.05  # apparent planet/star angular radius at theta=0
    bg_srgb: tuple[int, int, int] = (10, 16, 48)  # dark-blue universe (planet is #000000, darker!)
    t1: float = 5.0
    t2: float = 20.0

    reveal: float = 15.0
    transition: float = 5.0
    hold: float = 2.5
    migration_cycles: float = 1.0
    video_fps: float = 30.0
    accel_decay: float = 0.42
    direct_video: bool = False  # True: play video directly from frame 0 at video_fps (no accelerating intro)

    # Observation-satellite propulsion model ("solar_sail" | "kepler_ttv")
    propulsion_mode: str = "solar_sail"

    # NASA ACS3 Solar Sail reference defaults (80 m^2, 16 kg, 0.045 mm/s^2 @ 1 AU, 0.5 deg/s)
    sail_area_m2: float = 80.0
    sail_mass_kg: float = 16.0
    sail_a_char_ref: float = 0.045e-3
    sail_turn_rate_deg_s: float = 0.5

    def __post_init__(self):
        for key in ('timelapse', 'reveal', 'transition', 'migration_cycles', 'eclipse_ratio', 'video_fps'):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if not np.isfinite(self.hold) or self.hold < 0:
            raise ValueError('hold must be finite and non-negative')
        if not np.isfinite(self.accel_decay) or not (0.0 < self.accel_decay <= 1.0):
            raise ValueError('accel_decay must be in (0, 1]')
        if self.propulsion_mode not in VALID_PROPULSION_MODES:
            raise ValueError(f'propulsion_mode must be one of {VALID_PROPULSION_MODES}')
        for key in ('sail_area_m2', 'sail_mass_kg', 'sail_a_char_ref'):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if not np.isfinite(self.sail_turn_rate_deg_s) or self.sail_turn_rate_deg_s < 0:
            raise ValueError('sail_turn_rate_deg_s must be finite and non-negative')

    @property
    def require_propulsion_data(self) -> bool:
        return self.propulsion_mode == "solar_sail"

    @property
    def years_per_second(self):
        return self.timelapse / (365.25 * 86400)

    @property
    def bg(self) -> np.ndarray:
        return srgb_to_linear(np.array(self.bg_srgb) / 255.0)

    def to_json(self) -> dict:
        d = asdict(self)
        d["bg_linear"] = self.bg.tolist()
        d["years_per_second"] = self.years_per_second
        return d

"""Shared scene constants and colour helpers.

Units: the sun has radius 1 and sits at the centre of a 2x2 square cell.
Every planet's orbit lies in the plane containing the line of sight, so on
screen every body is centred on the horizontal line y = 0.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

# Transmission colours of the glass planets: !R, !G, !B (rows = planet, cols = channel).
TRANSMISSION = np.array(
    [
        [0.0, 1.0, 1.0],  # !R absorbs red   -> cyan glass
        [1.0, 0.0, 1.0],  # !G absorbs green -> magenta glass
        [1.0, 1.0, 0.0],  # !B absorbs blue  -> yellow glass
    ]
)


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


@dataclass
class Params:
    v0: float  # base angular velocity (rad/s), always supplied by the user
    rp: float = 1.1  # planet radius (sun radius = 1); must be > 1 to allow black
    margin: float = 0.3  # extra 3D clearance between planet surfaces / sun
    albedo: float = 0.12  # glass glow strength
    bg_srgb: tuple[int, int, int] = (10, 16, 48)  # dark-blue universe
    ramp: float = 1.5  # smoothstep ramp width w (s)
    t1: float = 15.0
    t2: float = 30.0
    mode: str = "square"  # "square" (cell average) or "disc" (sun disc only)
    extra: dict = field(default_factory=dict)

    @property
    def bg(self) -> np.ndarray:
        return srgb_to_linear(np.array(self.bg_srgb) / 255.0)

    @property
    def reach(self) -> float:
        """|x| beyond which a planet no longer touches the cell / sun."""
        return 1.0 + self.rp

    def to_json(self) -> dict:
        d = asdict(self)
        d["bg_linear"] = self.bg.tolist()
        return d


def phase(theta):
    """Glow phase: 0 when directly in front of the sun (dark side faces us),
    1 when directly behind it (lit side faces us)."""
    return ((1.0 - np.cos(theta)) * 0.5) ** 3

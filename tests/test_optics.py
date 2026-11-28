import numpy as np
import pytest

from project.optics import ChannelModel, disk_square_area, lens_area
from project.scene import Params, linear_to_srgb, srgb_to_linear


def test_srgb_roundtrip():
    x = np.linspace(0, 1, 256)
    assert np.allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-12)


def test_lens_area_limits():
    rp = 1.1
    assert np.isclose(lens_area(0.0, 1.0, rp), np.pi)
    assert np.isclose(lens_area(0.1, 1.0, rp), np.pi)
    assert np.isclose(lens_area(1.0 + rp, 1.0, rp), 0.0)
    assert np.isclose(lens_area(5.0, 1.0, rp), 0.0)


def test_disk_square_area_matches_mc():
    rp = 1.1
    # Check against fine 2D grid quadrature
    g = np.linspace(-1, 1, 800, endpoint=False) + 1 / 800
    gx, gy = np.meshgrid(g, g)
    cell_area = (2.0 / 800) ** 2
    for x in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        exact = float(disk_square_area(x, rp))
        num = float(np.sum(((gx - x) ** 2 + gy**2) < rp * rp) * cell_area)
        assert abs(exact - num) < 2e-3


@pytest.mark.parametrize("mode", ["square", "disc"])
def test_channel_model_invert(mode):
    p = Params(v0=1.2566, mode=mode)
    m = ChannelModel(p.rp, p.bg, mode)
    for ch in range(3):
        vs = np.linspace(m.lo[ch], m.hi[ch], 200)
        xs = m.invert(vs, ch)
        re = m.value(xs, ch)
        assert np.max(np.abs(re - vs)) < 1e-6

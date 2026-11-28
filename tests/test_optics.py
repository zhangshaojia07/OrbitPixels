import numpy as np

from project.optics import eclipse_camera, eclipse_invert, eclipse_transmission, lens_area
from project.scene import linear_to_srgb, srgb_to_linear


def test_srgb_roundtrip():
    x = np.linspace(0, 1, 256)
    assert np.allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-12)


def test_lens_area_limits():
    assert np.isclose(lens_area(0.0, 1.0, 1.05), np.pi)
    assert np.isclose(lens_area(2.05, 1.0, 1.05), 0.0)


def test_eclipse_transmission_and_invert():
    for a, rp in [(5.0, 0.1), (25.0, 0.03), (80.0, 0.08), (3.0, 0.5)]:
        z_cam, tan_half = eclipse_camera(a, rp, 1.05)
        assert z_cam > a
        assert tan_half > 0
        # Total eclipse at theta=0, full star at theta=pi
        assert eclipse_transmission(0.0, a, rp, 1.05) < 1e-12
        assert eclipse_transmission(np.pi, a, rp, 1.05) == 1.0

        alphas = np.linspace(0.0, 1.0, 50)
        ths = eclipse_invert(alphas, a, rp, 1.05)
        re = eclipse_transmission(ths, a, rp, 1.05)
        assert np.max(np.abs(re - alphas)) < 1e-5

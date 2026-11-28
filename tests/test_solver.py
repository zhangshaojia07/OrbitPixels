import numpy as np
import pytest

from project import Params, solve
from project.profile import Profile
from project.render_ref import displayed_at, unmap
from project.scene import linear_to_srgb


@pytest.mark.parametrize("mode", ["square", "disc"])
def test_solver_accuracy_and_bounds(mode):
    rng = np.random.default_rng(7)
    H, W = 16, 20
    a = rng.random((H, W, 3))
    b = rng.random((H, W, 3))
    # Include extremes: pure black, pure white, primary colours
    a[0, 0] = [0, 0, 0]
    a[0, 1] = [1, 1, 1]
    a[0, 2] = [1, 0, 0]
    b[0, 0] = [1, 1, 1]
    b[0, 1] = [0, 0, 0]
    b[0, 2] = [0, 1, 1]

    p = Params(v0=2 * np.pi / 5, mode=mode)
    res = solve(a, b, p)

    assert res.tol >= res.lower_bound - 1e-12
    assert res.tol < p.v0 * 0.5

    # Check velocity bound over 0..40 s
    prof = Profile(p.ramp, p.t1, p.t2)
    for t in np.linspace(0, 40, 201):
        d = prof.delta(t, res.c1, res.c2)
        assert np.max(np.abs(d)) <= res.tol + 1e-12

    # Check t=15 and t=30 reconstruction accuracy
    tol_p999 = 1.0 if mode == "square" else 0.5
    tol_max = 2.0 if mode == "square" else 0.5
    for T, target_img in [(15.0, a), (30.0, b)]:
        disp = unmap(res, displayed_at(res, T, nx=512))
        err255 = np.abs(linear_to_srgb(disp) - linear_to_srgb(target_img)) * 255.0
        assert np.percentile(err255, 99.9) < tol_p999
        assert np.max(err255) < tol_max


def test_edge_cases_black_white_identical():
    p = Params(v0=2 * np.pi / 5, mode="square")
    zeros = np.zeros((4, 4, 3))
    ones = np.ones((4, 4, 3))
    mid = np.full((4, 4, 3), 0.5)

    for a, b in [(zeros, zeros), (ones, ones), (zeros, ones), (mid, mid)]:
        res = solve(a, b, p)
        assert np.isfinite(res.tol)
        for T, img in [(15.0, a), (30.0, b)]:
            disp = unmap(res, displayed_at(res, T, nx=256))
            err255 = np.abs(linear_to_srgb(disp) - linear_to_srgb(img)) * 255.0
            assert np.max(err255) < 1.0

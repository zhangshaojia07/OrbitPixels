import numpy as np

from project.catalog import load_catalog
from project.render_ref import brightness_at, render_cells
from project.scene import Params
from project.server import make_demo_pair
from project.solver import DAY_SEC, TWO_PI, solve


def test_solver_unique_stars_and_constant_real_speeds():
    cat = load_catalog()
    a, b = make_demo_pair(64)
    params = Params(timelapse=80.0)
    res = solve(a, b, params, cat)

    # All 64x64 = 4096 pixels must have strictly unique real host stars!
    assert res.unique_stars == 64 * 64
    assert len(np.unique(res.star_idx)) == 64 * 64

    # Verify every planet uses its exact real NASA orbital period at K = 1000x
    for r, c in [(0, 0), (15, 20), (32, 32), (63, 63)]:
        si = int(res.star_idx[r, c])
        pi = int(res.planet_local[r, c])
        per_days = cat.stars[si]["planets"][pi]["per"]
        expected_om = (TWO_PI / (per_days * DAY_SEC)) * params.timelapse
        assert np.isclose(res.omega[r, c], expected_om, rtol=1e-12)

    # Verify log-compressed visual orbits keep Z_cam clean and well-conditioned
    assert float(np.max(res.a_rs)) <= 16.0
    assert float(np.min(res.rp_rs)) >= 0.08

    # Verify accuracy at t1=5s and t2=20s
    a1 = brightness_at(res, params.t1)
    a2 = brightness_at(res, params.t2)
    e1 = np.abs(a1 - res.alpha1_target)
    e2 = np.abs(a2 - res.alpha2_target)
    assert float(np.mean(e1)) < 0.001
    assert float(np.mean(e2)) < 0.04

    # Verify occluded planet is pitch black (0.0), strictly darker than dark-blue space
    frame = render_cells(res, params.t1, px_per_cell=4)
    assert frame.shape == (64 * 4, 64 * 4, 3)
    assert float(np.min(frame)) == 0.0
    assert float(np.min(params.bg)) > 0.0

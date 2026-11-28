import numpy as np

from project import Params, solve
from project.lanes import radius
from project.profile import Profile


def test_3d_non_overlap_dense_time_grid():
    rng = np.random.default_rng(42)
    a = rng.random((16, 16, 3))
    b = rng.random((16, 16, 3))
    p = Params(v0=2 * np.pi / 5)
    res = solve(a, b, p)

    prof = Profile(p.ramp, p.t1, p.t2)
    c1 = res.c1.reshape(-1, 3)
    c2 = res.c2.reshape(-1, 3)
    # 10 ms grid over 0..60 s (every 100 ms across 600 points for speed, plus fine around ramps)
    ts = np.unique(
        np.concatenate(
            [
                np.linspace(0, 60, 601),
                np.linspace(0, 2, 201),
                np.linspace(13.5, 16.5, 301),
            ]
        )
    )
    min_pp = np.inf
    min_ps = np.inf
    for t in ts:
        om = p.v0 + prof.delta(t, c1, c2)
        R = radius(res.R0, om, p.v0)
        # Concentric circles in one plane: 3D distance >= R_{k+1} - R_k
        pp = min(float(np.min(R[:, 1] - R[:, 0])), float(np.min(R[:, 2] - R[:, 1])))
        ps = float(np.min(R[:, 0]))
        min_pp = min(min_pp, pp)
        min_ps = min(min_ps, ps)

    assert min_pp >= 2 * p.rp + p.margin * 0.99
    assert min_ps >= 1.0 + p.rp + p.margin * 0.99
    assert res.gap_pp >= p.margin * 0.99
    assert res.gap_ps >= p.margin * 0.99

import numpy as np

from project.profile import Profile


def test_c2_smoothness_and_kx3_start():
    prof = Profile(ramp=1.5, t1=15.0, t2=30.0)
    c1, c2 = 0.12, -0.09

    # At t=0: delta(0)=delta'(0)=delta''(0)=0, leading term is k*t^3
    h = 1e-5
    d0 = prof.delta(0.0, c1, c2)
    d1 = prof.delta(h, c1, c2)
    d2 = prof.delta(2 * h, c1, c2)
    assert abs(d0) < 1e-12
    assert abs((d1 - d0) / h) < 1e-9
    assert abs((d2 - 2 * d1 + d0) / (h * h)) < 1e-4
    # Exact k*t^3 leading coefficient = c1 * 10 / w^3
    assert np.isclose(d1 / (h**3), c1 * 10.0 / (prof.w**3), rtol=1e-4)

    # Continuity of delta, delta', delta'' at every joint
    joints = [prof.w, prof.ta, prof.ta + prof.w, prof.t1, prof.t2]
    for tj in joints:
        eps = 1e-4
        val_l = prof.delta(tj - eps, c1, c2)
        val_r = prof.delta(tj + eps, c1, c2)
        assert abs(val_l - val_r) < 1e-4
        # first derivative left vs right
        fp_l = (prof.delta(tj, c1, c2) - prof.delta(tj - eps, c1, c2)) / eps
        fp_r = (prof.delta(tj + eps, c1, c2) - prof.delta(tj, c1, c2)) / eps
        assert abs(fp_l - fp_r) < 1e-3
        # second derivative left vs right
        fpp_l = (
            prof.delta(tj, c1, c2)
            - 2 * prof.delta(tj - eps, c1, c2)
            + prof.delta(tj - 2 * eps, c1, c2)
        ) / (eps * eps)
        fpp_r = (
            prof.delta(tj + 2 * eps, c1, c2)
            - 2 * prof.delta(tj + eps, c1, c2)
            + prof.delta(tj, c1, c2)
        ) / (eps * eps)
        assert abs(fpp_l - fpp_r) < 2e-2


def test_bound_and_integral_and_constant_after_t2():
    prof = Profile(ramp=1.5, t1=15.0, t2=30.0)
    c1, c2 = 0.15, -0.21
    v0 = 1.2566
    ts = np.linspace(0.0, 45.0, 45001)  # 1 ms grid
    d = prof.delta(ts, c1, c2)
    assert np.max(np.abs(d)) <= max(abs(c1), abs(c2)) + 1e-12

    # Constant after t2
    after = ts >= prof.t2
    assert np.allclose(d[after], c2, atol=1e-12)

    # Integral theta(t) matches numerical trapezoid integration of v0 + delta(t)
    th_analytic = prof.theta(ts, c1, c2, v0)
    th_num = np.concatenate([[0.0], np.cumsum(0.5 * (d[:-1] + d[1:] + 2 * v0) * np.diff(ts))])
    assert np.max(np.abs(th_analytic - th_num)) < 1e-6

    # 2x2 solve hits exact displacements
    d1_req, d2_req = 1.7, -2.3
    k1, k2 = prof.coeffs(d1_req, d2_req)
    th1 = prof.theta(prof.t1, k1, k2, v0)
    th2 = prof.theta(prof.t2, k1, k2, v0)
    assert abs((th1 - v0 * prof.t1) - d1_req) < 1e-12
    assert abs((th2 - th1 - v0 * (prof.t2 - prof.t1)) - d2_req) < 1e-12

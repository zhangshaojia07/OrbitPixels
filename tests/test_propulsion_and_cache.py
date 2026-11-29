"""Tests for physically constrained satellite propulsion (ACS3 Solar Sail & NEXT-C Thruster)
and persistent binary .orbitbin caching."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from project.cache import (
    build_binary_bundle_bytes,
    compute_cache_key,
    get_bundle_path,
    list_demos,
    save_cached_demo,
)
from project.catalog import Catalog, load_catalog
from project.propulsion import (
    AU_M,
    DAY_SEC,
    G0_SI,
    G_SI,
    M_SUN_KG,
    YEAR_SEC,
    sail_advance,
    sail_k_max,
    select_thruster_operating_point,
    thruster_advance,
)
from project.render_ref import brightness_at
from project.scene import Params
from project.server import create_app
from project.solver import solve


def test_analytical_propulsion_integrals_match_numerical_quadrature():
    mu = np.array([G_SI * M_SUN_KG])
    r0 = np.array([0.25 * AU_M])
    w0 = np.sqrt(mu / (r0 ** 3))

    # 1. Solar sail (ACS3): prograde and retrograde against fine numerical quadrature
    k_max, _ = sail_k_max(mu, np.array([1.0]))
    for sign in (1.0, -1.0):
        b = sign * 3.0 * k_max / mu
        T = 0.4 * YEAR_SEC
        slew = 70.5
        dth_a, w1_a = sail_advance(w0, b, T, slew)
        t_g = np.linspace(0.0, T - slew, 100_001)
        w_g = w0[0] / (1.0 + b[0] * w0[0] * t_g)
        dth_n = w0[0] * slew + np.trapezoid(w_g, t_g)
        assert abs(dth_a[0] - dth_n) / dth_n < 1e-11
        assert abs(w1_a[0] - w_g[-1]) / w_g[-1] < 1e-14

    # 2. Variable-mass thruster (NEXT-C): tiny and large burns, prograde and retrograde
    ve = G0_SI * 4155.0
    F = 0.235
    m0 = np.array([610.0])
    for sigma in (0.0, 50.0, -50.0, 3.0e6, -3.0e6):
        dur = 4.0e6
        dth_a, w1_a, m1_a = thruster_advance(w0, mu, m0, F, ve, np.array([sigma]), dur)
        tau = abs(sigma)
        if tau == 0.0:
            assert np.isclose(dth_a[0], w0[0] * dur, rtol=1e-14)
            assert np.isclose(w1_a[0], w0[0], rtol=1e-14)
            assert np.isclose(m1_a[0], m0[0], rtol=1e-14)
            continue
        sgn = 1.0 if sigma > 0 else -1.0
        t_g = np.linspace(0.0, tau, 100_001)
        m_g = m0[0] - (F / ve) * t_g
        v0 = np.cbrt(mu[0] * w0[0])
        v_g = v0 - sgn * ve * np.log(m0[0] / m_g)
        w_g = (v_g ** 3) / mu[0]
        dth_n = np.trapezoid(w_g, t_g) + w_g[-1] * (dur - tau)
        assert abs(dth_a[0] - dth_n) / dth_n < 1e-12
        assert abs(w1_a[0] - w_g[-1]) / w_g[-1] < 1e-14
        assert abs(m1_a[0] - m_g[-1]) < 1e-12


def test_physical_scaling_laws():
    mu = np.array([G_SI * M_SUN_KG])
    # Higher stellar luminosity -> greater solar sail acceleration
    k_dim, _ = sail_k_max(mu, np.array([0.2]))
    k_bright, _ = sail_k_max(mu, np.array([2.0]))
    assert k_bright[0] > k_dim[0]

    # Larger spacecraft mass -> lower solar sail acceleration
    k_light, _ = sail_k_max(mu, np.array([1.0]), sail_mass_kg=16.0)
    k_heavy, _ = sail_k_max(mu, np.array([1.0]), sail_mass_kg=32.0)
    assert np.isclose(k_heavy[0], 0.5 * k_light[0], rtol=1e-12)

    # Higher thruster force -> shorter first-transition duration & burn time (all else equal)
    rng = np.random.default_rng(11)
    imgs = [rng.uniform(0.1, 0.9, size=(4, 4, 3)) for _ in range(3)]
    cat = load_catalog()
    res_low = solve(imgs, Params(propulsion_mode="thruster", thruster_max_n=0.05), cat)
    res_high = solve(imgs, Params(propulsion_mode="thruster", thruster_max_n=0.50), cat)
    tr_low = res_low.propulsion_summary["transitions"][0]
    tr_high = res_high.propulsion_summary["transitions"][0]
    assert tr_high["duration_days"] < tr_low["duration_days"]
    assert tr_high["max_burn_days"] < tr_low["max_burn_days"]


def test_three_image_both_propulsion_modes_invariants():
    rng = np.random.default_rng(21)
    imgs = [rng.uniform(0.05, 0.95, size=(5, 5, 3)) for _ in range(3)]
    cat = load_catalog()

    res_thr = solve(imgs, Params(propulsion_mode="thruster"), cat)
    res_sail = solve(imgs, Params(propulsion_mode="solar_sail"), cat)

    # Independently calculated timelapse durations
    assert res_thr.propulsion_summary["feasible"] is True
    assert res_sail.propulsion_summary["feasible"] is True
    assert res_thr.propulsion_summary["total_transition_days"] != res_sail.propulsion_summary["total_transition_days"]

    for res in (res_thr, res_sail):
        # Real NASA planetary periods remain strictly unchanged across all epochs
        flat_pl = cat.flat_planet_index(res.star_idx, res.planet_local)
        expected_wp = (2.0 * np.pi / (cat.pl_per[flat_pl] * DAY_SEC)).reshape(res.shape)
        np.testing.assert_allclose(res.omega_planet_si, expected_wp, rtol=1e-14)
        for ep in res.epochs:
            np.testing.assert_array_equal(ep.omega_planet, res.omega_planet_si)

        # Phase, turns, and satellite omega continuity across all consecutive epochs
        for e1, e2 in zip(res.epochs, res.epochs[1:]):
            th1, tr1, om1, ws1, m1 = e1.at_full(1.0)
            np.testing.assert_allclose(th1, e2.phase, atol=1e-12)
            np.testing.assert_array_equal(tr1, e2.turns)
            np.testing.assert_allclose(ws1, e2.omega_sat, rtol=1e-12)
            assert np.isclose(e2.years_start, e1.years_start + e1.duration_years, rtol=1e-14)
            # Satellite orbit respects physical clearance bounds [r_min, r_max]
            r_sat = np.cbrt(res.mu_si / (ws1 * ws1))
            assert np.all(r_sat >= res.r_sat_min_m * (1.0 - 1e-6))
            assert np.all(r_sat <= res.r_sat_max_m * (1.0 + 1e-6))

        # Accurate eclipse reconstruction at every formed image timestamp
        for t, target in zip(res.formation_times, res.targets):
            np.testing.assert_allclose(brightness_at(res, t), target, atol=2e-6)

    # Propellant conservation (monotonically non-increasing mass, never below dry mass)
    masses = [ep.mass_start for ep in res_thr.epochs if ep.mass_start is not None]
    for m_prev, m_next in zip(masses, masses[1:]):
        assert np.all(m_next <= m_prev + 1e-12)
        assert np.all(m_next >= res_thr.params.thruster_dry_mass_kg - 1e-9)
    assert res_thr.propulsion_summary["max_propellant_used_kg"] > 0.0


def test_limiting_cases_and_infeasibility_reporting():
    rng = np.random.default_rng(33)
    imgs = [rng.uniform(0.15, 0.85, size=(3, 3, 3)) for _ in range(3)]
    cat = load_catalog()

    # Zero thrust -> infeasible cleanly reported
    res_zero_f = solve(imgs, Params(propulsion_mode="thruster", thruster_max_n=0.0), cat)
    assert res_zero_f.propulsion_summary["feasible"] is False

    # Insufficient electrical power (< 0.54 kW NEXT-C minimum) -> infeasible
    op_low = select_thruster_operating_point(0.1)
    assert op_low.feasible is False
    res_low_p = solve(imgs, Params(propulsion_mode="thruster", thruster_avail_power_kw=0.1), cat)
    assert res_low_p.propulsion_summary["feasible"] is False

    # Zero xenon propellant -> infeasible (no silent refuelling)
    res_no_fuel = solve(imgs, Params(propulsion_mode="thruster", thruster_prop_mass_kg=0.0), cat)
    assert res_no_fuel.propulsion_summary["feasible"] is False

    # Missing astronomical data (st_mass = None) -> raises clear ValueError instead of inventing data
    bad_cat = Catalog({
        "source": "Synthetic Missing",
        "stars": [{
            "name": "Missing-1", "teff": 5800.0, "st_rad": 1.0, "st_mass": None,
            "mass_src": "missing", "spectype": "G2V", "dist": 10.0, "src": "Test",
            "planets": [{"name": "Missing-1 b", "rade": 1.0, "per": 10.0, "a": 20.0, "rp": 0.01, "teq": 600.0, "ptype": 0}],
        }],
    })
    try:
        solve(imgs[:2], Params(propulsion_mode="solar_sail"), bad_cat)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_binary_cache_and_api_demo_store(tmp_path):
    client = TestClient(create_app(Params(propulsion_mode="thruster"), default_res=4, demos_dir=tmp_path))

    # First call: cache miss -> solves, writes .orbitbin, registers in index.json
    r1 = client.post(
        "/api/solve-demo",
        data={"res": 4, "count": 3, "propulsion_mode": "thruster", "response_format": "binary"},
    )
    assert r1.status_code == 200
    j1 = r1.json()
    assert j1["cached"] is False
    assert j1["bundle_url"].startswith("/api/demos/")
    demo_id = j1["demo_id"]

    # Second identical call: instant cache hit!
    r2 = client.post(
        "/api/solve-demo",
        data={"res": 4, "count": 3, "propulsion_mode": "thruster", "response_format": "binary"},
    )
    assert r2.status_code == 200
    j2 = r2.json()
    assert j2["cached"] is True
    assert j2["demo_id"] == demo_id

    # Listing & downloading binary bundle
    demos = client.get("/api/demos").json()["demos"]
    assert any(d["id"] == demo_id for d in demos)
    b_resp = client.get(j1["bundle_url"])
    assert b_resp.status_code == 200
    assert b_resp.content[:8] == b"ORBITBN1"

    # Switching propulsion mode produces an independent cache entry
    r3 = client.post(
        "/api/solve-demo",
        data={"res": 4, "count": 3, "propulsion_mode": "solar_sail", "response_format": "binary"},
    )
    assert r3.status_code == 200
    assert r3.json()["demo_id"] != demo_id

    # Delete removes entry
    d_resp = client.delete(f"/api/demos/{demo_id}")
    assert d_resp.status_code == 200
    assert get_bundle_path(demo_id, tmp_path) is None


def test_direct_video_skips_accelerating_intro():
    rng = np.random.default_rng(77)
    imgs = [rng.uniform(0.1, 0.9, size=(3, 3, 3)) for _ in range(8)]
    cat = load_catalog()
    res = solve(imgs, Params(propulsion_mode="thruster", video_fps=30.0, direct_video=True), cat)

    # No initial sync hold, exact 1/30 s per frame from frame 0 through the last frame
    assert all(seg["kind"] not in ("sync", "hold") for seg in res.timeline)
    np.testing.assert_allclose(res.duration, len(imgs) / 30.0, rtol=1e-9)
    np.testing.assert_allclose(res.formation_times, [(j + 1) / 30.0 for j in range(len(imgs))], rtol=1e-9)
    for t, target in zip(res.formation_times, res.targets):
        np.testing.assert_allclose(brightness_at(res, t), target, atol=2e-6)


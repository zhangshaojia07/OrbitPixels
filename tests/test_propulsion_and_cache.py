"""Tests for NASA ACS3 solar-sail observation-satellite propulsion and .orbitbin caching."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from project.cache import get_bundle_path
from project.catalog import Catalog, load_catalog
from project.propulsion import (
    AU_M,
    DAY_SEC,
    G_SI,
    M_SUN_KG,
    YEAR_SEC,
    sail_advance,
    sail_k_max,
)
from project.render_ref import brightness_at
from project.scene import Params
from project.server import create_app
from project.solver import solve


def test_analytical_solar_sail_integral_matches_numerical_quadrature():
    mu = np.array([G_SI * M_SUN_KG])
    r0 = np.array([0.25 * AU_M])
    w0 = np.sqrt(mu / (r0 ** 3))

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


def test_physical_scaling_laws():
    mu = np.array([G_SI * M_SUN_KG])
    k_dim, _ = sail_k_max(mu, np.array([0.2]))
    k_bright, _ = sail_k_max(mu, np.array([2.0]))
    assert k_bright[0] > k_dim[0]

    k_light, _ = sail_k_max(mu, np.array([1.0]), sail_mass_kg=16.0)
    k_heavy, _ = sail_k_max(mu, np.array([1.0]), sail_mass_kg=32.0)
    assert np.isclose(k_heavy[0], 0.5 * k_light[0], rtol=1e-12)

    # Larger sail area -> shorter transition duration (all else equal)
    rng = np.random.default_rng(11)
    imgs = [rng.uniform(0.1, 0.9, size=(4, 4, 3)) for _ in range(3)]
    cat = load_catalog()
    res_small = solve(imgs, Params(propulsion_mode="solar_sail", sail_area_m2=40.0), cat)
    res_large = solve(imgs, Params(propulsion_mode="solar_sail", sail_area_m2=160.0), cat)
    assert res_large.propulsion_summary["transitions"][0]["duration_days"] < res_small.propulsion_summary["transitions"][0]["duration_days"]


def test_solar_sail_multi_frame_invariants():
    rng = np.random.default_rng(21)
    imgs = [rng.uniform(0.05, 0.95, size=(5, 5, 3)) for _ in range(3)]
    cat = load_catalog()

    res = solve(imgs, Params(propulsion_mode="solar_sail"), cat)
    assert res.propulsion_summary["feasible"] is True
    np.testing.assert_allclose(res.star_rgb, 1.0)

    # Real NASA planetary periods remain strictly unchanged across all epochs
    flat_pl = cat.flat_planet_index(res.star_idx, res.planet_local)
    expected_wp = (2.0 * np.pi / (cat.pl_per[flat_pl] * DAY_SEC)).reshape(res.shape)
    np.testing.assert_allclose(res.omega_planet_si, expected_wp, rtol=1e-14)
    for ep in res.epochs:
        np.testing.assert_array_equal(ep.omega_planet, res.omega_planet_si)

    # Phase, turns, and satellite omega continuity across all consecutive epochs
    for e1, e2 in zip(res.epochs, res.epochs[1:]):
        th1, tr1, om1, ws1 = e1.at_full(1.0)
        np.testing.assert_allclose(th1, e2.phase, atol=1e-12)
        np.testing.assert_array_equal(tr1, e2.turns)
        np.testing.assert_allclose(ws1, e2.omega_sat, rtol=1e-12)
        assert np.isclose(e2.years_start, e1.years_start + e1.duration_years, rtol=1e-14)
        r_sat = np.cbrt(res.mu_si / (ws1 * ws1))
        assert np.all(r_sat >= res.r_sat_min_m * (1.0 - 1e-6))
        assert np.all(r_sat <= res.r_sat_max_m * (1.0 + 1e-6))

    # Accurate greyscale eclipse reconstruction at every formed frame timestamp
    for t, target in zip(res.formation_times, res.targets):
        np.testing.assert_allclose(brightness_at(res, t), target, atol=2e-6)


def test_missing_astronomical_data_raises_value_error():
    rng = np.random.default_rng(33)
    imgs = [rng.uniform(0.15, 0.85, size=(3, 3, 3)) for _ in range(2)]
    bad_cat = Catalog({
        "source": "Synthetic Missing",
        "stars": [{
            "name": "Missing-1", "teff": 5800.0, "st_rad": 1.0, "st_mass": None,
            "mass_src": "missing", "spectype": "G2V", "dist": 10.0, "src": "Test",
            "planets": [{"name": "Missing-1 b", "rade": 1.0, "per": 10.0, "a": 20.0, "rp": 0.01, "teq": 600.0, "ptype": 0}],
        }],
    })
    try:
        solve(imgs, Params(propulsion_mode="solar_sail"), bad_cat)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_binary_cache_and_api_demo_store(tmp_path):
    client = TestClient(create_app(Params(propulsion_mode="solar_sail"), default_res=4, demos_dir=tmp_path, captures_dir=tmp_path / "captures"))

    r1 = client.post(
        "/api/solve-demo",
        data={"res": 4, "count": 3, "propulsion_mode": "solar_sail", "response_format": "binary"},
    )
    assert r1.status_code == 200
    j1 = r1.json()
    assert j1["cached"] is False
    assert j1["bundle_url"].startswith("/api/demos/")
    demo_id = j1["demo_id"]

    # Second identical call: instant cache hit
    r2 = client.post(
        "/api/solve-demo",
        data={"res": 4, "count": 3, "propulsion_mode": "solar_sail", "response_format": "binary"},
    )
    assert r2.status_code == 200
    j2 = r2.json()
    assert j2["cached"] is True
    assert j2["demo_id"] == demo_id

    demos = client.get("/api/demos").json()["demos"]
    assert any(d["id"] == demo_id for d in demos)
    b_resp = client.get(j1["bundle_url"])
    assert b_resp.status_code == 200
    assert b_resp.content[:8] == b"ORBITBN1"

    # Changing sail area produces an independent cache entry
    r3 = client.post(
        "/api/solve-demo",
        data={"res": 4, "count": 3, "propulsion_mode": "solar_sail", "sail_area_m2": 120, "response_format": "binary"},
    )
    assert r3.status_code == 200
    assert r3.json()["demo_id"] != demo_id

    d_resp = client.delete(f"/api/demos/{demo_id}")
    assert d_resp.status_code == 200
    assert get_bundle_path(demo_id, tmp_path) is None


def test_direct_video_skips_accelerating_intro():
    rng = np.random.default_rng(77)
    imgs = [rng.uniform(0.1, 0.9, size=(3, 3, 3)) for _ in range(8)]
    cat = load_catalog()
    res = solve(imgs, Params(propulsion_mode="solar_sail", video_fps=30.0, direct_video=True), cat)

    assert all(seg["kind"] not in ("sync", "hold") for seg in res.timeline)
    np.testing.assert_allclose(res.duration, len(imgs) / 30.0, rtol=1e-9)
    np.testing.assert_allclose(res.formation_times, [(j + 1) / 30.0 for j in range(len(imgs))], rtol=1e-9)
    for t, target in zip(res.formation_times, res.targets):
        np.testing.assert_allclose(brightness_at(res, t), target, atol=2e-6)

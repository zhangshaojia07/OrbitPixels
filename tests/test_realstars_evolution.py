"""Regressions for multi-frame orbital evolution, Kepler TTV bounds, and local video solving."""
import shutil
import subprocess

import numpy as np
from fastapi.testclient import TestClient

from project.catalog import load_catalog
from project.catalog_solver import solve as catalog_solve
from project.profile import TAU, clock_at
from project.render_ref import brightness_at, state_at
from project.scene import Params
from project.server import create_app
from project.solver import solve


def test_port_preserves_catalog_assignments_and_epoch_continuity():
    rng = np.random.default_rng(4)
    images = [rng.random((3, 3, 3)) for _ in range(3)]
    images[0][0] = 0
    images[1][0] = 1
    p = Params(propulsion_mode='kepler_ttv')
    cat = load_catalog()
    selected = catalog_solve(images[0], images[1], p, cat)
    result = solve(images, p, cat)
    np.testing.assert_array_equal(result.star_idx, selected.star_idx)
    np.testing.assert_array_equal(result.planet_local, selected.planet_local)
    np.testing.assert_allclose(result.star_rgb, 1.0)
    np.testing.assert_array_equal(result.catalog_omega, selected.omega / p.years_per_second)
    assert np.all(result.epochs[0].phase == 0)
    assert np.all(result.epochs[0].q == 0)
    for first, second in zip(result.epochs, result.epochs[1:]):
        for actual, expected in zip(first.at(1), (second.phase, second.turns, second.omega)):
            np.testing.assert_array_equal(actual, expected)
        assert second.years_start == first.years_start + first.duration_years
    for t, target in zip(result.formation_times, result.targets):
        np.testing.assert_allclose(brightness_at(result, t), target, atol=5e-6)
    sync = result.timeline[0]
    assert sync['kind'] == 'sync' and sync['start'] == 0 and sync['end'] == p.hold
    assert clock_at(result, sync['start'] + .1)[3] == 0.0
    assert clock_at(result, sync['end'] - .1)[3] == 0.0
    hold = next(s for s in result.timeline if s['kind'] == 'hold')
    assert clock_at(result, hold['start'] + .1)[3] == clock_at(result, hold['end'] - .1)[3]


def test_port_api_retains_catalog_and_all_siblings(tmp_path):
    client = TestClient(create_app(Params(), default_res=3, demos_dir=tmp_path / 'demos', captures_dir=tmp_path / 'captures'))
    info = client.get('/api/config').json()
    assert info['catalog']['star_count'] > 9000
    assert info['default_res'] == 3
    data = client.post('/api/solve-demo', data={'res': 3, 'count': 3}).json()
    assert data['report']['image_count'] == 3 and len(data['epochs']) == 5
    assert len(data['images_b64']) == 3
    assert 'orbit_dir_b64' in data
    cat = load_catalog()
    multi = next(i for i, s in enumerate(cat.stars) if len(s['planets']) > 1)
    star = client.get(f'/api/star/{multi}').json()
    assert len(star['planets']) == len(cat.stars[multi]['planets'])
    assert all(pl['sib_phi'] == 0 for pl in star['planets'])


def test_measured_amplitudes_constrain_all_epochs(monkeypatch):
    from project import timing
    rng = np.random.default_rng(18)
    images = [rng.random((4, 4, 3)) for _ in range(3)]
    real = solve(images, Params(propulsion_mode='kepler_ttv'))
    fits = [row.copy() for row in timing.load_fits()]
    for f in fits:
        f['amplitude_min'] /= 2
        f['sigma_min'] /= 2
        f['period_fraction'] = timing.fractional_period_amplitude(
            f['orbit_days'], f['modulation_days'], f['amplitude_min'], f['sigma_days'], f['sigma_min'])
    monkeypatch.setattr(timing, 'load_fits', lambda: fits)
    smaller = solve(images, Params(propulsion_mode='kepler_ttv'))
    np.testing.assert_array_equal(real.initial_omega, smaller.initial_omega)
    np.testing.assert_array_equal(real.star_idx, smaller.star_idx)
    np.testing.assert_allclose(smaller.period_fraction, real.period_fraction / 2)
    assert smaller.epochs[1].duration_years > 1.99 * real.epochs[1].duration_years
    assert not np.allclose(smaller.epochs[1].q, real.epochs[1].q, atol=1e-12)
    for result in (real, smaller):
        for e in result.epochs:
            for u in (0., .5, 1.):
                ratio = e.at(u)[2] / result.initial_omega
                assert np.all(ratio >= 1 / (1 + result.period_fraction) - 1e-14)
                assert np.all(ratio <= 1 / (1 - result.period_fraction) + 1e-14)
        for t, target in zip(result.formation_times, result.targets):
            np.testing.assert_allclose(brightness_at(result, t), target, atol=2e-6)


def test_actual_and_analogue_sources():
    from types import SimpleNamespace
    from project.timing import load_fits, match_fits, name_key
    fits = load_fits()
    catalogue = load_catalog()
    known = {name_key(f['planet']) for f in fits}
    entries = [(si, pi, p) for si, s in enumerate(catalogue.stars) for pi, p in enumerate(s['planets'])]
    direct = next(e for e in entries if name_key(e[2]['name']) in known)
    other = next(e for e in entries if name_key(e[2]['name']) not in known)
    assignment = SimpleNamespace(shape=(2,), star_idx=np.array([direct[0], other[0]]),
                                 planet_local=np.array([direct[1], other[1]]))
    indices, actual, h = match_fits(catalogue, assignment)
    assert list(actual) == [1, 0]
    assert name_key(fits[indices[0]]['planet']) == name_key(direct[2]['name'])
    assert indices[1] == np.argmin([abs(np.log(f['orbit_days'] / other[2]['per'])) for f in fits])
    assert h.tolist() == [fits[i]['period_fraction'] for i in indices]


def test_accelerating_timeline_and_local_video_endpoint(tmp_path):
    rng = np.random.default_rng(7)
    frames = [rng.random((3, 3, 3)) for _ in range(12)]
    p = Params(video_fps=30.0)
    res = solve(frames, p)
    ft = res.formation_times
    dt12 = ft[1] - ft[0]
    dt23 = ft[2] - ft[1]
    dt34 = ft[3] - ft[2]
    dt_last = ft[-1] - ft[-2]
    assert dt12 > dt23 > dt34 > dt_last
    np.testing.assert_allclose(dt_last, 1.0 / 30.0, rtol=1e-6)
    for t, target in zip(res.formation_times, res.targets):
        np.testing.assert_allclose(brightness_at(res, t), target, atol=2e-6)

    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        vid = tmp_path / 'sample.mp4'
        subprocess.run(
            [ffmpeg, '-y', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=duration=0.4:size=32x32:rate=30',
             '-pix_fmt', 'yuv420p', str(vid)],
            check=True,
        )
        client = TestClient(create_app(Params(), default_res=4, demos_dir=tmp_path / 'demos', captures_dir=tmp_path / 'captures'))
        with vid.open('rb') as f:
            resp = client.post(
                '/api/solve-video',
                files={'video': ('sample.mp4', f, 'video/mp4')},
                data={'res': 4, 'video_fps': 30, 'max_frames': 10},
            )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload['report']['image_count'] >= 4
        assert payload['timeline'][0]['kind'] == 'sync'

        # Verify non-1:1 (16:9) video preserves aspect ratio and packs raw_frames_u8
        wide_vid = tmp_path / 'wide.mp4'
        subprocess.run(
            [ffmpeg, '-y', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=duration=0.25:size=64x36:rate=30',
             '-pix_fmt', 'yuv420p', str(wide_vid)],
            check=True,
        )
        with wide_vid.open('rb') as f:
            wresp = client.post(
                '/api/solve-video',
                files={'video': ('wide.mp4', f, 'video/mp4')},
                data={'res': 16, 'video_fps': 30, 'max_frames': 4, 'response_format': 'binary'},
            )
        assert wresp.status_code == 200
        wjson = wresp.json()
        bundle = client.get(wjson['bundle_url']).content
        assert bundle[:8] == b'ORBITBN1'
        import json, struct
        hlen = struct.unpack('<I', bundle[8:12])[0]
        hdr = json.loads(bundle[12:12 + hlen])
        assert hdr['report']['shape'] == [9, 16]
        assert 'raw_frames_u8' in hdr['buffers']


def test_occlusion_branch_minimizes_frame_to_frame_wiggle():
    rng = np.random.default_rng(42)
    base = rng.uniform(0.15, 0.85, size=(4, 4, 3))
    frames = [base.copy() for _ in range(4)] + [
        np.clip(base + 0.08 * np.sin(0.5 * k), 0.05, 0.95) for k in range(6)
    ]
    res = solve(frames, Params(video_fps=30.0))

    signed_angles = []
    for t, target in zip(res.formation_times, res.targets):
        np.testing.assert_allclose(brightness_at(res, t), target, atol=2e-6)
        theta, _, _ = state_at(res, t)
        signed = (theta + np.pi) % TAU - np.pi
        signed_angles.append(signed)

    for k in range(1, 4):
        np.testing.assert_allclose(signed_angles[k], signed_angles[k - 1], atol=2e-3)

    for k in range(1, len(signed_angles)):
        prev_a = signed_angles[k - 1]
        curr_a = signed_angles[k]
        assert np.all(np.abs(curr_a - prev_a) <= np.abs(-curr_a - prev_a) + 1e-4)

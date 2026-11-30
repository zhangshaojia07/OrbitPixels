"""Small port-specific regressions; the original catalogue/optics tests remain."""
import numpy as np
from fastapi.testclient import TestClient
from project.catalog import doppler_beta, load_catalog, map_image_to_planckian, planck_rgb_linear
from project.scene import Params
from project.solver import solve
from project.catalog_solver import solve as catalog_solve
from project.profile import clock_at
from project.render_ref import brightness_at, star_rgb_at
from project.server import create_app


def test_port_preserves_catalog_assignments_and_epoch_continuity():
    rng=np.random.default_rng(4)
    images=[rng.random((3,3,3)) for _ in range(3)]
    images[0][0]=0
    images[1][0]=1
    p=Params(propulsion_mode='kepler_ttv')
    cat=load_catalog()
    selected=catalog_solve(images[0],images[1],p,cat)
    result=solve(images,p,cat)
    np.testing.assert_array_equal(result.star_idx,selected.star_idx)
    np.testing.assert_array_equal(result.planet_local,selected.planet_local)
    np.testing.assert_array_equal(result.star_teff_rest,cat.teff[selected.star_idx])
    assert len(result.image_star_rgb)==3 and len(result.image_teff_obs)==3
    np.testing.assert_array_equal(result.star_rgb,selected.star_rgb)
    np.testing.assert_array_equal(star_rgb_at(result,0.0),selected.star_rgb)
    mig=next(s for s in result.timeline if s['kind']=='migration')
    np.testing.assert_array_equal(star_rgb_at(result,0.5*(mig['start']+mig['end'])),selected.star_rgb)
    for j, t in enumerate(result.formation_times):
        np.testing.assert_allclose(star_rgb_at(result,t),result.image_star_rgb[j],atol=1e-12)
    np.testing.assert_array_equal(result.catalog_omega,selected.omega/p.years_per_second)
    assert np.all(result.epochs[0].phase==0)
    assert np.all(result.epochs[0].q==0)
    for first,second in zip(result.epochs,result.epochs[1:]):
        for actual,expected in zip(first.at(1),(second.phase,second.turns,second.omega)):
            np.testing.assert_array_equal(actual,expected)
        assert second.years_start==first.years_start+first.duration_years
    for t,target in zip(result.formation_times,result.targets):
        np.testing.assert_allclose(brightness_at(result,t),target,atol=2e-6)
    sync=result.timeline[0]
    assert sync['kind']=='sync' and sync['start']==0 and sync['end']==p.hold
    assert clock_at(result,sync['start']+.1)[3]==0.0
    assert clock_at(result,sync['end']-.1)[3]==0.0
    hold=next(s for s in result.timeline if s['kind']=='hold')
    assert clock_at(result,hold['start']+.1)[3]==clock_at(result,hold['end']-.1)[3]


def test_port_api_retains_catalog_and_all_siblings(tmp_path):
    client=TestClient(create_app(Params(),default_res=3,demos_dir=tmp_path/'demos',captures_dir=tmp_path/'captures'))
    info=client.get('/api/config').json()
    assert info['catalog']['star_count']>9000
    data=client.post('/api/solve-demo',data={'res':3,'count':3}).json()
    assert data['report']['image_count']==3 and len(data['epochs'])==5
    assert len(data['images_b64'])==3
    assert 'orbit_dir_b64' in data
    assert 'star_teff_rest_b64' in data
    assert len(data['image_star_rgb_u8_b64'])==3 and len(data['image_teff_obs_u16_b64'])==3
    cat=load_catalog()
    multi=next(i for i,s in enumerate(cat.stars) if len(s['planets'])>1)
    star=client.get(f'/api/star/{multi}').json()
    assert len(star['planets'])==len(cat.stars[multi]['planets'])
    assert all(pl['sib_phi']==0 for pl in star['planets'])


def test_measured_amplitudes_constrain_all_epochs(monkeypatch):
    from project import timing
    rng = np.random.default_rng(18)
    images = [rng.random((4, 4, 3)) for _ in range(3)]
    real = solve(images, Params(propulsion_mode='kepler_ttv'))
    # Change the measurements themselves, keeping the fractional fit uncertainty.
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
    assert indices[1] == np.argmin([abs(np.log(f['orbit_days']/other[2]['per'])) for f in fits])
    assert h.tolist() == [fits[i]['period_fraction'] for i in indices]


def test_planckian_locus_mapping_and_relativistic_doppler():
    # Assuming a 6000 K white reference, a 6000 K star hits target T_obs exactly
    temps = np.array([[2800.0, 6000.0], [14000.0, 5800.0]])
    pure = planck_rgb_linear(temps)
    pure[1, 1] = 0.0  # black pixel
    rest = np.full((2, 2), 6000.0)
    s_rgb, t_obs, alpha = map_image_to_planckian(pure, rest, broaden=0.22)
    assert np.all((s_rgb >= 0.0) & (s_rgb <= 1.0))
    assert np.all((alpha >= 0.0) & (alpha <= 1.0))
    np.testing.assert_allclose(t_obs[0, 0], 2800.0, rtol=0.01)
    np.testing.assert_allclose(t_obs[0, 1], 6000.0, rtol=0.01)
    np.testing.assert_allclose(t_obs[1, 0], 14000.0, rtol=0.01)
    assert alpha[1, 1] == 0.0
    assert t_obs[1, 1] == 6000.0

    # Non-white stars shifted by the same assume-white Doppler factor produce natural colour noise
    white_img = np.ones((1, 2, 3))
    nonwhite_rest = np.array([[3800.0, 9500.0]])
    s_nw, t_nw, _ = map_image_to_planckian(white_img, nonwhite_rest)
    np.testing.assert_allclose(t_nw, nonwhite_rest, rtol=0.01)
    assert s_nw[0, 0, 0] > s_nw[0, 0, 2]  # cool star stays warmer
    assert s_nw[0, 1, 2] > s_nw[0, 1, 0]  # hot star stays bluer

    # Off-locus green and magenta remain distinct with broadening
    off = np.array([[[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]])
    s_off, _, _ = map_image_to_planckian(off, np.full((1, 2), 6000.0), broaden=0.22)
    assert s_off[0, 0, 1] > s_off[0, 0, 0] and s_off[0, 0, 1] > s_off[0, 0, 2]
    assert s_off[0, 1, 0] > s_off[0, 1, 1] and s_off[0, 1, 2] > s_off[0, 1, 1]

    # Exact relativistic Doppler inversion: T_obs = T_rest * sqrt((1 - beta)/(1 + beta))
    b = doppler_beta(rest, t_obs)
    assert np.all(np.abs(b) < 1.0)
    assert b[0, 0] > 0.0  # 2800 K < 6000 K -> receding (redshift)
    assert b[1, 0] < 0.0  # 14000 K > 6000 K -> approaching (blueshift)
    assert b[1, 1] == 0.0
    recovered = rest * np.sqrt((1.0 - b) / (1.0 + b))
    np.testing.assert_allclose(recovered, t_obs, rtol=1e-12)


def test_accelerating_timeline_and_local_video_endpoint(tmp_path):
    import shutil
    import subprocess
    rng = np.random.default_rng(7)
    frames = [rng.random((3, 3, 3)) for _ in range(12)]
    p = Params(video_fps=30.0)
    res = solve(frames, p)
    # 1st->2nd step is longer than 2nd->3rd, which is longer than 3rd->4th,
    # and late steps converge to 1 / video_fps (30 fps)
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
        assert len(payload['image_star_rgb_u8_b64']) == payload['report']['image_count']
        assert payload['timeline'][0]['kind'] == 'sync'


def test_occlusion_branch_minimizes_frame_to_frame_wiggle():
    from project.profile import TAU
    from project.render_ref import state_at

    rng = np.random.default_rng(42)
    base = rng.uniform(0.15, 0.85, size=(4, 4, 3))
    # Mix of identical frames (static background) and smoothly changing frames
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

    # Identical consecutive frames should stay on the same occlusion side (no left/right flipping)
    for k in range(1, 4):
        np.testing.assert_allclose(signed_angles[k], signed_angles[k - 1], atol=2e-3)

    # Across all consecutive frames, the chosen occlusion side must be no farther
    # from the previous frame than the opposite (mirrored) occlusion side
    for k in range(1, len(signed_angles)):
        prev_a = signed_angles[k - 1]
        curr_a = signed_angles[k]
        assert np.all(np.abs(curr_a - prev_a) <= np.abs(-curr_a - prev_a) + 1e-4)

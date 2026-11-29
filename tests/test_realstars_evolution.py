"""Small port-specific regressions; the original catalogue/optics tests remain."""
import numpy as np
from fastapi.testclient import TestClient
from project.catalog import load_catalog
from project.scene import Params
from project.solver import solve
from project.catalog_solver import solve as catalog_solve
from project.profile import clock_at
from project.render_ref import brightness_at
from project.server import create_app


def test_port_preserves_catalog_assignments_and_epoch_continuity():
    rng=np.random.default_rng(4)
    images=[rng.random((3,3,3)) for _ in range(3)]
    images[0][0]=0
    images[1][0]=1
    p=Params()
    cat=load_catalog()
    selected=catalog_solve(images[0],images[1],p,cat)
    result=solve(images,p,cat)
    np.testing.assert_array_equal(result.star_idx,selected.star_idx)
    np.testing.assert_array_equal(result.planet_local,selected.planet_local)
    np.testing.assert_array_equal(result.star_rgb,selected.star_rgb)
    np.testing.assert_array_equal(result.catalog_omega,selected.omega/p.years_per_second)
    assert np.all(result.epochs[0].phase==0)
    assert np.all(result.epochs[0].q==0)
    for first,second in zip(result.epochs,result.epochs[1:]):
        for actual,expected in zip(first.at(1),(second.phase,second.turns,second.omega)):
            np.testing.assert_array_equal(actual,expected)
        assert second.years_start==first.years_start+first.duration_years
    for t,target in zip(result.formation_times,result.targets):
        np.testing.assert_allclose(brightness_at(result,t),target,atol=2e-6)
    hold=result.timeline[1]
    assert clock_at(result,hold['start']+.1)[3]==clock_at(result,hold['end']-.1)[3]


def test_port_api_retains_catalog_and_all_siblings():
    client=TestClient(create_app(Params(),default_res=3))
    info=client.get('/api/config').json()
    assert info['catalog']['star_count']>9000
    data=client.post('/api/solve-demo',data={'res':3,'count':3}).json()
    assert data['report']['image_count']==3 and len(data['epochs'])==5
    assert len(data['images_b64'])==3
    cat=load_catalog()
    multi=next(i for i,s in enumerate(cat.stars) if len(s['planets'])>1)
    star=client.get(f'/api/star/{multi}').json()
    assert len(star['planets'])==len(cat.stars[multi]['planets'])
    assert all(pl['sib_phi']==0 for pl in star['planets'])


def test_measured_amplitudes_constrain_all_epochs(monkeypatch):
    from project import timing
    rng = np.random.default_rng(18)
    images = [rng.random((4, 4, 3)) for _ in range(3)]
    real = solve(images, Params())
    # Change the measurements themselves, keeping the fractional fit uncertainty.
    fits = [row.copy() for row in timing.load_fits()]
    for f in fits:
        f['amplitude_min'] /= 2
        f['sigma_min'] /= 2
        f['period_fraction'] = timing.fractional_period_amplitude(
            f['orbit_days'], f['modulation_days'], f['amplitude_min'], f['sigma_days'], f['sigma_min'])
    monkeypatch.setattr(timing, 'load_fits', lambda: fits)
    smaller = solve(images, Params())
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

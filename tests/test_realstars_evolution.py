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

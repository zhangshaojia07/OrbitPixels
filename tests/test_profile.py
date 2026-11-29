import numpy as np
import pytest
from project.profile import advance, exprel


@pytest.mark.parametrize('q', [0,1e-14,-1e-14,.3,-.3])
def test_analytic_integral_and_kepler(q):
    duration=12345.
    omega=np.array([3.,7.,12.])
    phase=np.array([.1,2.,6.])
    turns=np.array([13,987,0],dtype=np.int64)
    end,laps,speed=advance(phase,turns,omega,q,duration)
    us=np.linspace(0,1,100001)
    numerical=np.trapezoid(omega[:,None]*np.exp(q*us),us,axis=1)*duration
    np.testing.assert_allclose(end+(laps-turns)*2*np.pi-phase,numerical,rtol=1e-11,atol=1e-9)
    np.testing.assert_allclose(speed,omega*np.exp(q),rtol=1e-14)
    a_ratio=np.exp(-2*q/3)
    np.testing.assert_allclose(speed**2*a_ratio**3,omega**2)


def test_small_and_large_time_stability():
    assert exprel(0)==1
    np.testing.assert_allclose(exprel(np.array([-1e-15,0,1e-15])),1,atol=1e-15)
    phase,laps,omega=advance(np.array([.125]),np.array([10**9]),np.array([2*np.pi]),np.array([1e-12]),1e8)
    assert np.isfinite(phase).all() and np.isfinite(omega).all()
    assert 0<=phase[0]<2*np.pi
    assert laps[0] >= 10**9+10**8

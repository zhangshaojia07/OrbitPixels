"""Match a sequence of eclipses using NASA systems and Kepler timing envelopes.

The original catalogue selector remains available, unmodified, in catalog_solver.
It supplies persistent star/planet assignments, real periods and visual geometry.
Only its old phase-offset solution is replaced by synchronised birth periods.
"""
import time
import numpy as np
from .catalog import load_catalog, map_image_to_planckian
from .catalog_solver import DAY_SEC, TWO_PI, to_luminance, solve as solve_catalog_pair
from .evolution import Result as EvolutionResult, solve_evolution
from .optics import eclipse_invert, eclipse_transmission, eclipse_camera
from .scene import Params
from .timing import match_fits


class Result(EvolutionResult):
    def report(self):
        errors=[]
        for j, target in enumerate(self.targets):
            e=self.epochs[2*j]
            theta,_,omega=e.at(1)
            radius=self.R0*(self.initial_omega/omega)**(2/3)
            actual=eclipse_transmission(theta,radius,self.rp_rs,self.params.eclipse_ratio)
            error=np.abs(actual-target)
            errors.append(dict(image=j,mean=float(error.mean()),max=float(error.max())))
        return dict(shape=list(self.shape),image_count=len(self.targets),
                    total_pixels=int(np.prod(self.shape)),unique_stars=self.unique_stars,
                    duration=self.duration,formation_times=self.formation_times,
                    total_years=self.epochs[-1].years_start+self.epochs[-1].duration_years,
                    solve_seconds=self.solve_seconds,errors=errors,timelapse=self.params.timelapse,
                    period_min_days=float((TWO_PI/self.catalog_omega*365.25).min()),
                    period_max_days=float((TWO_PI/self.catalog_omega*365.25).max()),
                    model='Kepler TTV-constrained frequency extrapolation')


def solve(images, params, catalog=None, legacy_catalog=None):
    # Preserve existing two-image Python callers and the original matching tests.
    if not isinstance(params, Params):
        return solve_catalog_pair(images, params, catalog, legacy_catalog)
    started=time.perf_counter()
    images=[np.asarray(im,dtype=np.float64) for im in images]
    if not images or images[0].ndim!=3 or images[0].shape[-1]!=3:
        raise ValueError('Upload one or more RGB PNG images')
    if any(im.shape!=images[0].shape or not np.isfinite(im).all() or
           np.any((im<0)|(im>1)) for im in images):
        raise ValueError('Images must be equally sized finite RGB arrays in [0,1]')
    cat=catalog or load_catalog()
    # Reuse compact-system filtering, uniqueness/multiplanet priorities and the
    # catalogue's established period/optical matching, once per entire sequence
    # (period/frequency matching is independent of star rest colour).
    selected=solve_catalog_pair(images[0],images[min(1,len(images)-1)],params,cat)
    preferred=selected.omega/params.years_per_second
    star_teff_rest=cat.teff[selected.star_idx]
    mapped=[map_image_to_planckian(im,star_teff_rest) for im in images]
    image_star_rgb=[m[0] for m in mapped]
    image_teff_obs=[m[1] for m in mapped]
    targets=[m[2] for m in mapped]
    def inverse(alpha,radius):
        return eclipse_invert(np.maximum(alpha,1e-12),radius,selected.rp_rs,params.eclipse_ratio,iters=32)
    fit_index, direct, fraction = match_fits(cat, selected)
    def transmission(theta, radius):
        return eclipse_transmission(theta, radius, selected.rp_rs, params.eclipse_ratio)
    evo=solve_evolution(targets,params,preferred,selected.a_rs,inverse,transmission,fraction)
    result=Result(**evo.__dict__)
    for key in ('star_idx','planet_local','rp_rs','unique_stars'):
        setattr(result,key,getattr(selected,key))
    result.star_teff_rest=star_teff_rest
    result.star_rgb_rest=selected.star_rgb
    result.image_star_rgb=image_star_rgb
    result.image_teff_obs=image_teff_obs
    result.star_rgb=selected.star_rgb
    result.orbit_dir=np.where(np.random.default_rng().integers(0,2,size=result.shape)==0,-1,1).astype(np.int8)
    result.fit_index, result.direct_fit = fit_index, direct
    result.period_fraction = fraction
    result.catalog_omega=preferred
    result.a_rs=result.R0
    result.z_cam=eclipse_camera(result.a_rs,result.rp_rs,params.eclipse_ratio)[0]
    result.phi=np.zeros(result.shape)
    result.omega=result.initial_omega*params.years_per_second
    reference_a=np.array([cat.stars[int(si)]['planets'][int(pi)]['a']
                         for si,pi in zip(result.star_idx.flat,result.planet_local.flat)]).reshape(result.shape)
    result.physical_radius=reference_a*(preferred/result.initial_omega)**(2/3)
    result.solve_seconds=time.perf_counter()-started
    return result

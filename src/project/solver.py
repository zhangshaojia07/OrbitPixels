"""Match a sequence of eclipses using NASA systems and satellite propulsion physics.

The original catalogue selector remains available in catalog_solver.
It supplies persistent star/planet assignments, real periods and visual geometry.
In propulsion modes ('thruster' | 'solar_sail'), real planetary orbital periods stay
strictly fixed and observation satellites orbiting the same host stars create the
required apparent eclipse phase shifts under NASA NEXT-C or NASA ACS3 constraints.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .catalog import load_catalog, map_image_to_planckian, planck_rgb_fast
from .catalog_solver import DAY_SEC, TWO_PI, to_luminance, solve as solve_catalog_pair
from .evolution import Result as EvolutionResult, solve_evolution, solve_propulsion_evolution
from .optics import eclipse_invert, eclipse_transmission, eclipse_camera
from .propulsion import YEAR_SEC
from .scene import Params
from .timing import match_fits


class Result(EvolutionResult):
    def report(self):
        errors = []
        is_prop = self.params.propulsion_mode in ("thruster", "solar_sail")
        for j, target in enumerate(self.targets):
            e = self.epochs[2 * j]
            theta, _, omega = e.at(1)
            radius = self.R0 if is_prop else self.R0 * (self.initial_omega / omega) ** (2 / 3)
            actual = eclipse_transmission(theta, radius, self.rp_rs, self.params.eclipse_ratio)
            error = np.abs(actual - target)
            errors.append(dict(image=j, mean=float(error.mean()), max=float(error.max())))
        if self.params.propulsion_mode == "solar_sail":
            model_name = "NASA ACS3 Solar Sail Observation Satellites"
        elif self.params.propulsion_mode == "thruster":
            model_name = "NASA NEXT-C Ion Thruster Observation Satellites"
        else:
            model_name = "Kepler TTV-constrained frequency extrapolation"
        out = dict(
            shape=list(self.shape),
            image_count=len(self.targets),
            total_pixels=int(np.prod(self.shape)),
            unique_stars=self.unique_stars,
            duration=self.duration,
            formation_times=self.formation_times,
            total_years=self.epochs[-1].years_start + self.epochs[-1].duration_years,
            solve_seconds=self.solve_seconds,
            errors=errors,
            timelapse=self.params.timelapse,
            period_min_days=float((TWO_PI / self.catalog_omega * 365.25).min()),
            period_max_days=float((TWO_PI / self.catalog_omega * 365.25).max()),
            propulsion_mode=self.params.propulsion_mode,
            model=model_name,
        )
        if self.propulsion_summary:
            out["propulsion"] = self.propulsion_summary
        return out


def solve(images, params, catalog=None, legacy_catalog=None, progress_cb=None):
    # Preserve existing two-image Python callers and the original matching tests.
    if not isinstance(params, Params):
        return solve_catalog_pair(images, params, catalog, legacy_catalog)
    started = time.perf_counter()
    images = [np.asarray(im, dtype=np.float64) for im in images]
    if not images or images[0].ndim != 3 or images[0].shape[-1] != 3:
        raise ValueError('Upload one or more RGB PNG images')
    if any(
        im.shape != images[0].shape or not np.isfinite(im).all() or np.any((im < 0) | (im > 1))
        for im in images
    ):
        raise ValueError('Images must be equally sized finite RGB arrays in [0,1]')
    cat = catalog or load_catalog()

    # Reuse compact-system filtering, uniqueness/multiplanet priorities and the
    # catalogue's established period/optical matching, once per entire sequence.
    selected = solve_catalog_pair(
        images[0],
        images[min(1, len(images) - 1)],
        params,
        cat,
        require_propulsion=params.require_propulsion_data,
    )
    preferred = selected.omega / params.years_per_second  # rad/yr (real NASA planet angular speed)
    star_teff_rest = cat.teff[selected.star_idx]
    rest_rgb = planck_rgb_fast(star_teff_rest)

    # Parallelise Planckian colour mapping across frames when multiple frames exist
    if len(images) > 1 and images[0].shape[0] * images[0].shape[1] >= 4096:
        n_workers = min(8, os.cpu_count() or 4, len(images))
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            mapped = list(
                pool.map(
                    lambda im: map_image_to_planckian(im, star_teff_rest, rest_rgb=rest_rgb),
                    images,
                )
            )
    else:
        mapped = [map_image_to_planckian(im, star_teff_rest, rest_rgb=rest_rgb) for im in images]

    image_star_rgb = [m[0] for m in mapped]
    image_teff_obs = [m[1] for m in mapped]
    targets = [m[2] for m in mapped]

    def inverse(alpha, radius):
        return eclipse_invert(np.clip(alpha, 0.0, 1.0), radius, selected.rp_rs, params.eclipse_ratio, iters=32)

    fit_index, direct, fraction = match_fits(cat, selected)
    flat_pl = cat.flat_planet_index(selected.star_idx, selected.planet_local)

    if params.propulsion_mode in ("thruster", "solar_sail"):
        # SI astronomical parameters from NASA catalogue (no invented values)
        mu_si = cat.st_mu_si[selected.star_idx]
        r_star_si = cat.st_rad_si[selected.star_idx]
        l_star_lsun = cat.st_lum_lsun[selected.star_idx]
        a_planet_si = cat.pl_a_m[flat_pl].reshape(selected.shape)
        omega_planet_si = (TWO_PI / (cat.pl_per[flat_pl] * DAY_SEC)).reshape(selected.shape)
        if not np.all(np.isfinite(mu_si) & (mu_si > 0) & np.isfinite(l_star_lsun) & (l_star_lsun > 0)):
            raise ValueError("Selected astronomical systems lack required stellar mass/luminosity data")

        star_names = [cat.stars[int(si)]["name"] for si in selected.star_idx.flat]
        planet_names = [cat.pl_names[int(fp)] for fp in flat_pl.flat]
        evo = solve_propulsion_evolution(
            targets,
            params,
            omega_planet_si,
            selected.a_rs,
            mu_si,
            r_star_si,
            a_planet_si,
            l_star_lsun,
            inverse,
            star_names=star_names,
            planet_names=planet_names,
            progress_cb=progress_cb,
        )
    else:
        def transmission(theta, radius):
            return eclipse_transmission(theta, radius, selected.rp_rs, params.eclipse_ratio)

        evo = solve_evolution(targets, params, preferred, selected.a_rs, inverse, transmission, fraction)

    result = Result(**{k: v for k, v in evo.__dict__.items() if k in EvolutionResult.__dataclass_fields__})
    # Carry extra propulsion diagnostics attached to evo
    for k, v in evo.__dict__.items():
        if k not in EvolutionResult.__dataclass_fields__:
            setattr(result, k, v)
    for key in ('star_idx', 'planet_local', 'rp_rs', 'unique_stars'):
        setattr(result, key, getattr(selected, key))
    result.star_teff_rest = star_teff_rest
    result.star_rgb_rest = selected.star_rgb
    result.image_star_rgb = image_star_rgb
    result.image_teff_obs = image_teff_obs
    result.star_rgb = selected.star_rgb
    result.orbit_dir = np.where(np.random.default_rng().integers(0, 2, size=result.shape) == 0, -1, 1).astype(np.int8)
    result.fit_index, result.direct_fit = fit_index, direct
    result.period_fraction = fraction
    result.catalog_omega = preferred
    result.a_rs = result.R0
    result.z_cam = eclipse_camera(result.a_rs, result.rp_rs, params.eclipse_ratio)[0]
    result.phi = np.zeros(result.shape)
    result.omega = result.initial_omega * params.years_per_second
    reference_a = cat.pl_a[flat_pl].reshape(result.shape)
    if params.propulsion_mode in ("thruster", "solar_sail"):
        # Planet physical semi-major axis remains FIXED; satellite radius is tracked separately.
        result.physical_radius = reference_a
        result.mass_reported = cat.st_mass_reported[selected.star_idx].astype(np.uint8)
        result.lum_reported = cat.st_lum_reported[selected.star_idx].astype(np.uint8)
    else:
        result.physical_radius = reference_a * (preferred / result.initial_omega) ** (2 / 3)
    result.solve_seconds = time.perf_counter() - started
    return result

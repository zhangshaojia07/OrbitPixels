"""Offline Kepler timing-fit selection and fractional frequency envelopes."""
import csv
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .paths import data_dir

SOURCE = 'https://arxiv.org/pdf/1606.01744#page=35'


def fractional_period_amplitude(period, modulation, amplitude_min, sigma_days, sigma_min):
    """Amplitude of (O-C)[n+1] - (O-C)[n], divided by ephemeris period.

    Use a two-standard-error inward margin on amplitude and modulation period.
    Our selected fits all have P/M < 0.1, where increasing M reduces the sine.
    """
    amplitude_days = (amplitude_min - 2 * sigma_min) / 1440
    return 2 * amplitude_days * np.sin(np.pi * period / (modulation + 2*sigma_days)) / period


def name_key(name):
    return re.sub(r'[^a-z0-9]', '', name.lower())


@lru_cache(maxsize=1)
def load_fits():
    with (data_dir() / 'kepler_ttv.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ('orbit_days','modulation_days','amplitude_min','sigma_days','sigma_min','scatter_min'):
            row[key] = float(row[key])
        row['count'] = int(row['count'])
        row['period_fraction'] = float(fractional_period_amplitude(
            row['orbit_days'], row['modulation_days'], row['amplitude_min'],
            row['sigma_days'], row['sigma_min']))
        if not 0 < row['period_fraction'] < 1:
            raise ValueError(f"Invalid timing fit for KOI {row['koi']}")
    return sorted(rows, key=lambda row: row['orbit_days'])


def match_fits(cat, assignment):
    """Vectorised matching of assigned catalog planets to Kepler TTV fits."""
    fits = load_fits()
    names = {name_key(row['planet']): i for i, row in enumerate(fits)}
    log_period = np.log([row['orbit_days'] for row in fits])
    frac_table = np.array([row['period_fraction'] for row in fits], dtype=np.float64)

    # Match all ~12k catalog planets once in vectorised NumPy (< 2 ms) instead of per pixel
    n_pl = len(cat.pl_per)
    cat_log_per = np.log(cat.pl_per)
    # Nearest log-period analogue via searchsorted on sorted log_period
    pos = np.searchsorted(log_period, cat_log_per)
    left = np.clip(pos - 1, 0, len(log_period) - 1)
    right = np.clip(pos, 0, len(log_period) - 1)
    pick_right = np.abs(cat_log_per - log_period[right]) < np.abs(cat_log_per - log_period[left])
    pl_indices = np.where(pick_right, right, left).astype(np.uint16)
    pl_actual = np.zeros(n_pl, dtype=np.uint8)

    # Override with direct name+period matches
    for flat_i, pname in enumerate(cat.pl_names):
        direct = names.get(name_key(pname))
        if direct is not None and abs(cat_log_per[flat_i] - log_period[direct]) < 0.01:
            pl_indices[flat_i] = direct
            pl_actual[flat_i] = 1

    flat_assigned = cat.flat_planet_index(assignment.star_idx, assignment.planet_local)
    indices = pl_indices[flat_assigned].reshape(assignment.shape)
    actual = pl_actual[flat_assigned].reshape(assignment.shape)
    fractions = frac_table[indices]
    return indices, actual, fractions

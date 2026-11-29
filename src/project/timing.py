"""Offline Kepler timing-fit selection and fractional frequency envelopes."""
import csv
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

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
    with Path(__file__).with_name('data').joinpath('kepler_ttv.csv').open() as stream:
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
    fits = load_fits()
    names = {name_key(row['planet']): i for i,row in enumerate(fits)}
    log_period = np.log([row['orbit_days'] for row in fits])
    indices = np.empty(assignment.shape, dtype=np.uint16)
    actual = np.zeros(assignment.shape, dtype=np.uint8)
    for pos in np.ndindex(assignment.shape):
        planet = cat.stars[assignment.star_idx[pos]]['planets'][assignment.planet_local[pos]]
        direct = names.get(name_key(planet['name']))
        # The published orbital periods are rounded; an identifier + period
        # check prevents a mistaken component/letter match from being labelled direct.
        if direct is not None and abs(np.log(planet['per']) - log_period[direct]) < .01:
            indices[pos] = direct
            actual[pos] = 1
        else:
            indices[pos] = np.argmin(abs(log_period - np.log(planet['per'])))
    fractions = np.array([row['period_fraction'] for row in fits])[indices]
    return indices, actual, fractions

"""Extract the offline cache from layout-preserving text of Holczer et al. Table 5.

Source: arXiv:1606.01744, pp. 35–44. Run from the repository root:
    python scripts/cache_kepler_fits.py table5.txt
"""
import csv
import re
import sys
from pathlib import Path


def extract_rows(lines):
    # Key by KOI so that a continuation cosine can invalidate its parent fit.
    fits = {}
    koi = None
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == 'Cos':
            fits.pop(koi, None)
            continue
        if not re.fullmatch(r'\d+\.\d+', fields[0]):
            continue
        koi = fields[0]
        if len(fields) < 10 or fields[2] != 'Cos':
            continue
        name = re.search(r'Kepler\s*-?\s*(\d+)([A-Z]?)([b-z])\b', line)
        if not name:
            continue
        period, modulation, sigma_m, amplitude, sigma_a, scatter, n = map(
            float, [fields[1], *fields[3:9]])
        if (n >= 20 and amplitude >= 5 * sigma_a and sigma_m <= modulation * .1
                and modulation <= 1460 and period < modulation / 10):
            planet = f'Kepler-{name[1]}{name[2]} {name[3]}'
            fits[koi] = (koi, planet, period, modulation, sigma_m, amplitude,
                         sigma_a, scatter, int(n))
    return fits.values()


if __name__ == '__main__':
    rows = extract_rows(Path(sys.argv[1]).read_text().splitlines())
    if not rows:
        raise ValueError('No qualifying Table 5 fits found')
    with Path('src/project/data/kepler_ttv.csv').open('w', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(('koi', 'planet', 'orbit_days', 'modulation_days', 'sigma_days',
                         'amplitude_min', 'sigma_min', 'scatter_min', 'count'))
        writer.writerows(rows)
    print(len(rows), 'quality-selected fits')

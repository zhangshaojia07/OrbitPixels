# Orbit Pixels — Out of Sync

Each pixel shows a star, an encoding planet and any known siblings drawn from the bundled NASA catalogue. All planets begin at the same angle. Slightly different eclipse phases reveal the luminance of each uploaded PNG. Kepler transit timing measurements constrain how the encoding planets can drift during subsequent reveals.

## Run on macOS

From this checkout, with Python 3.12 installed, run:

```sh
cd /Users/hercules/Projects/orbit-pixels
test -x .venv/bin/python || python3.12 -m venv .venv
source .venv/bin/activate
command -v uv >/dev/null || python -m pip install uv
uv sync --active --locked --inexact --python "$VIRTUAL_ENV/bin/python"
project serve --host 127.0.0.1 --port 8001 --res 32
```

Keep that terminal open. Open [Orbit Pixels in Safari](http://127.0.0.1:8001/) or run this in a second terminal:

```sh
open -a Safari http://127.0.0.1:8001/
```

The first installation may need internet access. The catalogue, timing fits, demo images and Three.js assets are bundled. On future starts, activate the same environment and run the final server command. If Safari cannot connect, check that the terminal reports Uvicorn running on the same address. A live backend responds to `curl -fsS http://127.0.0.1:8001/api/config` with catalogue counts.

Change **Resolution** to regenerate the sequence. An empty upload list uses the two bundled demo images. To use your own, choose **Add PNG images**, arrange the list and click **Generate**. Use the numbered thumbnails to seek to formations. Hover over a pixel for its timing source and frequency graph. Click a pixel to enter its real system, use **Tilt 3D** to orbit, and press **Esc** to return. Reveal, fast-forward and hold durations are in screen seconds. The hold pauses the shared physical clock.

## What the data determines

- The NASA Exoplanet Archive snapshot contains 10,400 hosts and 12,251 planets and candidates from the composite and TOI tables. The original catalogue selector assigns an identity once. Its catalogue period guides the choice of a positive constant birth frequency among the two eclipse-phase branches and neighbouring whole-turn solutions for the first reveal. The observed and simulated periods can differ substantially. [NASA planetary system fields](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html)
- The offline CSV contains 63 named planets from Table 5 of Holczer et al. (2016). Each row stores the KOI, planet, orbital period, fitted cosine amplitude and modulation period, their uncertainties, residual scatter and number of transit timings. These fits use the timing residuals relative to a linear ephemeris. Fitting the indexed observations accommodates gaps and avoids interpreting individual noisy transit intervals as real changes. Keep single-cosine fits with at least 20 timings, amplitude at least five times its fit error, modulation-period error at most 10%, modulation period at most 1,460 days, and orbital period below one tenth of the modulation period. The published fit supplies a range of measured timing behaviour without requiring a dissipation coefficient for each target. [Holczer et al., Table 5](https://arxiv.org/pdf/1606.01744#page=35)
- A match requires the same normalised planet name and catalogue period agreement within approximately 1%. Otherwise the solver uses the observed planet nearest in log orbital period and labels it as an analogue. All 63 donors have NASA counterparts. Donor periods span 5.91–60.33 days. Outside that span the nearest endpoint is an extrapolation. Orbital period alone cannot establish dynamical similarity.

For donor orbital period **P**, modulation period **M** and fitted timing amplitude **A**, take the difference between consecutive values of the fitted sinusoidal timing residual. Its maximum absolute difference is `2 A |sin(π P/M)|`. With P and M in days and A in minutes, the fractional period excursion used by the solver is

```text
h = 2 [(A − 2σA)/1440] sin(π P/(M + 2σM)) / P
ωmin = ωbirth / (1+h)
ωmax = ωbirth / (1−h)
```

The two-fit-error inward margin is a modelling choice. It uses the fitted periodic component only. For an analogue, transfer this dimensionless interval to the persistent planet’s simulated birth period. The bounds are absolute across all later epochs, so permitted deviations cannot compound from image to image.

For fast-forward duration D, starting frequency ωs and permitted endpoint ωe, set `q = log(ωe/ωs)`. A smooth effective frequency ramp gives `ω(t) = ωs exp(q t/D)`. Integrated phase through the fast-forward and reveal of physical duration R is

```text
θend = θstart + ωs D exprel(q) + ωe R
exprel(q) = expm1(q)/q, with exprel(0) = 1
```

For each planet, evaluate the mean ramp frequency at the lower bound, birth frequency and upper bound. D is large enough that each side of the birth solution spans at least one whole turn for every planet. The narrowest available phase range sets the shared clock. The inverse solver tries both eclipse branches and their nearest integer windings. It bisects only within the allowed endpoints, evaluates the eclipse with the changed effective radius, and prefers the solution closest to birth frequency. The same phase, complete turn count, radius and frequency carry into the next epoch. The effective Keplerian radius scales as ω to the power −2/3.

**Scientific assumption.** Observed TTVs fluctuate. Sustaining an independently chosen effective offset for thousands of years, and treating it as an effective circular orbit for display, is a hypothetical extrapolation. The inspector distinguishes catalogue periods, fitted measurements, permitted variations and the optimiser’s selected endpoint. The renderer encodes **linear luminance** through eclipse geometry. The visible result also includes the star’s colour, limb-darkening and dark-blue background.

## CLI and verification

```sh
project solve img1.png img2.png img3.png --res 32 --gif out.gif --json sequence.json
python -m pytest -q
node tests/js/kinematics.test.mjs
node tests/js/evolution.test.mjs
```

With Playwright and its Chromium browser installed, `ORBIT_BASE_URL=http://127.0.0.1:8001 python tests/port_browser_smoke.py` uploads three distinct PNGs, seeks to their formation times and compares actual framebuffer pixels with the expected luminance calculated from the source PNG bytes.

The timing cache is versioned at `src/project/data/kepler_ttv.csv`. To rebuild it, extract the Table 5 pages from the linked paper as layout-preserving text and run `python scripts/cache_kepler_fits.py table5.txt` from the repository root. Normal generation only reads the cache. The separate `project fetch-catalog` command refreshes the NASA snapshot.

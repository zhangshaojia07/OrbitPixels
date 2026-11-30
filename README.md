# Orbit Pixels — Out of Sync

Each pixel in the image is a real star–exoplanet system drawn from the bundled NASA Exoplanet Archive. All systems begin synchronised at phase zero; perspective solar-eclipse geometry controls each pixel's luminance, and relativistic Doppler colour mapping shifts star hues along the Planckian locus to assemble uploaded PNG sequences, local videos, or live captures from the embedded Orbit Studio simulator.

Real planetary orbits stay fixed. Between image formations, each pixel's observation satellite manoeuvres using physically modelled **NASA NEXT-C ion thruster** or **NASA ACS3 solar sail** propulsion (or, optionally, **Kepler TTV** frequency bounds) to shift the apparent eclipse phase. Clicking any pixel zooms seamlessly into a 3D Three.js view of that star system, complete with procedural photosphere granulation, solar corona, sibling planets, and exomoons.

## Download & Run (No Setup)

Pre-built standalone archives for **Windows**, **macOS**, and **Linux** (including the NASA catalogue, offline Three.js UI, and bundled `ffmpeg` for video & simulator playback) can be downloaded from [GitHub Releases](https://github.com/zhangshaojia07/OrbitPixels/releases):

1. Download and extract the archive for your OS (`OrbitPixels-windows-x64.zip`, `OrbitPixels-macos-arm64.zip`, or `OrbitPixels-linux-x64.tar.gz`).
2. Launch:
   - **Windows:** Double-click `OrbitPixels.exe` *(if SmartScreen prompts, choose **More info → Run anyway**)*.
   - **macOS:** Double-click `Launch Orbit Pixels.command` *(on first run, right-click → **Open**, or run `xattr -dr com.apple.quarantine .` inside the extracted folder)*.
   - **Linux:** Run `./OrbitPixels`.
3. Orbit Pixels automatically picks a free local port and opens in your default browser. Close the launcher window or press `Ctrl+C` to quit.

## Quick Start (From Source)

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). Optional: `ffmpeg` on `PATH` (or `uv sync --extra bundle`) for local video decoding and MP4 export.

From the repository root:

```sh
uv sync
uv run project serve --host 127.0.0.1 --port 8001 --res 128 --open
```

Then open [http://127.0.0.1:8001/](http://127.0.0.1:8001/) in your browser (opened automatically with `--open`).

The initial `uv sync` installs Python dependencies. All runtime assets — the NASA Exoplanet Archive snapshot, Kepler TTV fits, bundled demo media (`img1.png`, `img2.png`, `output.mp4`), local fonts, and Three.js modules — are bundled offline. A running backend responds to `curl -fsS http://127.0.0.1:8001/api/config` with catalogue counts and defaults.

## Using the App

- **Propulsion switcher (top bar & Sequence panel):** Switch between **Thruster** (NASA NEXT-C ion engine) and **Solar Sail** (NASA ACS3), with expandable spacecraft parameter controls.
- **Image sequences & videos:** Open **Sequence** to upload 2+ PNGs or a local video (`.mp4`, `.webm`, `.mov`, etc.), choose resolution (`16`–`512`), time-lapse speed, and reveal/fast-forward/hold durations, or click **Play demo**.
- **Orbit Studio Simulator:** Switch to the **Simulator** tab to sketch multi-layer orbital drawings and click **Render & Illustrate in Orbit Pixels** to feed the rendered capture straight into the solver.
- **2D ↔ 3D inspection:** Hover any pixel in Image View to inspect its host star, propulsion telemetry, and apparent angular velocity curve. Click any pixel to zoom into its 3D star system, drag or click **Tilt 3D** to orbit, and press **Esc** to return.
- **Instant local cache:** Solved sequences can be cached as aligned `.orbitbin` bundles under `demos/` for sub-second reload via the **Cache** panel or `uv run project prebuild`.

## Data & Physical Model

- **NASA Exoplanet Archive snapshot (`src/project/data/exoplanets.json`):** Contains 10,400 unique host stars and 12,251 planets and candidates from the composite (`pscomppars`) and TESS TOI tables ([NASA planetary system fields](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html)).
- **Observation-satellite propulsion (`src/project/propulsion.py`):** Real planetary orbital periods $P$ remain fixed ($\omega_p = 2\pi/P$). An observation satellite orbits outside the planet ($r_s > 1.45\,a_p$, $\omega_s = \sqrt{\mu/r_s^3}$), giving apparent eclipse frequency $\omega_{\text{app}} = \omega_p - \omega_s$ and relative phase $\theta_{\text{rel}} = \theta_p - \theta_s$:
  - **Thruster (default):** NASA NEXT-C gridded ion thruster max operating point (`0.235 N`, `4,155 s` $I_{\text{sp}}$, `7.33 kW`, variable-mass Tsiolkovsky evolution) on a hypothetical DART-scale bus (`550 kg` dry + `60 kg` xenon).
  - **Solar Sail:** NASA ACS3 reference (`80 m²`, `16 kg`, `0.045 mm/s²` characteristic acceleration at 1 AU, `0.5°/s` slew rate).
- **Kepler TTV mode (`src/project/data/kepler_ttv.csv`, `src/project/timing.py`):** Includes 63 quality-selected single-cosine fits from Table 5 of [Holczer et al. (2016)](https://arxiv.org/pdf/1606.01744#page=35) (`≥ 20` timings, $A \ge 5\sigma_A$, $\sigma_M \le 0.1 M$, $M \le 1460\text{ d}$, $P < M/10$). Direct planet matches use their measured fractional excursion $h = 2[(A - 2\sigma_A)/1440]\sin(\pi P / (M + 2\sigma_M)) / P$; other planets use the nearest log-period donor as an analogue, constraining every epoch to $\omega_{\text{birth}}/(1+h) \le \omega \le \omega_{\text{birth}}/(1-h)$.
- **Doppler Planckian colour mapping (`src/project/catalog.py`):** Star colours follow a 6000 K white-balanced blackbody curve, shifted via relativistic Doppler inversion $T_{\text{obs}} = T_{\text{rest}}\sqrt{(1-\beta)/(1+\beta)}$ to match target image hues at formation times while returning to rest colours in between.

**Scientific note:** Perspective eclipse magnification, sustained propulsion trajectories over multi-year to multi-millennium timescales, and relativistic Doppler colour shifts are visual/computational abstractions layered onto real NASA catalogue data.

## CLI & Verification

```sh
# Start the web app (defaults: --host 127.0.0.1 --port 8001 --res 128 --timelapse 80)
uv run project serve

# Solve PNGs or a local video from the CLI and optionally cache or export GIF/MP4/JSON
uv run project solve img1.png img2.png --res 64 --propulsion thruster --gif out.gif
uv run project solve clip.mp4 --res 128 --propulsion solar_sail --cache --mp4 out.mp4

# Pre-build local .orbitbin bundles under demos/ for instant startup playback
uv run project prebuild --res 128 --modes thruster,solar_sail

# Refresh the NASA Exoplanet Archive snapshot (requires network)
uv run project fetch-catalog

# Build, smoke-test, and archive a standalone executable bundle locally in dist/
uv sync --extra bundle
uv run python packaging/build_bundle.py --archive
```

### Tests

```sh
uv run pytest -q
node tests/js/kinematics.test.mjs
node tests/js/evolution.test.mjs
node tests/js/propulsion.test.mjs
for f in src/project/static/*.js; do node --check "$f"; done
```

With Playwright and Chromium installed (`uv sync --extra browser-test`), `ORBIT_BASE_URL=http://127.0.0.1:8001 uv run python tests/port_browser_smoke.py` verifies live WebGL rendering against source PNG luminance.

To rebuild the Kepler TTV cache (`src/project/data/kepler_ttv.csv`), extract Table 5 from Holczer et al. (2016) as layout-preserving text and run `uv run python scripts/cache_kepler_fits.py table5.txt`.

# Orbit Pixels — Out of Sync

Each pixel in the video is a real star–exoplanet system from the bundled NASA Exoplanet Archive. All systems start synchronised at phase zero; perspective solar-eclipse occlusion renders each video frame in pure greyscale luminance.

Real planetary orbits stay strictly fixed. Between frames, each pixel's observation satellite steers using a **NASA ACS3 solar sail** powered by its host star's own radiation pressure — requiring zero propellant across long video sequences. Click any pixel to zoom seamlessly into its 3D Three.js star system (complete with procedural star granulation, corona, sibling planets, exomoons, and orbiting solar sail), or click **Fullscreen** (`F`) to watch the pixel animation full-screen.

> The original hackathon submission snapshot is preserved on the `camhack` branch.

## Demo Video

[![Orbit Pixels Demo Video](https://img.youtube.com/vi/zU4zkyNeT_Y/maxresdefault.jpg)](https://youtu.be/zU4zkyNeT_Y)

▶ **[Watch the demo on YouTube](https://youtu.be/zU4zkyNeT_Y)**

## Quick Start

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), and `ffmpeg` on `PATH`.

From the repository root:

```sh
uv sync
uv run project serve
```

Then open [http://127.0.0.1:8001/](http://127.0.0.1:8001/) in your browser.

All runtime assets — the NASA Exoplanet Archive snapshot (`exoplanets.json`), bundled default video (`output.mp4`), local fonts, and Three.js modules — are bundled offline. Default grid resolution is `32×32`.

## Using the App

- **Upload Video:** Click **Upload Video** to encode any local video (`.mp4`, `.mov`, `.webm`, `.mkv`, `.avi`, `.m4v`, `.gif` — including non-1:1 aspect ratios) into eclipsing exoplanet pixels, or play the bundled `output.mp4` by default. Video audio automatically fades in over 2 seconds once playback reaches full FPS.
- **Fullscreen & Live Overlays:** Click **⛶ Fullscreen** (or press `F`) to view the live pixel animation full-screen alongside the top **Star Year** timeline bar and bottom-right **Raw Video** monitor.
- **Controls:** Choose a **Quality** preset (**Lowest** → **High-Res**, spanning `8`–`128` max grid side while preserving video aspect ratio, default **Medium** / `32`), **Time-lapse**, **Playback FPS** (`30` / `60`), and optional **Solar sail & timing** parameters in the sidebar.
- **2D ↔ 3D Star Inspection:** Hover any pixel to inspect its host star and solar-sail angular velocity curve. Click any pixel to zoom into its 3D star system, drag or click **Tilt 3D** to orbit, and press **Esc** to return.

## Physical Model & Data

- **NASA Exoplanet Archive (`src/project/data/exoplanets.json`):** 10,400 unique host stars and 12,251 planets/candidates from `pscomppars` and TESS TOI ([NASA planetary system fields](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html)).
- **NASA ACS3 Solar Sail (`src/project/propulsion.py`):** Real planetary orbital periods $P$ remain fixed ($\omega_p = 2\pi/P$). An observation satellite orbits outside the planet ($r_s > 1.45\,a_p$, $\omega_s = \sqrt{\mu/r_s^3}$), giving apparent eclipse frequency $\omega_{\text{app}} = \omega_p - \omega_s$ and relative phase $\theta_{\text{rel}} = \theta_p - \theta_s$. Defaults follow the NASA ACS3 reference (`80 m²`, `16 kg`, `0.045 mm/s²` at 1 AU, `0.5°/s` slew rate).
- **Greyscale Eclipse Optics (`src/project/optics.py`):** Each pixel encodes linear greyscale luminance purely through perspective planet–star eclipse overlap.

## CLI & Verification

```sh
# Start the web app (default: --host 127.0.0.1 --port 8001 --res 32 --timelapse 80)
uv run project serve

# Solve a local video from the CLI and optionally export MP4/GIF/JSON
uv run project solve clip.mp4 --res 32 --mp4 out.mp4

# Refresh the NASA Exoplanet Archive snapshot (requires network)
uv run project fetch-catalog
```

### Tests

```sh
uv run pytest -q
node tests/js/kinematics.test.mjs
node tests/js/evolution.test.mjs
node tests/js/propulsion.test.mjs
for f in src/project/static/*.js; do node --check "$f"; done
```

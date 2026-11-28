# Orbit Pixels — Real Stars & Exoplanets

Each pixel is a **real star and its real planetary system** from the NASA Exoplanet Archive (10,400 unique host stars, 12,251 confirmed + TESS planets). Every exoplanet orbits at its **real constant orbital period** under a single shared real-time-lapse multiplier, assembling **Image 1 at `t = 5 s`** and **Image 2 at `t = 20 s`** via solar-eclipse perspective transits.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.13 (all NASA catalog data and Three.js assets are bundled offline).

```bash
git clone <repo-url>
cd <repo-dir>
git checkout real-stars
uv sync
uv run project serve
```

Open **http://127.0.0.1:8000** in your browser. It automatically loads the default `img1.png` / `img2.png` pair at `128×128`.

## Controls

- **Upload images:** Pick any two images in the right sidebar (both are resized to `N×N` with Lanczos resampling) and click **Solve**.
- **Video player (under the image):**
  - `Space` — Play / Pause
  - Drag the scrub bar to seek live (pauses while dragging, resumes on release), or click the **`5s · Img 1`** / **`20s · Img 2`** markers
  - Speed slider (`0.1×`–`8×`), **`⏩`** fast-forward cycle, `,` / `.` frame step, `←` / `→` seek ±1 s, `[` / `]` speed down/up
- **Zoom & 3D Star System View:**
  - Scroll to zoom, drag to pan in Image View
  - **Click any pixel** to zoom straight into that real star system (keeping the exact image perspective)
  - Drag to orbit in 3D, click **Tilt 3D** for an angled orbital view, or click (without dragging) / press `Esc` to return to Image View

## CLI Commands

```bash
# Interactive web server (defaults: --res 128 --timelapse 80 --port 8000)
uv run project serve --timelapse 80 --res 128

# Solve two images from the CLI and export a GIF
uv run project solve img1.png img2.png --timelapse 80 --res 128 --gif out.gif

# Refresh the offline NASA Exoplanet Archive catalog (optional, needs internet)
uv run project fetch-catalog

# Run tests
uv run pytest -q
node tests/js/kinematics.test.mjs
```

## Branches

- **`real-stars`** (active): Real NASA stars & exoplanets, constant real-time-lapse orbits, perspective ray-tracing, sibling planets & exomoons.
- **`main`** (`f0652ea`): Earlier 3-glass-planet (`!R`, `!G`, `!B`) C² velocity-profile version (`uv run project serve --v0 1.2566`).

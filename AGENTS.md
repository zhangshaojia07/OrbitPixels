# AGENTS.md — Guide for AI Coding Agents

## Overview
- **`main`:** Real NASA stars & exoplanets, physically constrained observation-satellite propulsion (NASA NEXT-C ion thruster & NASA ACS3 solar sail) plus Kepler TTV-constrained multi-image orbital evolution, Doppler Planckian colour mapping, local video playback, embedded Orbit Studio HTML simulator, solar-eclipse perspective ray-tracing, procedural stars/corona/solar wind & planets, sibling planets & exomoons, binary `.orbitbin` caching, and a smoked-glass Three.js frontend.

## Quick Commands
```bash
uv sync                                        # install deps (.venv, Python >= 3.12)
uv run project serve                           # start web app (default: --port 8001 --res 128 --timelapse 80)
uv run project serve --timelapse 80 --res 128  # explicit flags
uv run pytest -q                               # Python unit tests (must stay green)
node tests/js/kinematics.test.mjs              # verifies static/kinematics.js == Python optics (1e-9)
node tests/js/evolution.test.mjs               # verifies epoch/clock parity
node tests/js/propulsion.test.mjs              # verifies .orbitbin + thruster/solar_sail JS/Python parity
for f in src/project/static/*.js; do node --check "$f"; done
uv run project solve a.png b.png --timelapse 80 --res 128 --gif out.gif
uv run project prebuild --res 128              # pre-build local .orbitbin bundles under demos/
uv sync --extra bundle && uv run python packaging/build_bundle.py --archive  # build & smoke-test standalone bundle
uv run project fetch-catalog                   # refresh NASA Exoplanet Archive (requires network)
```
Package name stays **`project`** (do not rename `src/project` or `pyproject.toml`).

## Architecture

### Backend (`src/project/`)
- `data/exoplanets.json` — Bundled NASA Exoplanet Archive (`pscomppars` confirmed + non-FP `toi` TESS): **10,400 unique host stars, 12,251 planets**. Bundled offline; do not delete.
- `data/kepler_ttv.csv` — Bundled quality-selected Kepler transit timing fits from Holczer et al. (2016) Table 5 (rebuilt via `scripts/cache_kepler_fits.py`).
- `data/img1.png`, `data/img2.png`, `data/output.mp4` — Bundled default demo image pair and default demo video.
- `scene.py` — Shared `Params` dataclass (propulsion mode, NEXT-C thruster & ACS3 solar sail defaults, timing parameters) and sRGB ↔ linear helpers.
- `catalog.py` — Loads `exoplanets.json`, computes Planck blackbody `planck_rgb_linear(teff)` (white-balanced at 6000 K), and handles Doppler Planckian colour mapping (`map_image_to_planckian`, `doppler_beta`).
- `images.py` — `load_pair`, `load_images`, and `load_video_frames` (via `ffmpeg`), resizing frames to `(max_res, max_res)` with `Image.Resampling.LANCZOS`.
- `optics.py` — Solar-eclipse perspective model (`eclipse_camera`, `eclipse_reach_angle`, `eclipse_transmission`, `eclipse_invert`) + NASA Eyes-style log-compressed `visual_orbit(a_real, rp_real)`.
- `propulsion.py` — SI-unit observation-satellite propulsion physics for NASA NEXT-C ion thrusters and NASA ACS3 solar sails.
- `timing.py`, `lanes.py`, `profile.py`, `evolution.py` — Kepler TTV fit matching, orbital radius scaling, timeline/clock mapping, and multi-epoch trajectory solver.
- `catalog_solver.py`, `solver.py` — Star/planet selection from the NASA catalogue and multi-image / video orbital solver.
- `cache.py` — Aligned binary `.orbitbin` bundle packing and local `demos/` cache registry (gitignored at runtime).
- `paths.py` — Centralized package asset (`data/`, `static/`), writable runtime root (`ORBITPIXELS_DATA_DIR`, repo root in dev, OS user data dir when frozen), and `ffmpeg` (`PATH` → `imageio-ffmpeg`) resolution.
- `launcher.py` — Double-click standalone desktop launcher: picks a free local port, prints status, and opens the default browser automatically.
- `server.py` — FastAPI app: `GET /api/config`, `GET /api/demos`, `GET /api/demos/{id}/bundle`, `DELETE /api/demos/{id}`, `GET /api/star/{id}`, `POST /api/solve`, `POST /api/solve-video`, `POST /api/solve-demo`, plus static files.
- `cli.py` — CLI entry point (`project = "project.cli:main"`): `serve` (supports `--open`), `solve`, `prebuild`, `fetch-catalog`, `export-fixture`.
- `render_ref.py` — CPU reference renderer for tests and GIF/MP4 export.

### Packaging & Releases
- `packaging/entrypoint.py`, `packaging/orbitpixels.spec`, `packaging/build_bundle.py` — PyInstaller `--onedir` standalone bundle (with bundled NASA data, offline UI, and `imageio-ffmpeg`), automated `PATH=""` smoke test, and OS archive creation.
- `.github/workflows/release.yml` — Automated Windows, macOS, and Linux standalone builds on `v*` tags or manual workflow dispatch.

### Frontend (`src/project/static/`, vanilla ES modules, no build step)
- `vendor/three.module.min.js`, `vendor/OrbitControls.js`, `vendor/addons/` — Offline vendored Three.js r170 and addons.
- `fonts/`, `fonts.css` — Offline vendored Bricolage Grotesque, Geist, and Geist Mono fonts.
- `kinematics.js` — Exact JS mirror of `optics.py`, `profile.py`, `evolution.py`, `propulsion.py`, and `.orbitbin` decoding.
- `shaders.js`, `imageview.js` — WebGL2 perspective ray-traced star/planet grid.
- `systemview.js` — Three.js 3D single-system view with procedural star photosphere/corona/solar wind & planet shaders, real sibling planets + orbit rings, exomoon on gas giants, NASA card HUD, and 2D pixel inset.
- `glass.js`, `fx.js`, `slider.js`, `slider.css` — Smoked-glass shard layout, shatter transitions, and Wake sliders.
- `player.js` — Timeline transport bar with dynamic formation markers, play/pause, frame stepping, scrub, and `0.1×`–`8×` speed.
- `simulator.html` — Embedded Orbit Studio HTML simulator with canvas capture/render handoff into Orbit Pixels.
- `app.js`, `index.html`, `style.css` — Main controller, propulsion switcher, uploads, cached demo loader, and seamless 2D ↔ 3D handoff.

## Critical Invariants (Do Not Break)
1. **Python ↔ JS math parity:** Any change to `optics.py`, `profile.py`, `evolution.py`, `propulsion.py`, or `.orbitbin` packing must be mirrored in `static/kinematics.js` and verified with `node tests/js/kinematics.test.mjs`, `node tests/js/evolution.test.mjs`, and `node tests/js/propulsion.test.mjs`.
2. **Visual orbit parity:** `visual_orbit` and the sibling orbit clamp (`max_sa = z_cam * max(0.35, 1 - srp_vis / 0.45)`) must match between `server.py`/`cache.py` and `systemview.js` so the Image View, 3D View, and inset agree 1:1.
3. **Zero shader flicker / flashing:** Keep `hitSphere` in `shaders.js` using the cancellation-free perpendicular formulation (`perp = oc - rd * tca`), and keep analytic `lensArea` cell blending for zoomed-out cells (`pxPerCell < 4.5` blended to `9.5`).
4. **Same perspective on zoom-in:** Clicking a pixel must hand off to `systemview.js` at `eclipsePose()` without auto-tilting; tilting is opt-in via mouse drag or the `Tilt 3D` button.
5. **Offline-ready:** Do not add CDN links; keep all fonts, JS modules, `exoplanets.json`, and `kepler_ttv.csv` local.
6. **Clean test isolation:** Tests using `create_app` must pass `demos_dir` and `captures_dir` under `tmp_path` so running `pytest` never writes into the repository root.

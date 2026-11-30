# AGENTS.md — Guide for AI Coding Agents

## Branches
- **`main`:** Clean, simplified greyscale video-only Orbit Pixels using real NASA stars & exoplanets, NASA ACS3 solar-sail observation satellites, solar-eclipse perspective ray-tracing, 3D Three.js star inspection (procedural stars/corona, sibling planets, exomoons, orbiting solar sail), binary `.orbitbin` caching, `32×32` default resolution, and a simple dark-theme UI with fullscreen playback.
- **`camhack`:** Preserved snapshot of the original hackathon submission (before cleanup and simplification). Do not overwrite `camhack`.

## Quick Commands
```bash
uv sync                                       # install deps (.venv, Python >= 3.12)
uv run project serve                          # start web app (default: --port 8001 --res 32 --timelapse 80)
uv run pytest -q                              # Python unit tests (must stay green)
node tests/js/kinematics.test.mjs             # verifies static/kinematics.js == Python optics (1e-9)
node tests/js/evolution.test.mjs              # verifies epoch/clock parity
node tests/js/propulsion.test.mjs             # verifies .orbitbin + solar_sail JS/Python parity
for f in src/project/static/*.js; do node --check "$f"; done
uv run project solve clip.mp4 --res 32 --mp4 out.mp4
uv run project fetch-catalog                  # refresh NASA Exoplanet Archive (requires network)
```
Package name stays **`project`** (do not rename `src/project` or `pyproject.toml`). Users are assumed to have `uv` and `ffmpeg`.

## Architecture

### Backend (`src/project/`)
- `data/exoplanets.json` — Bundled NASA Exoplanet Archive (`pscomppars` + TESS TOI): **10,400 unique host stars, 12,251 planets**. Bundled offline; do not delete.
- `data/kepler_ttv.csv` — Bundled quality-selected Kepler TTV fits from Holczer et al. (2016) Table 5 (rebuilt via `scripts/cache_kepler_fits.py`).
- `data/output.mp4` — Bundled default demo video.
- `scene.py` — Shared `Params` dataclass (NASA ACS3 solar sail defaults, timing parameters) and sRGB ↔ linear helpers.
- `catalog.py` — Loads `exoplanets.json` and computes Planck blackbody helpers.
- `images.py` — `load_video_frames` (via `ffmpeg`), `load_images`, and `load_pair`, resizing frames to `(max_res, max_res)` with Lanczos.
- `optics.py` — Solar-eclipse perspective model (`eclipse_camera`, `eclipse_reach_angle`, `eclipse_transmission`, `eclipse_invert`) + log-compressed `visual_orbit(a_real, rp_real)`.
- `propulsion.py` — SI-unit observation-satellite propulsion physics for NASA ACS3 solar sails.
- `timing.py`, `lanes.py`, `profile.py`, `evolution.py` — Timeline/clock mapping, orbital radius scaling, solar-sail trajectory solver, and legacy Kepler TTV support.
- `catalog_solver.py`, `solver.py` — Star/planet selection from the NASA catalogue and greyscale luminance orbital solver.
- `cache.py` — Aligned binary `.orbitbin` bundle packing and local `demos/` cache registry (gitignored at runtime).
- `server.py` — FastAPI app: `GET /api/config`, `GET /api/demos`, `GET /api/demos/{id}/bundle`, `DELETE /api/demos/{id}`, `GET /api/star/{id}`, `POST /api/solve-video`, `POST /api/solve`, `POST /api/solve-demo`, plus static files.
- `cli.py` — CLI entry point (`project = "project.cli:main"`): `serve`, `solve`, `prebuild`, `fetch-catalog`, `export-fixture`.
- `render_ref.py` — CPU reference renderer for tests and GIF/MP4 export.

### Frontend (`src/project/static/`, vanilla ES modules, no build step)
- `vendor/three.module.min.js`, `vendor/OrbitControls.js` — Offline vendored Three.js r170.
- `fonts/`, `fonts.css` — Offline vendored Bricolage Grotesque, Geist, and Geist Mono fonts.
- `kinematics.js` — Exact JS mirror of `optics.py`, `profile.py`, `evolution.py`, `propulsion.py`, and `.orbitbin` decoding.
- `shaders.js`, `imageview.js` — WebGL2 perspective ray-traced greyscale star/planet grid.
- `systemview.js` — Three.js 3D single-system view with procedural star photosphere/corona & planet shaders, sibling planets + orbit rings, exomoon on gas giants, orbiting ACS3 solar sail, NASA card HUD, and 2D pixel inset.
- `slider.js`, `slider.css` — Wake sliders.
- `player.js` — Timeline transport bar with play/pause, frame stepping, scrub, and speed controls.
- `app.js`, `index.html`, `style.css` — Simple dark-theme video controller, fullscreen pixel animation toggle, and seamless 2D ↔ 3D zoom handoff.

## Critical Invariants (Do Not Break)
1. **Python ↔ JS math parity:** Any change to `optics.py`, `profile.py`, `evolution.py`, `propulsion.py`, or `.orbitbin` packing must be mirrored in `static/kinematics.js` and verified with `node tests/js/kinematics.test.mjs`, `node tests/js/evolution.test.mjs`, and `node tests/js/propulsion.test.mjs`.
2. **Visual orbit parity:** `visual_orbit` and the sibling orbit clamp (`max_sa = z_cam * max(0.35, 1 - srp_vis / 0.45)`) must match between `server.py`/`cache.py` and `systemview.js` so the Video View, 3D View, and inset agree 1:1.
3. **Zero shader flicker / flashing:** Keep `hitSphere` in `shaders.js` using the cancellation-free perpendicular formulation (`perp = oc - rd * tca`), and keep analytic `lensArea` cell blending for zoomed-out cells (`pxPerCell < 4.5` blended to `9.5`).
4. **Same perspective on zoom-in:** Clicking a pixel must hand off to `systemview.js` at `eclipsePose()` without auto-tilting; tilting is opt-in via mouse drag or the `Tilt 3D` button.
5. **Offline-ready:** Do not add CDN links; keep all fonts, JS modules, `exoplanets.json`, and `kepler_ttv.csv` local.
6. **Clean test isolation:** Tests using `create_app` must pass `demos_dir` and `captures_dir` under `tmp_path` so running `pytest` never writes into the repository root.

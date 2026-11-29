# AGENTS.md — Guide for AI Coding Agents

## Branches
- **`main` (active):** Real NASA stars & exoplanets, Kepler TTV-constrained multi-image orbital evolution, solar-eclipse perspective ray-tracing, realistic procedural stars/corona/solar wind & planets, sibling planets & exomoons, greyscale luminance assembly with Lanczos `N×N` resize.
- **`RGB-stars` (`f0652ea`):** Preserved reference checkpoint of the earlier 3-glass-planet (`!R`, `!G`, `!B`) C² velocity-profile version. Do not overwrite or rebase `RGB-stars` unless asked.

## Quick Commands
```bash
uv sync                                        # install deps (.venv, Python >= 3.12)
uv run project serve                           # start web app (default: --port 8001 --res 128 --timelapse 80)
uv run project serve --timelapse 80 --res 128  # explicit flags
uv run pytest -q                               # Python unit tests (must stay green)
node tests/js/kinematics.test.mjs              # verifies static/kinematics.js == Python optics (1e-9)
node tests/js/evolution.test.mjs               # verifies ported epoch/clock parity
for f in src/project/static/*.js; do node --check "$f"; done
uv run project solve a.png b.png --timelapse 80 --res 128 --gif out.gif
uv run project fetch-catalog                   # refresh NASA Exoplanet Archive (requires network)
```
Package name stays **`project`** (do not rename `src/project` or `pyproject.toml`).

## Architecture (`real-stars` branch)

### Backend (`src/project/`)
- `data/exoplanets.json` — Pre-downloaded NASA Exoplanet Archive (`pscomppars` confirmed + non-FP `toi` TESS): **10,400 unique host stars, 12,251 planets**. Bundled offline; do not delete.
- `data/img1.png`, `data/img2.png` — Default image pair loaded on startup and via "Demo Pair".
- `catalog.py` — Loads `exoplanets.json` and computes pure Planck blackbody `planck_rgb_linear(teff)` (white-balanced at 6000 K; no artificial colour boost).
- `images.py` — `load_pair(data1, data2, max_res)` resizes any two images directly to `(max_res, max_res)` (not preserving aspect ratio) using `Image.Resampling.LANCZOS`.
- `optics.py` — Solar-eclipse perspective model (`eclipse_camera`, `eclipse_reach_angle`, `eclipse_transmission`, `eclipse_invert`) + NASA Eyes-style log-compressed `visual_orbit(a_real, rp_real)`.
- `solver.py` — Constant-speed real-time-lapse catalog-matching solver. Converts input images directly to linear greyscale luminance (no dithering), filters to compact systems (`a <= 150`, `per <= 500 d`, `rp >= 0.01`), prioritizes multi-planet stars and unique host stars, and solves starting phase `phi` at real constant `omega = (2π / P) * timelapse` to assemble Image 1 at `t = 5 s` and Image 2 at `t = 20 s`.
- `server.py` — FastAPI app: `GET /api/config`, `GET /api/star/{id}`, `POST /api/solve`, `POST /api/solve-demo`, plus static files. Packs per-pixel `RGBA32F` arrays (`orbit`, `star`, `meta`, `sib1`) and chooses fast sibling transit phases (`P <= 20 d` brief crossings, `P > 20 d` safely to the side).
- `cli.py` — CLI entry point (`project = "project.cli:main"`).
- `render_ref.py` — CPU reference renderer for tests and GIF export.

### Frontend (`src/project/static/`, vanilla ES modules, no build step)
- `vendor/three.module.min.js`, `vendor/OrbitControls.js` — Offline vendored Three.js r170 (`OrbitControls.js` imports `./three.module.min.js`).
- `kinematics.js` — Exact JS mirror of `optics.py` (`lensArea`, `eclipseCamera`, `planetState`).
- `shaders.js`, `imageview.js` — WebGL2 perspective ray-traced star/planet grid.
- `systemview.js` — Three.js 3D single-system view with procedural star & planet shaders, all real sibling planets + orbit rings, exomoon on gas giants, NASA card HUD, and 2D pixel inset.
- `player.js` — Video-style timeline bar directly underneath the viewport (`0 s`, `5 s · Img 1`, `20 s · Img 2`, play/pause, draggable scrub, `0.1×`–`8×` speed, fast-forward).
- `app.js`, `index.html`, `style.css` — Main controller, live advancing UTC calendar year/date, uploads, and seamless perspective zoom-in/out.

## Critical Invariants (Do Not Break)
1. **Python ↔ JS math parity:** Any change to `eclipse_camera` or `eclipse_transmission` in `optics.py` must be mirrored in `static/kinematics.js` and verified with `uv run project export-fixture tests/js/kinematics_fixture.json && node tests/js/kinematics.test.mjs`.
2. **Visual orbit parity:** `visual_orbit` and the sibling orbit clamp (`max_sa = z_cam * max(0.35, 1 - srp_vis / 0.45)`) must match between `server.py` and `systemview.js` so the Image View, 3D View, and left-bottom inset agree 1:1.
3. **Zero shader flicker / flashing:** Keep `hitSphere` in `shaders.js` using the cancellation-free perpendicular formulation (`perp = oc - rd * tca`), and keep analytic `lensArea` cell blending for zoomed-out cells (`pxPerCell < 4.5` blended to `9.5`).
4. **Same perspective on zoom-in:** Clicking a pixel must hand off to `systemview.js` at `eclipsePose()` without auto-tilting; tilting is opt-in via mouse drag or the `Tilt 3D` button.
5. **Offline-ready:** Do not add CDN links; keep all assets and `exoplanets.json` local.


## Multi-image port (current)

The initial branch description above documents the original real-star baseline.
The active default uses exponential frequency ramps constrained by Kepler transit timing fits:
`catalog_solver.py` preserves the original selector verbatim; `solver.py` adapts
its assignments to the reused `evolution.py` and `profile.py` epoch solver.
The UI/API use ordered image lists and dynamic formation markers. Initial phases
are zero; real catalogue periods and hypothetical birth/current periods must stay
separately labelled. Siblings use zero-phase sky-plane orbits and the common
physical clock; the existing visual orbit/clamp remains identical in server and
viewer. Preserve the original eclipse optics and cached fixture. In addition to
the commands above, run `node tests/js/evolution.test.mjs` for the ported clock.
The allowed ranges come from `data/kepler_ttv.csv` via `timing.py`. Match an
actual planet by name and period, otherwise identify the nearest log-period
donor as an analogue. Keep every epoch inside the same birth-relative bounds.
The loopback server defaults to port 8001.
Do not replace the real catalogue/renderer with the old glass-planet model.

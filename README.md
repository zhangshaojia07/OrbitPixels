# Orbit Pixels — Real Stars & Exoplanets

Each pixel remains a **real NASA star and its planetary system**, using the
bundled offline catalogue, original catalogue selector, Planck colours and
solar-eclipse perspective renderer. The completed multi-image tidal implementation
has been ported here from the uncommitted `main` work, rather than rebuilt.

All encoding planets start at phase zero. Adapted constant initial periods reveal
the first image; analytical exponential tidal migration then reveals an arbitrary
ordered sequence using the same systems. Images retain this branch's greyscale
luminance encoding and `N×N` Lanczos resize. Catalogue periods are displayed
separately from hypothetical birth/current periods.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.12 (all NASA catalog data and Three.js assets are bundled offline).

```bash
git clone <repo-url>
cd <repo-dir>
git checkout real-stars
uv sync
uv run project serve
```

Open **http://127.0.0.1:8000** in your browser. It automatically loads the default `img1.png` / `img2.png` pair at `128×128`.

## Controls

- **Upload images:** Pick any number of PNG images in the right sidebar (both are resized to `N×N` with Lanczos resampling) reorder or remove them and click **Generate images**.
- **Video player (under the image):**
  - `Space` — Play / Pause
  - Drag the scrub bar to seek live (pauses while dragging, resumes on release), or click any numbered image-formation marker
  - Speed slider (`0.1×`–`8×`), **`⏩`** fast-forward cycle, `,` / `.` frame step, `←` / `→` seek ±1 s, `[` / `]` speed down/up
- **Zoom & 3D Star System View:**
  - Scroll to zoom, drag to pan in Image View
  - **Click any pixel** to zoom straight into that real star system (keeping the exact image perspective)
  - Drag to orbit in 3D, click **Tilt 3D** for an angled orbital view, or click (without dragging) / press `Esc` to return to Image View

## CLI Commands

```bash
# Interactive web server (defaults: --res 128 --timelapse 80 --port 8000)
uv run project serve --timelapse 80 --res 128

# Solve an ordered sequence; screen timing is independent of the common physical clock
uv run project solve img1.png img2.png img3.png --timelapse 80 --res 128 \
  --reveal 15 --transition 5 --hold 2.5 --gif out.gif --json sequence.json

# Refresh the offline NASA Exoplanet Archive catalog (optional, needs internet)
uv run project fetch-catalog

# Run tests
uv run pytest -q
node tests/js/kinematics.test.mjs
node tests/js/evolution.test.mjs
```

## Branches

- **`real-stars`** (active): Real NASA stars & exoplanets, catalogue-based, hypothetically evolving orbits, perspective ray-tracing, sibling planets & exomoons.
- **`main`** (`f0652ea`): Earlier 3-glass-planet (`!R`, `!G`, `!B`) C² velocity-profile version (`uv run project serve --v0 1.2566`).

## Port details and retained functionality

- `catalog_solver.py` is the original `real-stars` solver **verbatim**, retaining
  compact-system filters, unique-host/multiplanet priorities and optical period
  matching. It is called once to select persistent identities for the sequence.
  Legacy two-image Python callers remain supported.
- `evolution.py` is the transferred multi-image solver with an inverse-optics
  callback. Its branch/revolution search, 48-step bracketed root solve, shared
  duration selection and restoring-frequency preference are retained. The callback
  uses this branch's existing `eclipse_invert`, including evolving orbital radius.
  Total eclipses use the contact edge of the allowed black phase interval to avoid
  manufacturing a near-infinite period from a numerically zero target angle.
- `profile.py` is copied unchanged from the completed implementation:
  `a = a_start exp(-kt)`, `omega = omega_start exp(3kt/2)`, with the stable
  `expm1` phase integral, wrapped phase plus complete turns, common-clock holds
  and deterministic seeking. All durations use physical years; the normal clock
  remains the branch's `timelapse` multiplier.
- Real catalogue radii and periods remain available. Hypothetical birth radii
  follow the catalogue-relative Kepler ratio; visual orbits retain the existing
  log-compressed birth geometry and evolve with a fixed display scale. The
  perspective framing tracks the evolved radius consistently in both renderers.
- The NASA card, observation-date display, procedural surfaces, real sibling
  planets, decorative exomoons, same-perspective zoom-in and opt-in **Tilt 3D**
  remain. Siblings start at zero phase on sky-plane orbits so their additional
  transits cannot corrupt arbitrary image reveals; their catalogue periods stay
  constant and use the same astronomical clock. Exomoons also use that clock.
- Ordered uploads, previews, timing controls, image markers, fast-forward effects
  and frequency graphs are reused from the completed UI. The API accepts repeated
  multipart `images` fields; `/api/star/{id}` and `fetch-catalog` are retained.

The model uses independently adjustable hypothetical tidal torques, not actual
predictions for these stars. The original colour/limb-darkening and background
mapping is retained: reconstruction error measures eclipse transmission against
target luminance, rather than claiming full-colour PNG reproduction on this branch.

No catalogue fetch, expensive optimization experiment or full prior benchmark run
is needed for this port. Bundled NASA data, demo PNGs, vendored assets and the
original optics fixture are unchanged. Port checks cover catalogue identity,
phase continuity, transmission reconstruction and Python/JS parity. Optional
small offline browser check (uses an already installed Chromium):

```sh
uv run --extra browser-test python tests/port_browser_smoke.py
```

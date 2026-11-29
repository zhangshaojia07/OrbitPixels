"""FastAPI server for Real-Star Exoplanet Orbit Pixels."""

from __future__ import annotations

import base64
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .catalog import Catalog, load_catalog
from .timing import SOURCE, load_fits
from .images import load_pair, load_images, load_video_frames
from .optics import visual_orbit
from .scene import Params, linear_to_srgb, srgb_to_linear
from .solver import DAY_SEC, TWO_PI, Result, solve

STATIC_DIR = Path(__file__).parent / "static"
DATA_DIR = Path(__file__).parent / "data"
CAPTURES_DIR = Path.cwd() / "captures"
DEFAULT_IMG1 = DATA_DIR / "img1.png"
DEFAULT_IMG2 = DATA_DIR / "img2.png"
DEFAULT_VIDEO = DATA_DIR / "output.mp4"


def _sibling_visual(sa_real: float, srp_real: float, z_cam: float) -> tuple[float, float]:
    """Keep sibling planet clearly visible in the pixel (projected radius <= 0.45 R*)
    without ever swallowing the whole star or clipping the camera."""
    sa_vis, srp_vis = visual_orbit(sa_real, srp_real)
    sa_vis, srp_vis = float(sa_vis), float(srp_vis)
    # Require srp_vis * z_cam / (z_cam - sa_vis) <= 0.45  =>  sa_vis <= z_cam * (1 - srp_vis / 0.45)
    max_sa = z_cam * max(0.35, 1.0 - srp_vis / 0.45)
    sa_vis = max(1.6, min(sa_vis, max_sa, z_cam - 0.8))
    return sa_vis, srp_vis


def _obs_year(star: dict, star_idx: int) -> int:
    """Deterministic real-era observation year matching NASA Kepler/TESS/ground surveys."""
    name = star["name"]
    h = (star_idx * 2654435761) & 0xFF
    if name.startswith("Kepler-"):
        return 2011 + (h % 6)  # Kepler mission 2011-2016
    if name.startswith("K2-"):
        return 2015 + (h % 4)  # K2 mission 2015-2018
    if name.startswith("TIC ") or name.startswith("TOI-"):
        return 2019 + (h % 7)  # TESS mission 2019-2025
    return 2014 + (h % 12)  # Ground / RV / transit surveys 2014-2025


def _pack_response(res: Result, images, cat: Catalog) -> dict:
    H, W = res.shape
    p = res.params

    # Texture 1: (phi, omega, a_rs, rp_rs)
    orbit = np.stack([res.phi, res.omega, res.a_rs, res.rp_rs], axis=-1).astype(np.float32)

    # Texture 2: (star_r, star_g, star_b, seed)
    seeds = ((res.star_idx.astype(np.uint32) * 2654435761) & 0xFFFF) / 65536.0
    star_tex = np.concatenate([res.star_rgb, seeds[..., None]], axis=-1).astype(np.float32)

    # Texture 3: (z_cam, ptype, teq_norm, has_sib) + Texture 4: nearest sibling (phi_s, om_s, a_s, rp_s)
    ptype = np.zeros((H, W), dtype=np.float32)
    teq_norm = np.zeros((H, W), dtype=np.float32)
    sib1 = np.zeros((H, W, 4), dtype=np.float32)

    for r in range(H):
        for c in range(W):
            si = int(res.star_idx[r, c])
            pi = int(res.planet_local[r, c])
            pls = cat.stars[si]["planets"]
            pl = pls[pi]
            ptype[r, c] = float(pl["ptype"])
            teq_norm[r, c] = float(np.clip((pl["teq"] - 300.0) / 2200.0, 0.0, 1.0))
            if len(pls) > 1:
                # Prefer a fast sibling (P <= 20d) if available so its transit is crisp & brief
                others = [k for k in range(len(pls)) if k != pi]
                other = min(others, key=lambda k: (0 if pls[k]["per"] <= 20.0 else 1, abs(pls[k]["a"] - pl["a"])))
                spl = pls[other]
                om_s = (TWO_PI / (spl["per"] * DAY_SEC)) * p.timelapse
                phi_s = 0.0  # all companions start at phase zero
                zc = float(res.z_cam[r, c])
                sa_vis, srp_vis = _sibling_visual(spl["a"], spl["rp"], zc)
                sib1[r, c] = [phi_s, om_s, sa_vis, srp_vis]

    meta_tex = np.stack(
        [res.z_cam.astype(np.float32), ptype, teq_norm, (sib1[..., 2] > 0).astype(np.float32)],
        axis=-1,
    )

    b64 = lambda arr: base64.b64encode(arr.tobytes()).decode("ascii")  # noqa: E731
    # Compact epoch encoding: epoch 0 sends initial omega, migration epochs send only q;
    # phase/turns/omega for all subsequent epochs are reconstructed deterministically on decode.
    packed_epochs = []
    for idx_e, e in enumerate(res.epochs):
        entry = dict(kind=e.kind, image=e.image, years_start=e.years_start,
                     duration_years=e.duration_years)
        if idx_e == 0:
            entry['omega_b64'] = b64(np.asarray(e.omega, dtype='<f8'))
        elif e.kind == 'migration':
            entry['q_b64'] = b64(np.asarray(e.q, dtype='<f8'))
        packed_epochs.append(entry)

    # Limit sidebar preview thumbnails for long videos while keeping every frame seekable
    n_imgs = len(images)
    if n_imgs <= 24:
        thumb_indices = list(range(n_imgs))
    else:
        thumb_indices = sorted({int(round(k * (n_imgs - 1) / 15)) for k in range(16)})

    return {
        "params": p.to_json(),
        "report": res.report(),
        "orbit_b64": b64(orbit),
        "star_b64": b64(star_tex),
        "meta_b64": b64(meta_tex),
        "sib1_b64": b64(sib1),
        "star_idx_b64": b64(res.star_idx.astype(np.int32)),
        "planet_local_b64": b64(res.planet_local.astype(np.uint8)),
        "version": 4,
        "fit_source": SOURCE,
        "timing_fits": load_fits(),
        "fit_index_b64": b64(res.fit_index.astype('<u2')),
        "direct_fit_b64": b64(res.direct_fit),
        "timeline": res.timeline,
        "epochs": packed_epochs,
        "initial_radius_b64": b64(res.R0.astype('<f8')),
        "planet_radius_b64": b64(res.rp_rs.astype('<f8')),
        "catalog_omega_b64": b64(res.catalog_omega.astype('<f8')),
        "physical_radius_b64": b64(res.physical_radius.astype('<f8')),
        "orbit_dir_b64": b64(res.orbit_dir.astype('<i1')),
        "star_teff_rest_b64": b64(res.star_teff_rest.astype('<f4')),
        "image_star_rgb_u8_b64": [b64(np.clip(np.rint(rgb * 255.0), 0, 255).astype('u1')) for rgb in res.image_star_rgb],
        "image_teff_obs_u16_b64": [b64(np.clip(np.rint(teff), 1, 65535).astype('<u2')) for teff in res.image_teff_obs],
        "thumbnail_indices": thumb_indices,
        "images_b64": [b64(np.rint(linear_to_srgb(images[j])*255).astype('u1')) for j in thumb_indices],
    }


def make_demo_pair(size: int = 128):
    """Load default img1.png and img2.png resized to (size, size) via Lanczos."""
    if DEFAULT_IMG1.exists() and DEFAULT_IMG2.exists():
        return load_pair(DEFAULT_IMG1.read_bytes(), DEFAULT_IMG2.read_bytes(), max_res=size)
    y, x = np.mgrid[0:size, 0:size]
    u = (x + 0.5) / size * 2.0 - 1.0
    v = (y + 0.5) / size * 2.0 - 1.0
    r = np.hypot(u, v)
    ang = np.arctan2(v, u)

    # Image 1: ringed planet with warm sunset-to-indigo sky
    img1 = np.zeros((size, size, 3), dtype=np.float64)
    img1[..., 0] = np.clip(0.12 + 0.45 * (0.5 - 0.5 * v), 0, 1)
    img1[..., 1] = np.clip(0.08 + 0.25 * (0.5 + 0.5 * u), 0, 1)
    img1[..., 2] = np.clip(0.35 + 0.55 * (0.5 + 0.5 * v), 0, 1)
    planet = r < 0.48
    stripe = 0.5 + 0.5 * np.sin(14.0 * v + 2.0 * u)
    img1[planet, 0] = 0.96
    img1[planet, 1] = 0.45 + 0.38 * stripe[planet]
    img1[planet, 2] = 0.14 + 0.20 * stripe[planet]
    ru = u * np.cos(0.35) - v * np.sin(0.35)
    rv = (u * np.sin(0.35) + v * np.cos(0.35)) * 3.2
    rr = np.hypot(ru, rv)
    ring = (rr > 0.58) & (rr < 0.88) & (~planet | (rv > 0))
    img1[ring] = [0.98, 0.90, 0.55]

    # Image 2: colourful cosmic flower / compass
    img2 = np.zeros((size, size, 3), dtype=np.float64)
    petals = 0.56 + 0.28 * np.cos(5.0 * ang)
    inside = r < petals
    img2[..., 0] = 0.08 + 0.12 * (0.5 + 0.5 * u)
    img2[..., 1] = 0.20 + 0.28 * (0.5 - 0.5 * v)
    img2[..., 2] = 0.28 + 0.38 * (0.5 + 0.5 * v)
    img2[inside, 0] = 0.5 + 0.5 * np.cos(ang[inside] + 0.0)
    img2[inside, 1] = 0.5 + 0.5 * np.cos(ang[inside] + 2.1)
    img2[inside, 2] = 0.5 + 0.5 * np.cos(ang[inside] + 4.2)
    core = r < 0.18
    img2[core] = [1.0, 0.96, 0.84]

    return srgb_to_linear(np.clip(img1, 0, 1)), srgb_to_linear(np.clip(img2, 0, 1))


def create_app(default_params: Params, default_res: int = 128) -> FastAPI:
    app = FastAPI(title="Orbit Pixels — Real Stars & Exoplanets")
    cat = load_catalog()

    @app.get("/api/config")
    def get_config():
        return {
            "params": default_params.to_json(),
            "default_res": default_res,
            "has_default_video": DEFAULT_VIDEO.exists(),
            "catalog": {
                "source": cat.source,
                "star_count": cat.n_stars,
                "planet_count": len(cat.pl_star),
            },
        }

    @app.get("/api/star/{star_idx}")
    def get_star(star_idx: int, timelapse: float | None = None):
        if not (0 <= star_idx < cat.n_stars):
            raise HTTPException(status_code=404, detail="star_idx out of range")
        s = cat.stars[star_idx]
        K = timelapse if timelapse is not None else default_params.timelapse
        rgb = cat.star_colors()[star_idx].tolist()
        planets = []
        for k, pl in enumerate(s["planets"]):
            om = (TWO_PI / (pl["per"] * DAY_SEC)) * K
            a_v, rp_v = visual_orbit(pl["a"], pl["rp"])
            planets.append(
                {
                    **pl,
                    "a_vis": float(a_v),
                    "rp_vis": float(rp_v),
                    "omega": om,
                    "sib_phi": 0.0,
                }
            )
        return {
            "star_idx": star_idx,
            "name": s["name"],
            "teff": s["teff"],
            "st_rad": s["st_rad"],
            "spectype": s["spectype"],
            "dist": s["dist"],
            "src": s["src"],
            "obs_year": _obs_year(s, star_idx),
            "rgb_linear": rgb,
            "planets": planets,
        }

    def generate(blobs, res, timelapse, reveal, transition, hold, video_fps=None, count=None, video_blob=None, video_suffix='.mp4', max_frames=None):
        if not 1 <= res <= 512:
            raise ValueError('Resolution must be between 1 and 512')
        p = replace(default_params,
                    **{key:value for key,value in dict(timelapse=timelapse,reveal=reveal,
                       transition=transition,hold=hold,video_fps=video_fps).items() if value is not None})
        if video_blob is not None:
            images = load_video_frames(video_blob, max_res=res, fps=p.video_fps, max_frames=max_frames, suffix=video_suffix)
        elif count is not None:
            if count < 1:
                raise ValueError('Image count must be positive')
            pair=make_demo_pair(res)  # reuse the bundled default PNGs
            images=[pair[j%2] for j in range(count)]
        else:
            images=load_images(blobs,res)
        return _pack_response(solve(images,p,cat),images,cat)

    @app.post('/api/solve')
    async def api_solve(images: list[UploadFile] = File(...), res: int = Form(default_res),
                        timelapse: float | None = Form(None), reveal: float | None = Form(None),
                        transition: float | None = Form(None), hold: float | None = Form(None),
                        video_fps: float | None = Form(None)):
        try:
            blobs=[await image.read() for image in images]
            return await run_in_threadpool(generate,blobs,res,timelapse,reveal,transition,hold,video_fps)
        except ValueError as exc:
            raise HTTPException(400,detail=str(exc)) from exc
        finally:
            for image in images:
                await image.close()

    @app.post('/api/solve-video')
    async def api_solve_video(video: UploadFile | None = File(None), res: int = Form(default_res),
                              timelapse: float | None = Form(None), reveal: float | None = Form(None),
                              transition: float | None = Form(None), hold: float | None = Form(None),
                              video_fps: float = Form(30.0), max_frames: int | None = Form(None)):
        try:
            saved_path = None
            if video is not None:
                blob = await video.read()
                orig = Path(video.filename or 'video.mp4')
                suffix = orig.suffix or '.mp4'
                CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                out_file = CAPTURES_DIR / f'{orig.stem}_{stamp}{suffix}'
                out_file.write_bytes(blob)
                saved_path = str(out_file)
            else:
                if not DEFAULT_VIDEO.exists():
                    raise ValueError('No default video available')
                blob = DEFAULT_VIDEO
                suffix = DEFAULT_VIDEO.suffix
            payload = await run_in_threadpool(
                generate, None, res, timelapse, reveal, transition, hold,
                video_fps, None, blob, suffix, max_frames,
            )
            if saved_path:
                payload['saved_video_path'] = saved_path
            return payload
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        finally:
            if video is not None:
                await video.close()

    @app.post('/api/solve-demo')
    def api_solve_demo(res: int = Form(default_res), count: int = Form(2),
                       timelapse: float | None = Form(None), reveal: float | None = Form(None),
                       transition: float | None = Form(None), hold: float | None = Form(None),
                       video_fps: float | None = Form(None)):
        try:
            return generate(None,res,timelapse,reveal,transition,hold,video_fps,count)
        except ValueError as exc:
            raise HTTPException(400,detail=str(exc)) from exc

    app.mount('/', StaticFiles(directory=str(STATIC_DIR), html=True), name='static')
    return app

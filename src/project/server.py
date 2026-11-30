"""FastAPI server for Real-Star Exoplanet Orbit Pixels."""

from __future__ import annotations

import base64
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .cache import (
    DEMOS_DIR,
    compute_cache_key,
    compute_content_hash,
    delete_cached_demo,
    get_bundle_path,
    list_demos,
    pack_textures_vectorised,
    save_cached_demo,
    save_input_file,
)
from .catalog import Catalog, load_catalog
from .images import load_images, load_pair, load_video_frames
from .optics import visual_orbit
from .paths import data_dir, runtime_root, static_dir
from .scene import Params, linear_to_srgb, srgb_to_linear
from .solver import DAY_SEC, TWO_PI, Result, solve
from .timing import SOURCE, load_fits

STATIC_DIR = static_dir()
DATA_DIR = data_dir()
CAPTURES_DIR = runtime_root() / "captures"
DEFAULT_IMG1 = DATA_DIR / "img1.png"
DEFAULT_IMG2 = DATA_DIR / "img2.png"
DEFAULT_VIDEO = DATA_DIR / "output.mp4"


def _sibling_visual(sa_real: float, srp_real: float, z_cam: float) -> tuple[float, float]:
    """Keep sibling planet clearly visible in the pixel (projected radius <= 0.45 R*)
    without ever swallowing the whole star or clipping the camera."""
    sa_vis, srp_vis = visual_orbit(sa_real, srp_real)
    sa_vis, srp_vis = float(sa_vis), float(srp_vis)
    max_sa = z_cam * max(0.35, 1.0 - srp_vis / 0.45)
    sa_vis = max(1.6, min(sa_vis, max_sa, z_cam - 0.8))
    return sa_vis, srp_vis


def _obs_year(star: dict, star_idx: int) -> int:
    """Deterministic real-era observation year matching NASA Kepler/TESS/ground surveys."""
    name = star["name"]
    h = (star_idx * 2654435761) & 0xFF
    if name.startswith("Kepler-"):
        return 2011 + (h % 6)
    if name.startswith("K2-"):
        return 2015 + (h % 4)
    if name.startswith("TIC ") or name.startswith("TOI-"):
        return 2019 + (h % 7)
    return 2014 + (h % 12)


def _pack_response(res: Result, images, cat: Catalog) -> dict:
    p = res.params
    orbit, star_tex, meta_tex, sib1 = pack_textures_vectorised(res, cat)

    b64 = lambda arr: base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")  # noqa: E731
    is_prop = p.propulsion_mode in ("thruster", "solar_sail")

    packed_epochs = []
    for idx_e, e in enumerate(res.epochs):
        entry = dict(
            kind=e.kind,
            image=e.image,
            years_start=float(e.years_start),
            duration_years=float(e.duration_years),
            mode=e.mode,
            slew_s=float(e.slew_s),
            thrust_n=float(e.thrust_n),
            v_exhaust=float(e.v_exhaust),
        )
        if e.telemetry:
            entry["telemetry"] = e.telemetry
        if idx_e == 0:
            entry["omega_b64"] = b64(np.asarray(e.omega, dtype="<f8"))
        elif e.kind == "migration":
            if is_prop and e.prop_param is not None:
                entry["prop_b64"] = b64(np.asarray(e.prop_param, dtype="<f8"))
            else:
                entry["q_b64"] = b64(np.asarray(e.q, dtype="<f8"))
        packed_epochs.append(entry)

    n_imgs = len(images)
    if n_imgs <= 24:
        thumb_indices = list(range(n_imgs))
    else:
        thumb_indices = sorted({int(round(k * (n_imgs - 1) / 15)) for k in range(16)})

    out = {
        "params": p.to_json(),
        "propulsion_mode": p.propulsion_mode,
        "report": res.report(),
        "orbit_b64": b64(orbit),
        "star_b64": b64(star_tex),
        "meta_b64": b64(meta_tex),
        "sib1_b64": b64(sib1),
        "star_idx_b64": b64(res.star_idx.astype(np.int32)),
        "planet_local_b64": b64(res.planet_local.astype(np.uint8)),
        "version": 5,
        "fit_source": SOURCE,
        "timing_fits": load_fits(),
        "fit_index_b64": b64(res.fit_index.astype("<u2")),
        "direct_fit_b64": b64(res.direct_fit),
        "timeline": res.timeline,
        "epochs": packed_epochs,
        "initial_radius_b64": b64(res.R0.astype("<f8")),
        "planet_radius_b64": b64(res.rp_rs.astype("<f8")),
        "catalog_omega_b64": b64(res.catalog_omega.astype("<f8")),
        "physical_radius_b64": b64(res.physical_radius.astype("<f8")),
        "orbit_dir_b64": b64(res.orbit_dir.astype("<i1")),
        "star_teff_rest_b64": b64(res.star_teff_rest.astype("<f4")),
        "image_star_rgb_u8_b64": [b64(np.clip(np.rint(rgb * 255.0), 0, 255).astype("u1")) for rgb in res.image_star_rgb],
        "image_teff_obs_u16_b64": [b64(np.clip(np.rint(teff), 1, 65535).astype("<u2")) for teff in res.image_teff_obs],
        "thumbnail_indices": thumb_indices,
        "images_b64": [b64(np.rint(linear_to_srgb(images[j]) * 255).astype("u1")) for j in thumb_indices],
    }
    if is_prop:
        out.update({
            "omega_planet_si_b64": b64(res.omega_planet_si.astype("<f8")),
            "omega_sat_initial_b64": b64(res.omega_sat_initial.astype("<f8")),
            "mu_si_b64": b64(res.mu_si.astype("<f8")),
            "l_star_lsun_b64": b64(res.l_star_lsun.astype("<f8")),
            "r_sat_min_m_b64": b64(res.r_sat_min_m.astype("<f8")),
            "r_sat_max_m_b64": b64(res.r_sat_max_m.astype("<f8")),
            "mass_reported_b64": b64(res.mass_reported.astype("u1")),
            "lum_reported_b64": b64(res.lum_reported.astype("u1")),
        })
    return out


def make_demo_pair(size: int = 128):
    """Load default img1.png and img2.png resized to (size, size) via Lanczos."""
    if DEFAULT_IMG1.exists() and DEFAULT_IMG2.exists():
        return load_pair(DEFAULT_IMG1.read_bytes(), DEFAULT_IMG2.read_bytes(), max_res=size)
    y, x = np.mgrid[0:size, 0:size]
    u = (x + 0.5) / size * 2.0 - 1.0
    v = (y + 0.5) / size * 2.0 - 1.0
    r = np.hypot(u, v)
    ang = np.arctan2(v, u)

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


def _override_params(default_params: Params, **overrides) -> Params:
    clean = {k: v for k, v in overrides.items() if v is not None}
    return replace(default_params, **clean)


def create_app(
    default_params: Params,
    default_res: int = 128,
    demos_dir: Path = DEMOS_DIR,
    captures_dir: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="Orbit Pixels — Real Stars & Exoplanets")
    cat = load_catalog()
    cap_dir = captures_dir if captures_dir is not None else CAPTURES_DIR

    @app.get("/api/config")
    def get_config():
        return {
            "params": default_params.to_json(),
            "default_res": default_res,
            "has_default_video": DEFAULT_VIDEO.exists(),
            "cached_demos": list_demos(demos_dir),
            "catalog": {
                "source": cat.source,
                "star_count": cat.n_stars,
                "planet_count": len(cat.pl_star),
                "propulsion_ready_planets": int(cat.pl_has_propulsion_data.sum()),
            },
        }

    @app.get("/api/demos")
    def api_list_demos():
        return {"demos": list_demos(demos_dir)}

    @app.get("/api/demos/{demo_id}/bundle")
    def api_get_demo_bundle(demo_id: str):
        path = get_bundle_path(demo_id, demos_dir)
        if path is None:
            raise HTTPException(status_code=404, detail="Cached demo bundle not found")
        return FileResponse(
            path,
            media_type="application/octet-stream",
            filename=f"{demo_id}.orbitbin",
            headers={"Cache-Control": "no-cache"},
        )

    @app.delete("/api/demos/{demo_id}")
    def api_delete_demo(demo_id: str):
        if not delete_cached_demo(demo_id, demos_dir):
            raise HTTPException(status_code=404, detail="Cached demo not found")
        return {"deleted": demo_id}

    @app.get("/api/star/{star_idx}")
    def get_star(star_idx: int, timelapse: float | None = None):
        if not (0 <= star_idx < cat.n_stars):
            raise HTTPException(status_code=404, detail="star_idx out of range")
        s = cat.stars[star_idx]
        K = timelapse if timelapse is not None else default_params.timelapse
        rgb = cat.star_colors()[star_idx].tolist()
        planets = []
        for pl in s["planets"]:
            om = (TWO_PI / (pl["per"] * DAY_SEC)) * K
            a_v, rp_v = visual_orbit(pl["a"], pl["rp"])
            planets.append({
                **pl,
                "a_vis": float(a_v),
                "rp_vis": float(rp_v),
                "omega": om,
                "sib_phi": 0.0,
            })
        return {
            "star_idx": star_idx,
            "name": s["name"],
            "teff": s["teff"],
            "st_rad": s["st_rad"],
            "st_mass": float(cat.st_mass[star_idx]) if np.isfinite(cat.st_mass[star_idx]) else None,
            "mass_src": "reported" if bool(cat.st_mass_reported[star_idx]) else s.get("mass_src", "derived"),
            "st_lum": s.get("st_lum"),
            "lum_lsun": float(cat.st_lum_lsun[star_idx]),
            "lum_src": "reported" if bool(cat.st_lum_reported[star_idx]) else "derived_sb",
            "spectype": s["spectype"],
            "dist": s["dist"],
            "src": s["src"],
            "obs_year": _obs_year(s, star_idx),
            "rgb_linear": rgb,
            "planets": planets,
        }

    def generate(
        blobs,
        res,
        p: Params,
        count=None,
        video_blob=None,
        video_suffix=".mp4",
        max_frames=None,
        response_format="json",
        demo_name=None,
        source_kind="images",
        input_files=None,
        source_hash=None,
    ):
        if not 1 <= res <= 512:
            raise ValueError("Resolution must be between 1 and 512")

        use_cache = response_format == "binary"
        if use_cache:
            if source_hash is None:
                if video_blob is not None:
                    source_hash = compute_content_hash([video_blob])
                elif count is not None:
                    h_items = [DEFAULT_IMG1, DEFAULT_IMG2] if (DEFAULT_IMG1.exists() and DEFAULT_IMG2.exists()) else [b"synthetic_demo"]
                    source_hash = compute_content_hash(h_items)
                else:
                    source_hash = compute_content_hash(blobs)
            cache_key = compute_cache_key(source_hash, res, p, max_frames=max_frames, count=count)
            existing = get_bundle_path(cache_key, demos_dir)
            if existing is not None:
                demos = list_demos(demos_dir)
                entry = next((d for d in demos if d["id"] == cache_key), None)
                return {
                    "demo_id": cache_key,
                    "cached": True,
                    "bundle_url": f"/api/demos/{cache_key}/bundle",
                    "demo": entry,
                }

        if video_blob is not None:
            images = load_video_frames(video_blob, max_res=res, fps=p.video_fps, max_frames=max_frames, suffix=video_suffix)
        elif count is not None:
            if count < 1:
                raise ValueError("Image count must be positive")
            pair = make_demo_pair(res)
            images = [pair[j % 2] for j in range(count)]
        else:
            images = load_images(blobs, res)

        result = solve(images, p, cat)
        if use_cache:
            label = demo_name or (f"Demo ({count} imgs)" if count is not None else "Sequence")
            entry = save_cached_demo(
                cache_key,
                label,
                source_kind,
                input_files or [],
                result,
                images,
                cat,
                base_dir=demos_dir,
            )
            return {
                "demo_id": cache_key,
                "cached": False,
                "bundle_url": f"/api/demos/{cache_key}/bundle",
                "demo": entry,
            }
        return _pack_response(result, images, cat)

    @app.post("/api/solve")
    async def api_solve(
        images: list[UploadFile] = File(...),
        res: int = Form(default_res),
        timelapse: float | None = Form(None),
        reveal: float | None = Form(None),
        transition: float | None = Form(None),
        hold: float | None = Form(None),
        video_fps: float | None = Form(None),
        propulsion_mode: str | None = Form(None),
        sail_area_m2: float | None = Form(None),
        sail_mass_kg: float | None = Form(None),
        sail_turn_rate_deg_s: float | None = Form(None),
        thruster_max_n: float | None = Form(None),
        thruster_isp_s: float | None = Form(None),
        thruster_avail_power_kw: float | None = Form(None),
        thruster_dry_mass_kg: float | None = Form(None),
        thruster_prop_mass_kg: float | None = Form(None),
        response_format: str = Form("json"),
        demo_name: str | None = Form(None),
    ):
        try:
            blobs = [await image.read() for image in images]
            names = [image.filename or f"img_{i+1}.png" for i, image in enumerate(images)]
            saved_inputs = []
            if response_format == "binary":
                for blob, nm in zip(blobs, names):
                    saved_inputs.append(str(save_input_file(blob, nm, demos_dir)))
            p = _override_params(
                default_params,
                timelapse=timelapse, reveal=reveal, transition=transition, hold=hold,
                video_fps=video_fps, propulsion_mode=propulsion_mode,
                sail_area_m2=sail_area_m2, sail_mass_kg=sail_mass_kg, sail_turn_rate_deg_s=sail_turn_rate_deg_s,
                thruster_max_n=thruster_max_n, thruster_isp_s=thruster_isp_s,
                thruster_avail_power_kw=thruster_avail_power_kw,
                thruster_dry_mass_kg=thruster_dry_mass_kg, thruster_prop_mass_kg=thruster_prop_mass_kg,
            )
            label = demo_name or (", ".join(Path(n).stem for n in names[:3]) + (f" (+{len(names)-3})" if len(names) > 3 else ""))
            return await run_in_threadpool(
                generate, blobs, res, p, None, None, ".mp4", None,
                response_format, label, "images", saved_inputs,
            )
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        finally:
            for image in images:
                await image.close()

    @app.post("/api/solve-video")
    async def api_solve_video(
        video: UploadFile | None = File(None),
        res: int = Form(default_res),
        timelapse: float | None = Form(None),
        reveal: float | None = Form(None),
        transition: float | None = Form(None),
        hold: float | None = Form(None),
        video_fps: float = Form(30.0),
        max_frames: int | None = Form(None),
        direct_video: bool | None = Form(None),
        propulsion_mode: str | None = Form(None),
        sail_area_m2: float | None = Form(None),
        sail_mass_kg: float | None = Form(None),
        sail_turn_rate_deg_s: float | None = Form(None),
        thruster_max_n: float | None = Form(None),
        thruster_isp_s: float | None = Form(None),
        thruster_avail_power_kw: float | None = Form(None),
        thruster_dry_mass_kg: float | None = Form(None),
        thruster_prop_mass_kg: float | None = Form(None),
        response_format: str = Form("json"),
        demo_name: str | None = Form(None),
    ):
        try:
            saved_path = None
            input_files = []
            if video is not None:
                blob = await video.read()
                orig = Path(video.filename or "video.mp4")
                suffix = orig.suffix or ".mp4"
                cap_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_file = cap_dir / f"{orig.stem}_{stamp}{suffix}"
                out_file.write_bytes(blob)
                saved_path = str(out_file)
                demo_input = save_input_file(blob, orig.name, demos_dir)
                input_files = [str(demo_input)]
                label = demo_name or orig.stem
                source_kind = "simulator" if "orbit-studio" in orig.stem or "simulator" in orig.stem else "video"
            else:
                if not DEFAULT_VIDEO.exists():
                    raise ValueError("No default video available")
                blob = DEFAULT_VIDEO
                suffix = DEFAULT_VIDEO.suffix
                input_files = [str(DEFAULT_VIDEO)]
                label = demo_name or "Default Video (output.mp4)"
                source_kind = "default_video"

            use_direct_video = direct_video if direct_video is not None else (source_kind == "simulator")
            p = _override_params(
                default_params,
                timelapse=timelapse, reveal=reveal, transition=transition, hold=hold,
                video_fps=video_fps, direct_video=use_direct_video, propulsion_mode=propulsion_mode,
                sail_area_m2=sail_area_m2, sail_mass_kg=sail_mass_kg, sail_turn_rate_deg_s=sail_turn_rate_deg_s,
                thruster_max_n=thruster_max_n, thruster_isp_s=thruster_isp_s,
                thruster_avail_power_kw=thruster_avail_power_kw,
                thruster_dry_mass_kg=thruster_dry_mass_kg, thruster_prop_mass_kg=thruster_prop_mass_kg,
            )
            payload = await run_in_threadpool(
                generate, None, res, p, None, blob, suffix, max_frames,
                response_format, label, source_kind, input_files,
            )
            if saved_path:
                payload["saved_video_path"] = saved_path
            return payload
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        finally:
            if video is not None:
                await video.close()

    @app.post("/api/solve-demo")
    def api_solve_demo(
        res: int = Form(default_res),
        count: int = Form(2),
        timelapse: float | None = Form(None),
        reveal: float | None = Form(None),
        transition: float | None = Form(None),
        hold: float | None = Form(None),
        video_fps: float | None = Form(None),
        propulsion_mode: str | None = Form(None),
        sail_area_m2: float | None = Form(None),
        sail_mass_kg: float | None = Form(None),
        sail_turn_rate_deg_s: float | None = Form(None),
        thruster_max_n: float | None = Form(None),
        thruster_isp_s: float | None = Form(None),
        thruster_avail_power_kw: float | None = Form(None),
        thruster_dry_mass_kg: float | None = Form(None),
        thruster_prop_mass_kg: float | None = Form(None),
        response_format: str = Form("json"),
        demo_name: str | None = Form(None),
    ):
        try:
            p = _override_params(
                default_params,
                timelapse=timelapse, reveal=reveal, transition=transition, hold=hold,
                video_fps=video_fps, propulsion_mode=propulsion_mode,
                sail_area_m2=sail_area_m2, sail_mass_kg=sail_mass_kg, sail_turn_rate_deg_s=sail_turn_rate_deg_s,
                thruster_max_n=thruster_max_n, thruster_isp_s=thruster_isp_s,
                thruster_avail_power_kw=thruster_avail_power_kw,
                thruster_dry_mass_kg=thruster_dry_mass_kg, thruster_prop_mass_kg=thruster_prop_mass_kg,
            )
            label = demo_name or f"Demo Pair ({count} images)"
            input_files = [str(DEFAULT_IMG1), str(DEFAULT_IMG2)] if DEFAULT_IMG1.exists() else []
            return generate(
                None, res, p, count=count,
                response_format=response_format, demo_name=label,
                source_kind="demo_pair", input_files=input_files,
            )
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc

    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
    return app

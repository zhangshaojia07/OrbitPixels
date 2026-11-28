"""FastAPI server for Orbit Pixels."""

from __future__ import annotations

import base64
from dataclasses import replace
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from .images import load_pair
from .render_ref import displayed_at, unmap
from .scene import Params, linear_to_srgb, srgb_to_linear
from .solver import Result, solve

STATIC_DIR = Path(__file__).parent / "static"


def _eval_errors(res: Result, img1_lin: np.ndarray, img2_lin: np.ndarray):
    errs = {}
    for label, T, img in [("15", res.params.t1, img1_lin), ("30", res.params.t2, img2_lin)]:
        disp = unmap(res, displayed_at(res, T, nx=256))
        e = np.abs(linear_to_srgb(disp) - linear_to_srgb(img)) * 255.0
        errs[f"err{label}_p999"] = float(np.percentile(e, 99.9))
        errs[f"err{label}_max"] = float(np.max(e))
    return errs


def _solve_with_fallback(img1_lin: np.ndarray, img2_lin: np.ndarray, params: Params):
    res = solve(img1_lin, img2_lin, params)
    errs = _eval_errors(res, img1_lin, img2_lin)
    if params.mode == "square" and max(errs["err15_p999"], errs["err30_p999"]) > 1.0:
        fallback_params = replace(params, mode="disc")
        res = solve(img1_lin, img2_lin, fallback_params)
        errs = _eval_errors(res, img1_lin, img2_lin)
    return res, errs


def _pack_response(res: Result, errs: dict, img1_lin: np.ndarray, img2_lin: np.ndarray) -> dict:
    report = res.report()
    report.update(errs)
    c1_b64 = base64.b64encode(res.c1.astype(np.float32).tobytes()).decode("ascii")
    c2_b64 = base64.b64encode(res.c2.astype(np.float32).tobytes()).decode("ascii")
    i1_u8 = np.clip(np.round(linear_to_srgb(img1_lin) * 255.0), 0, 255).astype(np.uint8)
    i2_u8 = np.clip(np.round(linear_to_srgb(img2_lin) * 255.0), 0, 255).astype(np.uint8)
    return {
        "params": res.params.to_json(),
        "report": report,
        "lo": res.lo.tolist(),
        "scale": res.scale,
        "c1_b64": c1_b64,
        "c2_b64": c2_b64,
        "img1_b64": base64.b64encode(i1_u8.tobytes()).decode("ascii"),
        "img2_b64": base64.b64encode(i2_u8.tobytes()).decode("ascii"),
    }


def make_demo_pair(size: int = 64):
    """Generate two distinct, colourful synthetic images for instant demoing."""
    y, x = np.mgrid[0:size, 0:size]
    u = (x + 0.5) / size * 2.0 - 1.0
    v = (y + 0.5) / size * 2.0 - 1.0
    r = np.hypot(u, v)
    ang = np.arctan2(v, u)

    # Image 1: ringed planet with warm gradient sky
    img1 = np.zeros((size, size, 3), dtype=np.float64)
    img1[..., 0] = np.clip(0.15 + 0.45 * (0.5 - 0.5 * v), 0, 1)
    img1[..., 1] = np.clip(0.08 + 0.25 * (0.5 + 0.5 * u), 0, 1)
    img1[..., 2] = np.clip(0.35 + 0.55 * (0.5 + 0.5 * v), 0, 1)
    planet = r < 0.48
    stripe = 0.5 + 0.5 * np.sin(14.0 * v + 2.0 * u)
    img1[planet, 0] = 0.95
    img1[planet, 1] = 0.45 + 0.35 * stripe[planet]
    img1[planet, 2] = 0.15 + 0.2 * stripe[planet]
    # Tilted ring
    ru = u * np.cos(0.35) - v * np.sin(0.35)
    rv = (u * np.sin(0.35) + v * np.cos(0.35)) * 3.2
    rr = np.hypot(ru, rv)
    ring = (rr > 0.58) & (rr < 0.88) & (~planet | (rv > 0))
    img1[ring] = [0.95, 0.88, 0.55]

    # Image 2: colourful geometric compass / flower
    img2 = np.zeros((size, size, 3), dtype=np.float64)
    petals = 0.55 + 0.28 * np.cos(5.0 * ang)
    inside = r < petals
    img2[..., 0] = 0.08 + 0.12 * (0.5 + 0.5 * u)
    img2[..., 1] = 0.22 + 0.25 * (0.5 - 0.5 * v)
    img2[..., 2] = 0.28 + 0.35 * (0.5 + 0.5 * v)
    img2[inside, 0] = 0.5 + 0.5 * np.cos(ang[inside] + 0.0)
    img2[inside, 1] = 0.5 + 0.5 * np.cos(ang[inside] + 2.1)
    img2[inside, 2] = 0.5 + 0.5 * np.cos(ang[inside] + 4.2)
    core = r < 0.18
    img2[core] = [1.0, 0.96, 0.82]

    return srgb_to_linear(np.clip(img1, 0, 1)), srgb_to_linear(np.clip(img2, 0, 1))


def create_app(default_params: Params, default_res: int = 128) -> FastAPI:
    app = FastAPI(title="Orbit Pixels")

    @app.get("/api/config")
    def get_config():
        return {
            "params": default_params.to_json(),
            "default_res": default_res,
        }

    @app.post("/api/solve")
    async def api_solve(
        img1: UploadFile = File(...),
        img2: UploadFile = File(...),
        res: int = Form(default_res),
        mode: str | None = Form(None),
    ):
        res = int(np.clip(res, 8, 256))
        try:
            d1 = await img1.read()
            d2 = await img2.read()
            a, b = load_pair(d1, d2, max_res=res)
            p = replace(default_params, mode=mode or default_params.mode)
            result, errs = _solve_with_fallback(a, b, p)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return _pack_response(result, errs, a, b)

    @app.post("/api/solve-demo")
    def api_solve_demo(res: int = Form(64), mode: str | None = Form(None)):
        res = int(np.clip(res, 8, 256))
        a, b = make_demo_pair(res)
        p = replace(default_params, mode=mode or default_params.mode)
        try:
            result, errs = _solve_with_fallback(a, b, p)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return _pack_response(result, errs, a, b)

    if STATIC_DIR.exists():
        app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
    return app

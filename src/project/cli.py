"""CLI entry point for Orbit Pixels (`uv run project ...`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import uvicorn
from PIL import Image

from .images import load_pair
from .lanes import radius
from .profile import Profile
from .render_ref import render_cells
from .scene import Params, linear_to_srgb
from .server import _solve_with_fallback, create_app, make_demo_pair
from .solver import solve


def _add_physics_args(p: argparse.ArgumentParser):
    p.add_argument(
        "--v0",
        type=float,
        required=True,
        help="Base angular velocity in rad/s (required; try 1.2566 for a 5 s orbit).",
    )
    p.add_argument("--res", type=int, default=128, help="Max grid resolution (default: 128).")
    p.add_argument("--ramp", type=float, default=1.5, help="Smoothstep ramp width w in s.")
    p.add_argument("--rp", type=float, default=1.1, help="Planet radius (sun radius = 1).")
    p.add_argument("--margin", type=float, default=0.3, help="3D clearance margin between surfaces.")
    p.add_argument(
        "--target",
        choices=["square", "disc"],
        default="square",
        help="Target model: square cell average (default) or sun disc only.",
    )


def _cmd_serve(args):
    params = Params(
        v0=args.v0,
        rp=args.rp,
        margin=args.margin,
        ramp=args.ramp,
        mode=args.target,
    )
    app = create_app(params, default_res=args.res)
    uvicorn.run(app, host=args.host, port=args.port)


def _cmd_solve(args):
    params = Params(
        v0=args.v0,
        rp=args.rp,
        margin=args.margin,
        ramp=args.ramp,
        mode=args.target,
    )
    d1 = Path(args.img1).read_bytes()
    d2 = Path(args.img2).read_bytes()
    a, b = load_pair(d1, d2, max_res=args.res)
    res, errs = _solve_with_fallback(a, b, params)
    rep = res.report()
    rep.update(errs)
    print(json.dumps(rep, indent=2))
    if args.gif:
        n_frames = max(2, int(round(args.duration * args.fps)))
        ts = np.linspace(0.0, args.duration, n_frames)
        # Ensure t1 and t2 are hit cleanly by snapping nearest frame
        for T in (params.t1, params.t2):
            if T <= args.duration:
                ts[int(np.argmin(np.abs(ts - T)))] = T
        frames = []
        for t in ts:
            lin = render_cells(res, float(t), px_per_cell=args.px)
            u8 = np.clip(np.round(linear_to_srgb(lin) * 255.0), 0, 255).astype(np.uint8)
            frames.append(Image.fromarray(u8))
        frames[0].save(
            args.gif,
            save_all=True,
            append_images=frames[1:],
            duration=int(round(1000 / args.fps)),
            loop=0,
        )
        print(f"Wrote {len(frames)} frames to {args.gif}")


def _cmd_export_fixture(args):
    a, b = make_demo_pair(8)
    params = Params(v0=2 * np.pi / 5)
    res = solve(a, b, params)
    prof = Profile(params.ramp, params.t1, params.t2)
    cells = [(0, 0), (2, 5), (4, 4), (7, 3)]
    times = [0.0, 0.25, 1.5, 7.5, 14.25, 15.0, 15.75, 22.0, 30.0, 37.5]
    samples = []
    for r, c in cells:
        c1 = res.c1[r, c]
        c2 = res.c2[r, c]
        per_t = []
        for t in times:
            d = prof.delta(t, c1, c2)
            om = params.v0 + d
            th = prof.theta(t, c1, c2, params.v0)
            R = radius(res.R0, om, params.v0)
            per_t.append(
                {
                    "t": t,
                    "delta": d.tolist(),
                    "omega": om.tolist(),
                    "theta": th.tolist(),
                    "R": R.tolist(),
                }
            )
        samples.append({"c1": c1.tolist(), "c2": c2.tolist(), "states": per_t})
    fixture = {
        "v0": params.v0,
        "ramp": params.ramp,
        "t1": params.t1,
        "t2": params.t2,
        "R0": res.R0.tolist(),
        "samples": samples,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture, indent=2))
    print(f"Wrote fixture to {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="project", description="Orbit Pixels")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Run the interactive web server.")
    _add_physics_args(p_serve)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=_cmd_serve)

    p_solve = sub.add_parser("solve", help="Solve two images from the CLI and optionally export a GIF.")
    p_solve.add_argument("img1", help="Path to first image (t=15 s).")
    p_solve.add_argument("img2", help="Path to second image (t=30 s).")
    _add_physics_args(p_solve)
    p_solve.add_argument("--gif", default=None, help="Optional output GIF path.")
    p_solve.add_argument("--fps", type=int, default=12)
    p_solve.add_argument("--duration", type=float, default=34.0)
    p_solve.add_argument("--px", type=int, default=4, help="Pixels per cell in GIF.")
    p_solve.set_defaults(func=_cmd_solve)

    p_fix = sub.add_parser("export-fixture", help="Export kinematics fixture for JS tests.")
    p_fix.add_argument("out", help="Output JSON path.")
    p_fix.set_defaults(func=_cmd_export_fixture)

    args = parser.parse_args(argv)
    args.func(args)

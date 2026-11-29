"""CLI entry point for Real-Star Exoplanet Orbit Pixels (`uv run project ...`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import uvicorn
from PIL import Image

from .catalog import fetch_catalog, load_catalog
from .images import is_video_filename, load_images, load_video_frames
from .optics import eclipse_transmission
from .render_ref import render_cells
from .scene import Params, linear_to_srgb
from .server import create_app, make_demo_pair, _pack_response
from .solver import solve


def _add_physics_args(p: argparse.ArgumentParser):
    p.add_argument(
        "--timelapse",
        type=float,
        default=80.0,
        help="Shared real-time-lapse speed-up multiplier K (default: 80x real time).",
    )
    p.add_argument("--res", type=int, default=128, help="Grid resolution (default: 128).")
    p.add_argument('--reveal', type=float, default=15)
    p.add_argument('--transition', type=float, default=5)
    p.add_argument('--hold', type=float, default=2.5)
    p.add_argument('--video-fps', type=float, default=30.0, help="Target video playback FPS after acceleration (default: 30).")
    p.add_argument('--migration-cycles', type=float, default=1, help="Optional minimum fast-forward duration in longest orbital cycles")


def _params(args):
    return Params(timelapse=args.timelapse,reveal=args.reveal,transition=args.transition,
                  hold=args.hold,video_fps=args.video_fps,migration_cycles=args.migration_cycles)


def _cmd_fetch(_args):
    payload = fetch_catalog()
    print(f"Downloaded {payload['star_count']} unique stars ({payload['planet_count']} planets).")


def _cmd_serve(args):
    params = _params(args)
    app = create_app(params, default_res=args.res)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        timeout_graceful_shutdown=1,
        timeout_keep_alive=2,
    )


def _cmd_solve(args):
    params = _params(args)
    if len(args.images) == 1 and is_video_filename(args.images[0]):
        images = load_video_frames(Path(args.images[0]), max_res=args.res, fps=args.video_fps, max_frames=args.max_frames)
    else:
        images = load_images([Path(path).read_bytes() for path in args.images], args.res)
    cat=load_catalog()
    res=solve(images,params,cat)
    print(json.dumps(res.report(),indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(_pack_response(res,images,cat)))
    if args.gif:
        duration=res.duration if args.duration is None else args.duration
        n_frames = max(2, int(round(duration * args.fps)))
        ts = np.linspace(0.0, duration, n_frames)
        for T in res.formation_times:
            if T <= duration:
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
    a, b = make_demo_pair(16)
    params = Params(timelapse=1000.0)
    res = solve(a, b, params, load_catalog())
    cells = [(0, 0), (3, 7), (8, 8), (15, 12)]
    times = [0.0, 2.5, 5.0, 12.5, 20.0, 27.5]
    samples = []
    for r, c in cells:
        phi = float(res.phi[r, c])
        om = float(res.omega[r, c])
        a_rs = float(res.a_rs[r, c])
        rp_rs = float(res.rp_rs[r, c])
        z_cam = float(res.z_cam[r, c])
        per_t = []
        for t in times:
            th = phi + om * t
            alpha = float(eclipse_transmission(th, a_rs, rp_rs, params.eclipse_ratio))
            per_t.append(
                {
                    "t": t,
                    "theta": th,
                    "x": a_rs * float(np.sin(th)),
                    "Z": a_rs * float(np.cos(th)),
                    "alpha": alpha,
                }
            )
        samples.append(
            {
                "phi": phi,
                "omega": om,
                "a_rs": a_rs,
                "rp_rs": rp_rs,
                "z_cam": z_cam,
                "states": per_t,
            }
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"eclipse_ratio": params.eclipse_ratio, "samples": samples}, indent=2))
    print(f"Wrote fixture to {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="project", description="Orbit Pixels — Real Stars & Exoplanets")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch-catalog", help="Download NASA Exoplanet Archive (Confirmed + TESS TOI).")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_serve = sub.add_parser("serve", help="Run the interactive web server.")
    _add_physics_args(p_serve)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8001)
    p_serve.set_defaults(func=_cmd_serve)

    p_solve = sub.add_parser("solve", help="Solve an ordered PNG sequence or local video and optionally export a GIF.")
    p_solve.add_argument("images", nargs="+", help="Ordered PNG paths or a single local video path")
    p_solve.add_argument("--max-frames", type=int, default=None, help="Optional max frames to extract from a local video (default: unlimited).")
    p_solve.add_argument("--json", help="Save the complete seekable sequence")
    _add_physics_args(p_solve)
    p_solve.add_argument("--gif", default=None, help="Optional output GIF path.")
    p_solve.add_argument("--fps", type=int, default=12)
    p_solve.add_argument("--duration", type=float, default=None)
    p_solve.add_argument("--px", type=int, default=4, help="Pixels per cell in GIF.")
    p_solve.set_defaults(func=_cmd_solve)

    p_fix = sub.add_parser("export-fixture", help="Export kinematics fixture for JS tests.")
    p_fix.add_argument("out", help="Output JSON path.")
    p_fix.set_defaults(func=_cmd_export_fixture)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

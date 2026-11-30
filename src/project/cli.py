"""CLI entry point for Real-Star Exoplanet Orbit Pixels (`uv run project ...`)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import uvicorn
from PIL import Image

from .cache import (
    DEMOS_DIR,
    RENDERS_DIR,
    compute_cache_key,
    compute_content_hash,
    get_bundle_path,
    save_cached_demo,
)
from .catalog import fetch_catalog, load_catalog
from .images import is_video_filename, load_images, load_video_frames
from .optics import eclipse_transmission
from .paths import find_ffmpeg
from .render_ref import render_cells
from .scene import Params, VALID_PROPULSION_MODES, linear_to_srgb
from .server import (
    CAPTURES_DIR,
    DEFAULT_IMG1,
    DEFAULT_IMG2,
    DEFAULT_VIDEO,
    _pack_response,
    create_app,
    make_demo_pair,
)
from .solver import solve


def _add_physics_args(p: argparse.ArgumentParser):
    p.add_argument(
        "--timelapse",
        type=float,
        default=80.0,
        help="Shared real-time-lapse speed-up multiplier K (default: 80x real time).",
    )
    p.add_argument("--res", type=int, default=128, help="Grid resolution (default: 128).")
    p.add_argument("--reveal", type=float, default=15)
    p.add_argument("--transition", type=float, default=5)
    p.add_argument("--hold", type=float, default=2.5)
    p.add_argument("--video-fps", type=float, default=30.0, help="Target video playback FPS after acceleration (default: 30).")
    p.add_argument("--migration-cycles", type=float, default=1, help="Optional minimum fast-forward duration in longest orbital cycles")
    p.add_argument(
        "--propulsion",
        choices=VALID_PROPULSION_MODES,
        default="thruster",
        help="Observation-satellite propulsion model (default: thruster).",
    )
    p.add_argument("--sail-area", type=float, default=80.0, help="ACS3 solar sail area in m^2 (default: 80).")
    p.add_argument("--sail-mass", type=float, default=16.0, help="ACS3 solar sail spacecraft mass in kg (default: 16).")
    p.add_argument("--thruster-thrust", type=float, default=0.235, help="NEXT-C max thrust in N (default: 0.235).")
    p.add_argument("--thruster-isp", type=float, default=4155.0, help="NEXT-C Isp in s (default: 4155).")
    p.add_argument("--thruster-power", type=float, default=7.33, help="Available electrical PPU input power in kW (default: 7.33).")
    p.add_argument("--thruster-dry-mass", type=float, default=550.0, help="Spacecraft dry mass in kg (default: 550).")
    p.add_argument("--thruster-prop-mass", type=float, default=60.0, help="Initial xenon propellant mass in kg (default: 60).")


def _params(args) -> Params:
    return Params(
        timelapse=args.timelapse,
        reveal=args.reveal,
        transition=args.transition,
        hold=args.hold,
        video_fps=args.video_fps,
        migration_cycles=args.migration_cycles,
        propulsion_mode=args.propulsion,
        sail_area_m2=args.sail_area,
        sail_mass_kg=args.sail_mass,
        thruster_max_n=args.thruster_thrust,
        thruster_isp_s=args.thruster_isp,
        thruster_avail_power_kw=args.thruster_power,
        thruster_dry_mass_kg=args.thruster_dry_mass,
        thruster_prop_mass_kg=args.thruster_prop_mass,
    )


def _export_mp4(res, out_path: Path, fps: int = 30, px_per_cell: int = 2, duration: float | None = None):
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for --mp4 export")
    dur = res.duration if duration is None else duration
    n_frames = max(2, int(round(dur * fps)))
    ts = np.linspace(0.0, dur, n_frames)
    for T in res.formation_times:
        if T <= dur:
            ts[int(np.argmin(np.abs(ts - T)))] = T
    H, W = res.shape
    out_w, out_h = W * px_per_cell, H * px_per_cell
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for t in ts:
            lin = render_cells(res, float(t), px_per_cell=px_per_cell)
            u8 = np.clip(np.round(linear_to_srgb(lin) * 255.0), 0, 255).astype(np.uint8)
            proc.stdin.write(u8.tobytes())
    finally:
        proc.stdin.close()
        ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg MP4 export failed with exit code {ret}")
    print(f"Wrote {n_frames} frames to {out_path}")


def _cmd_fetch(_args):
    payload = fetch_catalog()
    print(f"Downloaded {payload['star_count']} unique stars ({payload['planet_count']} planets).")


def _cmd_serve(args):
    if args.open:
        from .launcher import launch

        launch(
            host=args.host,
            port=args.port,
            res=args.res,
            timelapse=args.timelapse,
            propulsion=args.propulsion,
            open_browser=True,
        )
        return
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
    src_paths = [Path(p) for p in args.images]
    if len(src_paths) == 1 and is_video_filename(src_paths[0].name):
        images = load_video_frames(src_paths[0], max_res=args.res, fps=args.video_fps, max_frames=args.max_frames)
        source_kind = "video"
        label = args.name or src_paths[0].stem
    else:
        images = load_images([p.read_bytes() for p in src_paths], args.res)
        source_kind = "images"
        label = args.name or ", ".join(p.stem for p in src_paths[:3])

    cat = load_catalog()
    res = solve(images, params, cat)
    print(json.dumps(res.report(), indent=2))

    if args.cache:
        src_hash = compute_content_hash(src_paths)
        key = compute_cache_key(src_hash, args.res, params, max_frames=args.max_frames)
        entry = save_cached_demo(key, label, source_kind, [str(p) for p in src_paths], res, images, cat)
        print(f"Cached binary bundle demos/cache/{key}.orbitbin ({entry['size_mb']} MB)")

    if args.json:
        Path(args.json).write_text(json.dumps(_pack_response(res, images, cat)))
    if args.mp4:
        _export_mp4(res, Path(args.mp4), fps=args.fps, px_per_cell=args.px, duration=args.duration)
    if args.gif:
        duration = res.duration if args.duration is None else args.duration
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


def _cmd_prebuild(args):
    """Pre-solve and cache bundled demos & captures into demos/cache/ for instant playback."""
    cat = load_catalog()
    resolutions = [int(x.strip()) for x in args.res_list.split(",") if x.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    jobs: list[tuple[str, str, list[Path], int | None]] = []
    if DEFAULT_IMG1.exists() and DEFAULT_IMG2.exists():
        jobs.append(("Demo Pair (2 images)", "demo_pair", [DEFAULT_IMG1, DEFAULT_IMG2], 2))
    if DEFAULT_VIDEO.exists() and not args.skip_video:
        jobs.append(("Default Video (output.mp4)", "default_video", [DEFAULT_VIDEO], None))
    if args.include_captures and CAPTURES_DIR.exists():
        for vf in sorted(CAPTURES_DIR.iterdir()):
            if vf.is_file() and is_video_filename(vf.name) and vf.stat().st_size > 10_000:
                jobs.append((vf.stem, "simulator", [vf], None))

    for label, kind, paths, count in jobs:
        src_hash = compute_content_hash(paths)
        for res_px in resolutions:
            for mode in modes:
                p = Params(
                    timelapse=args.timelapse,
                    reveal=args.reveal,
                    transition=args.transition,
                    hold=args.hold,
                    video_fps=args.video_fps,
                    direct_video=(kind == "simulator"),
                    propulsion_mode=mode,
                )
                key = compute_cache_key(src_hash, res_px, p, max_frames=args.max_frames, count=count)
                if not args.force and get_bundle_path(key, DEMOS_DIR) is not None:
                    print(f"[SKIP cached] {label} | {res_px}x{res_px} | {mode} -> {key}")
                    continue
                print(f"[BUILD] {label} | {res_px}x{res_px} | {mode} ...", flush=True)
                if kind == "demo_pair":
                    pair = make_demo_pair(res_px)
                    imgs = [pair[j % 2] for j in range(count or 2)]
                else:
                    imgs = load_video_frames(paths[0], max_res=res_px, fps=args.video_fps, max_frames=args.max_frames)
                result = solve(imgs, p, cat)
                entry = save_cached_demo(key, label, kind, [str(x) for x in paths], result, imgs, cat)
                print(
                    f"  -> {key}.orbitbin | {entry['image_count']} frames | {entry['solve_seconds']}s | "
                    f"{entry['size_mb']} MB | {entry['total_years']:.2f} yr",
                    flush=True,
                )
                if args.mp4:
                    mp4_path = RENDERS_DIR / f"{key}_{res_px}px_{mode}.mp4"
                    _export_mp4(result, mp4_path, fps=int(round(args.video_fps)), px_per_cell=max(1, 512 // res_px))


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
            per_t.append({
                "t": t,
                "theta": th,
                "x": a_rs * float(np.sin(th)),
                "Z": a_rs * float(np.cos(th)),
                "alpha": alpha,
            })
        samples.append({
            "phi": phi,
            "omega": om,
            "a_rs": a_rs,
            "rp_rs": rp_rs,
            "z_cam": z_cam,
            "states": per_t,
        })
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
    p_serve.add_argument("--open", action="store_true", help="Open the app in the default web browser once ready.")
    p_serve.set_defaults(func=_cmd_serve)

    p_solve = sub.add_parser("solve", help="Solve an ordered PNG sequence or local video and optionally cache/export.")
    p_solve.add_argument("images", nargs="+", help="Ordered PNG paths or a single local video path")
    p_solve.add_argument("--max-frames", type=int, default=None, help="Optional max frames to extract from a local video.")
    p_solve.add_argument("--json", help="Save the complete seekable sequence as JSON.")
    p_solve.add_argument("--cache", action="store_true", help="Save compact .orbitbin bundle into demos/cache/.")
    p_solve.add_argument("--name", default=None, help="Friendly display name for demos/index.json.")
    _add_physics_args(p_solve)
    p_solve.add_argument("--gif", default=None, help="Optional output GIF path.")
    p_solve.add_argument("--mp4", default=None, help="Optional output MP4 path (requires ffmpeg).")
    p_solve.add_argument("--fps", type=int, default=12)
    p_solve.add_argument("--duration", type=float, default=None)
    p_solve.add_argument("--px", type=int, default=4, help="Pixels per cell in GIF/MP4.")
    p_solve.set_defaults(func=_cmd_solve)

    p_pre = sub.add_parser("prebuild", help="Pre-solve and cache all bundled demos for instant playback.")
    p_pre.add_argument("--res", dest="res_list", default="128,512", help="Comma-separated resolutions (default: 128,512).")
    p_pre.add_argument("--modes", default="thruster,solar_sail", help="Comma-separated propulsion modes (default: thruster,solar_sail).")
    p_pre.add_argument("--timelapse", type=float, default=80.0)
    p_pre.add_argument("--reveal", type=float, default=15.0)
    p_pre.add_argument("--transition", type=float, default=5.0)
    p_pre.add_argument("--hold", type=float, default=2.5)
    p_pre.add_argument("--video-fps", type=float, default=30.0)
    p_pre.add_argument("--max-frames", type=int, default=None)
    p_pre.add_argument("--skip-video", action="store_true", help="Skip default video and only build image pairs.")
    p_pre.add_argument("--include-captures", action="store_true", help="Also prebuild simulator videos in captures/.")
    p_pre.add_argument("--mp4", action="store_true", help="Also render flat MP4 backups into demos/renders/.")
    p_pre.add_argument("--force", action="store_true", help="Rebuild even if already cached.")
    p_pre.set_defaults(func=_cmd_prebuild)

    p_fix = sub.add_parser("export-fixture", help="Export kinematics fixture for JS tests.")
    p_fix.add_argument("out", help="Output JSON path.")
    p_fix.set_defaults(func=_cmd_export_fixture)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

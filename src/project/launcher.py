"""User-friendly desktop launcher for Orbit Pixels.

Starts the local FastAPI server on a free port, prints a clear status banner,
and opens the app automatically in the user's default web browser.
"""

from __future__ import annotations

import argparse
import multiprocessing
import socket
import threading
import time
import webbrowser

import uvicorn

from .paths import find_ffmpeg, runtime_root
from .scene import VALID_PROPULSION_MODES, Params
from .server import create_app


def find_free_port(host: str = "127.0.0.1", preferred: int = 8001) -> int:
    """Return `preferred` if available on `host`, otherwise an OS-assigned free port."""
    if preferred and preferred > 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, preferred))
                return preferred
            except OSError:
                pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _open_browser_when_ready(
    url: str,
    host: str,
    port: int,
    stop_event: threading.Event,
    timeout: float = 20.0,
) -> None:
    deadline = time.monotonic() + timeout
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    while not stop_event.is_set() and time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.25)
            try:
                s.connect((connect_host, port))
                webbrowser.open(url)
                return
            except OSError:
                stop_event.wait(0.15)


def launch(
    *,
    host: str = "127.0.0.1",
    port: int = 8001,
    res: int = 128,
    timelapse: float = 80.0,
    propulsion: str = "thruster",
    open_browser: bool = True,
) -> None:
    """Start Orbit Pixels and optionally open it in the default web browser."""
    multiprocessing.freeze_support()

    actual_port = find_free_port(host, port)
    browser_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{browser_host}:{actual_port}/"

    data_root = runtime_root()
    demos_dir = data_root / "demos"
    captures_dir = data_root / "captures"
    ffmpeg_path = find_ffmpeg()

    params = Params(timelapse=timelapse, propulsion_mode=propulsion)
    app = create_app(
        params,
        default_res=res,
        demos_dir=demos_dir,
        captures_dir=captures_dir,
    )

    print("====================================================", flush=True)
    print("  Orbit Pixels — Out of Sync", flush=True)
    print(f"  URL:        {url}", flush=True)
    print(f"  Data cache: {data_root}", flush=True)
    print(f"  FFmpeg:     {'ready' if ffmpeg_path else 'not found (PNG mode)'}", flush=True)
    print("====================================================", flush=True)
    print("Press Ctrl+C or close this window to quit.", flush=True)

    stop_event = threading.Event()
    if open_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(url, host, actual_port, stop_event),
            daemon=True,
        ).start()

    try:
        uvicorn.run(
            app,
            host=host,
            port=actual_port,
            log_level="warning",
            timeout_graceful_shutdown=1,
            timeout_keep_alive=2,
        )
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="OrbitPixels",
        description="Launch Orbit Pixels — Out of Sync in your web browser.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8001, help="Preferred port; 0 picks any free port (default: 8001).")
    parser.add_argument("--res", type=int, default=128, help="Default grid resolution (default: 128).")
    parser.add_argument("--timelapse", type=float, default=80.0, help="Time-lapse multiplier (default: 80).")
    parser.add_argument(
        "--propulsion",
        choices=VALID_PROPULSION_MODES,
        default="thruster",
        help="Default propulsion mode (default: thruster).",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser window automatically.")
    args = parser.parse_args(argv)

    launch(
        host=args.host,
        port=args.port,
        res=args.res,
        timelapse=args.timelapse,
        propulsion=args.propulsion,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()

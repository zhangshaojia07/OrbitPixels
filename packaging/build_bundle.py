"""Build, smoke-test, and archive the standalone Orbit Pixels bundle.

Usage:
    uv sync --extra bundle
    uv run python packaging/build_bundle.py --archive
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "packaging" / "orbitpixels.spec"
DIST_DIR = ROOT / "dist"
BUNDLE_DIR = DIST_DIR / "OrbitPixels"

README_RUN_TEXT = """\
Orbit Pixels — Out of Sync (Standalone Build)
=============================================

How to run:
  - Windows: Double-click `OrbitPixels.exe`.
             (If SmartScreen prompts, click "More info" -> "Run anyway".)
  - macOS:   Double-click `Launch Orbit Pixels.command` (or run `./OrbitPixels` in Terminal).
             (If Gatekeeper prompts on first launch, right-click -> Open, or run:
              `xattr -dr com.apple.quarantine .` inside this folder.)
  - Linux:   Run `./OrbitPixels` from a terminal or file manager.

Orbit Pixels starts a local server on 127.0.0.1 and opens automatically in your browser.
Cached demos and simulator captures are stored in your user data directory
(or set ORBITPIXELS_DATA_DIR to choose a custom folder).
Close the console window or press Ctrl+C to quit.
"""


def _platform_tag() -> str:
    sys_name = platform.system().lower()
    os_tag = {"windows": "windows", "darwin": "macos", "linux": "linux"}.get(sys_name, sys_name)
    mach = platform.machine().lower()
    arch_map = {
        "x86_64": "x64",
        "amd64": "x64",
        "arm64": "arm64",
        "aarch64": "arm64",
    }
    return f"{os_tag}-{arch_map.get(mach, mach)}"


def _executable_path() -> Path:
    name = "OrbitPixels.exe" if sys.platform == "win32" else "OrbitPixels"
    return BUNDLE_DIR / name


def build() -> Path:
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--clean",
        "--noconfirm",
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(ROOT / "build" / "pyinstaller"),
        str(SPEC_PATH),
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    exe = _executable_path()
    if not exe.is_file():
        raise RuntimeError(f"Expected executable not found at {exe}")

    (BUNDLE_DIR / "README_RUN.txt").write_text(README_RUN_TEXT, encoding="utf-8")

    if sys.platform == "darwin":
        launcher_cmd = BUNDLE_DIR / "Launch Orbit Pixels.command"
        launcher_cmd.write_text(
            '#!/bin/sh\ncd "$(dirname "$0")"\nexec ./OrbitPixels "$@"\n',
            encoding="utf-8",
        )
        launcher_cmd.chmod(launcher_cmd.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    return exe


def _http_json(url: str, data: bytes | None = None, content_type: str | None = None) -> tuple[int, dict]:
    headers = {}
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def smoke_test(exe: Path, require_ffmpeg: bool = True) -> None:
    print(f"Smoke-testing standalone binary: {exe}", flush=True)
    with tempfile.TemporaryDirectory(prefix="orbitpixels_smoke_") as tmp:
        env = os.environ.copy()
        env["ORBITPIXELS_DATA_DIR"] = tmp
        if os.name != "nt":
            # Prove zero reliance on host PATH binaries (including system ffmpeg).
            env["PATH"] = ""

        proc = subprocess.Popen(
            [str(exe), "--no-browser", "--port", "0", "--res", "16"],
            cwd=tmp,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.stdout is not None
        url = None
        output_lines: list[str] = []
        deadline = time.monotonic() + 30.0
        try:
            while time.monotonic() < deadline:
                line = proc.stdout.readline()
                if not line:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.05)
                    continue
                output_lines.append(line.rstrip())
                m = re.search(r"URL:\s+(http://127\.0\.0\.1:\d+/)", line)
                if m:
                    url = m.group(1).rstrip("/")
                    break

            if not url:
                raise RuntimeError("Launcher did not report URL:\n" + "\n".join(output_lines))

            # Wait until HTTP server accepts requests.
            ready = False
            for _ in range(80):
                try:
                    status, cfg = _http_json(f"{url}/api/config")
                    if status == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.1)
            if not ready:
                raise RuntimeError("Server did not respond on /api/config")

            assert cfg["catalog"]["star_count"] > 9000, f"Unexpected catalog: {cfg}"
            assert cfg["has_default_video"] is True, "Bundled default video missing"

            # Verify root HTML static files serve properly.
            with urllib.request.urlopen(f"{url}/", timeout=15) as resp:
                html = resp.read().decode("utf-8")
                assert resp.status == 200 and "Orbit Pixels" in html

            # Verify image demo solve + binary cache persistence in ORBITPIXELS_DATA_DIR.
            form = urllib.parse.urlencode({
                "res": "4",
                "count": "2",
                "propulsion_mode": "thruster",
                "response_format": "binary",
            }).encode("utf-8")
            status, solved = _http_json(
                f"{url}/api/solve-demo",
                data=form,
                content_type="application/x-www-form-urlencoded",
            )
            assert status == 200 and solved["bundle_url"].startswith("/api/demos/")
            assert (Path(tmp) / "demos" / "cache" / f"{solved['demo_id']}.orbitbin").is_file()

            # Verify bundled ffmpeg decodes default output.mp4 cleanly.
            if require_ffmpeg:
                vform = urllib.parse.urlencode({
                    "res": "4",
                    "video_fps": "15",
                    "max_frames": "4",
                    "propulsion_mode": "thruster",
                }).encode("utf-8")
                status, vsolved = _http_json(
                    f"{url}/api/solve-video",
                    data=vform,
                    content_type="application/x-www-form-urlencoded",
                )
                assert status == 200 and vsolved["report"]["image_count"] == 4
                print("Smoke test passed (UI + NASA catalog + binary cache + bundled ffmpeg video decode).", flush=True)
            else:
                print("Smoke test passed (UI + NASA catalog + binary cache).", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def make_archive(tag: str) -> Path:
    if sys.platform == "linux":
        archive_path = DIST_DIR / f"OrbitPixels-{tag}.tar.gz"
        with tarfile.open(archive_path, "w:gz") as tf:
            tf.add(BUNDLE_DIR, arcname="OrbitPixels")
    else:
        archive_path = DIST_DIR / f"OrbitPixels-{tag}.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(BUNDLE_DIR.rglob("*")):
                rel = Path("OrbitPixels") / item.relative_to(BUNDLE_DIR)
                if item.is_dir():
                    continue
                if item.is_symlink():
                    zi = zipfile.ZipInfo(rel.as_posix())
                    zi.create_system = 3
                    zi.external_attr = (stat.S_IFLNK | 0o777) << 16
                    zf.writestr(zi, os.readlink(item))
                else:
                    zi = zipfile.ZipInfo.from_file(item, rel.as_posix())
                    zi.compress_type = zipfile.ZIP_DEFLATED
                    if os.name != "nt":
                        zi.create_system = 3
                        zi.external_attr = (item.stat().st_mode & 0xFFFF) << 16
                    with item.open("rb") as f:
                        zf.writestr(zi, f.read())

    size_mb = archive_path.stat().st_size / (1024 * 1024)
    print(f"Created archive: {archive_path} ({size_mb:.1f} MB)", flush=True)
    return archive_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build standalone Orbit Pixels bundle.")
    parser.add_argument("--archive", action="store_true", help="Create a release zip/tar.gz archive in dist/.")
    parser.add_argument("--skip-smoke", action="store_true", help="Skip launching the built binary for smoke tests.")
    parser.add_argument("--no-require-ffmpeg", action="store_true", help="Do not fail smoke test if ffmpeg is absent.")
    args = parser.parse_args(argv)

    exe = build()
    if not args.skip_smoke:
        smoke_test(exe, require_ffmpeg=not args.no_require_ffmpeg)
    if args.archive:
        make_archive(_platform_tag())


if __name__ == "__main__":
    main()

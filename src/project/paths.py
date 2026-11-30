"""Centralized asset, runtime data directory, and ffmpeg resolution.

Supports both source checkouts (`uv run project serve`) and frozen standalone
executables built with PyInstaller (`OrbitPixels` / `OrbitPixels.exe`).
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller frozen bundle."""
    return bool(getattr(sys, "frozen", False))


def package_dir() -> Path:
    """Directory containing read-only bundled package assets (`data/`, `static/`)."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        candidate = Path(sys._MEIPASS) / "project"
        if candidate.exists():
            return candidate
    return Path(__file__).resolve().parent


def data_dir() -> Path:
    return package_dir() / "data"


def static_dir() -> Path:
    return package_dir() / "static"


def runtime_root() -> Path:
    """Writable root directory for runtime `demos/` cache and `captures/`.

    - Respects `ORBITPIXELS_DATA_DIR` if set.
    - When running from source, uses the repository root (unchanged from dev mode).
    - When frozen, uses a persistent per-user application data directory.
    """
    override = os.environ.get("ORBITPIXELS_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser()

    if not is_frozen():
        return Path(__file__).resolve().parents[2]

    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            return Path(local_app_data) / "OrbitPixels"
        return Path.home() / "OrbitPixels"

    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "OrbitPixels"

    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg_data:
        return Path(xdg_data) / "orbitpixels"
    return Path.home() / ".local" / "share" / "orbitpixels"


def find_ffmpeg() -> str | None:
    """Locate `ffmpeg` on PATH, falling back to `imageio-ffmpeg` if bundled/installed."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).is_file():
            return bundled
    except Exception:
        pass
    return None

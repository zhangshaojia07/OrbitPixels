"""Tests for standalone packaging helpers (`paths.py` and `launcher.py`)."""

from __future__ import annotations

import socket
import sys
import types
from pathlib import Path

from project import launcher, paths


def test_runtime_root_env_override(monkeypatch, tmp_path):
    custom = tmp_path / "custom_data"
    monkeypatch.setenv("ORBITPIXELS_DATA_DIR", str(custom))
    assert paths.runtime_root() == custom


def test_runtime_root_unfrozen_is_repo_root(monkeypatch):
    monkeypatch.delenv("ORBITPIXELS_DATA_DIR", raising=False)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    root = paths.runtime_root()
    assert (root / "pyproject.toml").is_file()


def test_runtime_root_frozen_per_platform(monkeypatch, tmp_path):
    monkeypatch.delenv("ORBITPIXELS_DATA_DIR", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData" / "Local"))
    assert paths.runtime_root() == tmp_path / "AppData" / "Local" / "OrbitPixels"

    monkeypatch.setattr(sys, "platform", "darwin")
    assert paths.runtime_root() == tmp_path / "Library" / "Application Support" / "OrbitPixels"

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert paths.runtime_root() == tmp_path / "xdg" / "orbitpixels"


def test_package_dir_uses_meipass_when_frozen(monkeypatch, tmp_path):
    fake_pkg = tmp_path / "project"
    fake_pkg.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert paths.package_dir() == fake_pkg
    assert paths.data_dir() == fake_pkg / "data"
    assert paths.static_dir() == fake_pkg / "static"


def test_find_ffmpeg_falls_back_to_imageio_ffmpeg(monkeypatch, tmp_path):
    fake_exe = tmp_path / "ffmpeg-static"
    fake_exe.write_bytes(b"#!/bin/sh\n")

    monkeypatch.setattr(paths.shutil, "which", lambda _name: None)
    fake_mod = types.SimpleNamespace(get_ffmpeg_exe=lambda: str(fake_exe))
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", fake_mod)
    assert paths.find_ffmpeg() == str(fake_exe)


def test_find_free_port_avoids_bound_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        busy_port = occupied.getsockname()[1]

        chosen = launcher.find_free_port("127.0.0.1", preferred=busy_port)
        assert chosen != busy_port
        assert 1 <= chosen <= 65535

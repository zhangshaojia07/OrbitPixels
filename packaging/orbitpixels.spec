# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building the standalone Orbit Pixels distribution."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).resolve().parent
SRC_DIR = ROOT / "src"
PKG_DIR = SRC_DIR / "project"

datas = [
    (str(PKG_DIR / "data"), "project/data"),
    (str(PKG_DIR / "static"), "project/static"),
]
binaries = []
hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "anyio._backends._asyncio",
    "multipart",
    "python_multipart",
]

# Bundle static ffmpeg via imageio-ffmpeg when installed (included in `--extra bundle`).
try:
    ff_datas, ff_bins, ff_hidden = collect_all("imageio_ffmpeg")
    datas += ff_datas
    binaries += ff_bins
    hiddenimports += ff_hidden
except Exception:
    pass

a = Analysis(
    [str(ROOT / "packaging" / "entrypoint.py")],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "pytest",
        "playwright",
        "matplotlib",
        "scipy",
        "IPython",
        "jupyter",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OrbitPixels",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="OrbitPixels",
)

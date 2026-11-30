"""Persistent binary cache (.orbitbin) and project-local Demo Library store (`demos/`).

Stores all demo source assets, Simulator captures, and pre-solved orbital
sequences inside the project directory under `demos/`:
  demos/
    index.json             # Registry of cached demos (metadata + bundle lookup)
    inputs/                # Persisted source images, videos, Simulator recordings
    cache/<key>.orbitbin   # Zero-copy aligned binary bundle for < 0.5 s loading
    renders/               # Optional exported MP4 / GIF renders
"""

from __future__ import annotations

import hashlib
import json
import struct
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .catalog import Catalog
from .optics import visual_orbit
from .paths import runtime_root
from .scene import Params, linear_to_srgb
from .solver import DAY_SEC, TWO_PI, Result
from .timing import SOURCE, load_fits

MAGIC = b"ORBITBN1"
CACHE_FORMAT_VERSION = 5

PROJECT_ROOT = runtime_root()
DEMOS_DIR = PROJECT_ROOT / "demos"
INPUTS_DIR = DEMOS_DIR / "inputs"
CACHE_DIR = DEMOS_DIR / "cache"
RENDERS_DIR = DEMOS_DIR / "renders"
INDEX_PATH = DEMOS_DIR / "index.json"

_INDEX_LOCK = threading.Lock()


def ensure_dirs(base_dir: Path = DEMOS_DIR) -> tuple[Path, Path, Path, Path]:
    inputs_d = base_dir / "inputs"
    cache_d = base_dir / "cache"
    renders_d = base_dir / "renders"
    inputs_d.mkdir(parents=True, exist_ok=True)
    cache_d.mkdir(parents=True, exist_ok=True)
    renders_d.mkdir(parents=True, exist_ok=True)
    return inputs_d, cache_d, renders_d, base_dir / "index.json"


def compute_content_hash(blobs_or_paths: list[bytes | Path]) -> str:
    h = hashlib.sha256()
    for item in blobs_or_paths:
        if isinstance(item, Path):
            with item.open("rb") as f:
                while chunk := f.read(1024 * 1024):
                    h.update(chunk)
        else:
            h.update(item)
        h.update(b"\x00--SEP--\x00")
    return h.hexdigest()[:24]


def compute_cache_key(
    source_hash: str,
    res: int,
    params: Params,
    max_frames: int | None = None,
    count: int | None = None,
) -> str:
    payload = {
        "v": CACHE_FORMAT_VERSION,
        "src": source_hash,
        "res": int(res),
        "max_frames": max_frames,
        "count": count,
        "mode": params.propulsion_mode,
        "timelapse": round(float(params.timelapse), 6),
        "reveal": round(float(params.reveal), 6),
        "transition": round(float(params.transition), 6),
        "hold": round(float(params.hold), 6),
        "video_fps": round(float(params.video_fps), 6),
        "direct_video": bool(params.direct_video),
        "migration_cycles": round(float(params.migration_cycles), 6),
        "eclipse_ratio": round(float(params.eclipse_ratio), 6),
        "sail_area_m2": round(float(params.sail_area_m2), 6),
        "sail_mass_kg": round(float(params.sail_mass_kg), 6),
        "sail_a_char_ref": round(float(params.sail_a_char_ref), 10),
        "sail_turn_rate_deg_s": round(float(params.sail_turn_rate_deg_s), 6),
        "thruster_max_n": round(float(params.thruster_max_n), 6),
        "thruster_isp_s": round(float(params.thruster_isp_s), 6),
        "thruster_power_kw": round(float(params.thruster_power_kw), 6),
        "thruster_avail_power_kw": round(float(params.thruster_avail_power_kw), 6),
        "thruster_dry_mass_kg": round(float(params.thruster_dry_mass_kg), 6),
        "thruster_prop_mass_kg": round(float(params.thruster_prop_mass_kg), 6),
        "thruster_max_impulse_ns": round(float(params.thruster_max_impulse_ns), 2),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def pack_textures_vectorised(res: Result, cat: Catalog) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build RGBA32F (orbit, star, meta, sib1) textures with zero Python pixel loops."""
    H, W = res.shape
    p = res.params
    flat_pl = cat.flat_planet_index(res.star_idx, res.planet_local).reshape(H, W)

    orbit = np.stack([res.phi, res.omega, res.a_rs, res.rp_rs], axis=-1).astype(np.float32)
    seeds = ((res.star_idx.astype(np.uint32) * 2654435761) & 0xFFFF) / 65536.0
    star_tex = np.concatenate([res.star_rgb, seeds[..., None]], axis=-1).astype(np.float32)

    ptype = cat.pl_ptype[flat_pl]
    teq_norm = cat.pl_teq_norm[flat_pl]

    has_sib = cat.pl_sib_has[flat_pl]
    sib1 = np.zeros((H, W, 4), dtype=np.float32)
    if np.any(has_sib):
        s_per = cat.pl_sib_per[flat_pl[has_sib]]
        s_a = cat.pl_sib_a[flat_pl[has_sib]]
        s_rp = cat.pl_sib_rp[flat_pl[has_sib]]
        zc = res.z_cam[has_sib]
        om_s = (TWO_PI / (s_per * DAY_SEC)) * p.timelapse
        sa_vis, srp_vis = visual_orbit(s_a, s_rp)
        max_sa = zc * np.maximum(0.35, 1.0 - srp_vis / 0.45)
        sa_vis = np.maximum(1.6, np.minimum(np.minimum(sa_vis, max_sa), zc - 0.8))
        sib1[has_sib, 0] = 0.0
        sib1[has_sib, 1] = om_s.astype(np.float32)
        sib1[has_sib, 2] = sa_vis.astype(np.float32)
        sib1[has_sib, 3] = srp_vis.astype(np.float32)

    meta_tex = np.stack(
        [res.z_cam.astype(np.float32), ptype, teq_norm, (sib1[..., 2] > 0).astype(np.float32)],
        axis=-1,
    )
    return orbit, star_tex, meta_tex, sib1


def build_binary_bundle_bytes(res: Result, images: list[np.ndarray], cat: Catalog) -> bytes:
    """Pack a solved sequence into the zero-copy aligned ORBITBN1 binary format."""
    orbit, star_tex, meta_tex, sib1 = pack_textures_vectorised(res, cat)
    p = res.params
    n_imgs = len(images)
    if n_imgs <= 24:
        thumb_indices = list(range(n_imgs))
    else:
        thumb_indices = sorted({int(round(k * (n_imgs - 1) / 15)) for k in range(16)})

    buffers_meta: dict[str, list] = {}
    chunks: list[bytes] = []
    offset = 0

    def add_buf(name: str, arr: np.ndarray, dtype_tag: str):
        nonlocal offset
        np_dt = {
            "f8": "<f8", "f4": "<f4", "i4": "<i4", "u2": "<u2", "u1": "u1", "i1": "<i1",
        }[dtype_tag]
        raw = np.ascontiguousarray(arr, dtype=np_dt).tobytes()
        # 8-byte alignment for zero-copy Float64Array views in JS
        pad = (-offset) & 7
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        buffers_meta[name] = [offset, len(raw), dtype_tag]
        chunks.append(raw)
        offset += len(raw)

    add_buf("orbit", orbit, "f4")
    add_buf("star", star_tex, "f4")
    add_buf("meta", meta_tex, "f4")
    add_buf("sib1", sib1, "f4")
    add_buf("star_idx", res.star_idx, "i4")
    add_buf("planet_local", res.planet_local, "u1")
    add_buf("fit_index", res.fit_index, "u2")
    add_buf("direct_fit", res.direct_fit, "u1")
    add_buf("initial_radius", res.R0, "f8")
    add_buf("planet_radius", res.rp_rs, "f8")
    add_buf("catalog_omega", res.catalog_omega, "f8")
    add_buf("physical_radius", res.physical_radius, "f8")
    add_buf("orbit_dir", res.orbit_dir, "i1")
    add_buf("star_teff_rest", res.star_teff_rest, "f4")

    is_prop = p.propulsion_mode in ("thruster", "solar_sail")
    if is_prop:
        add_buf("omega_planet_si", res.omega_planet_si, "f8")
        add_buf("omega_sat_initial", res.omega_sat_initial, "f8")
        add_buf("mu_si", res.mu_si, "f8")
        add_buf("l_star_lsun", res.l_star_lsun, "f8")
        add_buf("r_sat_min_m", res.r_sat_min_m, "f8")
        add_buf("r_sat_max_m", res.r_sat_max_m, "f8")
        add_buf("mass_reported", res.mass_reported, "u1")
        add_buf("lum_reported", res.lum_reported, "u1")

    packed_epochs = []
    for idx_e, e in enumerate(res.epochs):
        entry = {
            "kind": e.kind,
            "image": e.image,
            "years_start": float(e.years_start),
            "duration_years": float(e.duration_years),
            "mode": e.mode,
            "slew_s": float(e.slew_s),
            "thrust_n": float(e.thrust_n),
            "v_exhaust": float(e.v_exhaust),
        }
        if e.telemetry:
            entry["telemetry"] = e.telemetry
        if idx_e == 0:
            add_buf("epoch_0_omega", e.omega, "f8")
            entry["omega_buf"] = "epoch_0_omega"
        elif e.kind == "migration":
            if is_prop and e.prop_param is not None:
                key = f"ep_{idx_e}_p"
                add_buf(key, e.prop_param, "f8")
                entry["prop_buf"] = key
            else:
                key = f"ep_{idx_e}_q"
                add_buf(key, e.q, "f8")
                entry["q_buf"] = key
        packed_epochs.append(entry)

    # Pack all frames into two contiguous typed buffers (huge speedup + tiny header)
    rgb_u8_stack = np.stack(
        [np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8) for rgb in res.image_star_rgb],
        axis=0,
    )
    teff_u16_stack = np.stack(
        [np.clip(np.rint(teff), 1, 65535).astype("<u2") for teff in res.image_teff_obs],
        axis=0,
    )
    thumbs_u8_stack = np.stack(
        [np.clip(np.rint(linear_to_srgb(images[j]) * 255.0), 0, 255).astype(np.uint8) for j in thumb_indices],
        axis=0,
    )
    add_buf("image_star_rgb_u8", rgb_u8_stack, "u1")
    add_buf("image_teff_obs_u16", teff_u16_stack, "u2")
    add_buf("thumbs_rgb_u8", thumbs_u8_stack, "u1")

    header = {
        "version": CACHE_FORMAT_VERSION,
        "propulsion_mode": p.propulsion_mode,
        "params": p.to_json(),
        "report": res.report(),
        "fit_source": SOURCE,
        "timing_fits": load_fits(),
        "timeline": res.timeline,
        "epochs": packed_epochs,
        "thumbnail_indices": thumb_indices,
        "image_count": n_imgs,
        "buffers": buffers_meta,
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    prefix_len = 8 + 4 + len(header_bytes)
    header_pad = (-prefix_len) & 7
    return b"".join([
        MAGIC,
        struct.pack("<I", len(header_bytes)),
        header_bytes,
        b"\x00" * header_pad,
        *chunks,
    ])


def _load_index(index_path: Path) -> list[dict]:
    if not index_path.exists():
        return []
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_index(index_path: Path, entries: list[dict]) -> None:
    tmp = index_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    tmp.replace(index_path)


def list_demos(base_dir: Path = DEMOS_DIR) -> list[dict]:
    _, cache_d, _, index_path = ensure_dirs(base_dir)
    with _INDEX_LOCK:
        entries = _load_index(index_path)
    out = []
    for e in entries:
        bundle = cache_d / f"{e['id']}.orbitbin"
        if bundle.exists():
            out.append({**e, "size_mb": round(bundle.stat().st_size / (1024 * 1024), 2)})
    out.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return out


def get_bundle_path(demo_id: str, base_dir: Path = DEMOS_DIR) -> Path | None:
    if not demo_id or "/" in demo_id or "\\" in demo_id or ".." in demo_id:
        return None
    _, cache_d, _, _ = ensure_dirs(base_dir)
    p = cache_d / f"{demo_id}.orbitbin"
    return p if p.exists() else None


def save_input_file(blob: bytes, filename: str, base_dir: Path = DEMOS_DIR) -> Path:
    """Persist an uploaded or Simulator-captured media file into demos/inputs/."""
    inputs_d, _, _, _ = ensure_dirs(base_dir)
    orig = Path(filename or "input.bin")
    safe_stem = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in orig.stem)[:48] or "media"
    suffix = orig.suffix.lower() or ".bin"
    short_hash = hashlib.sha256(blob).hexdigest()[:10]
    target = inputs_d / f"{safe_stem}_{short_hash}{suffix}"
    if not target.exists():
        target.write_bytes(blob)
    return target


def save_cached_demo(
    cache_key: str,
    name: str,
    source_kind: str,
    input_files: list[str],
    res: Result,
    images: list[np.ndarray],
    cat: Catalog,
    base_dir: Path = DEMOS_DIR,
) -> dict:
    """Write .orbitbin bundle to demos/cache/ and register/update demos/index.json."""
    _, cache_d, _, index_path = ensure_dirs(base_dir)
    bundle_bytes = build_binary_bundle_bytes(res, images, cat)
    bundle_path = cache_d / f"{cache_key}.orbitbin"
    tmp_path = bundle_path.with_suffix(".tmp")
    tmp_path.write_bytes(bundle_bytes)
    tmp_path.replace(bundle_path)

    rep = res.report()
    entry = {
        "id": cache_key,
        "name": name,
        "source_kind": source_kind,
        "input_files": input_files,
        "res": int(res.shape[0]),
        "image_count": int(rep["image_count"]),
        "duration": round(float(rep["duration"]), 2),
        "total_years": round(float(rep["total_years"]), 4),
        "propulsion_mode": res.params.propulsion_mode,
        "video_fps": float(res.params.video_fps),
        "solve_seconds": round(float(rep["solve_seconds"]), 2),
        "size_mb": round(len(bundle_bytes) / (1024 * 1024), 2),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    with _INDEX_LOCK:
        entries = [e for e in _load_index(index_path) if e.get("id") != cache_key]
        entries.insert(0, entry)
        _save_index(index_path, entries)
    return entry


def delete_cached_demo(demo_id: str, base_dir: Path = DEMOS_DIR) -> bool:
    bundle = get_bundle_path(demo_id, base_dir)
    _, _, _, index_path = ensure_dirs(base_dir)
    removed = False
    if bundle and bundle.exists():
        bundle.unlink()
        removed = True
    with _INDEX_LOCK:
        entries = _load_index(index_path)
        new_entries = [e for e in entries if e.get("id") != demo_id]
        if len(new_entries) != len(entries):
            _save_index(index_path, new_entries)
            removed = True
    return removed

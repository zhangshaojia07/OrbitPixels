"""Pre-downloaded NASA Exoplanet Archive catalog (Confirmed + TESS TOI).

Groups all confirmed/candidate exoplanets by unique host star so every pixel
can display a distinct real star along with all of its real sibling planets.
"""

from __future__ import annotations

import csv
import io
import json
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).parent / "data" / "exoplanets.json"

R_SUN_KM = 695_700.0
R_EARTH_KM = 6_371.0
AU_KM = 149_597_870.7

# Spectral bucket boundaries (K) matching the 2x2 mosaic (25% Cool : 50% Mid : 25% Hot)
T_COOL_MAX = 4900.0
T_MID_MAX = 5900.0

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"


def _tap_csv(query: str) -> list[dict]:
    url = TAP_URL + "?" + urllib.parse.urlencode({"query": query, "format": "csv"})
    req = urllib.request.Request(url, headers={"User-Agent": "OrbitPixels/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    return list(csv.DictReader(io.StringIO(text)))


def _f(val, default=None):
    if val is None or val == "":
        return default
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except ValueError:
        return default


def fetch_catalog(out_path: Path = DATA_PATH) -> dict:
    """Download NASA Confirmed Exoplanets (pscomppars) + TESS TOI (toi) and save
    a compact, host-grouped offline JSON catalog."""
    q_conf = (
        "select pl_name,hostname,st_teff,st_rad,st_mass,st_spectype,"
        "pl_rade,pl_orbper,pl_orbsmax,sy_dist "
        "from pscomppars "
        "where st_teff is not null and st_rad is not null "
        "and pl_rade is not null and pl_orbper is not null"
    )
    q_toi = (
        "select toi,tid,st_teff,st_rad,pl_rade,pl_orbper,st_dist,tfopwg_disp "
        "from toi "
        "where st_teff is not null and st_rad is not null "
        "and pl_rade is not null and pl_orbper is not null "
        "and tfopwg_disp != 'FP'"
    )

    hosts: dict[str, dict] = {}

    def add_planet(host_key, host_name, teff, st_rad, st_mass, spectype, dist, pl_name, pl_rade, orbper, orbsmax, source):
        if teff < 1500 or teff > 50000 or st_rad <= 0.01 or pl_rade <= 0.1 or orbper <= 0.05:
            return
        if orbsmax is None or orbsmax <= 0:
            mass = st_mass if (st_mass and st_mass > 0.05) else 1.0
            orbsmax = (mass * (orbper / 365.25) ** 2) ** (1.0 / 3.0)
        rp_over_rs = (pl_rade * R_EARTH_KM) / (st_rad * R_SUN_KM)
        if rp_over_rs < 0.0015 or rp_over_rs > 2.5:
            return
        a_over_rs = max((orbsmax * AU_KM) / (st_rad * R_SUN_KM), 1.35 + rp_over_rs)
        teq = teff * np.sqrt(0.5 / max(a_over_rs, 1.0))
        ptype = 0 if pl_rade < 2.0 else (1 if pl_rade < 4.5 else 2)

        entry = hosts.get(host_key)
        if entry is None:
            entry = {
                "name": host_name,
                "teff": round(teff, 1),
                "st_rad": round(st_rad, 4),
                "spectype": spectype or "",
                "dist": round(dist, 2) if dist is not None else None,
                "src": source,
                "planets": [],
            }
            hosts[host_key] = entry
        entry["planets"].append(
            {
                "name": pl_name,
                "rade": round(pl_rade, 3),
                "per": round(orbper, 5),
                "a": round(a_over_rs, 4),
                "rp": round(rp_over_rs, 5),
                "teq": round(teq, 1),
                "ptype": ptype,
            }
        )

    for row in _tap_csv(q_conf):
        hn = (row["hostname"] or "").strip()
        if not hn:
            continue
        add_planet(
            host_key=f"C:{hn}",
            host_name=hn,
            teff=_f(row["st_teff"]),
            st_rad=_f(row["st_rad"]),
            st_mass=_f(row["st_mass"]),
            spectype=(row["st_spectype"] or "").strip(),
            dist=_f(row["sy_dist"]),
            pl_name=(row["pl_name"] or "").strip(),
            pl_rade=_f(row["pl_rade"]),
            orbper=_f(row["pl_orbper"]),
            orbsmax=_f(row["pl_orbsmax"]),
            source="NASA Confirmed",
        )

    seen_toi_names = {h["name"].upper() for h in hosts.values()}
    for row in _tap_csv(q_toi):
        tid = (row["tid"] or "").strip()
        toi = (row["toi"] or "").strip()
        if not tid or not toi:
            continue
        hname = f"TIC {tid}"
        if hname.upper() in seen_toi_names:
            continue
        add_planet(
            host_key=f"T:{tid}",
            host_name=hname,
            teff=_f(row["st_teff"]),
            st_rad=_f(row["st_rad"]),
            st_mass=None,
            spectype="",
            dist=_f(row["st_dist"]),
            pl_name=f"TOI-{toi}",
            pl_rade=_f(row["pl_rade"]),
            orbper=_f(row["pl_orbper"]),
            orbsmax=None,
            source="NASA TESS",
        )

    stars = list(hosts.values())
    # Sort each star's planets by orbital period (innermost first)
    for s in stars:
        s["planets"].sort(key=lambda p: p["per"])
    stars.sort(key=lambda s: (s["teff"], s["name"]))

    payload = {
        "source": "NASA Exoplanet Archive (pscomppars + toi)",
        "star_count": len(stars),
        "planet_count": sum(len(s["planets"]) for s in stars),
        "stars": stars,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")))
    return payload


def planck_rgb_linear(teff) -> np.ndarray:
    """Compute pure physical Planck blackbody linear RGB for effective temperature(s) `teff` (K)."""
    T = np.clip(np.asarray(teff, dtype=np.float64), 1000.0, 45000.0)
    lam = np.linspace(380.0, 730.0, 36) * 1e-9  # metres
    h_c_k = 0.0143877688  # h*c / k_B in m*K
    ex = np.clip(h_c_k / (lam * T[..., None]), 1e-6, 100.0)
    B = (1.0 / (lam**5)) / np.expm1(ex)
    B = B / np.max(B, axis=-1, keepdims=True)

    lam_nm = lam * 1e9
    wR = np.exp(-0.5 * ((lam_nm - 615.0) / 42.0) ** 2) + 0.12 * np.exp(-0.5 * ((lam_nm - 445.0) / 22.0) ** 2)
    wG = np.exp(-0.5 * ((lam_nm - 540.0) / 44.0) ** 2)
    wB = np.exp(-0.5 * ((lam_nm - 455.0) / 36.0) ** 2)
    W = np.stack([wR, wG, wB], axis=-1)

    # White-balance at 6000 K (between G and F stars)
    ex_ref = np.clip(h_c_k / (lam * 6000.0), 1e-6, 100.0)
    B_ref = (1.0 / (lam**5)) / np.expm1(ex_ref)
    B_ref = B_ref / np.max(B_ref)
    W = W / np.maximum(B_ref @ W, 1e-12)

    rgb = B @ W
    rgb = rgb / np.maximum(np.max(rgb, axis=-1, keepdims=True), 1e-12)
    return np.clip(rgb, 0.0, 1.0)


C_LIGHT_KMS = 299_792.458


def doppler_beta(teff_rest, teff_obs) -> np.ndarray:
    """Relativistic radial velocity beta = v_r / c shifting a blackbody from teff_rest to teff_obs.

    Positive beta means receding (redshift, T_obs < T_rest);
    negative beta means approaching (blueshift, T_obs > T_rest).
    """
    tr = np.maximum(np.asarray(teff_rest, dtype=np.float64), 1.0)
    to = np.maximum(np.asarray(teff_obs, dtype=np.float64), 1.0)
    tr2 = tr * tr
    to2 = to * to
    return (tr2 - to2) / (tr2 + to2)


def rgb_to_cie_uv(rgb_lin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert linear sRGB (..., 3) to CIE 1976 (u', v') chromaticity."""
    rgb = np.asarray(rgb_lin, dtype=np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    X = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    Y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    Z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    denom = np.maximum(X + 15.0 * Y + 3.0 * Z, 1e-12)
    return (4.0 * X) / denom, (9.0 * Y) / denom


@lru_cache(maxsize=1)
def _planckian_uv_lut() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached 512-point log-spaced Planckian locus table in [1000 K, 45000 K]."""
    log_t = np.linspace(np.log(1000.0), np.log(45000.0), 512)
    teff = np.exp(log_t)
    rgb = planck_rgb_linear(teff)
    u, v = rgb_to_cie_uv(rgb)
    return log_t, teff, u, v


def map_image_to_planckian(
    img_lin: np.ndarray,
    rest_teff: np.ndarray,
    broaden: float = 0.15,
    white_lift: float = 0.62,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map linear RGB image (H, W, 3) to a bright, gently tinted Planckian-locus star colour + occlusion.

    No dithering is used. Every non-black pixel is projected onto its closest CIE (u', v')
    Planckian blackbody temperature T_obs, softly broadened toward the target chromaticity,
    lifted toward bright stellar white so stars stay luminous and less saturated, and paired
    with the optimal eclipse transmission alpha in [0, 1].
    """
    rgb = np.clip(np.asarray(img_lin, dtype=np.float64), 0.0, 1.0)
    H, W, _ = rgb.shape
    N = H * W
    flat = rgb.reshape(N, 3)
    rest_flat = np.asarray(rest_teff, dtype=np.float64).reshape(N)

    max_c = np.max(flat, axis=-1)
    lit = max_c > 1e-4

    log_t_lut, _, u_lut, v_lut = _planckian_uv_lut()
    u_pix, v_pix = rgb_to_cie_uv(flat)

    # Chunked nearest-neighbour lookup in CIE (u', v') to keep peak memory small
    k_best = np.zeros(N, dtype=np.int32)
    du_lut = u_lut[None, :]
    dv_lut = v_lut[None, :]
    chunk = 4096
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        du = u_pix[start:end, None] - du_lut
        dv = v_pix[start:end, None] - dv_lut
        k_best[start:end] = np.argmin(du * du + dv * dv, axis=1)

    # Smooth sub-bin parabolic refinement along log(T)
    k_lo = np.maximum(k_best - 1, 0)
    k_hi = np.minimum(k_best + 1, len(log_t_lut) - 1)
    d_lo = (u_pix - u_lut[k_lo]) ** 2 + (v_pix - v_lut[k_lo]) ** 2
    d_mid = (u_pix - u_lut[k_best]) ** 2 + (v_pix - v_lut[k_best]) ** 2
    d_hi = (u_pix - u_lut[k_hi]) ** 2 + (v_pix - v_lut[k_hi]) ** 2
    denom = d_lo - 2.0 * d_mid + d_hi
    interior = (k_best > 0) & (k_best < len(log_t_lut) - 1) & (denom > 1e-18)
    offset = np.where(interior, np.clip(0.5 * (d_lo - d_hi) / np.where(interior, denom, 1.0), -0.5, 0.5), 0.0)
    step = log_t_lut[1] - log_t_lut[0]
    t_target = np.where(lit, np.exp(log_t_lut[k_best] + offset * step), 6000.0)
    t_target = np.clip(t_target, 1000.0, 45000.0)

    # Probe assumes every star is 6000 K white and applies Doppler factor D = T_target / 6000,
    # except each real NASA star actually has its own rest temperature T_rest -> natural colour noise!
    doppler_factor = np.where(lit, t_target / 6000.0, 1.0)
    teff_obs = np.clip(rest_flat * doppler_factor, 1000.0, 45000.0)

    # Shifted Planckian blackbody RGB at T_obs, softly broadened and lifted toward bright stellar white
    p_rgb = planck_rgb_linear(teff_obs)
    c_norm = flat / np.maximum(max_c[:, None], 1e-12)
    b = float(np.clip(broaden, 0.0, 1.0))
    lift = float(np.clip(white_lift, 0.0, 0.85))
    s_raw = (1.0 - b) * p_rgb + b * c_norm
    s_rgb = s_raw / np.maximum(np.max(s_raw, axis=-1, keepdims=True), 1e-12)
    s_rgb = (1.0 - lift) * s_rgb + lift
    s_rgb = np.where(lit[:, None], np.clip(s_rgb, 0.0, 1.0), planck_rgb_linear(rest_flat))

    # Optimal least-squares eclipse transmission alpha in [0, 1] matching alpha * s_rgb ~= flat
    denom_s = np.maximum(np.sum(s_rgb * s_rgb, axis=-1), 1e-12)
    alpha = np.where(lit, np.clip(np.sum(flat * s_rgb, axis=-1) / denom_s, 0.0, 1.0), 0.0)

    return s_rgb.reshape(H, W, 3), teff_obs.reshape(H, W), alpha.reshape(H, W)


def bucket_of_teff(teff) -> np.ndarray:
    T = np.asarray(teff, dtype=np.float64)
    return np.where(T < T_COOL_MAX, 0, np.where(T < T_MID_MAX, 1, 2))


def mosaic_buckets(H: int, W: int) -> np.ndarray:
    """2x2 repeating spectral mosaic: [[0 (Cool), 1 (Mid)], [1 (Mid), 2 (Hot)]]."""
    r = np.arange(H)[:, None] & 1
    c = np.arange(W)[None, :] & 1
    return r + c  # 0=(0,0), 1=(0,1)|(1,0), 2=(1,1)


class Catalog:
    def __init__(self, payload: dict):
        self.source = payload["source"]
        self.stars: list[dict] = payload["stars"]
        self.n_stars = len(self.stars)
        self.teff = np.array([s["teff"] for s in self.stars], dtype=np.float64)
        self.bucket = bucket_of_teff(self.teff)

        # Primary candidate table: every (star_idx, planet_idx) pair
        s_idx, p_idx, per, a_rs, rp_rs, bkt = [], [], [], [], [], []
        for si, s in enumerate(self.stars):
            b = int(self.bucket[si])
            for pi, pl in enumerate(s["planets"]):
                s_idx.append(si)
                p_idx.append(pi)
                per.append(pl["per"])
                a_rs.append(pl["a"])
                rp_rs.append(pl["rp"])
                bkt.append(b)

        self.pl_star = np.array(s_idx, dtype=np.int32)
        self.pl_local = np.array(p_idx, dtype=np.int32)
        self.pl_per = np.array(per, dtype=np.float64)
        self.pl_a = np.array(a_rs, dtype=np.float64)
        self.pl_rp = np.array(rp_rs, dtype=np.float64)
        self.pl_bucket = np.array(bkt, dtype=np.int32)

        # Representative bucket temperatures (medians)
        self.bucket_teff = np.array(
            [float(np.median(self.teff[self.bucket == b])) for b in range(3)],
            dtype=np.float64,
        )

    def bucket_colors(self) -> np.ndarray:
        return planck_rgb_linear(self.bucket_teff)

    def star_colors(self) -> np.ndarray:
        return planck_rgb_linear(self.teff)


@lru_cache(maxsize=1)
def load_catalog() -> Catalog:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Catalog not found at {DATA_PATH}. Run `uv run project fetch-catalog` first."
        )
    return Catalog(json.loads(DATA_PATH.read_text()))

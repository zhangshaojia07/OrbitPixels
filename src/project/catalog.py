"""Pre-downloaded NASA Exoplanet Archive catalog (Confirmed + TESS TOI).

Groups all confirmed/candidate exoplanets by unique host star so every pixel
can display a distinct real star along with all of its real sibling planets.
Stores SI-convertible stellar/planetary parameters (mass, luminosity, radius,
period, semi-major axis, eccentricity, inclination) with explicit provenance.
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

# SI physical constants (IAU 2015 / CODATA)
G_SI = 6.67430e-11          # m^3 kg^-1 s^-2
M_SUN_KG = 1.98847e30       # kg
L_SUN_W = 3.828e26          # W
R_SUN_M = 6.957e8           # m
AU_M = 1.495978707e11       # m
SIGMA_SB = 5.670374419e-8   # W m^-2 K^-4
DAY_SEC = 86_400.0

# Spectral bucket boundaries (K) matching the 2x2 mosaic (25% Cool : 50% Mid : 25% Hot)
T_COOL_MAX = 4900.0
T_MID_MAX = 5900.0

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"


def _tap_csv(query: str) -> list[dict]:
    url = TAP_URL + "?" + urllib.parse.urlencode({"query": query, "format": "csv"})
    req = urllib.request.Request(url, headers={"User-Agent": "OrbitPixels/1.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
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


def stefan_boltzmann_lum_lsun(st_rad_rsun: float, teff_k: float) -> float:
    """Derived stellar luminosity in L_sun from R_star and T_eff via Stefan-Boltzmann."""
    r_m = st_rad_rsun * R_SUN_M
    l_w = 4.0 * np.pi * (r_m * r_m) * SIGMA_SB * (teff_k ** 4)
    return float(l_w / L_SUN_W)


def fetch_catalog(out_path: Path = DATA_PATH) -> dict:
    """Download NASA Confirmed Exoplanets (pscomppars) + TESS TOI (toi) and save
    a compact, host-grouped offline JSON catalog with mass/luminosity/orbital
    measurements and provenance."""
    q_conf = (
        "select pl_name,hostname,st_teff,st_rad,st_mass,st_lum,st_spectype,"
        "pl_rade,pl_orbper,pl_orbsmax,pl_orbeccen,pl_orbincl,sy_dist "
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

    def add_planet(
        host_key,
        host_name,
        teff,
        st_rad,
        st_mass,
        st_lum_log10,
        spectype,
        dist,
        pl_name,
        pl_rade,
        orbper,
        orbsmax,
        eccen,
        incl,
        source,
    ):
        if teff is None or st_rad is None or pl_rade is None or orbper is None:
            return
        if teff < 1500 or teff > 50000 or st_rad <= 0.01 or pl_rade <= 0.1 or orbper <= 0.05:
            return

        mass_reported = st_mass is not None and st_mass > 0.05
        a_reported = orbsmax is not None and orbsmax > 0.0
        if a_reported:
            a_au = orbsmax
            a_src = "reported"
        elif mass_reported:
            mu = G_SI * (st_mass * M_SUN_KG)
            p_s = orbper * DAY_SEC
            a_au = float((mu * p_s * p_s / (4.0 * np.pi * np.pi)) ** (1.0 / 3.0) / AU_M)
            a_src = "derived_kepler"
        else:
            # Visual-only fallback for TOI entries without reported st_mass or orbsmax
            a_au = float(((orbper / 365.25) ** 2) ** (1.0 / 3.0))
            a_src = "fallback_1msun"

        rp_over_rs = (pl_rade * R_EARTH_KM) / (st_rad * R_SUN_KM)
        if rp_over_rs < 0.0015 or rp_over_rs > 2.5:
            return
        a_over_rs = max((a_au * AU_KM) / (st_rad * R_SUN_KM), 1.35 + rp_over_rs)
        teq = teff * np.sqrt(0.5 / max(a_over_rs, 1.0))
        ptype = 0 if pl_rade < 2.0 else (1 if pl_rade < 4.5 else 2)

        if st_lum_log10 is not None and -6.0 <= st_lum_log10 <= 6.0:
            lum_lsun = float(10.0 ** st_lum_log10)
            lum_src = "reported"
        else:
            lum_lsun = stefan_boltzmann_lum_lsun(st_rad, teff)
            lum_src = "derived_sb"

        entry = hosts.get(host_key)
        if entry is None:
            entry = {
                "name": host_name,
                "teff": round(teff, 1),
                "st_rad": round(st_rad, 4),
                "st_mass": round(st_mass, 4) if mass_reported else None,
                "mass_src": "reported" if mass_reported else "missing",
                "st_lum": round(st_lum_log10, 4) if st_lum_log10 is not None and -6.0 <= st_lum_log10 <= 6.0 else None,
                "lum_lsun": round(lum_lsun, 6),
                "lum_src": lum_src,
                "spectype": spectype or "",
                "dist": round(dist, 2) if dist is not None else None,
                "src": source,
                "planets": [],
            }
            hosts[host_key] = entry
        else:
            if entry["st_mass"] is None and mass_reported:
                entry["st_mass"] = round(st_mass, 4)
                entry["mass_src"] = "reported"
            if entry["lum_src"] != "reported" and lum_src == "reported":
                entry["st_lum"] = round(st_lum_log10, 4)
                entry["lum_lsun"] = round(lum_lsun, 6)
                entry["lum_src"] = "reported"

        pl_entry = {
            "name": pl_name,
            "rade": round(pl_rade, 3),
            "per": round(orbper, 5),
            "a": round(a_over_rs, 4),
            "a_au": round(a_au, 6),
            "a_src": a_src,
            "rp": round(rp_over_rs, 5),
            "teq": round(teq, 1),
            "ptype": ptype,
        }
        if eccen is not None and 0.0 <= eccen < 1.0:
            pl_entry["ecc"] = round(eccen, 4)
        if incl is not None and 0.0 <= incl <= 180.0:
            pl_entry["incl"] = round(incl, 3)
        entry["planets"].append(pl_entry)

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
            st_lum_log10=_f(row["st_lum"]),
            spectype=(row["st_spectype"] or "").strip(),
            dist=_f(row["sy_dist"]),
            pl_name=(row["pl_name"] or "").strip(),
            pl_rade=_f(row["pl_rade"]),
            orbper=_f(row["pl_orbper"]),
            orbsmax=_f(row["pl_orbsmax"]),
            eccen=_f(row["pl_orbeccen"]),
            incl=_f(row["pl_orbincl"]),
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
            st_lum_log10=None,
            spectype="",
            dist=_f(row["st_dist"]),
            pl_name=f"TOI-{toi}",
            pl_rade=_f(row["pl_rade"]),
            orbper=_f(row["pl_orbper"]),
            orbsmax=None,
            eccen=None,
            incl=None,
            source="NASA TESS",
        )

    stars = list(hosts.values())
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
        self.st_rad = np.array([s["st_rad"] for s in self.stars], dtype=np.float64)
        self.bucket = bucket_of_teff(self.teff)

        # Stellar mass & luminosity (SI-ready, with explicit provenance)
        st_mass = np.full(self.n_stars, np.nan, dtype=np.float64)
        mass_reported = np.zeros(self.n_stars, dtype=bool)
        lum_lsun = np.zeros(self.n_stars, dtype=np.float64)
        lum_reported = np.zeros(self.n_stars, dtype=bool)
        max_pl_a_m = np.zeros(self.n_stars, dtype=np.float64)

        for si, s in enumerate(self.stars):
            m_val = s.get("st_mass")
            if m_val is not None and m_val > 0.05:
                st_mass[si] = float(m_val)
                mass_reported[si] = (s.get("mass_src", "reported") == "reported")
            else:
                # Backward-compatible derivation from Kepler's 3rd law ONLY for older offline
                # catalog snapshots lacking st_mass, where confirmed planets have measured a & P.
                if s.get("src") == "NASA Confirmed" and s.get("mass_src") is None and s["planets"]:
                    pl0 = s["planets"][0]
                    a_m = pl0["a"] * s["st_rad"] * R_SUN_M
                    p_s = pl0["per"] * DAY_SEC
                    m_der = (4.0 * np.pi * np.pi * (a_m ** 3)) / (G_SI * p_s * p_s * M_SUN_KG)
                    if 0.05 <= m_der <= 50.0:
                        st_mass[si] = float(m_der)
                        mass_reported[si] = False

            if s.get("lum_lsun") is not None and s["lum_lsun"] > 0:
                lum_lsun[si] = float(s["lum_lsun"])
                lum_reported[si] = (s.get("lum_src") == "reported")
            elif s.get("st_lum") is not None:
                lum_lsun[si] = float(10.0 ** float(s["st_lum"]))
                lum_reported[si] = True
            else:
                lum_lsun[si] = stefan_boltzmann_lum_lsun(s["st_rad"], s["teff"])
                lum_reported[si] = False

        self.st_mass = st_mass                      # M_sun (NaN if missing)
        self.st_mass_reported = mass_reported       # True if directly from NASA pscomppars
        self.st_lum_lsun = lum_lsun                 # L_sun
        self.st_lum_reported = lum_reported         # True if directly from NASA st_lum
        self.st_mu_si = st_mass * (G_SI * M_SUN_KG) # m^3 s^-2 (NaN if missing)
        self.st_lum_si = lum_lsun * L_SUN_W         # W
        self.st_rad_si = self.st_rad * R_SUN_M      # m

        # Primary candidate table: every (star_idx, planet_idx) pair
        s_idx, p_idx, per, a_rs, rp_rs, bkt = [], [], [], [], [], []
        pl_a_m_list, pl_ptype, pl_teq_norm = [], [], []
        sib_has, sib_per, sib_a, sib_rp = [], [], [], []
        pl_names = []
        star_pl_offset = np.zeros(self.n_stars, dtype=np.int32)
        pl_has_prop = []

        cursor = 0
        for si, s in enumerate(self.stars):
            star_pl_offset[si] = cursor
            b = int(self.bucket[si])
            pls = s["planets"]
            has_mass = bool(np.isfinite(st_mass[si]) and st_mass[si] > 0.05)
            has_lum = bool(np.isfinite(lum_lsun[si]) and lum_lsun[si] > 0.0)
            s_max_a_m = 0.0
            for pi, pl in enumerate(pls):
                s_idx.append(si)
                p_idx.append(pi)
                per.append(pl["per"])
                a_rs.append(pl["a"])
                rp_rs.append(pl["rp"])
                bkt.append(b)
                pl_names.append(pl["name"])
                pl_ptype.append(float(pl["ptype"]))
                pl_teq_norm.append(float(np.clip((pl["teq"] - 300.0) / 2200.0, 0.0, 1.0)))

                if pl.get("a_au") is not None and pl["a_au"] > 0:
                    a_m = float(pl["a_au"]) * AU_M
                elif has_mass:
                    p_s = float(pl["per"]) * DAY_SEC
                    a_m = float((self.st_mu_si[si] * p_s * p_s / (4.0 * np.pi * np.pi)) ** (1.0 / 3.0))
                else:
                    a_m = float(pl["a"]) * float(s["st_rad"]) * R_SUN_M
                pl_a_m_list.append(a_m)
                if a_m > s_max_a_m:
                    s_max_a_m = a_m
                pl_has_prop.append(has_mass and has_lum and pl["per"] > 0.05 and a_m > 0.0)

                if len(pls) > 1:
                    others = [k for k in range(len(pls)) if k != pi]
                    other = min(others, key=lambda k: (0 if pls[k]["per"] <= 20.0 else 1, abs(pls[k]["a"] - pl["a"])))
                    spl = pls[other]
                    sib_has.append(True)
                    sib_per.append(float(spl["per"]))
                    sib_a.append(float(spl["a"]))
                    sib_rp.append(float(spl["rp"]))
                else:
                    sib_has.append(False)
                    sib_per.append(1.0)
                    sib_a.append(0.0)
                    sib_rp.append(0.0)
                cursor += 1
            max_pl_a_m[si] = s_max_a_m

        self.star_pl_offset = star_pl_offset
        self.star_max_pl_a_m = max_pl_a_m
        self.pl_star = np.array(s_idx, dtype=np.int32)
        self.pl_local = np.array(p_idx, dtype=np.int32)
        self.pl_per = np.array(per, dtype=np.float64)
        self.pl_a = np.array(a_rs, dtype=np.float64)
        self.pl_a_m = np.array(pl_a_m_list, dtype=np.float64)
        self.pl_rp = np.array(rp_rs, dtype=np.float64)
        self.pl_bucket = np.array(bkt, dtype=np.int32)
        self.pl_names = pl_names
        self.pl_ptype = np.array(pl_ptype, dtype=np.float32)
        self.pl_teq_norm = np.array(pl_teq_norm, dtype=np.float32)
        self.pl_sib_has = np.array(sib_has, dtype=bool)
        self.pl_sib_per = np.array(sib_per, dtype=np.float64)
        self.pl_sib_a = np.array(sib_a, dtype=np.float64)
        self.pl_sib_rp = np.array(sib_rp, dtype=np.float64)
        self.pl_has_propulsion_data = np.array(pl_has_prop, dtype=bool)

        # Representative bucket temperatures (medians, with safe fallback for tiny synthetic catalogs)
        self.bucket_teff = np.array(
            [
                float(np.median(self.teff[self.bucket == b])) if np.any(self.bucket == b) else float(np.median(self.teff))
                for b in range(3)
            ],
            dtype=np.float64,
        )
        self._star_colors_cache: np.ndarray | None = None

    def flat_planet_index(self, star_idx: np.ndarray, planet_local: np.ndarray) -> np.ndarray:
        """Map (star_idx, planet_local) arrays to flat planet table indices in O(1)."""
        return self.star_pl_offset[star_idx] + planet_local

    def bucket_colors(self) -> np.ndarray:
        return planck_rgb_linear(self.bucket_teff)

    def star_colors(self) -> np.ndarray:
        if self._star_colors_cache is None:
            self._star_colors_cache = planck_rgb_linear(self.teff)
        return self._star_colors_cache


@lru_cache(maxsize=1)
def load_catalog() -> Catalog:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Catalog not found at {DATA_PATH}. Run `uv run project fetch-catalog` first."
        )
    return Catalog(json.loads(DATA_PATH.read_text()))

/**
 * Exact JS mirror of real-star orbital kinematics, perspective solar-eclipse optics,
 * NASA ACS3 solar sail & NASA NEXT-C variable-mass thruster propulsion, plus
 * zero-copy ORBITBN1 binary decoding and low-RAM keyframed epoch stepping.
 */

export const TAU = 2 * Math.PI;
export const DAY_SEC = 86400.0;
export const YEAR_SEC = 365.25 * DAY_SEC;
export const AU_M = 1.495978707e11;
export const L_SUN_W = 3.828e26;
export const C_LIGHT_MS = 299792458.0;
export const C_LIGHT_KMS = 299792.458;
export const ACS3_AREA_M2 = 80.0;
export const ACS3_MASS_KG = 16.0;
export const ACS3_A_CHAR_REF = 0.045e-3;
export const ALPHA_OPT_RAD = Math.asin(1 / Math.sqrt(3));
export const COS2_SIN_OPT = Math.pow(Math.cos(ALPHA_OPT_RAD), 2) * Math.sin(ALPHA_OPT_RAD);

export function lensArea(d, r1, r2) {
  d = Math.abs(d);
  if (d <= Math.abs(r1 - r2)) {
    const r = Math.min(r1, r2);
    return Math.PI * r * r;
  }
  if (d >= r1 + r2) return 0;
  const c1 = Math.max(-1, Math.min(1, (d * d + r1 * r1 - r2 * r2) / (2 * d * r1)));
  const c2 = Math.max(-1, Math.min(1, (d * d + r2 * r2 - r1 * r1) / (2 * d * r2)));
  const k = Math.max(0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2));
  return r1 * r1 * Math.acos(c1) + r2 * r2 * Math.acos(c2) - 0.5 * Math.sqrt(k);
}

export function eclipseCamera(aRs, rpRs, eclipseRatio = 1.05) {
  const denom = Math.max(eclipseRatio - rpRs, 0.13);
  const d = rpRs < 0.92
    ? (aRs * rpRs) / denom
    : Math.max((aRs * rpRs) / denom, 1.8 * rpRs);
  const zCam = aRs + d;
  const tanHalf = 1.0 / zCam;
  return { zCam, tanHalf };
}

export function planetState(t, phi, omega, aRs, rpRs, eclipseRatio = 1.05) {
  const theta = phi + omega * t;
  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);
  const x = aRs * sinT;
  const Z = aRs * cosT;
  const { zCam } = eclipseCamera(aRs, rpRs, eclipseRatio);

  let alpha = 1.0;
  if (cosT > 0) {
    const dz = Math.max(zCam - Z, 1e-6);
    const xProj = x * (zCam / dz);
    const rProj = rpRs * (zCam / dz);
    const occ = lensArea(xProj, 1.0, rProj) / Math.PI;
    alpha = Math.max(0, Math.min(1, 1.0 - occ));
  }
  return { theta, x, Z, alpha, zCam };
}

export function exprel(x) {
  return Math.abs(x) < 1e-5 ? 1 + x * (0.5 + x * (1 / 6 + x * (1 / 24 + x / 120))) : Math.expm1(x) / x;
}

export function log1prel(x) {
  if (Math.abs(x) < 1e-4) {
    return 1 + x * (-0.5 + x * (1 / 3 + x * (-0.25 + x * (0.2 - x / 6))));
  }
  const safe = Math.max(x, -1 + 1e-15);
  return Math.log1p(safe) / safe;
}

const INV_FACT_ALT = [1, -1, 0.5, -1 / 6, 1 / 24, -1 / 120, 1 / 720, -1 / 5040, 1 / 40320];

export function sailAdvanceScalar(w0, b, durS, slewS) {
  const slew = Math.min(slewS || 0, durS);
  const tau = Math.max(durS - slew, 0);
  const x = Math.max(b * w0 * tau, -1 + 1e-12);
  const dth = w0 * slew + w0 * tau * log1prel(x);
  const wEnd = w0 / (1 + x);
  return { dth, wEnd };
}

export function thrusterAdvanceScalar(w0, mu, m0, thrustN, vExhaust, signedBurnS, durS) {
  const tau = Math.min(Math.abs(signedBurnS), durS);
  const sgn = signedBurnS >= 0 ? 1 : -1;
  const mdot = thrustN / Math.max(vExhaust, 1e-9);
  const mUsed = Math.min(mdot * tau, 0.9999 * m0);
  const mEnd = m0 - mUsed;
  const frac = mUsed / Math.max(m0, 1e-12);
  const u = -Math.log1p(-frac);

  const v0 = Math.cbrt(mu * w0);
  const v1 = Math.max(v0 - sgn * vExhaust * u, 1e-6);
  const wEnd = (v1 * v1 * v1) / mu;

  let dthBurn = 0;
  if (tau > 0 && mdot > 0) {
    let i0, i1, i2, i3;
    if (Math.abs(u) < 0.05) {
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0, p = 1;
      for (let n = 0; n < INV_FACT_ALT.length; n++) {
        const term = INV_FACT_ALT[n] * p;
        s0 += term / (n + 1);
        s1 += term / (n + 2);
        s2 += term / (n + 3);
        s3 += term / (n + 4);
        p *= u;
      }
      const u2 = u * u, u3 = u2 * u, u4 = u3 * u;
      i0 = u * s0; i1 = u2 * s1; i2 = u3 * s2; i3 = u4 * s3;
    } else {
      const em = Math.exp(-u);
      const u2 = u * u, u3 = u2 * u;
      i0 = -Math.expm1(-u);
      i1 = 1 - (1 + u) * em;
      i2 = 2 - (2 + 2 * u + u2) * em;
      i3 = 6 - (6 + 6 * u + 3 * u2 + u3) * em;
    }
    const ve = vExhaust, ve2 = ve * ve, ve3 = ve2 * ve;
    const poly = v0 * v0 * v0 * i0 - 3 * sgn * v0 * v0 * ve * i1 + 3 * v0 * ve2 * i2 - sgn * ve3 * i3;
    dthBurn = (m0 / Math.max(mu * mdot, 1e-30)) * poly;
  }
  const dthCoast = wEnd * Math.max(durS - tau, 0);
  return { dth: dthBurn + dthCoast, wEnd, mEnd };
}

export function sailAngleFromRatio(ratio) {
  const r = Math.max(-1, Math.min(1, ratio));
  const sgn = r >= 0 ? 1 : -1;
  const target = Math.abs(r) * COS2_SIN_OPT;
  let s = (target / Math.max(COS2_SIN_OPT, 1e-12)) / Math.sqrt(3);
  for (let k = 0; k < 6; k++) {
    const f = s - s * s * s - target;
    const df = Math.max(1 - 3 * s * s, 1e-6);
    s = Math.max(0, Math.min(1 / Math.sqrt(3), s - f / df));
  }
  return sgn * Math.asin(s);
}

// ---------------------------------------------------------------------------
// Low-RAM Keyframed Epoch Stepper (prevents 3.4 GB RAM blowup at 512x512)
// ---------------------------------------------------------------------------

function _stepEpochArraysInPlace(data, ep, phase, turns, omega, omegaSat, mass) {
  const nPix = phase.length;
  const isProp = ep.mode === 'solar_sail' || ep.mode === 'thruster';
  if (!isProp) {
    const qArr = ep.q;
    const dur = ep.duration_years;
    for (let i = 0; i < nPix; i++) {
      const q = qArr ? qArr[i] : 0;
      const total = phase[i] + omega[i] * dur * exprel(q);
      const laps = Math.floor(total / TAU);
      phase[i] = total - laps * TAU;
      turns[i] += laps;
      if (qArr) omega[i] *= Math.exp(q);
    }
    return;
  }

  const durS = ep.duration_years * YEAR_SEC;
  const wp = data.omegaPlanetSi;
  const mu = data.muSi;
  const prop = ep.prop;
  if (ep.kind === 'reveal' || !prop) {
    for (let i = 0; i < nPix; i++) {
      const dthRel = (wp[i] - omegaSat[i]) * durS;
      const total = phase[i] + dthRel;
      const laps = Math.floor(total / TAU);
      phase[i] = total - laps * TAU;
      turns[i] += laps;
      omega[i] = (wp[i] - omegaSat[i]) * YEAR_SEC;
    }
  } else if (ep.mode === 'solar_sail') {
    const slew = ep.slew_s || 0;
    for (let i = 0; i < nPix; i++) {
      const adv = sailAdvanceScalar(omegaSat[i], prop[i], durS, slew);
      const dthRel = wp[i] * durS - adv.dth;
      const total = phase[i] + dthRel;
      const laps = Math.floor(total / TAU);
      phase[i] = total - laps * TAU;
      turns[i] += laps;
      omegaSat[i] = adv.wEnd;
      omega[i] = (wp[i] - adv.wEnd) * YEAR_SEC;
    }
  } else if (ep.mode === 'thruster') {
    const F = ep.thrust_n || 0;
    const ve = ep.v_exhaust || 1;
    for (let i = 0; i < nPix; i++) {
      const adv = thrusterAdvanceScalar(omegaSat[i], mu[i], mass[i], F, ve, prop[i], durS);
      const dthRel = wp[i] * durS - adv.dth;
      const total = phase[i] + dthRel;
      const laps = Math.floor(total / TAU);
      phase[i] = total - laps * TAU;
      turns[i] += laps;
      omegaSat[i] = adv.wEnd;
      mass[i] = adv.mEnd;
      omega[i] = (wp[i] - adv.wEnd) * YEAR_SEC;
    }
  }
}

function _buildStepper(data) {
  const nPix = data.R0.length;
  const nEp = data.epochs.length;
  const isProp = data.propulsionMode === 'solar_sail' || data.propulsionMode === 'thruster';
  const hasThruster = data.propulsionMode === 'thruster';
  // Choose checkpoint stride so RAM stays tiny even for 512x512 x 425 epochs
  const stride = nPix >= 65536 ? 32 : (nEp > 32 ? 16 : 1);

  const curPhase = new Float64Array(nPix);
  const curTurns = new Float64Array(nPix);
  const curOmega = new Float64Array(data.epochs[0].omega);
  const curOmegaSat = isProp ? new Float64Array(data.omegaSatInitial) : null;
  const initMass = hasThruster
    ? (data.params.thruster_dry_mass_kg + data.params.thruster_prop_mass_kg)
    : (data.params.sail_mass_kg || 16);
  const curMass = hasThruster ? new Float64Array(nPix).fill(initMass) : null;

  const checkpoints = new Map();
  const snap = (idx) => {
    checkpoints.set(idx, {
      phase: new Float64Array(curPhase),
      turns: new Float64Array(curTurns),
      omega: new Float64Array(curOmega),
      omegaSat: curOmegaSat ? new Float64Array(curOmegaSat) : null,
      mass: curMass ? new Float64Array(curMass) : null,
    });
  };

  for (let idx = 0; idx < nEp; idx++) {
    if (idx % stride === 0) snap(idx);
    if (idx < nEp - 1) {
      _stepEpochArraysInPlace(data, data.epochs[idx], curPhase, curTurns, curOmega, curOmegaSat, curMass);
    }
  }

  // Reusable active cursor (zero allocations during playback & scrubbing!)
  const cp0 = checkpoints.get(0);
  data._stepper = {
    stride,
    checkpoints,
    curIdx: 0,
    phase: new Float64Array(cp0.phase),
    turns: new Float64Array(cp0.turns),
    omega: new Float64Array(cp0.omega),
    omegaSat: cp0.omegaSat ? new Float64Array(cp0.omegaSat) : null,
    mass: cp0.mass ? new Float64Array(cp0.mass) : null,
  };
}

export function getEpochState(data, epochIdx) {
  const ep = data.epochs[epochIdx];
  // Legacy eager epochs (e.g., evolution_fixture.json) have phase/turns/omega directly on ep
  if (ep.phase && ep.turns && ep.omega && !data._stepper) {
    return {
      phase: ep.phase,
      turns: ep.turns,
      omega: ep.omega,
      omegaSat: ep.omegaSat || null,
      mass: ep.mass || null,
    };
  }
  const st = data._stepper;
  if (st.curIdx === epochIdx) return st;

  // Step forward in-place if moving forward within one stride; otherwise jump to nearest checkpoint
  if (epochIdx < st.curIdx || epochIdx - st.curIdx > st.stride) {
    const cpIdx = Math.floor(epochIdx / st.stride) * st.stride;
    const cp = st.checkpoints.get(cpIdx);
    st.phase.set(cp.phase);
    st.turns.set(cp.turns);
    st.omega.set(cp.omega);
    if (st.omegaSat && cp.omegaSat) st.omegaSat.set(cp.omegaSat);
    if (st.mass && cp.mass) st.mass.set(cp.mass);
    st.curIdx = cpIdx;
  }
  while (st.curIdx < epochIdx) {
    _stepEpochArraysInPlace(data, data.epochs[st.curIdx], st.phase, st.turns, st.omega, st.omegaSat, st.mass);
    st.curIdx++;
  }
  return st;
}

// ---------------------------------------------------------------------------
// Decoders: Zero-copy Binary (ORBITBN1) + Backward-Compatible JSON
// ---------------------------------------------------------------------------

export function decodeBinaryBundle(arrayBuffer) {
  const magicBytes = new Uint8Array(arrayBuffer, 0, 8);
  const magic = String.fromCharCode(...magicBytes);
  if (magic !== 'ORBITBN1') {
    throw new Error(`Invalid binary bundle magic: ${magic}`);
  }
  const view = new DataView(arrayBuffer);
  const headerLen = view.getUint32(8, true);
  const headerText = new TextDecoder('utf-8').decode(new Uint8Array(arrayBuffer, 12, headerLen));
  const header = JSON.parse(headerText);
  const prefix = 12 + headerLen;
  const dataOffset = prefix + ((-prefix) & 7);

  const bufView = (name) => {
    const spec = header.buffers[name];
    if (!spec) return null;
    const [relOff, byteLen, dtype] = spec;
    const absOff = dataOffset + relOff;
    switch (dtype) {
      case 'f8': return new Float64Array(arrayBuffer, absOff, byteLen / 8);
      case 'f4': return new Float32Array(arrayBuffer, absOff, byteLen / 4);
      case 'i4': return new Int32Array(arrayBuffer, absOff, byteLen / 4);
      case 'u2': return new Uint16Array(arrayBuffer, absOff, byteLen / 2);
      case 'i1': return new Int8Array(arrayBuffer, absOff, byteLen);
      case 'u1': return new Uint8Array(arrayBuffer, absOff, byteLen);
      default: throw new Error(`Unknown dtype ${dtype}`);
    }
  };

  const R0 = bufView('initial_radius');
  const nPix = R0.length;
  const zeroQ = new Float64Array(nPix);
  const epochs = header.epochs.map((e, idx) => {
    const out = { ...e, idx };
    if (idx === 0) out.omega = bufView(e.omega_buf || 'epoch_0_omega');
    out.q = e.q_buf ? bufView(e.q_buf) : zeroQ;
    out.prop = e.prop_buf ? bufView(e.prop_buf) : null;
    return out;
  });

  const nImgs = header.image_count;
  const rgbAll = bufView('image_star_rgb_u8');
  const teffAll = bufView('image_teff_obs_u16');
  const thumbsAll = bufView('thumbs_rgb_u8');
  const thumbIndices = header.thumbnail_indices || [];

  const imageStarRgb = new Array(nImgs);
  const imageTeffObs = new Array(nImgs);
  for (let j = 0; j < nImgs; j++) {
    imageStarRgb[j] = rgbAll.subarray(j * nPix * 3, (j + 1) * nPix * 3);
    imageTeffObs[j] = teffAll.subarray(j * nPix, (j + 1) * nPix);
  }
  const images = new Array(thumbIndices.length);
  for (let k = 0; k < thumbIndices.length; k++) {
    images[k] = thumbsAll.subarray(k * nPix * 3, (k + 1) * nPix * 3);
  }

  const data = {
    version: header.version,
    propulsionMode: header.propulsion_mode || header.params?.propulsion_mode || 'kepler_ttv',
    params: header.params,
    report: header.report,
    fit_source: header.fit_source,
    timing_fits: header.timing_fits,
    timeline: header.timeline,
    shape: header.report.shape,
    R0,
    epochs,
    images,
    thumbnailIndices: thumbIndices,
    orbit: bufView('orbit'),
    star: bufView('star'),
    meta: bufView('meta'),
    sib1: bufView('sib1'),
    starIdx: bufView('star_idx'),
    planetLocal: bufView('planet_local'),
    fitIndex: bufView('fit_index'),
    directFit: bufView('direct_fit'),
    planetRadius: bufView('planet_radius'),
    catalogOmega: bufView('catalog_omega'),
    physicalRadius: bufView('physical_radius'),
    orbitDir: bufView('orbit_dir'),
    starTeffRest: bufView('star_teff_rest'),
    omegaPlanetSi: bufView('omega_planet_si'),
    omegaSatInitial: bufView('omega_sat_initial'),
    muSi: bufView('mu_si'),
    lStarLsun: bufView('l_star_lsun'),
    rSatMinM: bufView('r_sat_min_m'),
    rSatMaxM: bufView('r_sat_max_m'),
    massReported: bufView('mass_reported'),
    lumReported: bufView('lum_reported'),
    imageStarRgb,
    imageStarRgbScale: 1 / 255,
    imageTeffObs,
  };
  _buildStepper(data);
  return data;
}

export function decodeResponse(json) {
  const bytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const R0 = new Float64Array(bytes(json.initial_radius_b64).buffer);
  const nPix = R0.length;
  const zeroQ = new Float64Array(nPix);
  const hasExplicitEpochs = json.epochs.length > 0 && Boolean(json.epochs[0].phase_b64);

  const epochs = json.epochs.map((e, idx) => {
    const out = { ...e, idx };
    if (e.phase_b64) {
      for (const key of ['phase', 'turns', 'omega', 'q']) {
        out[key] = new Float64Array(bytes(e[key + '_b64']).buffer);
        delete out[key + '_b64'];
      }
    } else {
      if (e.omega_b64) {
        out.omega = new Float64Array(bytes(e.omega_b64).buffer);
        delete out.omega_b64;
      }
      out.q = e.q_b64 ? new Float64Array(bytes(e.q_b64).buffer) : zeroQ;
      delete out.q_b64;
      out.prop = e.prop_b64 ? new Float64Array(bytes(e.prop_b64).buffer) : null;
      delete out.prop_b64;
    }
    return out;
  });

  const hasU8Rgb = Boolean(json.image_star_rgb_u8_b64);
  const data = {
    ...json,
    propulsionMode: json.propulsion_mode || json.params?.propulsion_mode || 'kepler_ttv',
    shape: json.report.shape,
    R0,
    epochs,
    images: json.images_b64.map(bytes),
    thumbnailIndices: json.thumbnail_indices || json.images_b64.map((_, i) => i),
    orbit: new Float32Array(bytes(json.orbit_b64).buffer),
    star: new Float32Array(bytes(json.star_b64).buffer),
    meta: new Float32Array(bytes(json.meta_b64).buffer),
    sib1: new Float32Array(bytes(json.sib1_b64).buffer),
    starIdx: new Int32Array(bytes(json.star_idx_b64).buffer),
    planetLocal: bytes(json.planet_local_b64),
    fitIndex: json.fit_index_b64 ? new Uint16Array(bytes(json.fit_index_b64).buffer) : null,
    directFit: json.direct_fit_b64 ? bytes(json.direct_fit_b64) : null,
    planetRadius: new Float64Array(bytes(json.planet_radius_b64).buffer),
    catalogOmega: new Float64Array(bytes(json.catalog_omega_b64).buffer),
    physicalRadius: new Float64Array(bytes(json.physical_radius_b64).buffer),
    orbitDir: json.orbit_dir_b64 ? new Int8Array(bytes(json.orbit_dir_b64).buffer) : null,
    starTeffRest: json.star_teff_rest_b64 ? new Float32Array(bytes(json.star_teff_rest_b64).buffer) : null,
    omegaPlanetSi: json.omega_planet_si_b64 ? new Float64Array(bytes(json.omega_planet_si_b64).buffer) : null,
    omegaSatInitial: json.omega_sat_initial_b64 ? new Float64Array(bytes(json.omega_sat_initial_b64).buffer) : null,
    muSi: json.mu_si_b64 ? new Float64Array(bytes(json.mu_si_b64).buffer) : null,
    lStarLsun: json.l_star_lsun_b64 ? new Float64Array(bytes(json.l_star_lsun_b64).buffer) : null,
    rSatMinM: json.r_sat_min_m_b64 ? new Float64Array(bytes(json.r_sat_min_m_b64).buffer) : null,
    rSatMaxM: json.r_sat_max_m_b64 ? new Float64Array(bytes(json.r_sat_max_m_b64).buffer) : null,
    massReported: json.mass_reported_b64 ? bytes(json.mass_reported_b64) : null,
    lumReported: json.lum_reported_b64 ? bytes(json.lum_reported_b64) : null,
    imageStarRgb: hasU8Rgb
      ? json.image_star_rgb_u8_b64.map(bytes)
      : (json.image_star_rgb_b64 ? json.image_star_rgb_b64.map((b) => new Float32Array(bytes(b).buffer)) : null),
    imageStarRgbScale: hasU8Rgb ? (1 / 255) : 1,
    imageTeffObs: json.image_teff_obs_u16_b64
      ? json.image_teff_obs_u16_b64.map((b) => new Uint16Array(bytes(b).buffer))
      : (json.image_teff_obs_b64 ? json.image_teff_obs_b64.map((b) => new Float32Array(bytes(b).buffer)) : null),
  };
  if (!hasExplicitEpochs) {
    _buildStepper(data);
  }
  return data;
}

// ---------------------------------------------------------------------------
// Clock, Kinematics & Telemetry
// ---------------------------------------------------------------------------

export function clockAt(data, t) {
  t = Math.max(0, Math.min(data.report.duration, t));
  const list = data.timeline;
  let low = 0, high = list.length - 1;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (list[mid].end <= t) low = mid + 1; else high = mid;
  }
  const segment = list[low];
  let epochIdx = segment.epoch;
  let epoch = data.epochs[epochIdx];
  const span = Math.max(1e-12, segment.end - segment.start);
  const isDirect = Boolean(data.params?.direct_video);
  if (segment.kind !== 'sync' && segment.kind !== 'hold' && (isDirect || span < 0.25)) {
    const dispJ = segment.kind === 'migration' ? Math.max(0, segment.image - 1) : segment.image;
    epochIdx = Math.min(2 * dispJ, data.epochs.length - 1);
    epoch = data.epochs[epochIdx];
    return { segment, epoch, epochIdx, u: 1, years: epoch.years_start + epoch.duration_years, speed: 0 };
  }
  const f = Math.max(0, Math.min(1, (t - segment.start) / span));
  const u = segment.kind === 'sync' ? 0 : segment.kind === 'hold' ? 1 : segment.kind === 'migration' ? f * f * f * (10 + f * (-15 + 6 * f)) : f;
  const speed = (segment.kind === 'hold' || segment.kind === 'sync') ? 0 : (epoch.duration_years / span) *
    (segment.kind === 'migration' ? 30 * f * f * (1 - f) * (1 - f) : 1);
  return { segment, epoch, epochIdx, u, years: epoch.years_start + epoch.duration_years * u, speed };
}

export function evolvedState(data, t, i) {
  const c = clockAt(data, t);
  const e = c.epoch;
  const st = getEpochState(data, c.epochIdx);
  const dir = data.orbitDir ? data.orbitDir[i] : 1;
  const isProp = e.mode === 'solar_sail' || e.mode === 'thruster';

  if (!isProp) {
    const q = e.q[i] * c.u;
    const total = st.phase[i] + st.omega[i] * e.duration_years * c.u * exprel(q);
    const laps = Math.floor(total / TAU);
    const theta = dir * (total - laps * TAU);
    const omega = st.omega[i] * Math.exp(q);
    const ratio = Math.pow(data.epochs[0].omega[i] / omega, 2 / 3);
    const aRs = data.R0[i] * ratio;
    return {
      ...c,
      ...planetState(0, theta, 0, aRs, data.planetRadius[i], data.params.eclipse_ratio),
      omega,
      aRs,
      dir,
      turns: st.turns[i] + laps,
      k: 2 * e.q[i] / (3 * e.duration_years),
      physicalRadius: data.physicalRadius[i] * ratio,
      omegaPlanetSi: null,
      omegaSatSi: null,
      rSatAu: null,
      massKg: null,
    };
  }

  const dtS = c.u * e.duration_years * YEAR_SEC;
  const wp = data.omegaPlanetSi[i];
  const mu = data.muSi[i];
  const ws0 = st.omegaSat[i];
  let dthS = ws0 * dtS;
  let ws = ws0;
  let massKg = st.mass ? st.mass[i] : (data.params.sail_mass_kg || 16);
  let activeBurn = false;
  let sailAngleDeg = 0;

  if (e.kind === 'migration' && e.prop) {
    if (e.mode === 'solar_sail') {
      const adv = sailAdvanceScalar(ws0, e.prop[i], dtS, e.slew_s || 0);
      dthS = adv.dth;
      ws = adv.wEnd;
      activeBurn = dtS > (e.slew_s || 0) && Math.abs(e.prop[i]) > 1e-30;
      const lLsun = data.lStarLsun ? data.lStarLsun[i] : 1;
      const scale = ((data.params.sail_area_m2 || 80) / ACS3_AREA_M2) * (ACS3_MASS_KG / Math.max(data.params.sail_mass_kg || 16, 1e-6));
      const aChar1au = (data.params.sail_a_char_ref || ACS3_A_CHAR_REF) * lLsun * scale;
      const betaSrp = (aChar1au * AU_M * AU_M) / Math.max(mu, 1);
      const eff = betaSrp > 0.08 ? 0.08 / betaSrp : 1;
      const bMax = (3 * aChar1au * AU_M * AU_M * COS2_SIN_OPT * eff) / Math.max(mu, 1);
      sailAngleDeg = (sailAngleFromRatio(e.prop[i] / Math.max(bMax, 1e-30)) * 180) / Math.PI;
    } else if (e.mode === 'thruster') {
      const adv = thrusterAdvanceScalar(ws0, mu, st.mass[i], e.thrust_n || 0, e.v_exhaust || 1, e.prop[i], dtS);
      dthS = adv.dth;
      ws = adv.wEnd;
      massKg = adv.mEnd;
      activeBurn = dtS > 0 && dtS < Math.abs(e.prop[i]);
    }
  }

  const total = st.phase[i] + (wp * dtS - dthS);
  const laps = Math.floor(total / TAU);
  const theta = dir * (total - laps * TAU);
  const omegaApp = (wp - ws) * YEAR_SEC;
  const aRs = data.R0[i]; // Planet orbit is FIXED!
  const rSatM = Math.cbrt(mu / (ws * ws));
  const rSatInitM = Math.cbrt(mu / (data.omegaSatInitial[i] * data.omegaSatInitial[i]));

  return {
    ...c,
    ...planetState(0, theta, 0, aRs, data.planetRadius[i], data.params.eclipse_ratio),
    omega: omegaApp,
    aRs,
    dir,
    turns: st.turns[i] + laps,
    k: 0,
    physicalRadius: data.physicalRadius[i],
    omegaPlanetSi: wp,
    omegaSatSi: ws,
    omegaSatInitSi: data.omegaSatInitial[i],
    rSatM,
    rSatAu: rSatM / AU_M,
    rSatInitAu: rSatInitM / AU_M,
    massKg,
    activeBurn,
    sailAngleDeg,
  };
}

export function timingReadout(data, state, i) {
  if (data.propulsionMode === 'solar_sail' && state.omegaSatSi != null) {
    const p = data.params;
    const mu = data.muSi[i];
    const lLsun = data.lStarLsun ? data.lStarLsun[i] : 1;
    const rM = state.rSatM;
    const srpPa = (lLsun * L_SUN_W) / (4 * Math.PI * rM * rM * C_LIGHT_MS);
    const scale = ((p.sail_area_m2 || 80) / ACS3_AREA_M2) * (ACS3_MASS_KG / Math.max(p.sail_mass_kg || 16, 1e-6));
    const aChar = (p.sail_a_char_ref || ACS3_A_CHAR_REF) * lLsun * scale * Math.pow(AU_M / rM, 2);
    const aRad = (state.sailAngleDeg * Math.PI) / 180;
    const aTan = aChar * Math.cos(aRad) * Math.cos(aRad) * Math.sin(aRad);
    const massSrc = data.massReported?.[i] ? 'NASA reported' : 'Kepler-derived';
    const lumSrc = data.lumReported?.[i] ? 'NASA reported' : 'Stefan–Boltzmann derived';
    return [
      `Propulsion · Solar Sail (NASA ACS3 ref: ${p.sail_area_m2} m², ${p.sail_mass_kg} kg, 0.045 mm/s² @ 1 AU)`,
      `Planet ω_p (fixed NASA): ${(state.omegaPlanetSi * YEAR_SEC).toFixed(4)} rad/yr · Satellite ω_s: ${(state.omegaSatSi * YEAR_SEC).toFixed(4)} rad/yr`,
      `Apparent ω_app = ω_p − ω_s: ${state.omega.toFixed(4)} rad/yr · r_sat: ${state.rSatInitAu.toFixed(4)} → ${state.rSatAu.toFixed(4)} AU`,
      `SRP: ${(srpPa * 1e6).toFixed(3)} µPa · Sail angle α: ${state.sailAngleDeg.toFixed(2)}° · a_tan: ${(aTan * 1e3).toFixed(4)} mm/s²`,
      `Data provenance · M★ (${massSrc}) · L★ = ${lLsun.toPrecision(3)} L☉ (${lumSrc})`,
    ].join('\n');
  }

  if (data.propulsionMode === 'thruster' && state.omegaSatSi != null) {
    const p = data.params;
    const initM = p.thruster_dry_mass_kg + p.thruster_prop_mass_kg;
    const propUsed = Math.max(0, initM - state.massKg);
    const propRem = Math.max(0, state.massKg - p.thruster_dry_mass_kg);
    const ve = 9.80665 * p.thruster_isp_s;
    const dvCum = ve * Math.log(initM / Math.max(state.massKg, 1e-6));
    const impulseNs = propUsed * ve;
    const massSrc = data.massReported?.[i] ? 'NASA reported' : 'Kepler-derived';
    const lumSrc = data.lumReported?.[i] ? 'NASA reported' : 'Stefan–Boltzmann derived';
    return [
      `Propulsion · Thruster (NASA NEXT-C ${Math.round(p.thruster_max_n * 1000)} mN, ${p.thruster_isp_s} s, ${p.thruster_avail_power_kw} kW)`,
      `Hypothetical DART-scale bus (${p.thruster_dry_mass_kg} kg dry + ${p.thruster_prop_mass_kg} kg Xe)`,
      `Planet ω_p (fixed NASA): ${(state.omegaPlanetSi * YEAR_SEC).toFixed(4)} rad/yr · Satellite ω_s: ${(state.omegaSatSi * YEAR_SEC).toFixed(4)} rad/yr`,
      `Apparent ω_app = ω_p − ω_s: ${state.omega.toFixed(4)} rad/yr · r_sat: ${state.rSatInitAu.toFixed(4)} → ${state.rSatAu.toFixed(4)} AU`,
      `Δv: ${dvCum.toFixed(1)} m/s · Xe used/rem: ${propUsed.toFixed(3)} / ${propRem.toFixed(3)} kg · J: ${(impulseNs / 1e3).toFixed(1)} kN·s`,
      `Data provenance · M★ (${massSrc}) · L★ (${lumSrc})`,
    ].join('\n');
  }

  // Legacy Kepler TTV readout
  const fit = data.timing_fits[data.fitIndex[i]];
  const h = fit.period_fraction;
  const birth = data.epochs[0].omega[i];
  const lo = -h / (1 + h), hi = h / (1 - h);
  const st = getEpochState(data, state.epochIdx ?? 0);
  const end = st.omega[i] * Math.exp(state.epoch.q[i]);
  const selected = end - birth;
  const source = data.directFit[i] ? 'Assigned planet' : 'Period-matched analogue';
  return [
    `${source} · ${fit.planet} (KOI ${fit.koi}, P = ${fit.orbit_days} d)`,
    `Kepler timing fit · ${fit.amplitude_min} ± ${fit.sigma_min} min over ${fit.modulation_days} ± ${fit.sigma_days} d · ${fit.count} transits`,
    'Model · sustained transit-timing perturbation (extrapolated)',
    `Allowed Δω from birth · ${(birth * lo).toPrecision(3)} to +${(birth * hi).toPrecision(3)} rad/yr (${(100 * lo).toPrecision(3)} to +${(100 * hi).toPrecision(3)}%)`,
    `Selected endpoint Δω · ${selected.toPrecision(4)} rad/yr (${(100 * selected / birth).toPrecision(4)}%)`,
  ].join('\n');
}

export function dopplerBeta(teffRest, teffObs) {
  const tr = Math.max(1, teffRest);
  const to = Math.max(1, teffObs);
  const tr2 = tr * tr;
  const to2 = to * to;
  return (tr2 - to2) / (tr2 + to2);
}

export function dopplerBlendAt(data, t) {
  const tc = Math.max(0, Math.min(data.report.duration, t));
  const c = clockAt(data, tc);
  const seg = c.segment;
  const kind = seg.kind;
  const j = seg.image;
  const span = Math.max(1e-12, seg.end - seg.start);

  const isDirect = Boolean(data.params?.direct_video);
  if (kind === 'sync') return { mode: 'rest', image: 0, prevImage: 0, w: 0, key: 'rest' };
  if (kind === 'hold' || isDirect || span < 0.25 || (kind === 'reveal' && c.u >= 1 - 1e-6)) {
    const dispJ = (kind === 'migration' && (isDirect || span < 0.25)) ? Math.max(0, j - 1) : j;
    return { mode: 'target', image: dispJ, prevImage: dispJ, w: 1, key: `t:${dispJ}:1` };
  }
  return { mode: 'rest', image: j, prevImage: j, w: 0, key: 'rest' };
}

export function dopplerStateAt(data, t, i) {
  const o4 = i * 4;
  const restR = data.star[o4], restG = data.star[o4 + 1], restB = data.star[o4 + 2];
  if (!data.imageStarRgb || !data.imageTeffObs || !data.starTeffRest) {
    return {
      rgb: [restR, restG, restB],
      teffRest: 6000,
      teffObs: 6000,
      beta: 0,
      speedKms: 0,
    };
  }
  const teffRest = data.starTeffRest[i];
  const blend = dopplerBlendAt(data, t);
  if (blend.mode === 'rest') {
    return { rgb: [restR, restG, restB], teffRest, teffObs: teffRest, beta: 0, speedKms: 0 };
  }
  const o3 = i * 3;
  const sc = data.imageStarRgbScale ?? 1;
  let r, g, b, teffObs;
  if (blend.mode === 'video') {
    const u = blend.w;
    const prevRgb = data.imageStarRgb[blend.prevImage];
    const nextRgb = data.imageStarRgb[blend.image];
    r = ((1 - u) * prevRgb[o3] + u * nextRgb[o3]) * sc;
    g = ((1 - u) * prevRgb[o3 + 1] + u * nextRgb[o3 + 1]) * sc;
    b = ((1 - u) * prevRgb[o3 + 2] + u * nextRgb[o3 + 2]) * sc;
    const t0 = Math.max(1, data.imageTeffObs[blend.prevImage][i]);
    const t1 = Math.max(1, data.imageTeffObs[blend.image][i]);
    teffObs = Math.exp((1 - u) * Math.log(t0) + u * Math.log(t1));
  } else {
    const w = blend.w;
    const curRgb = data.imageStarRgb[blend.image];
    r = (1 - w) * restR + w * (curRgb[o3] * sc);
    g = (1 - w) * restG + w * (curRgb[o3 + 1] * sc);
    b = (1 - w) * restB + w * (curRgb[o3 + 2] * sc);
    const tTarget = Math.max(1, data.imageTeffObs[blend.image][i]);
    teffObs = Math.exp((1 - w) * Math.log(Math.max(1, teffRest)) + w * Math.log(tTarget));
  }
  const beta = dopplerBeta(teffRest, teffObs);
  return { rgb: [r, g, b], teffRest, teffObs, beta, speedKms: beta * C_LIGHT_KMS };
}

export function formatDopplerSpeed(d) {
  const sign = d.beta >= 0 ? '+' : '';
  const dir = Math.abs(d.beta) < 1e-4
    ? 'at rest'
    : (d.beta > 0 ? 'receding · redshift' : 'approaching · blueshift');
  const kms = Math.round(d.speedKms).toLocaleString();
  return `${sign}${d.beta.toFixed(4)} c (${sign}${kms} km/s · ${dir})`;
}

export function updateStarTexture(data, t, starBuffer) {
  if (!data.imageStarRgb) return false;
  const blend = dopplerBlendAt(data, t);
  const n = data.starIdx.length;
  const sc = data.imageStarRgbScale ?? 1;
  const rest = data.star;
  if (blend.mode === 'rest') {
    for (let i = 0; i < n; i++) {
      const i4 = i * 4;
      starBuffer[i4] = rest[i4];
      starBuffer[i4 + 1] = rest[i4 + 1];
      starBuffer[i4 + 2] = rest[i4 + 2];
    }
  } else if (blend.mode === 'video') {
    const u = blend.w, om = 1 - u;
    const prev = data.imageStarRgb[blend.prevImage];
    const next = data.imageStarRgb[blend.image];
    for (let i = 0; i < n; i++) {
      const i3 = i * 3, i4 = i * 4;
      starBuffer[i4] = (om * prev[i3] + u * next[i3]) * sc;
      starBuffer[i4 + 1] = (om * prev[i3 + 1] + u * next[i3 + 1]) * sc;
      starBuffer[i4 + 2] = (om * prev[i3 + 2] + u * next[i3 + 2]) * sc;
    }
  } else {
    const w = blend.w, om = 1 - w;
    const cur = data.imageStarRgb[blend.image];
    for (let i = 0; i < n; i++) {
      const i3 = i * 3, i4 = i * 4;
      starBuffer[i4] = om * rest[i4] + w * (cur[i3] * sc);
      starBuffer[i4 + 1] = om * rest[i4 + 1] + w * (cur[i3 + 1] * sc);
      starBuffer[i4 + 2] = om * rest[i4 + 2] + w * (cur[i3 + 2] * sc);
    }
  }
  return true;
}

export function updateOrbitTextures(data, t, orbit, meta, siblings) {
  const c = clockAt(data, t);
  const e = c.epoch;
  const st = getEpochState(data, c.epochIdx);
  const seconds = c.years / data.params.years_per_second;
  const dirs = data.orbitDir;
  const nPix = data.R0.length;
  const isProp = e.mode === 'solar_sail' || e.mode === 'thruster';
  const er = data.params.eclipse_ratio;

  if (!isProp) {
    const qArr = e.q;
    const om0 = data.epochs[0].omega;
    const dur = e.duration_years;
    for (let i = 0; i < nPix; i++) {
      const q = qArr[i] * c.u;
      const total = st.phase[i] + st.omega[i] * dur * c.u * exprel(q);
      const omega = st.omega[i] * Math.exp(q);
      const a = data.R0[i] * Math.pow(om0[i] / omega, 2 / 3);
      const dir = dirs ? dirs[i] : 1;
      const i4 = i * 4;
      orbit[i4] = dir * (total - Math.floor(total / TAU) * TAU);
      orbit[i4 + 1] = 0;
      orbit[i4 + 2] = a;
      orbit[i4 + 3] = data.planetRadius[i];
      meta[i4] = eclipseCamera(a, data.planetRadius[i], er).zCam;
      if (siblings) {
        const th = data.sib1[i4 + 1] * seconds;
        siblings[i4] = th - Math.floor(th / TAU) * TAU;
        siblings[i4 + 1] = 0;
      }
    }
    return c;
  }

  const dtS = c.u * e.duration_years * YEAR_SEC;
  const wp = data.omegaPlanetSi;
  const ws = st.omegaSat;
  const R0 = data.R0;
  const rp = data.planetRadius;

  if (e.kind === 'reveal' || !e.prop) {
    for (let i = 0; i < nPix; i++) {
      const total = st.phase[i] + (wp[i] - ws[i]) * dtS;
      const dir = dirs ? dirs[i] : 1;
      const i4 = i * 4;
      orbit[i4] = dir * (total - Math.floor(total / TAU) * TAU);
      orbit[i4 + 1] = 0;
      orbit[i4 + 2] = R0[i];
      orbit[i4 + 3] = rp[i];
      meta[i4] = eclipseCamera(R0[i], rp[i], er).zCam;
    }
  } else if (e.mode === 'solar_sail') {
    const prop = e.prop;
    const slew = e.slew_s || 0;
    for (let i = 0; i < nPix; i++) {
      const adv = sailAdvanceScalar(ws[i], prop[i], dtS, slew);
      const total = st.phase[i] + (wp[i] * dtS - adv.dth);
      const dir = dirs ? dirs[i] : 1;
      const i4 = i * 4;
      orbit[i4] = dir * (total - Math.floor(total / TAU) * TAU);
      orbit[i4 + 1] = 0;
      orbit[i4 + 2] = R0[i];
      orbit[i4 + 3] = rp[i];
      meta[i4] = eclipseCamera(R0[i], rp[i], er).zCam;
    }
  } else {
    const prop = e.prop;
    const mu = data.muSi;
    const mass = st.mass;
    const F = e.thrust_n || 0;
    const ve = e.v_exhaust || 1;
    for (let i = 0; i < nPix; i++) {
      const adv = thrusterAdvanceScalar(ws[i], mu[i], mass[i], F, ve, prop[i], dtS);
      const total = st.phase[i] + (wp[i] * dtS - adv.dth);
      const dir = dirs ? dirs[i] : 1;
      const i4 = i * 4;
      orbit[i4] = dir * (total - Math.floor(total / TAU) * TAU);
      orbit[i4 + 1] = 0;
      orbit[i4 + 2] = R0[i];
      orbit[i4 + 3] = rp[i];
      meta[i4] = eclipseCamera(R0[i], rp[i], er).zCam;
    }
  }

  if (siblings) {
    for (let i = 0; i < nPix; i++) {
      const i4 = i * 4;
      const th = data.sib1[i4 + 1] * seconds;
      siblings[i4] = th - Math.floor(th / TAU) * TAU;
      siblings[i4 + 1] = 0;
    }
  }
  return c;
}

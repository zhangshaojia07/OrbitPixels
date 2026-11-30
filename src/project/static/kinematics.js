/**
 * Exact JS mirror of real-star orbital kinematics, perspective solar-eclipse optics,
 * NASA ACS3 solar-sail observation-satellite propulsion, plus zero-copy ORBITBN1
 * binary decoding and low-RAM keyframed epoch stepping.
 */

export const TAU = 2 * Math.PI;
export const DAY_SEC = 86400.0;
export const YEAR_SEC = 365.25 * DAY_SEC;
export const AU_M = 1.495978707e11;
export const L_SUN_W = 3.828e26;
export const C_LIGHT_MS = 299792458.0;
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

export function sailAdvanceScalar(w0, b, durS, slewS) {
  const slew = Math.min(slewS || 0, durS);
  const tau = Math.max(durS - slew, 0);
  const x = Math.max(b * w0 * tau, -1 + 1e-12);
  const dth = w0 * slew + w0 * tau * log1prel(x);
  const wEnd = w0 / (1 + x);
  return { dth, wEnd };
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
// Low-RAM Keyframed Epoch Stepper
// ---------------------------------------------------------------------------

function _stepEpochArraysInPlace(data, ep, phase, turns, omega, omegaSat) {
  const nPix = phase.length;
  const isProp = ep.mode === 'solar_sail';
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
  } else {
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
  }
}

function _buildStepper(data) {
  const nPix = data.R0.length;
  const nEp = data.epochs.length;
  const isProp = data.propulsionMode === 'solar_sail';
  const stride = nPix >= 65536 ? 32 : (nEp > 32 ? 16 : 1);

  const curPhase = new Float64Array(nPix);
  const curTurns = new Float64Array(nPix);
  const curOmega = new Float64Array(data.epochs[0].omega);
  const curOmegaSat = isProp ? new Float64Array(data.omegaSatInitial) : null;

  const checkpoints = new Map();
  const snap = (idx) => {
    checkpoints.set(idx, {
      phase: new Float64Array(curPhase),
      turns: new Float64Array(curTurns),
      omega: new Float64Array(curOmega),
      omegaSat: curOmegaSat ? new Float64Array(curOmegaSat) : null,
    });
  };

  for (let idx = 0; idx < nEp; idx++) {
    if (idx % stride === 0) snap(idx);
    if (idx < nEp - 1) {
      _stepEpochArraysInPlace(data, data.epochs[idx], curPhase, curTurns, curOmega, curOmegaSat);
    }
  }

  const cp0 = checkpoints.get(0);
  data._stepper = {
    stride,
    checkpoints,
    curIdx: 0,
    phase: new Float64Array(cp0.phase),
    turns: new Float64Array(cp0.turns),
    omega: new Float64Array(cp0.omega),
    omegaSat: cp0.omegaSat ? new Float64Array(cp0.omegaSat) : null,
  };
}

export function getEpochState(data, epochIdx) {
  const ep = data.epochs[epochIdx];
  if (ep.phase && ep.turns && ep.omega && !data._stepper) {
    return {
      phase: ep.phase,
      turns: ep.turns,
      omega: ep.omega,
      omegaSat: ep.omegaSat || null,
    };
  }
  const st = data._stepper;
  if (st.curIdx === epochIdx) return st;

  if (epochIdx < st.curIdx || epochIdx - st.curIdx > st.stride) {
    const cpIdx = Math.floor(epochIdx / st.stride) * st.stride;
    const cp = st.checkpoints.get(cpIdx);
    st.phase.set(cp.phase);
    st.turns.set(cp.turns);
    st.omega.set(cp.omega);
    if (st.omegaSat && cp.omegaSat) st.omegaSat.set(cp.omegaSat);
    st.curIdx = cpIdx;
  }
  while (st.curIdx < epochIdx) {
    _stepEpochArraysInPlace(data, data.epochs[st.curIdx], st.phase, st.turns, st.omega, st.omegaSat);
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

  const thumbsAll = bufView('thumbs_rgb_u8');
  const thumbIndices = header.thumbnail_indices || [];

  const images = new Array(thumbIndices.length);
  for (let k = 0; k < thumbIndices.length; k++) {
    images[k] = thumbsAll.subarray(k * nPix * 3, (k + 1) * nPix * 3);
  }

  const data = {
    version: header.version,
    propulsionMode: header.propulsion_mode || header.params?.propulsion_mode || 'solar_sail',
    params: header.params,
    report: header.report,
    fit_source: header.fit_source,
    timing_fits: header.timing_fits,
    timeline: header.timeline,
    shape: header.report.shape,
    R0,
    epochs,
    images,
    rawFrames: bufView('raw_frames_u8'),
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
    omegaPlanetSi: bufView('omega_planet_si'),
    omegaSatInitial: bufView('omega_sat_initial'),
    muSi: bufView('mu_si'),
    lStarLsun: bufView('l_star_lsun'),
    rSatMinM: bufView('r_sat_min_m'),
    rSatMaxM: bufView('r_sat_max_m'),
    massReported: bufView('mass_reported'),
    lumReported: bufView('lum_reported'),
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

  const data = {
    ...json,
    propulsionMode: json.propulsion_mode || json.params?.propulsion_mode || 'solar_sail',
    shape: json.report.shape,
    R0,
    epochs,
    images: json.images_b64.map(bytes),
    rawFrames: json.raw_frames_u8_b64 ? bytes(json.raw_frames_u8_b64) : null,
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
    omegaPlanetSi: json.omega_planet_si_b64 ? new Float64Array(bytes(json.omega_planet_si_b64).buffer) : null,
    omegaSatInitial: json.omega_sat_initial_b64 ? new Float64Array(bytes(json.omega_sat_initial_b64).buffer) : null,
    muSi: json.mu_si_b64 ? new Float64Array(bytes(json.mu_si_b64).buffer) : null,
    lStarLsun: json.l_star_lsun_b64 ? new Float64Array(bytes(json.l_star_lsun_b64).buffer) : null,
    rSatMinM: json.r_sat_min_m_b64 ? new Float64Array(bytes(json.r_sat_min_m_b64).buffer) : null,
    rSatMaxM: json.r_sat_max_m_b64 ? new Float64Array(bytes(json.r_sat_max_m_b64).buffer) : null,
    massReported: json.mass_reported_b64 ? bytes(json.mass_reported_b64) : null,
    lumReported: json.lum_reported_b64 ? bytes(json.lum_reported_b64) : null,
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
  const eased = (segment.kind === 'reveal' || segment.kind === 'migration');
  const u = segment.kind === 'sync' ? 0 : segment.kind === 'hold' ? 1 : eased ? f * f * f * (10 + f * (-15 + 6 * f)) : f;
  const speed = (segment.kind === 'hold' || segment.kind === 'sync') ? 0 : (epoch.duration_years / span) *
    (eased ? 30 * f * f * (1 - f) * (1 - f) : 1);
  return { segment, epoch, epochIdx, u, years: epoch.years_start + epoch.duration_years * u, speed };
}

export function evolvedState(data, t, i) {
  const c = clockAt(data, t);
  const e = c.epoch;
  const st = getEpochState(data, c.epochIdx);
  const dir = data.orbitDir ? data.orbitDir[i] : 1;
  const isProp = e.mode === 'solar_sail';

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
    };
  }

  const dtS = c.u * e.duration_years * YEAR_SEC;
  const wp = data.omegaPlanetSi[i];
  const mu = data.muSi[i];
  const ws0 = st.omegaSat[i];
  let dthS = ws0 * dtS;
  let ws = ws0;
  let activeBurn = false;
  let sailAngleDeg = 0;

  if (e.kind === 'migration' && e.prop) {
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
  }

  const total = st.phase[i] + (wp * dtS - dthS);
  const laps = Math.floor(total / TAU);
  const theta = dir * (total - laps * TAU);
  const omegaApp = (wp - ws) * YEAR_SEC;
  const aRs = data.R0[i];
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
    activeBurn,
    sailAngleDeg,
  };
}

export function timingReadout(data, state, i) {
  if (data.propulsionMode === 'solar_sail' && state.omegaSatSi != null) {
    const p = data.params;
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
      `Propulsion · Solar Sail (NASA ACS3: ${p.sail_area_m2} m², ${p.sail_mass_kg} kg)`,
      `Planet ω_p (fixed): ${(state.omegaPlanetSi * YEAR_SEC).toFixed(4)} rad/yr · Sail ω_s: ${(state.omegaSatSi * YEAR_SEC).toFixed(4)} rad/yr`,
      `r_sat: ${state.rSatInitAu.toFixed(4)} → ${state.rSatAu.toFixed(4)} AU · α: ${state.sailAngleDeg.toFixed(2)}° · SRP: ${(srpPa * 1e6).toFixed(3)} µPa`,
      `a_tan: ${(aTan * 1e3).toFixed(4)} mm/s² · M★ (${massSrc}) · L★ = ${lLsun.toPrecision(3)} L☉ (${lumSrc})`,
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
    `Allowed Δω from birth · ${(birth * lo).toPrecision(3)} to +${(birth * hi).toPrecision(3)} rad/yr`,
    `Selected endpoint Δω · ${selected.toPrecision(4)} rad/yr`,
  ].join('\n');
}

export function updateOrbitTextures(data, t, orbit, meta, siblings) {
  const c = clockAt(data, t);
  const e = c.epoch;
  const st = getEpochState(data, c.epochIdx);
  const seconds = c.years / data.params.years_per_second;
  const dirs = data.orbitDir;
  const nPix = data.R0.length;
  const isProp = e.mode === 'solar_sail';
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
  } else {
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

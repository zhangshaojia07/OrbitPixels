/**
 * Exact JS mirror of real-star constant-speed orbital kinematics & perspective
 * solar-eclipse transmission (matches project/optics.py and project/solver.py).
 */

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

/** Float64 analytic motion shared by the GPU input, inspector and 3D viewer.
 * Only already-reduced phases enter float32 WebGL textures: millions of
 * accumulated revolutions must never be integrated in a fragment shader.
 */
export const TAU = 2 * Math.PI;
export function exprel(x) {
  return Math.abs(x) < 1e-5 ? 1 + x*(.5 + x*(1/6 + x*(1/24 + x/120))) : Math.expm1(x)/x;
}
export function decodeResponse(json) {
  const bytes = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const R0 = new Float64Array(bytes(json.initial_radius_b64).buffer);
  const nPix = R0.length;
  const zeroQ = new Float64Array(nPix);
  const epochs = [];
  let curPhase = new Float64Array(nPix);
  let curTurns = new Float64Array(nPix);
  let curOmega = null;
  for (const e of json.epochs) {
    const out = { ...e };
    if (e.phase_b64) {
      for (const key of ['phase', 'turns', 'omega', 'q']) {
        out[key] = new Float64Array(bytes(e[key + '_b64']).buffer);
        delete out[key + '_b64'];
      }
      curPhase = out.phase;
      curTurns = out.turns;
      curOmega = out.omega;
    } else {
      out.phase = curPhase;
      out.turns = curTurns;
      out.omega = e.omega_b64 ? new Float64Array(bytes(e.omega_b64).buffer) : curOmega;
      out.q = e.q_b64 ? new Float64Array(bytes(e.q_b64).buffer) : zeroQ;
      delete out.omega_b64;
      delete out.q_b64;
      // Advance state deterministically to seed the next epoch
      const nextPhase = new Float64Array(nPix);
      const nextTurns = new Float64Array(nPix);
      const nextOmega = e.q_b64 ? new Float64Array(nPix) : out.omega;
      const dur = out.duration_years;
      for (let i = 0; i < nPix; i++) {
        const q = out.q[i];
        const total = out.phase[i] + out.omega[i] * dur * exprel(q);
        const laps = Math.floor(total / TAU);
        nextPhase[i] = total - laps * TAU;
        nextTurns[i] = out.turns[i] + laps;
        if (e.q_b64) nextOmega[i] = out.omega[i] * Math.exp(q);
      }
      curPhase = nextPhase;
      curTurns = nextTurns;
      curOmega = nextOmega;
    }
    epochs.push(out);
  }
  const hasU8Rgb = Boolean(json.image_star_rgb_u8_b64);
  return {
    ...json, shape: json.report.shape, R0, epochs,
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
    imageStarRgb: hasU8Rgb
      ? json.image_star_rgb_u8_b64.map(bytes)
      : (json.image_star_rgb_b64 ? json.image_star_rgb_b64.map(b => new Float32Array(bytes(b).buffer)) : null),
    imageStarRgbScale: hasU8Rgb ? (1 / 255) : 1,
    imageTeffObs: json.image_teff_obs_u16_b64
      ? json.image_teff_obs_u16_b64.map(b => new Uint16Array(bytes(b).buffer))
      : (json.image_teff_obs_b64 ? json.image_teff_obs_b64.map(b => new Float32Array(bytes(b).buffer)) : null),
  };
}
export function clockAt(data, t) {
  t = Math.max(0, Math.min(data.report.duration, t));
  const list = data.timeline;
  let low = 0, high = list.length - 1;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (list[mid].end <= t) low = mid + 1; else high = mid;
  }
  const segment = list[low];
  let epoch = data.epochs[segment.epoch];
  const span = Math.max(1e-12, segment.end - segment.start);
  if (segment.kind !== 'sync' && segment.kind !== 'hold' && span < 0.25) {
    // Video-rate playback: snap cleanly to the formed frame (no mid-orbit flashing)
    const dispJ = segment.kind === 'migration' ? Math.max(0, segment.image - 1) : segment.image;
    const revealIdx = Math.min(2 * dispJ, data.epochs.length - 1);
    epoch = data.epochs[revealIdx];
    return { segment, epoch, u: 1, years: epoch.years_start + epoch.duration_years, speed: 0 };
  }
  const f = Math.max(0, Math.min(1, (t - segment.start) / span));
  const u = segment.kind === 'sync' ? 0 : segment.kind === 'hold' ? 1 : segment.kind === 'migration' ? f*f*f*(10+f*(-15+6*f)) : f;
  const speed = (segment.kind === 'hold' || segment.kind === 'sync') ? 0 : epoch.duration_years / span *
    (segment.kind === 'migration' ? 30*f*f*(1-f)*(1-f) : 1);
  return {segment, epoch, u, years: epoch.years_start + epoch.duration_years*u, speed};
}

export function evolvedState(data,t,i) {
  const c=clockAt(data,t),e=c.epoch,q=e.q[i]*c.u;
  const total=e.phase[i]+e.omega[i]*e.duration_years*c.u*exprel(q);
  const laps=Math.floor(total/TAU);
  const dir=data.orbitDir ? data.orbitDir[i] : 1;
  const theta=dir*(total-laps*TAU);
  const omega=e.omega[i]*Math.exp(q);
  const ratio=Math.pow(data.epochs[0].omega[i]/omega,2/3);
  const aRs=data.R0[i]*ratio;
  return {...c,...planetState(0,theta,0,aRs,data.planetRadius[i],data.params.eclipse_ratio),
    omega,aRs,dir,turns:e.turns[i]+laps,k:2*e.q[i]/(3*e.duration_years),
    physicalRadius:data.physicalRadius[i]*ratio};
}

// Effective frequency differences are always relative to the simulated birth
// orbit, even after multiple epochs. The donor's period remains observational.
export function timingReadout(data, state, i) {
  const fit = data.timing_fits[data.fitIndex[i]];
  const h = fit.period_fraction;
  const birth = data.epochs[0].omega[i];
  const lo = -h / (1 + h), hi = h / (1 - h);
  const end = state.epoch.omega[i] * Math.exp(state.epoch.q[i]);
  const selected = end - birth;
  const source = data.directFit[i] ? 'Assigned planet' : 'Period-matched analogue';
  return [
    `${source} · ${fit.planet} (KOI ${fit.koi}, P = ${fit.orbit_days} d)`,
    `Kepler timing fit · ${fit.amplitude_min} ± ${fit.sigma_min} min over ${fit.modulation_days} ± ${fit.sigma_days} d · ${fit.count} transits`,
    'Model · sustained transit-timing perturbation (extrapolated)',
    `Allowed Δω from birth · ${(birth*lo).toPrecision(3)} to +${(birth*hi).toPrecision(3)} rad/yr (${(100*lo).toPrecision(3)} to +${(100*hi).toPrecision(3)}%)`,
    `Selected endpoint Δω · ${selected.toPrecision(4)} rad/yr (${(100*selected/birth).toPrecision(4)}%)`,
  ].join('\n');
}

export const C_LIGHT_KMS = 299792.458;

export function dopplerBeta(teffRest, teffObs) {
  const tr = Math.max(1, teffRest);
  const to = Math.max(1, teffObs);
  const tr2 = tr * tr;
  const to2 = to * to;
  return (tr2 - to2) / (tr2 + to2);
}

/**
 * Probe-telescope Doppler state (no fade in/out flashing):
 * - Intrinsic rest colour (w = 0, beta = 0) at t = 0 and during slow time-lapse.
 * - Full Doppler-shifted colour (w = 1) cleanly at each formed frame timestamp
 *   (hold segments) and continuously during fast 30/60 fps video playback.
 */
export function dopplerBlendAt(data, t) {
  const tc = Math.max(0, Math.min(data.report.duration, t));
  const c = clockAt(data, tc);
  const seg = c.segment;
  const kind = seg.kind;
  const j = seg.image;
  const span = Math.max(1e-12, seg.end - seg.start);

  if (kind === 'sync') return { mode: 'rest', image: 0, prevImage: 0, w: 0, key: 'rest' };
  if (kind === 'hold' || span < 0.25 || (kind === 'reveal' && c.u >= 1 - 1e-6)) {
    const dispJ = (kind === 'migration' && span < 0.25) ? Math.max(0, j - 1) : j;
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

export function updateOrbitTextures(data,t,orbit,meta,siblings) {
  const c=clockAt(data,t),e=c.epoch,seconds=c.years/data.params.years_per_second;
  const dirs=data.orbitDir;
  for(let i=0;i<e.omega.length;i++) {
    const q=e.q[i]*c.u;
    const total=e.phase[i]+e.omega[i]*e.duration_years*c.u*exprel(q);
    const omega=e.omega[i]*Math.exp(q);
    const a=data.R0[i]*Math.pow(data.epochs[0].omega[i]/omega,2/3);
    const dir=dirs ? dirs[i] : 1;
    orbit[i*4]=dir*(total-Math.floor(total/TAU)*TAU);
    orbit[i*4+1]=0;orbit[i*4+2]=a;orbit[i*4+3]=data.planetRadius[i];
    meta[i*4]=eclipseCamera(a,data.planetRadius[i],data.params.eclipse_ratio).zCam;
    if (siblings) {
      // Companion periods stay real; their zero-torque epochs use the same clock.
      const th=data.sib1[i*4+1]*seconds;
      siblings[i*4]=th-Math.floor(th/TAU)*TAU;siblings[i*4+1]=0;
    }
  }
  return c;
}

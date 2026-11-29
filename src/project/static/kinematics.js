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
  return {
    ...json, shape: json.report.shape, R0: new Float64Array(bytes(json.initial_radius_b64).buffer),
    epochs: json.epochs.map(e => {
      const out = {...e};
      for (const key of ['phase', 'turns', 'omega', 'q']) {
        out[key] = new Float64Array(bytes(e[key + '_b64']).buffer);
        delete out[key + '_b64'];
      }
      return out;
    }),
    images: json.images_b64.map(bytes),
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
  const segment = list[low], epoch = data.epochs[segment.epoch];
  const f = Math.max(0, Math.min(1, (t-segment.start)/(segment.end-segment.start)));
  const u = segment.kind === 'hold' ? 1 : segment.kind === 'migration' ? f*f*f*(10+f*(-15+6*f)) : f;
  const speed = segment.kind === 'hold' ? 0 : epoch.duration_years/(segment.end-segment.start) *
    (segment.kind === 'migration' ? 30*f*f*(1-f)*(1-f) : 1);
  return {segment, epoch, u, years: epoch.years_start + epoch.duration_years*u, speed};
}

export function evolvedState(data,t,i) {
  const c=clockAt(data,t),e=c.epoch,q=e.q[i]*c.u;
  const total=e.phase[i]+e.omega[i]*e.duration_years*c.u*exprel(q);
  const laps=Math.floor(total/TAU),theta=total-laps*TAU;
  const omega=e.omega[i]*Math.exp(q);
  const ratio=Math.pow(data.epochs[0].omega[i]/omega,2/3);
  const aRs=data.R0[i]*ratio;
  return {...c,...planetState(0,theta,0,aRs,data.planetRadius[i],data.params.eclipse_ratio),
    omega,aRs,turns:e.turns[i]+laps,k:2*e.q[i]/(3*e.duration_years),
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

export function updateOrbitTextures(data,t,orbit,meta,siblings) {
  const c=clockAt(data,t),e=c.epoch,seconds=c.years/data.params.years_per_second;
  for(let i=0;i<e.omega.length;i++) {
    const q=e.q[i]*c.u;
    const total=e.phase[i]+e.omega[i]*e.duration_years*c.u*exprel(q);
    const omega=e.omega[i]*Math.exp(q);
    const a=data.R0[i]*Math.pow(data.epochs[0].omega[i]/omega,2/3);
    orbit[i*4]=total-Math.floor(total/TAU)*TAU;
    orbit[i*4+1]=0;orbit[i*4+2]=a;orbit[i*4+3]=data.planetRadius[i];
    meta[i*4]=eclipseCamera(a,data.planetRadius[i],data.params.eclipse_ratio).zCam;
    // Companion periods stay real; their zero-torque epochs use the same clock.
    const th=data.sib1[i*4+1]*seconds;
    siblings[i*4]=th-Math.floor(th/TAU)*TAU;siblings[i*4+1]=0;
  }
  return c;
}

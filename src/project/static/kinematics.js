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

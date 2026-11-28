/**
 * Exact JS mirror of project/profile.py and project/lanes.py.
 * Shared by the 2D inspector, the WebGL shader uniforms, and the 3D view.
 */

export function S(u) {
  const c = Math.max(0, Math.min(1, u));
  return c * c * c * (10 - 15 * c + 6 * c * c);
}

export function P(u) {
  const c = Math.max(0, Math.min(1, u));
  const p = c * c * c * c * (2.5 - 3.0 * c + c * c);
  return p + Math.max(u - 1.0, 0.0);
}

export function profileBasis(t, ramp, t1 = 15.0) {
  const ta = t1 - ramp / 2;
  const beta = S((t - ta) / ramp);
  const s1 = (1.0 - beta) * S(t / ramp);
  return { s1, beta };
}

export function profileIntegrals(t, ramp, t1 = 15.0) {
  const ta = t1 - ramp / 2;
  const Ata = ramp * P(ta / ramp);
  const u = (t - ta) / ramp;
  const A = t <= ta ? ramp * P(t / ramp) : Ata + (t - ta) - ramp * P(u);
  const B = ramp * P(u);
  return { A, B };
}

export function profileUniforms(t, ramp, t1 = 15.0) {
  const { s1, beta } = profileBasis(t, ramp, t1);
  const { A, B } = profileIntegrals(t, ramp, t1);
  return { s1, beta, A, B };
}

export function planetState(t, c1, c2, R0, v0, ramp, t1 = 15.0) {
  const { s1, beta, A, B } = profileUniforms(t, ramp, t1);
  const delta = [0, 0, 0];
  const omega = [0, 0, 0];
  const theta = [0, 0, 0];
  const R = [0, 0, 0];
  const x = [0, 0, 0];
  const Z = [0, 0, 0];
  for (let k = 0; k < 3; k++) {
    const d = c1[k] * s1 + c2[k] * beta;
    const om = v0 + d;
    const th = v0 * t + c1[k] * A + c2[k] * B;
    const r = R0[k] * Math.pow(v0 / om, 2 / 3);
    delta[k] = d;
    omega[k] = om;
    theta[k] = th;
    R[k] = r;
    x[k] = r * Math.sin(th);
    Z[k] = r * Math.cos(th);
  }
  return { delta, omega, theta, R, x, Z };
}

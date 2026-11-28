import assert from 'node:assert/strict';
import fs from 'node:fs';
import { planetState } from '../../src/project/static/kinematics.js';

const fixturePath = process.argv[2] || 'tests/js/kinematics_fixture.json';
const data = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));

let maxErr = 0;
for (const s of data.samples) {
  for (const st of s.states) {
    const got = planetState(st.t, s.phi, s.omega, s.a_rs, s.rp_rs, data.eclipse_ratio);
    for (const key of ['theta', 'x', 'Z', 'alpha']) {
      const err = Math.abs(got[key] - st[key]);
      if (err > maxErr) maxErr = err;
      assert.ok(err < 1e-9, `Mismatch in ${key} at t=${st.t}: ${got[key]} vs ${st[key]}`);
    }
  }
}
console.log(`kinematics.js matches Python (max error = ${maxErr.toExponential(2)})`);

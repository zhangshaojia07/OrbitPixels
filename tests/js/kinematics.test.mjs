import assert from 'node:assert/strict';
import fs from 'node:fs';
import { planetState } from '../../src/project/static/kinematics.js';

const fixturePath = process.argv[2] || 'tests/js/kinematics_fixture.json';
const data = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));

let maxErr = 0;
for (const sample of data.samples) {
  for (const st of sample.states) {
    const got = planetState(st.t, sample.c1, sample.c2, data.R0, data.v0, data.ramp, data.t1);
    for (const key of ['delta', 'omega', 'theta', 'R']) {
      for (let k = 0; k < 3; k++) {
        const err = Math.abs(got[key][k] - st[key][k]);
        if (err > maxErr) maxErr = err;
        assert.ok(err < 1e-9, `Mismatch in ${key}[${k}] at t=${st.t}: ${got[key][k]} vs ${st[key][k]}`);
      }
    }
  }
}
console.log(`kinematics.js matches Python (max error = ${maxErr.toExponential(2)})`);

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  decodeBinaryBundle,
  evolvedState,
  updateOrbitTextures,
} from '../../src/project/static/kinematics.js';

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'orbit-prop-'));

try {
  // Generate both Thruster and Solar Sail .orbitbin bundles + Python ground-truth samples
  const pyScript = `
import json, numpy as np
from pathlib import Path
from project.cache import build_binary_bundle_bytes
from project.catalog import load_catalog
from project.render_ref import brightness_at, state_at
from project.scene import Params
from project.solver import solve

out_dir = Path(${JSON.stringify(tmpDir)})
cat = load_catalog()
rng = np.random.default_rng(99)
imgs = [rng.uniform(0.08, 0.92, size=(4, 4, 3)) for _ in range(4)]

for mode in ('thruster', 'solar_sail'):
    res = solve(imgs, Params(propulsion_mode=mode), cat)
    bundle = build_binary_bundle_bytes(res, imgs, cat)
    (out_dir / f'{mode}.orbitbin').write_bytes(bundle)
    sample_ts = [0.0, 0.5 * res.formation_times[0], res.formation_times[0],
                 0.5 * (res.formation_times[0] + res.formation_times[1]),
                 res.formation_times[1], res.formation_times[2], res.formation_times[3], res.duration]
    samples = []
    for t in sample_ts:
        th, rad, _ = state_at(res, t)
        alpha = brightness_at(res, t)
        samples.append({
            't': float(t),
            'theta': th.ravel().tolist(),
            'alpha': alpha.ravel().tolist(),
        })
    (out_dir / f'{mode}_truth.json').write_text(json.dumps(samples))
`;
  execFileSync('uv', ['run', 'python', '-c', pyScript], { stdio: 'inherit' });

  for (const mode of ['thruster', 'solar_sail']) {
    const raw = fs.readFileSync(path.join(tmpDir, `${mode}.orbitbin`));
    const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
    const data = decodeBinaryBundle(ab);
    const samples = JSON.parse(fs.readFileSync(path.join(tmpDir, `${mode}_truth.json`), 'utf8'));

    // Test forward AND reverse/arbitrary seeks across the keyframed stepper
    const checkOrder = [...samples, ...samples.slice().reverse()];
    let maxErr = 0;
    for (const s of checkOrder) {
      const orbit = new Float32Array(data.orbit);
      const meta = new Float32Array(data.meta);
      updateOrbitTextures(data, s.t, orbit, meta);
      for (let i = 0; i < data.starIdx.length; i++) {
        const st = evolvedState(data, s.t, i);
        const errTh = Math.abs(st.theta - s.theta[i]);
        const errAl = Math.abs(st.alpha - s.alpha[i]);
        maxErr = Math.max(maxErr, errTh, errAl);
        assert.ok(errTh < 1e-8, `${mode} theta err ${errTh} at t=${s.t} pix=${i}`);
        assert.ok(errAl < 1e-8, `${mode} alpha err ${errAl} at t=${s.t} pix=${i}`);
        assert.ok(Math.abs(st.theta - orbit[4 * i]) < 5e-7, `${mode} orbit tex mismatch`);
      }
    }
    console.log(`Binary .orbitbin + ${mode} JS/Python parity passed (${samples.length} timestamps, max error = ${maxErr.toExponential(2)})`);
  }
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

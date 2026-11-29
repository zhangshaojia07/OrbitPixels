import fs from 'node:fs';
import assert from 'node:assert/strict';
import {decodeResponse,evolvedState,updateOrbitTextures} from '../../src/project/static/kinematics.js';
const fixture=JSON.parse(fs.readFileSync('tests/js/evolution_fixture.json','utf8'));
const data=decodeResponse(fixture);
let max=0;
for(const sample of fixture.samples) {
  const orbit=new Float32Array(data.orbit),meta=new Float32Array(data.meta),siblings=new Float32Array(data.sib1);
  updateOrbitTextures(data,sample.t,orbit,meta,siblings);
  for(let i=0;i<data.starIdx.length;i++) {
    const s=evolvedState(data,sample.t,i);
    for(const [key,target] of [['theta','theta'],['turns','turns'],['omega','omega'],['aRs','radius'],['alpha','alpha']]) {
      const error=Math.abs(s[key]-sample[target][i]);max=Math.max(max,error);
      assert.ok(error<1e-8,`${key} ${error} at ${sample.t}`);
    }
    assert.ok(Math.abs(s.years-sample.years)<1e-9);
    assert.ok(Math.abs(s.theta-orbit[4*i])<3e-7);
  }
}
console.log(`Ported epoch/optics parity: ${fixture.samples.length} times; max error ${max}`);

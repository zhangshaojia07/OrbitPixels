/**
 * Main application controller:
 * - Upload + size check + Demo pair
 * - View state machine: Image -> ZoomingIn -> System3D -> ZoomingOut -> Image
 * - Stats + WebGL readPixels self-check
 * - Live pixel δ(t) inspector chart
 */

import { planetState } from './kinematics.js';
import { Player } from './player.js';
import { ImageView } from './imageview.js';
import { SystemView3D } from './systemview.js';

function b64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function decodeResponse(json) {
  const c1Bytes = b64ToBytes(json.c1_b64);
  const c2Bytes = b64ToBytes(json.c2_b64);
  return {
    params: json.params,
    report: json.report,
    shape: json.report.shape,
    R0: json.report.R0,
    lo: json.lo,
    scale: json.scale,
    c1: new Float32Array(c1Bytes.buffer),
    c2: new Float32Array(c2Bytes.buffer),
    img1: b64ToBytes(json.img1_b64),
    img2: b64ToBytes(json.img2_b64),
  };
}

function easeInOut(u) {
  return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
}

// DOM refs
const glCanvas = document.getElementById('gl-canvas');
const threeContainer = document.getElementById('three-container');
const modePill = document.getElementById('mode-pill');
const hud3d = document.getElementById('hud-3d');
const btnExit3d = document.getElementById('btn-exit-3d');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingText = document.getElementById('loading-text');
const statsGrid = document.getElementById('stats-grid');
const inspCoord = document.getElementById('insp-coord');
const inspReadout = document.getElementById('insp-readout');
const deltaChart = document.getElementById('delta-chart');
const swT1 = document.getElementById('sw-t1');
const swNow = document.getElementById('sw-now');
const swT2 = document.getElementById('sw-t2');

const file1 = document.getElementById('file-img1');
const file2 = document.getElementById('file-img2');
const prev1 = document.getElementById('prev-img1');
const prev2 = document.getElementById('prev-img2');
const meta1 = document.getElementById('meta-img1');
const meta2 = document.getElementById('meta-img2');
const uploadError = document.getElementById('upload-error');
const resSlider = document.getElementById('res-slider');
const resVal = document.getElementById('res-val');
const modeSelect = document.getElementById('mode-select');
const btnSolve = document.getElementById('btn-solve');
const btnDemo = document.getElementById('btn-demo');
const sidePanel = document.getElementById('side-panel');
const btnTogglePanel = document.getElementById('btn-toggle-panel');
const btnShowPanel = document.getElementById('btn-show-panel');

let appData = null;
let inspectedCell = null; // [col, row]
let viewState = 'image'; // 'image' | 'zooming-in' | 'system3d' | 'zooming-out'
let anim = null;

const player = new Player({ duration: 40.0 });

const imageView = new ImageView(glCanvas, {
  onHover: (col, row) => {
    if (viewState === 'image') {
      inspectedCell = col >= 0 ? [col, row] : null;
    }
  },
  onClickCell: (col, row) => {
    if (viewState === 'image' && appData) {
      startZoomIn(col, row);
    }
  },
});

const systemView = new SystemView3D(threeContainer, {
  onRequestExit: () => {
    if (viewState === 'system3d') startZoomOut();
  },
});

btnExit3d.addEventListener('click', () => {
  if (viewState === 'system3d') startZoomOut();
});

window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && viewState === 'system3d') {
    startZoomOut();
  }
});

// Side panel collapse
btnTogglePanel.addEventListener('click', () => {
  sidePanel.classList.add('collapsed');
  btnShowPanel.classList.remove('hidden');
});
btnShowPanel.addEventListener('click', () => {
  sidePanel.classList.remove('collapsed');
  btnShowPanel.classList.add('hidden');
});

// View transitions
function startZoomIn(col, row) {
  viewState = 'zooming-in';
  inspectedCell = [col, row];
  imageView.interactive = false;
  systemView.setCell(appData, col, row);
  systemView.setInteractive(false);
  const startCam = { ...imageView.cam };
  const targetCam = imageView.cellZoomCamera(col, row);
  anim = {
    phase: 'fly2d',
    t0: performance.now(),
    dur1: 700,
    dur2: 900,
    startCam,
    targetCam,
    savedCam: startCam,
    edgePose: null,
    orbitPose: null,
  };
  modePill.textContent = `Zooming into pixel (${col}, ${row})…`;
}

function startZoomOut() {
  viewState = 'zooming-out';
  systemView.setInteractive(false);
  hud3d.classList.add('hidden');
  const fromPose = systemView.capturePose();
  const edgePose = systemView.edgeOnPose();
  const [col, row] = systemView.cell;
  anim = {
    phase: 'tilt3d',
    t0: performance.now(),
    dur1: 750,
    dur2: 650,
    fromPose,
    edgePose,
    startCam: imageView.cellZoomCamera(col, row),
    targetCam: { ...imageView.homeCam },
  };
  modePill.textContent = 'Returning to Image View…';
}

function stepTransition(now) {
  if (!anim) return;
  if (viewState === 'zooming-in') {
    if (anim.phase === 'fly2d') {
      const u = Math.min(1, (now - anim.t0) / anim.dur1);
      const e = easeInOut(u);
      imageView.cam.cx = anim.startCam.cx + (anim.targetCam.cx - anim.startCam.cx) * e;
      imageView.cam.cy = anim.startCam.cy + (anim.targetCam.cy - anim.startCam.cy) * e;
      imageView.cam.halfH = anim.startCam.halfH + (anim.targetCam.halfH - anim.startCam.halfH) * e;
      if (u >= 1) {
        anim.phase = 'tilt3d';
        anim.t0 = now;
        threeContainer.classList.remove('hidden');
        systemView.resize();
        anim.edgePose = systemView.edgeOnPose();
        anim.orbitPose = systemView.defaultOrbitPose();
        systemView.applyPose(anim.edgePose, anim.orbitPose, 0);
        requestAnimationFrame(() => threeContainer.classList.add('visible'));
      }
    } else if (anim.phase === 'tilt3d') {
      const u = Math.min(1, (now - anim.t0) / anim.dur2);
      systemView.applyPose(anim.edgePose, anim.orbitPose, u);
      if (u >= 1) {
        viewState = 'system3d';
        anim = null;
        systemView.setInteractive(true);
        hud3d.classList.remove('hidden');
        modePill.textContent = `3D System · Pixel (${systemView.cell[0]}, ${systemView.cell[1]})`;
      }
    }
  } else if (viewState === 'zooming-out') {
    if (anim.phase === 'tilt3d') {
      const u = Math.min(1, (now - anim.t0) / anim.dur1);
      systemView.applyPose(anim.fromPose, anim.edgePose, u);
      if (u >= 1) {
        anim.phase = 'fly2d';
        anim.t0 = now;
        imageView.cam = { ...anim.startCam };
        threeContainer.classList.remove('visible');
        setTimeout(() => {
          if (viewState !== 'system3d') threeContainer.classList.add('hidden');
        }, 160);
      }
    } else if (anim.phase === 'fly2d') {
      const u = Math.min(1, (now - anim.t0) / anim.dur2);
      const e = easeInOut(u);
      imageView.cam.cx = anim.startCam.cx + (anim.targetCam.cx - anim.startCam.cx) * e;
      imageView.cam.cy = anim.startCam.cy + (anim.targetCam.cy - anim.startCam.cy) * e;
      imageView.cam.halfH = anim.startCam.halfH + (anim.targetCam.halfH - anim.startCam.halfH) * e;
      if (u >= 1) {
        viewState = 'image';
        anim = null;
        imageView.interactive = true;
        modePill.textContent = 'Image View · click any pixel to zoom into 3D';
      }
    }
  }
}

// Uploads & size validation
const chosen = { f1: null, f2: null, s1: null, s2: null };

function loadPreview(file, imgEl, metaEl, key) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  const im = new Image();
  im.onload = () => {
    imgEl.src = url;
    imgEl.classList.remove('hidden');
    metaEl.textContent = `${im.naturalWidth}×${im.naturalHeight}`;
    chosen[key] = file;
    chosen[key === 'f1' ? 's1' : 's2'] = [im.naturalWidth, im.naturalHeight];
    validateUploads();
  };
  im.src = url;
}

function validateUploads() {
  uploadError.classList.add('hidden');
  if (!chosen.f1 || !chosen.f2) {
    btnSolve.disabled = true;
    return;
  }
  if (chosen.s1[0] !== chosen.s2[0] || chosen.s1[1] !== chosen.s2[1]) {
    uploadError.textContent = `Size mismatch: ${chosen.s1[0]}×${chosen.s1[1]} vs ${chosen.s2[0]}×${chosen.s2[1]}. Images must have the same size.`;
    uploadError.classList.remove('hidden');
    btnSolve.disabled = true;
    return;
  }
  btnSolve.disabled = false;
}

file1.addEventListener('change', () => loadPreview(file1.files[0], prev1, meta1, 'f1'));
file2.addEventListener('change', () => loadPreview(file2.files[0], prev2, meta2, 'f2'));
resSlider.addEventListener('input', () => {
  resVal.textContent = resSlider.value;
});

function setLoading(on, msg = 'Solving planetary orbits…') {
  loadingText.textContent = msg;
  loadingOverlay.classList.toggle('hidden', !on);
}

function applySolved(json) {
  if (viewState !== 'image') {
    viewState = 'image';
    anim = null;
    threeContainer.classList.remove('visible');
    threeContainer.classList.add('hidden');
    hud3d.classList.add('hidden');
    imageView.interactive = true;
    modePill.textContent = 'Image View · click any pixel to zoom into 3D';
  }
  appData = decodeResponse(json);
  imageView.setData(appData);
  const selfChk = imageView.selfCheck();
  renderStats(appData.report, selfChk);
  inspectedCell = [Math.floor(appData.shape[1] / 2), Math.floor(appData.shape[0] / 2)];
  player.setTime(0);
  player.setPlaying(true);
}

function renderStats(r, selfChk) {
  const rows = [
    ['Grid', `${r.shape[1]} × ${r.shape[0]} (${r.shape[0] * r.shape[1]} systems)`],
    ['Target mode', r.mode],
    ['v₀', `${r.v0.toFixed(4)} rad/s`],
    ['Minimax tol', `${r.tol.toFixed(4)} rad/s (${(r.tol_rel * 100).toFixed(2)}%)`],
    ['Lower bound', `${r.lower_bound.toFixed(4)} rad/s`],
    ['Orbit lanes R⁰', r.R0.map((v) => v.toFixed(2)).join(' / ')],
    ['Min 3D gap (p-p)', `${r.gap_planets.toFixed(3)} r_s`],
    ['Min 3D gap (p-s)', `${r.gap_sun.toFixed(3)} r_s`],
    ['Err @ 15s (p99.9)', `${r.err15_p999.toFixed(2)} / 255`],
    ['Err @ 30s (p99.9)', `${r.err30_p999.toFixed(2)} / 255`],
  ];
  if (selfChk) {
    rows.push(['GPU self-check 15s', `${selfChk.err15_p999.toFixed(2)} / 255`]);
    rows.push(['GPU self-check 30s', `${selfChk.err30_p999.toFixed(2)} / 255`]);
  }
  statsGrid.innerHTML = rows
    .map(([k, v]) => `<div class="k">${k}</div><div class="v">${v}</div>`)
    .join('');
}

btnSolve.addEventListener('click', async () => {
  if (!chosen.f1 || !chosen.f2) return;
  setLoading(true, 'Uploading & solving orbits…');
  try {
    const fd = new FormData();
    fd.append('img1', chosen.f1);
    fd.append('img2', chosen.f2);
    fd.append('res', resSlider.value);
    fd.append('mode', modeSelect.value);
    const resp = await fetch('/api/solve', { method: 'POST', body: fd });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      throw new Error(err.detail || 'Solve failed');
    }
    applySolved(await resp.json());
  } catch (e) {
    uploadError.textContent = e.message;
    uploadError.classList.remove('hidden');
  } finally {
    setLoading(false);
  }
});

async function runDemo() {
  setLoading(true, 'Generating & solving demo pair…');
  try {
    const fd = new FormData();
    fd.append('res', Math.min(parseInt(resSlider.value, 10), 128));
    fd.append('mode', modeSelect.value);
    const resp = await fetch('/api/solve-demo', { method: 'POST', body: fd });
    if (!resp.ok) throw new Error('Demo solve failed');
    applySolved(await resp.json());
  } catch (e) {
    uploadError.textContent = e.message;
    uploadError.classList.remove('hidden');
  } finally {
    setLoading(false);
  }
}

btnDemo.addEventListener('click', runDemo);

// Inspector δ(t) chart
function drawInspector(t) {
  const ctx = deltaChart.getContext('2d');
  const W = deltaChart.width;
  const H = deltaChart.height;
  ctx.clearRect(0, 0, W, H);
  if (!appData || !inspectedCell) return;

  const [col, row] = inspectedCell;
  const [gH, gW] = appData.shape;
  const idx = (row * gW + col) * 3;
  const c1 = [appData.c1[idx], appData.c1[idx + 1], appData.c1[idx + 2]];
  const c2 = [appData.c2[idx], appData.c2[idx + 1], appData.c2[idx + 2]];
  const p = appData.params;
  const tol = Math.max(appData.report.tol, 1e-4);
  const yMax = tol * 1.2;

  inspCoord.textContent = `(${col}, ${row})`;
  swT1.style.background = `rgb(${appData.img1[idx]}, ${appData.img1[idx + 1]}, ${appData.img1[idx + 2]})`;
  swT2.style.background = `rgb(${appData.img2[idx]}, ${appData.img2[idx + 1]}, ${appData.img2[idx + 2]})`;

  const toX = (ts) => (ts / 40.0) * W;
  const toY = (d) => H * 0.5 - (d / yMax) * (H * 0.44);

  // Zero line & ±tol dashed bounds
  ctx.strokeStyle = 'rgba(255,255,255,0.15)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, toY(0));
  ctx.lineTo(W, toY(0));
  ctx.stroke();

  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = 'rgba(255,107,139,0.55)';
  for (const bound of [tol, -tol]) {
    ctx.beginPath();
    ctx.moveTo(0, toY(bound));
    ctx.lineTo(W, toY(bound));
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // 15s & 30s markers
  ctx.strokeStyle = 'rgba(76,201,240,0.28)';
  for (const tm of [15, 30]) {
    ctx.beginPath();
    ctx.moveTo(toX(tm), 0);
    ctx.lineTo(toX(tm), H);
    ctx.stroke();
  }

  // Curves for !R, !G, !B
  const colors = ['#00e5ff', '#ff3df0', '#ffe600'];
  for (let k = 0; k < 3; k++) {
    ctx.strokeStyle = colors[k];
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let i = 0; i <= 120; i++) {
      const ts = (i / 120) * 40.0;
      const st = planetState(ts, c1, c2, appData.R0, p.v0, p.ramp, p.t1);
      const x = toX(ts);
      const y = toY(st.delta[k]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // Current time cursor
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(toX(t), 0);
  ctx.lineTo(toX(t), H);
  ctx.stroke();

  const cur = planetState(t, c1, c2, appData.R0, p.v0, p.ramp, p.t1);
  // Rough live swatch from front transits
  const ch = [1, 1, 1];
  for (let k = 0; k < 3; k++) {
    if (cur.Z[k] > 0) {
      const d = Math.abs(cur.x[k]);
      const f = Math.max(0, Math.min(1, (d - (p.rp - 1)) / 2.0));
      ch[k] = f;
    }
  }
  swNow.style.background = `rgb(${Math.round(ch[0] * 255)}, ${Math.round(ch[1] * 255)}, ${Math.round(ch[2] * 255)})`;
  inspReadout.textContent = `δ=(${cur.delta.map((v) => v.toFixed(3)).join(', ')})  ±tol=±${tol.toFixed(3)}`;
}

// Main render loop
let lastFrame = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  player.tick(dt);
  stepTransition(now);

  if (viewState === 'image' || viewState === 'zooming-in' || viewState === 'zooming-out') {
    imageView.render(player.t);
  }
  if (viewState === 'system3d' || (anim && anim.phase === 'tilt3d')) {
    systemView.render(player.t);
  }
  drawInspector(player.t);
  requestAnimationFrame(frame);
}

// Startup: load server config and launch demo pair
async function init() {
  try {
    const cfg = await (await fetch('/api/config')).json();
    resSlider.value = cfg.default_res;
    resVal.textContent = cfg.default_res;
    modeSelect.value = cfg.params.mode;
  } catch {
    // ignore
  }
  requestAnimationFrame(frame);
  await runDemo();
}

init();

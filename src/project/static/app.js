/**
 * Main application controller for Real-Star Exoplanet Orbit Pixels:
 * - Upload + size check + Demo pair + Time-lapse & Star colour saturation controls
 * - Seamless perspective transition: Image -> ZoomingIn -> System3D -> ZoomingOut -> Image
 * - Live NASA star metadata cache & transit light-curve inspector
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
  return {
    params: json.params,
    report: json.report,
    shape: json.report.shape,
    orbit: new Float32Array(b64ToBytes(json.orbit_b64).buffer),
    star: new Float32Array(b64ToBytes(json.star_b64).buffer),
    meta: new Float32Array(b64ToBytes(json.meta_b64).buffer),
    sib1: new Float32Array(b64ToBytes(json.sib1_b64).buffer),
    starIdx: new Int32Array(b64ToBytes(json.star_idx_b64).buffer),
    planetLocal: b64ToBytes(json.planet_local_b64),
    img1: b64ToBytes(json.img1_b64),
    img2: b64ToBytes(json.img2_b64),
  };
}

function easeInOut(u) {
  return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
}

const glCanvas = document.getElementById('gl-canvas');
const threeContainer = document.getElementById('three-container');
const modePill = document.getElementById('mode-pill');
const hud3d = document.getElementById('hud-3d');
const btnTilt3d = document.getElementById('btn-tilt-3d');
const btnExit3d = document.getElementById('btn-exit-3d');
const timeBadge = document.getElementById('time-badge');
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
const tlSlider = document.getElementById('timelapse-slider');
const tlVal = document.getElementById('timelapse-val');
const btnSolve = document.getElementById('btn-solve');
const btnDemo = document.getElementById('btn-demo');
const sidePanel = document.getElementById('side-panel');
const btnTogglePanel = document.getElementById('btn-toggle-panel');
const btnShowPanel = document.getElementById('btn-show-panel');

let appData = null;
let catalogMeta = null;
let inspectedCell = null;
let viewState = 'image';
let anim = null;
const starCache = new Map();

const player = new Player({ duration: 30.0 });

function getTimelapse() {
  return Math.round(Math.pow(10, parseFloat(tlSlider.value)));
}

async function fetchStarInfo(si) {
  const key = `${si}_${appData?.params.timelapse}`;
  if (starCache.has(key)) return starCache.get(key);
  const q = new URLSearchParams({
    timelapse: String(appData.params.timelapse),
  });
  const resp = await fetch(`/api/star/${si}?${q}`);
  if (!resp.ok) return null;
  const info = await resp.json();
  starCache.set(key, info);
  return info;
}

const imageView = new ImageView(glCanvas, {
  onHover: (col, row) => {
    if (viewState === 'image') {
      inspectedCell = col >= 0 ? [col, row] : null;
      if (col >= 0 && appData) {
        const si = appData.starIdx[row * appData.shape[1] + col];
        fetchStarInfo(si); // warm cache asynchronously
      }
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

btnTilt3d.addEventListener('click', () => {
  if (viewState !== 'system3d') return;
  const fromPose = systemView.capturePose();
  const toPose = systemView.defaultOrbitPose();
  viewState = 'tilting';
  systemView.setInteractive(false);
  anim = { phase: 'tiltOnly', t0: performance.now(), dur: 850, fromPose, toPose };
});

window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && viewState === 'system3d') startZoomOut();
});

btnTogglePanel.addEventListener('click', () => {
  sidePanel.classList.add('collapsed');
  btnShowPanel.classList.remove('hidden');
});
btnShowPanel.addEventListener('click', () => {
  sidePanel.classList.remove('collapsed');
  btnShowPanel.classList.add('hidden');
});

async function startZoomIn(col, row) {
  viewState = 'zooming-in';
  inspectedCell = [col, row];
  imageView.interactive = false;
  const si = appData.starIdx[row * appData.shape[1] + col];
  const info = await fetchStarInfo(si);
  systemView.setSystem(appData, col, row, info);
  systemView.setInteractive(false);

  const startCam = { ...imageView.cam };
  const targetCam = imageView.cellZoomCamera(col, row);
  anim = {
    phase: 'fly2d',
    t0: performance.now(),
    dur1: 680,
    dur2: 950,
    startCam,
    targetCam,
    eclipsePose: null,
    orbitPose: null,
  };
  modePill.textContent = `Zooming into ${info ? info.name : `pixel (${col}, ${row})`}…`;
}

function startZoomOut() {
  viewState = 'zooming-out';
  systemView.setInteractive(false);
  hud3d.classList.add('hidden');
  const fromPose = systemView.capturePose();
  const eclipsePose = systemView.eclipsePose();
  const [col, row] = systemView.cell;
  anim = {
    phase: 'tilt3d',
    t0: performance.now(),
    dur1: 750,
    dur2: 650,
    fromPose,
    eclipsePose,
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
        // Keep the EXACT same perspective as in the image (no automatic tilt!)
        threeContainer.classList.remove('hidden');
        systemView.resize();
        const ep = systemView.eclipsePose();
        systemView.applyPose(ep, ep, 0);
        systemView.show3dFactor = 0.0;
        requestAnimationFrame(() => threeContainer.classList.add('visible'));
        viewState = 'system3d';
        anim = null;
        systemView.setInteractive(true);
        hud3d.classList.remove('hidden');
        const info = systemView.starInfo;
        const name = info ? `${info.name} (Obs. ${info.obs_year})` : `Pixel (${systemView.cell[0]}, ${systemView.cell[1]})`;
        modePill.textContent = `Star View · ${name} · same image perspective (drag to orbit)`;
      }
    }
  } else if (viewState === 'tilting') {
    const u = Math.min(1, (now - anim.t0) / anim.dur);
    systemView.applyPose(anim.fromPose, anim.toPose, u);
    if (u >= 1) {
      viewState = 'system3d';
      anim = null;
      systemView.setInteractive(true);
    }
  } else if (viewState === 'zooming-out') {
    if (anim.phase === 'tilt3d') {
      const u = Math.min(1, (now - anim.t0) / anim.dur1);
      systemView.applyPose(anim.fromPose, anim.eclipsePose, u);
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
        modePill.textContent = 'Image View · click any star pixel to zoom into 3D';
      }
    }
  }
}

// Uploads & controls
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
  btnSolve.disabled = !(chosen.f1 && chosen.f2);
}

file1.addEventListener('change', () => loadPreview(file1.files[0], prev1, meta1, 'f1'));
file2.addEventListener('change', () => loadPreview(file2.files[0], prev2, meta2, 'f2'));
resSlider.addEventListener('input', () => { resVal.textContent = resSlider.value; });
tlSlider.addEventListener('input', () => { tlVal.textContent = `${getTimelapse()}×`; });

function setLoading(on, msg = 'Matching real NASA exoplanets…') {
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
    modePill.textContent = 'Image View · click any star pixel to zoom into 3D';
  }
  appData = decodeResponse(json);
  imageView.setData(appData);
  renderStats(appData.report);
  const cx = Math.floor(appData.shape[1] / 2);
  const cy = Math.floor(appData.shape[0] / 2);
  inspectedCell = [cx, cy];
  fetchStarInfo(appData.starIdx[cy * appData.shape[1] + cx]);
  player.setTime(0);
  player.setPlaying(true);
}

function renderStats(r) {
  const uniqPct = ((r.unique_stars / r.total_pixels) * 100).toFixed(1);
  const rows = [
    ['Catalog', catalogMeta ? `${catalogMeta.star_count.toLocaleString()} stars` : 'NASA Archive'],
    ['Grid', `${r.shape[1]} × ${r.shape[0]} (${r.total_pixels.toLocaleString()} px)`],
    ['Unique stars', `${r.unique_stars.toLocaleString()} (${uniqPct}%)`],
    ['Time-lapse', `${r.timelapse}× real time`],
    ['Real periods', `${r.period_min_days.toFixed(2)} – ${r.period_max_days.toFixed(0)} d`],
    ['Img 1 (5s) err', `${(r.err1_mean * 100).toFixed(2)}% mean`],
    ['Img 2 (20s) err', `${(r.err2_mean * 100).toFixed(2)}% mean`],
  ];
  statsGrid.innerHTML = rows
    .map(([k, v]) => `<div class="k">${k}</div><div class="v">${v}</div>`)
    .join('');
}

btnSolve.addEventListener('click', async () => {
  if (!chosen.f1 || !chosen.f2) return;
  setLoading(true, 'Uploading & matching real NASA stars…');
  try {
    const fd = new FormData();
    fd.append('img1', chosen.f1);
    fd.append('img2', chosen.f2);
    fd.append('res', resSlider.value);
    fd.append('timelapse', String(getTimelapse()));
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
  setLoading(true, 'Matching real NASA exoplanets for demo…');
  try {
    const fd = new FormData();
    fd.append('res', resSlider.value);
    fd.append('timelapse', String(getTimelapse()));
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

// Live transit light-curve inspector (brightness alpha(t) over 0..30s)
function drawInspector(t) {
  const ctx = deltaChart.getContext('2d');
  const W = deltaChart.width;
  const H = deltaChart.height;
  ctx.clearRect(0, 0, W, H);
  if (!appData || !inspectedCell) return;

  const [col, row] = inspectedCell;
  const [gH, gW] = appData.shape;
  const idx = row * gW + col;
  const o4 = idx * 4;
  const i3 = idx * 3;
  const phi = appData.orbit[o4];
  const omega = appData.orbit[o4 + 1];
  const aRs = appData.orbit[o4 + 2];
  const rpRs = appData.orbit[o4 + 3];
  const srgb = [appData.star[o4], appData.star[o4 + 1], appData.star[o4 + 2]];
  const si = appData.starIdx[idx];
  const pi = appData.planetLocal[idx];
  const er = appData.params.eclipse_ratio;

  inspCoord.textContent = `(${col}, ${row})`;
  swT1.style.background = `rgb(${appData.img1[i3]}, ${appData.img1[i3 + 1]}, ${appData.img1[i3 + 2]})`;
  swT2.style.background = `rgb(${appData.img2[i3]}, ${appData.img2[i3 + 1]}, ${appData.img2[i3 + 2]})`;
  const sc = srgb.map((v) => Math.round(Math.pow(Math.max(0, Math.min(1, v)), 1 / 2.2) * 255));
  swNow.style.background = `rgb(${sc[0]}, ${sc[1]}, ${sc[2]})`;

  const toX = (ts) => (ts / 30.0) * W;
  const toY = (a) => H - 10 - a * (H - 20);

  // 5s & 20s markers
  ctx.strokeStyle = 'rgba(76,201,240,0.35)';
  ctx.lineWidth = 1;
  for (const tm of [5, 20]) {
    ctx.beginPath();
    ctx.moveTo(toX(tm), 0);
    ctx.lineTo(toX(tm), H);
    ctx.stroke();
  }

  // Transit light curve alpha(t)
  ctx.strokeStyle = `rgb(${sc[0]}, ${sc[1]}, ${sc[2]})`;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  for (let i = 0; i <= 150; i++) {
    const ts = (i / 150) * 30.0;
    const st = planetState(ts, phi, omega, aRs, rpRs, er);
    const x = toX(ts);
    const y = toY(st.alpha);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Current time cursor
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(toX(t), 0);
  ctx.lineTo(toX(t), H);
  ctx.stroke();

  const cur = planetState(t, phi, omega, aRs, rpRs, er);
  const key = `${si}_${appData.params.timelapse}`;
  const info = starCache.get(key);
  if (info) {
    const pl = info.planets[pi] || info.planets[0];
    inspReadout.textContent = `${info.name} (Obs. ${info.obs_year}, ${info.teff} K) · ${pl.name} · P=${pl.per.toFixed(1)}d · ${(cur.alpha * 100).toFixed(0)}%`;
  } else {
    inspReadout.textContent = `Star #${si} · Rp/R★=${rpRs.toFixed(3)} · brightness ${(cur.alpha * 100).toFixed(0)}%`;
  }
}

function formatRealDate(baseYear, tSec, timelapse) {
  const baseMs = Date.UTC(baseYear, 5, 15, 0, 0, 0); // June 15 of observation year
  const d = new Date(baseMs + tSec * timelapse * 1000);
  const iso = d.toISOString(); // YYYY-MM-DDTHH:MM:SS.sssZ
  return `${iso.slice(0, 10)} ${iso.slice(11, 19)} UTC`;
}

let lastFrame = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  player.tick(dt);
  stepTransition(now);

  // Live advancing real-time calendar year & date at Kx speed
  if (appData) {
    const K = appData.params.timelapse;
    const baseYr = (viewState === 'system3d' && systemView.starInfo?.obs_year) ? systemView.starInfo.obs_year : 2026;
    const dateStr = formatRealDate(baseYr, player.t, K);
    timeBadge.textContent = `Year ${dateStr.slice(0, 4)} · ${dateStr} (${K}×) · t = ${player.t.toFixed(2)} s`;
  }

  if (viewState === 'image' || viewState === 'zooming-in' || viewState === 'zooming-out') {
    imageView.render(player.t);
  }
  if (viewState === 'system3d' || viewState === 'tilting' || (anim && anim.phase === 'tilt3d')) {
    systemView.render(player.t);
  }
  drawInspector(player.t);
  requestAnimationFrame(frame);
}

async function init() {
  try {
    const cfg = await (await fetch('/api/config')).json();
    catalogMeta = cfg.catalog;
    resSlider.value = Math.max(64, cfg.default_res);
    resVal.textContent = resSlider.value;
    tlSlider.value = Math.log10(cfg.params.timelapse).toFixed(2);
    tlVal.textContent = `${Math.round(cfg.params.timelapse)}×`;
  } catch {
    // ignore
  }
  requestAnimationFrame(frame);
  await runDemo();
}

init();

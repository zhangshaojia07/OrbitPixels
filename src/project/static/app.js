/**
 * Orbit Pixels — Simple Video Controller
 * Real NASA stars · NASA ACS3 solar-sail observation satellites · Greyscale video
 * Seamless 2D pixel grid <-> 3D star system zoom + Fullscreen playback
 */

import {
  evolvedState,
  clockAt,
  decodeResponse,
  decodeBinaryBundle,
  timingReadout,
  TAU,
  YEAR_SEC,
} from './kinematics.js';
import { Player } from './player.js';
import { ImageView } from './imageview.js';
import { SystemView3D } from './systemview.js';

function easeInOut(u) {
  return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
}

const viewportWrap = document.getElementById('viewport-wrap');
const glCanvas = document.getElementById('gl-canvas');
const threeContainer = document.getElementById('three-container');
const modePill = document.getElementById('mode-pill');
const timeBadge = document.getElementById('time-badge');
const hud3d = document.getElementById('hud-3d');
const btnTilt3d = document.getElementById('btn-tilt-3d');
const btnExit3d = document.getElementById('btn-exit-3d');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingText = document.getElementById('loading-text');
const statsGrid = document.getElementById('stats-grid');
const inspCoord = document.getElementById('insp-coord');
const inspReadout = document.getElementById('insp-readout');
const deltaChart = document.getElementById('delta-chart');
const planetTable = document.getElementById('planet-table');
const evolutionStatus = document.getElementById('evolution-status');
const evolutionDetail = document.getElementById('evolution-detail');
const evolutionTime = document.getElementById('evolution-time');
const videoInput = document.getElementById('video-input');
const videoNameEl = document.getElementById('video-name');
const btnClearVideo = document.getElementById('btn-clear-video');
const uploadError = document.getElementById('upload-error');
const resSlider = document.getElementById('res-slider');
const resVal = document.getElementById('res-val');
const tlSlider = document.getElementById('timelapse-slider');
const tlVal = document.getElementById('timelapse-val');
const btnSolve = document.getElementById('btn-solve');
const btnFullscreen = document.getElementById('btn-fullscreen');
const btnViewportFs = document.getElementById('btn-viewport-fs');

let appData = null;
let chosenVideo = null;
let inspectedCell = null;
let viewState = 'image';
let anim = null;
let savedImageCam = null;
let chartCache = null;
const starCache = new Map();

const player = new Player({ duration: 1.0 });

function getTimelapse() {
  return Math.round(Math.pow(10, parseFloat(tlSlider.value)));
}

async function fetchStarInfo(si) {
  const key = `${si}_${appData?.params.timelapse}`;
  if (starCache.has(key)) return starCache.get(key);
  const q = new URLSearchParams({ timelapse: String(appData.params.timelapse) });
  const resp = await fetch(`/api/star/${si}?${q}`);
  if (!resp.ok) return null;
  const info = await resp.json();
  starCache.set(key, info);
  return info;
}

// ---------------------------------------------------------------------------
// Fullscreen Toggle
// ---------------------------------------------------------------------------

function updateFullscreenButtons() {
  const active = document.fullscreenElement === viewportWrap;
  const label = active ? '✕ Exit Fullscreen' : '⛶ Fullscreen';
  btnFullscreen.textContent = label;
  btnViewportFs.textContent = label;
}

async function toggleFullscreen() {
  try {
    if (document.fullscreenElement) {
      await document.exitFullscreen();
    } else if (viewportWrap.requestFullscreen) {
      await viewportWrap.requestFullscreen();
    }
  } catch (e) {
    showError(`Fullscreen unavailable: ${e.message}`);
  }
}

btnFullscreen.addEventListener('click', toggleFullscreen);
btnViewportFs.addEventListener('click', toggleFullscreen);
document.addEventListener('fullscreenchange', () => {
  updateFullscreenButtons();
  requestAnimationFrame(() => {
    if (viewState === 'image' && appData) imageView.resetCamera();
    if (viewState === 'system3d') systemView.resize();
  });
});

// ---------------------------------------------------------------------------
// 2D WebGL2 Grid & 3D Star System View
// ---------------------------------------------------------------------------

const imageView = new ImageView(glCanvas, {
  onHover: (col, row) => {
    if (viewState === 'image') {
      inspectedCell = col >= 0 ? [col, row] : null;
      if (col >= 0 && appData) {
        const si = appData.starIdx[row * appData.shape[1] + col];
        fetchStarInfo(si);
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
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  if (e.key === 'Escape' && viewState === 'system3d') {
    startZoomOut();
  } else if (e.key === 'f' || e.key === 'F') {
    e.preventDefault();
    toggleFullscreen();
  }
});

async function startZoomIn(col, row) {
  viewState = 'zooming-in';
  inspectedCell = [col, row];
  imageView.interactive = false;
  const si = appData.starIdx[row * appData.shape[1] + col];
  const info = await fetchStarInfo(si);
  systemView.setSystem(appData, col, row, info, player.t);
  systemView.setInteractive(false);

  const startCam = { ...imageView.cam };
  savedImageCam = { ...imageView.cam };
  const targetCam = imageView.cellZoomCamera(col, row);
  anim = { phase: 'fly2d', t0: performance.now(), dur1: 680, startCam, targetCam };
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
    targetCam: savedImageCam ? { ...savedImageCam } : { ...imageView.homeCam },
  };
  modePill.textContent = 'Returning to Video View…';
}

function stepTransition(now) {
  if (!anim) return;
  if (viewState === 'zooming-in') {
    const u = Math.min(1, (now - anim.t0) / anim.dur1);
    const e = easeInOut(u);
    imageView.cam.cx = anim.startCam.cx + (anim.targetCam.cx - anim.startCam.cx) * e;
    imageView.cam.cy = anim.startCam.cy + (anim.targetCam.cy - anim.startCam.cy) * e;
    imageView.cam.halfH = anim.startCam.halfH + (anim.targetCam.halfH - anim.startCam.halfH) * e;
    if (u >= 1) {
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
      modePill.textContent = `3D Star View · ${name} · drag to orbit`;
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
        modePill.textContent = 'Click any star pixel to inspect in 3D';
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Video Upload & Solving
// ---------------------------------------------------------------------------

function showError(message) {
  uploadError.textContent = message;
  uploadError.classList.remove('hidden');
}

function setLoading(on, msg = 'Solving solar-sail trajectories…') {
  loadingText.textContent = msg;
  loadingOverlay.classList.toggle('hidden', !on);
  btnSolve.disabled = on;
  resSlider.disabled = on;
}

function updateVideoLabel() {
  if (chosenVideo) {
    videoNameEl.textContent = chosenVideo.name;
    btnClearVideo.classList.remove('hidden');
  } else {
    videoNameEl.textContent = 'Default video (output.mp4)';
    btnClearVideo.classList.add('hidden');
  }
}

videoInput.addEventListener('change', () => {
  const file = videoInput.files?.[0];
  if (!file) return;
  uploadError.classList.add('hidden');
  chosenVideo = file;
  videoInput.value = '';
  updateVideoLabel();
  generateVideo();
});

btnClearVideo.addEventListener('click', () => {
  chosenVideo = null;
  updateVideoLabel();
  generateVideo();
});

resSlider.addEventListener('input', () => { resVal.textContent = resSlider.value; });
resSlider.addEventListener('change', () => generateVideo());
tlSlider.addEventListener('input', () => { tlVal.textContent = `${getTimelapse()}×`; });
btnSolve.addEventListener('click', () => generateVideo());

function buildVideoForm() {
  const fd = new FormData();
  fd.append('res', resSlider.value);
  fd.append('timelapse', String(getTimelapse()));
  fd.append('video_fps', document.getElementById('video-fps').value);
  fd.append('propulsion_mode', 'solar_sail');
  fd.append('response_format', 'binary');
  if (chosenVideo) fd.append('video', chosenVideo);

  const fields = [
    ['reveal-duration', 'reveal'],
    ['transition-duration', 'transition'],
    ['hold-duration', 'hold'],
    ['sail-area', 'sail_area_m2'],
    ['sail-mass', 'sail_mass_kg'],
    ['sail-turn-rate', 'sail_turn_rate_deg_s'],
  ];
  for (const [id, key] of fields) {
    const el = document.getElementById(id);
    if (el && el.value !== '') fd.append(key, el.value);
  }
  return fd;
}

async function loadBinaryBundle(bundleUrl, fromCacheHit) {
  const t0 = performance.now();
  const resp = await fetch(bundleUrl);
  if (!resp.ok) throw new Error(`Could not load solved video (${resp.status})`);
  const decoded = decodeBinaryBundle(await resp.arrayBuffer());
  decoded._loadedFromCache = fromCacheHit;
  decoded._loadMs = performance.now() - t0;
  applyDecoded(decoded);
}

async function generateVideo() {
  uploadError.classList.add('hidden');
  setLoading(true, 'Solving ACS3 solar-sail trajectories for video…');
  try {
    const resp = await fetch('/api/solve-video', { method: 'POST', body: buildVideoForm() });
    const json = await resp.json();
    if (!responseOk(resp, json)) return;
    if (json.bundle_url) {
      await loadBinaryBundle(json.bundle_url, Boolean(json.cached));
    } else {
      applyDecoded(decodeResponse(json));
    }
  } catch (e) {
    showError(e.message);
  } finally {
    setLoading(false);
  }
}

function responseOk(resp, json) {
  if (resp.ok) return true;
  throw new Error(typeof json.detail === 'string' ? json.detail : JSON.stringify(json.detail));
}

function applyDecoded(decoded) {
  viewState = 'image';
  anim = null;
  savedImageCam = null;
  threeContainer.classList.remove('visible');
  threeContainer.classList.add('hidden');
  hud3d.classList.add('hidden');
  imageView.interactive = true;
  modePill.textContent = 'Click any star pixel to inspect in 3D';

  appData = decoded;
  imageView.setData(appData);
  player.setTimeline(appData);
  renderStats(appData.report);
  chartCache = null;

  inspectedCell = [Math.floor(appData.shape[1] / 2), Math.floor(appData.shape[0] / 2)];
  fetchStarInfo(appData.starIdx[inspectedCell[1] * appData.shape[1] + inspectedCell[0]]);

  player.setTime(0);
  player.setPlaying(true);
}

// ---------------------------------------------------------------------------
// Telemetry, Inspector & Status
// ---------------------------------------------------------------------------

function fmtDurationYears(yr) {
  if (!Number.isFinite(yr)) return '—';
  if (yr < 1 / 12) return `${(yr * 365.25).toFixed(1)} d`;
  if (yr < 2) return `${(yr * 12).toFixed(1)} mo`;
  return `${yr.toFixed(2)} yr`;
}

function renderStats(r) {
  const prop = r.propulsion;
  const maxErr = r.errors.reduce((a, e) => Math.max(a, e.max), 0).toExponential(2);
  const loadStr = appData._loadedFromCache
    ? `Cached (${(appData._loadMs || 0).toFixed(0)} ms)`
    : `${r.solve_seconds.toFixed(2)} s`;

  const rows = [
    ['Propulsion', 'NASA ACS3 Solar Sail'],
    ['Grid & frames', `${r.shape[1]}×${r.shape[0]} · ${r.image_count}f`],
    ['Physical span', fmtDurationYears(r.total_years)],
  ];
  if (prop) {
    rows.push(['Sail (area / mass)', `${prop.sail_area_m2} m² · ${prop.sail_mass_kg} kg`]);
    const tr0 = prop.transitions?.[0];
    if (tr0) rows.push(['Peak a_tan · SRP', `${tr0.max_a_tan_mm_s2.toFixed(3)} mm/s² · ${tr0.mean_srp_upa.toFixed(1)} µPa`]);
    const bn = prop.transitions?.find((x) => x.bottleneck_star)?.bottleneck_star;
    if (bn) rows.push(['Bottleneck star', bn]);
  }
  rows.push(['Load / Solve', loadStr]);
  rows.push(['Max eclipse err', maxErr]);

  statsGrid.replaceChildren();
  for (const [k, v] of rows) {
    const dk = document.createElement('div');
    const dv = document.createElement('div');
    dk.className = 'k';
    dv.className = 'v';
    dk.textContent = k;
    dv.textContent = v;
    statsGrid.append(dk, dv);
  }
}

function drawInspector(t) {
  if (!appData || !inspectedCell) return;
  const [col, row] = inspectedCell;
  const idx = row * appData.shape[1] + col;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cw = Math.round(deltaChart.clientWidth * dpr);
  const ch = Math.round(deltaChart.clientHeight * dpr);
  if (cw > 8 && ch > 8 && (deltaChart.width !== cw || deltaChart.height !== ch)) {
    deltaChart.width = cw;
    deltaChart.height = ch;
  }

  const ctx = deltaChart.getContext('2d');
  const W = deltaChart.width;
  const H = deltaChart.height;
  const isProp = appData.propulsionMode === 'solar_sail';

  if (!chartCache || chartCache.idx !== idx) {
    const times = [0];
    const segStep = appData.timeline.length > 40 ? 1 : 8;
    for (const seg of appData.timeline) {
      for (let j = 0; j <= segStep; j++) {
        times.push(seg.start + ((seg.end - seg.start) * j) / segStep);
      }
    }
    const baseVal = isProp ? appData.omegaSatInitial[idx] : appData.epochs[0].omega[idx];
    const values = times.map((ts) => {
      const s = evolvedState(appData, ts, idx);
      const cur = isProp ? s.omegaSatSi : s.omega;
      return (cur / baseVal - 1) * 100;
    });
    const bound = values.reduce((a, v) => Math.max(a, Math.abs(v)), 0.0001) * 1.15;
    chartCache = { idx, times, values, bound };
  }

  const toX = (ts) => (ts / appData.report.duration) * W;
  const toY = (v) => H * 0.5 - (v / chartCache.bound) * H * 0.4;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#9db0ff';
  ctx.lineWidth = 1.5 * dpr;
  ctx.beginPath();
  chartCache.times.forEach((time, j) => {
    const x = toX(time);
    const y = toY(chartCache.values[j]);
    if (j) ctx.lineTo(x, y);
    else ctx.moveTo(x, y);
  });
  ctx.stroke();

  ctx.strokeStyle = '#fff';
  ctx.lineWidth = dpr;
  ctx.beginPath();
  ctx.moveTo(toX(t), 0);
  ctx.lineTo(toX(t), H);
  ctx.stroke();

  ctx.fillStyle = 'rgba(226, 232, 255, 0.55)';
  ctx.font = `${Math.round(11 * dpr)}px Geist Mono, monospace`;
  ctx.fillText(`±${chartCache.bound.toFixed(3)}% ω_sat`, 6 * dpr, H - 6 * dpr);

  const st = evolvedState(appData, t, idx);
  const info = starCache.get(`${appData.starIdx[idx]}_${appData.params.timelapse}`);
  inspCoord.textContent = `(${col}, ${row})`;
  inspReadout.textContent = `${info?.name || 'NASA host #' + appData.starIdx[idx]} · ${info?.planets[appData.planetLocal[idx]]?.name || 'Planet'} · ${st.years.toFixed(2)} yr · ${st.turns.toLocaleString()} orbits`;
  planetTable.textContent = timingReadout(appData, st, idx);
}

function updateEvolution(t) {
  if (!appData) return;
  const c = clockAt(appData, t);
  const s = c.segment;
  const e = c.epoch;
  const j = s.image;
  const segDur = s.end - s.start;
  const total = appData.report.image_count;
  const videoMode = (Boolean(appData.params.direct_video) || segDur < 0.25) && total > 2 && s.kind !== 'sync' && s.kind !== 'hold';

  if (s.kind === 'sync') {
    evolutionStatus.textContent = 'All systems in sync';
    evolutionDetail.textContent = 'Paused at t = 0 · all planet–satellite relative phases start at 0';
  } else if (videoMode) {
    evolutionStatus.textContent = `Video · frame ${j + 1} / ${total}`;
    evolutionDetail.textContent = `${appData.params.video_fps} fps · NASA ACS3 solar sails · ${fmtDurationYears(appData.report.total_years)} total`;
  } else if (s.kind === 'migration') {
    const pct = Math.round(c.u * 100);
    evolutionStatus.textContent = `Solar-sail manoeuvre · ${fmtDurationYears(e.duration_years)}`;
    evolutionDetail.textContent = `${pct}% complete · fixed NASA orbits, starlight steering satellites`;
  } else if (s.kind === 'hold') {
    evolutionStatus.textContent = `Frame ${j + 1} formed`;
    evolutionDetail.textContent = j + 1 < total ? `Next: frame ${j + 2}` : 'Playback complete';
  } else {
    evolutionStatus.textContent = `Frame ${j + 1} emerging`;
    evolutionDetail.textContent = `Fixed NASA planetary orbits · coasting solar sails`;
  }
  evolutionTime.textContent = `${c.years.toLocaleString(undefined, { maximumFractionDigits: 2 })} yr`;
}

function formatModelDate(years) {
  const baseMs = Date.UTC(2026, 5, 15, 0, 0, 0);
  const d = new Date(baseMs + years * YEAR_SEC * 1000);
  if (!Number.isFinite(d.getTime())) return `Year ${Math.floor(2026 + years).toLocaleString()}`;
  return d.toISOString().split('.')[0].replace('T', ' ') + ' UTC';
}

let lastFrame = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  player.tick(dt);
  stepTransition(now);

  if (appData) {
    const clk = clockAt(appData, player.t);
    timeBadge.textContent = `${formatModelDate(clk.years)} · t = ${player.t.toFixed(2)} s`;
  }

  if (viewState === 'image' || viewState === 'zooming-in' || viewState === 'zooming-out') {
    imageView.render(player.t);
  }
  if (viewState === 'system3d' || viewState === 'tilting' || (anim && anim.phase === 'tilt3d')) {
    systemView.render(player.t);
  }
  drawInspector(player.t);
  updateEvolution(player.t);
  requestAnimationFrame(frame);
}

async function init() {
  setLoading(true, 'Loading Orbit Pixels…');
  try {
    const cfg = await (await fetch('/api/config')).json();
    resSlider.value = String(cfg.default_res);
    resVal.textContent = String(cfg.default_res);
    tlSlider.value = String(Math.log10(cfg.params.timelapse));
    tlVal.textContent = `${cfg.params.timelapse}×`;
    document.getElementById('reveal-duration').value = cfg.params.reveal;
    document.getElementById('transition-duration').value = cfg.params.transition;
    document.getElementById('hold-duration').value = cfg.params.hold;
  } catch (e) {
    showError(e.message);
  }
  updateVideoLabel();
  requestAnimationFrame(frame);
  await generateVideo();
}

init();

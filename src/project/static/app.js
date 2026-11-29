/**
 * Main application controller for Real-Star Exoplanet Orbit Pixels:
 * - Observation-satellite propulsion switcher (NASA NEXT-C Thruster <-> NASA ACS3 Solar Sail)
 * - Persistent project-stored Demo Library & instant (< 0.5 s) binary .orbitbin cache loader
 * - Upload + Simulator recording + Seamless 2D -> 3D System View handoff
 */

import {
  evolvedState,
  clockAt,
  decodeResponse,
  decodeBinaryBundle,
  dopplerStateAt,
  formatDopplerSpeed,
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
const filesInput = document.getElementById('files-input');
const imageList = document.getElementById('image-list');
const sequenceList = document.getElementById('sequence-list');
const evolutionEyebrow = document.getElementById('evolution-eyebrow');
const evolution = document.getElementById('evolution-status');
const evolutionDetail = document.getElementById('evolution-detail');
const evolutionTime = document.getElementById('evolution-time');
const planetTable = document.getElementById('planet-table');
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
const savedDemosList = document.getElementById('saved-demos-list');
const quickDemoSelect = document.getElementById('quick-demo-select');
const propModeLabel = document.getElementById('prop-mode-label');
const advThrusterFields = document.getElementById('adv-thruster-fields');
const advSailFields = document.getElementById('adv-sail-fields');

let appData = null;
let catalogMeta = null;
let hasDefaultVideo = false;
let inspectedCell = null;
let viewState = 'image';
let anim = null;
let savedImageCam = null;
let currentPropulsionMode = 'thruster';
let currentDemoId = null;
let cachedDemos = [];
const starCache = new Map();

const player = new Player({ duration: 1.0 });

function getTimelapse() {
  return Math.round(Math.pow(10, parseFloat(tlSlider.value)));
}

function setPropulsionModeUI(mode) {
  currentPropulsionMode = mode === 'solar_sail' ? 'solar_sail' : 'thruster';
  for (const btn of document.querySelectorAll('.prop-opt')) {
    btn.classList.toggle('active', btn.dataset.propMode === currentPropulsionMode);
  }
  if (propModeLabel) {
    propModeLabel.textContent = currentPropulsionMode === 'solar_sail'
      ? 'Solar Sail (NASA ACS3)'
      : 'Thruster (NASA NEXT-C)';
  }
  if (advThrusterFields) advThrusterFields.classList.toggle('hidden', currentPropulsionMode !== 'thruster');
  if (advSailFields) advSailFields.classList.toggle('hidden', currentPropulsionMode !== 'solar_sail');
}

for (const btn of document.querySelectorAll('.prop-opt')) {
  btn.addEventListener('click', () => {
    const next = btn.dataset.propMode;
    if (next === currentPropulsionMode) return;
    setPropulsionModeUI(next);
    // If clicked from the top nav bar (stage visible), immediately re-solve / load cached in the new mode
    if (btn.closest('.nav-prop-switch')) {
      generate(false);
    }
  });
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
  systemView.setSystem(appData, col, row, info, player.t);
  systemView.setInteractive(false);

  const startCam = { ...imageView.cam };
  savedImageCam = { ...imageView.cam };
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
    targetCam: savedImageCam ? { ...savedImageCam } : { ...imageView.homeCam },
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

// ---------------------------------------------------------------------------
// Saved Demos & Instant Cache UI
// ---------------------------------------------------------------------------

function fmtModeShort(mode) {
  if (mode === 'solar_sail') return 'Solar Sail';
  if (mode === 'thruster') return 'Thruster';
  return 'TTV';
}

function renderSavedDemos() {
  if (quickDemoSelect) {
    quickDemoSelect.replaceChildren();
    const def = document.createElement('option');
    def.value = '';
    def.textContent = cachedDemos.length ? `Instant cache (${cachedDemos.length})…` : 'No cached demos';
    quickDemoSelect.append(def);
    for (const d of cachedDemos) {
      const opt = document.createElement('option');
      opt.value = d.id;
      opt.textContent = `${d.name} · ${d.res}px · ${fmtModeShort(d.propulsion_mode)} (${d.image_count}f)`;
      if (d.id === currentDemoId) opt.selected = true;
      quickDemoSelect.append(opt);
    }
    quickDemoSelect.classList.toggle('hidden', cachedDemos.length === 0);
  }

  if (!savedDemosList) return;
  savedDemosList.replaceChildren();
  if (!cachedDemos.length) {
    const empty = document.createElement('div');
    empty.className = 'muted small';
    empty.textContent = 'No cached demos yet. Generate a sequence or run `uv run project prebuild`.';
    savedDemosList.append(empty);
    return;
  }

  for (const d of cachedDemos) {
    const item = document.createElement('div');
    item.className = 'demo-item' + (d.id === currentDemoId ? ' active' : '');
    const info = document.createElement('div');
    info.className = 'demo-info';
    const title = document.createElement('div');
    title.className = 'demo-title';
    title.textContent = d.name;
    const meta = document.createElement('div');
    meta.className = 'demo-meta';
    meta.textContent = `${d.res}×${d.res} · ${fmtModeShort(d.propulsion_mode)} · ${d.image_count}f · ${d.total_years.toFixed(1)} yr · ${d.size_mb} MB`;
    info.append(title, meta);

    const acts = document.createElement('div');
    acts.className = 'demo-actions';
    const btnLoad = document.createElement('button');
    btnLoad.type = 'button';
    btnLoad.className = 'btn-small';
    btnLoad.textContent = 'Load';
    btnLoad.onclick = () => loadCachedDemo(d.id);

    const btnDel = document.createElement('button');
    btnDel.type = 'button';
    btnDel.className = 'btn-small';
    btnDel.textContent = '×';
    btnDel.title = 'Delete cached bundle';
    btnDel.onclick = async () => {
      await fetch(`/api/demos/${encodeURIComponent(d.id)}`, { method: 'DELETE' });
      await refreshCachedDemos();
    };
    acts.append(btnLoad, btnDel);
    item.append(info, acts);
    savedDemosList.append(item);
  }
}

async function refreshCachedDemos() {
  try {
    const resp = await fetch('/api/demos');
    if (!resp.ok) return;
    const json = await resp.json();
    cachedDemos = json.demos || [];
    renderSavedDemos();
  } catch {
    // ignore transient errors
  }
}

async function loadCachedDemo(demoId, fromCacheHit = true) {
  if (!demoId) return;
  uploadError.classList.add('hidden');
  setLoading(true, fromCacheHit ? 'Loading cached binary bundle…' : 'Streaming binary bundle…');
  try {
    const t0 = performance.now();
    const resp = await fetch(`/api/demos/${encodeURIComponent(demoId)}/bundle`);
    if (!resp.ok) throw new Error(`Could not load cached demo (${resp.status})`);
    const buf = await resp.arrayBuffer();
    const decoded = decodeBinaryBundle(buf);
    decoded._loadedFromCache = fromCacheHit;
    decoded._loadMs = performance.now() - t0;
    currentDemoId = demoId;
    if (decoded.propulsionMode === 'thruster' || decoded.propulsionMode === 'solar_sail') {
      setPropulsionModeUI(decoded.propulsionMode);
    }
    if (decoded.shape?.[0]) {
      resSlider.value = String(decoded.shape[0]);
      resVal.textContent = String(decoded.shape[0]);
    }
    applyDecoded(decoded);
    renderSavedDemos();
    window.dispatchEvent(new CustomEvent('orbit:close-panel'));
  } catch (e) {
    showError(e.message);
  } finally {
    setLoading(false);
  }
}

if (quickDemoSelect) {
  quickDemoSelect.addEventListener('change', () => {
    if (quickDemoSelect.value) loadCachedDemo(quickDemoSelect.value, true);
  });
}

// ---------------------------------------------------------------------------
// Uploads & Generation
// ---------------------------------------------------------------------------

const VIDEO_RE = /\.(mp4|mov|webm|mkv|avi|m4v|gif)$/i;
const chosen = [];
let chosenVideo = null;
let chosenVideoIsSimulator = false;
function renderUploads() {
  imageList.replaceChildren();
  if (chosenVideo) {
    const row = document.createElement('div'); row.className = 'image-row';
    const label = document.createElement('span');
    label.textContent = `🎬 ${chosenVideo.name} (local video)`;
    const b = document.createElement('button'); b.className = 'btn-small'; b.textContent = '×';
    b.title = 'Remove video'; b.setAttribute('aria-label', `Remove video: ${chosenVideo.name}`);
    b.onclick = () => { chosenVideo = null; chosenVideoIsSimulator = false; renderUploads(); };
    row.append(label, b);
    imageList.append(row);
    btnSolve.textContent = 'Generate from video';
    return;
  }
  chosen.forEach((entry, i) => {
    const row = document.createElement('div'); row.className = 'image-row';
    const img = document.createElement('img'); img.src = entry.url; img.alt = entry.file.name;
    const label = document.createElement('span'); label.textContent = `${i + 1}. ${entry.file.name}`;
    row.append(img, label);
    for (const [symbol, title, action] of [
      ['↑', 'Move image earlier', () => { [chosen[i - 1], chosen[i]] = [chosen[i], chosen[i - 1]]; }],
      ['↓', 'Move image later', () => { [chosen[i + 1], chosen[i]] = [chosen[i], chosen[i + 1]]; }],
      ['×', 'Remove image', () => { URL.revokeObjectURL(entry.url); chosen.splice(i, 1); }],
    ]) {
      const b = document.createElement('button'); b.className = 'btn-small'; b.textContent = symbol;
      b.title = title; b.setAttribute('aria-label', `${title}: ${entry.file.name}`);
      b.disabled = (symbol === '↑' && i === 0) || (symbol === '↓' && i === chosen.length - 1);
      b.onclick = () => { action(); renderUploads(); }; row.append(b);
    }
    imageList.append(row);
  });
  btnSolve.textContent = chosen.length
    ? `Generate ${chosen.length} image${chosen.length === 1 ? '' : 's'}`
    : (hasDefaultVideo ? 'Generate default video (output.mp4)' : 'Generate demo');
}
filesInput.addEventListener('change', () => {
  uploadError.classList.add('hidden');
  for (const file of filesInput.files) {
    if (VIDEO_RE.test(file.name) || (file.type && file.type.startsWith('video/'))) {
      for (const e of chosen) URL.revokeObjectURL(e.url);
      chosen.length = 0;
      chosenVideo = file;
      chosenVideoIsSimulator = false;
      break;
    }
    if (!/\.png$/i.test(file.name)) { showError('Please choose PNG images or a local video file (.mp4, .mov, .webm, .mkv, .gif).'); continue; }
    chosenVideo = null;
    chosenVideoIsSimulator = false;
    chosen.push({ file, url: URL.createObjectURL(file) });
  }
  filesInput.value = ''; renderUploads();
});
resSlider.addEventListener('input', () => { resVal.textContent = resSlider.value; });
resSlider.addEventListener('change', () => generate());
function showError(message) { uploadError.textContent = message; uploadError.classList.remove('hidden'); }
function setLoading(on, msg = 'Solving observation-satellite propulsion trajectories…') {
  loadingText.textContent = msg; loadingOverlay.classList.toggle('hidden', !on);
  btnDemo.disabled = on; btnSolve.disabled = on; resSlider.disabled = on;
}

function formOptions() {
  const fd = new FormData();
  fd.append('res', resSlider.value);
  fd.append('timelapse', String(getTimelapse()));
  for (const key of ['reveal', 'transition', 'hold']) {
    fd.append(key, document.getElementById(`${key}-duration`).value);
  }
  const fpsEl = document.getElementById('video-fps');
  if (fpsEl) fd.append('video_fps', fpsEl.value);
  fd.append('propulsion_mode', currentPropulsionMode);
  fd.append('response_format', 'binary');

  const numMap = [
    ['sail-area', 'sail_area_m2'],
    ['sail-mass', 'sail_mass_kg'],
    ['sail-turn-rate', 'sail_turn_rate_deg_s'],
    ['thruster-max-n', 'thruster_max_n'],
    ['thruster-isp', 'thruster_isp_s'],
    ['thruster-power', 'thruster_avail_power_kw'],
    ['thruster-dry-mass', 'thruster_dry_mass_kg'],
    ['thruster-prop-mass', 'thruster_prop_mass_kg'],
  ];
  for (const [elId, field] of numMap) {
    const el = document.getElementById(elId);
    if (el && el.value !== '') fd.append(field, el.value);
  }
  return fd;
}

function applyDecoded(decoded) {
  viewState = 'image'; anim = null; savedImageCam = null;
  threeContainer.classList.remove('visible');
  threeContainer.classList.add('hidden'); hud3d.classList.add('hidden');
  imageView.interactive = true;
  modePill.textContent = 'Image View · click any pixel to zoom into 3D';
  appData = decoded;
  imageView.setData(appData);
  player.setTimeline(appData);
  renderStats(appData.report);
  inspectedCell = [Math.floor(appData.shape[1] / 2), Math.floor(appData.shape[0] / 2)];
  fetchStarInfo(appData.starIdx[inspectedCell[1] * appData.shape[1] + inspectedCell[0]]);
  const refUrl = appData.propulsionMode === 'solar_sail'
    ? 'https://www.nasa.gov/mission/acs3/'
    : appData.propulsionMode === 'thruster'
      ? 'https://ntrs.nasa.gov/citations/20205005689'
      : appData.fit_source;
  const refLabel = appData.propulsionMode === 'solar_sail'
    ? 'NASA ACS3 Solar Sail Reference · Exoplanet Archive'
    : appData.propulsionMode === 'thruster'
      ? 'NASA NEXT-C Ion Thruster Reference · Exoplanet Archive'
      : 'Kepler timing measurements · Holczer et al., Table 5';
  for (const link of document.querySelectorAll('.timing-source')) {
    link.href = refUrl;
    link.textContent = refLabel;
  }
  chartCache = null;
  sequenceList.replaceChildren();
  appData.images.forEach((bytes, k) => {
    const j = appData.thumbnailIndices[k] ?? k;
    const [H, W] = appData.shape, canvas = document.createElement('canvas');
    canvas.width = W; canvas.height = H;
    const ctx = canvas.getContext('2d'), im = ctx.createImageData(W, H);
    for (let i = 0; i < W * H; i++) {
      im.data.set(bytes.subarray(i * 3, i * 3 + 3), i * 4);
      im.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
    const b = document.createElement('button'); b.className = 'sequence-frame';
    b.dataset.frame = String(j);
    b.title = `Seek to frame ${j + 1}`; b.append(canvas, document.createTextNode(`${j + 1}`));
    b.onclick = () => { player.setPlaying(false); player.setTime(appData.report.formation_times[j]); };
    sequenceList.append(b);
  });
  player.setTime(0);
  player.setPlaying(true);
}

function applySolved(json) {
  applyDecoded(decodeResponse(json));
}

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
    ['Propulsion', r.propulsion_mode === 'solar_sail' ? 'NASA ACS3 Solar Sail' : r.propulsion_mode === 'thruster' ? 'NASA NEXT-C Thruster' : 'Kepler TTV'],
    ['Grid & frames', `${r.shape[1]}×${r.shape[0]} · ${r.image_count}f`],
    ['Physical timelapse', fmtDurationYears(r.total_years)],
  ];
  if (prop) {
    if (r.propulsion_mode === 'thruster') {
      rows.push(['Max Xe used / rem', `${(prop.max_propellant_used_kg ?? 0).toFixed(2)} / ${(prop.min_propellant_remaining_kg ?? 0).toFixed(2)} kg`]);
      rows.push(['Max Δv · Impulse', `${(prop.max_cumulative_dv_ms ?? 0).toFixed(0)} m/s · ${((prop.max_total_impulse_ns ?? 0) / 1e6).toFixed(2)} MN·s`]);
    } else {
      const tr0 = prop.transitions?.[0];
      rows.push(['ACS3 Sail (A / m)', `${prop.sail_area_m2} m² · ${prop.sail_mass_kg} kg`]);
      rows.push(['Peak a_tan · SRP', tr0 ? `${tr0.max_a_tan_mm_s2.toFixed(3)} mm/s² · ${tr0.mean_srp_upa.toFixed(1)} µPa` : '—']);
    }
    const lastBn = prop.transitions?.find((x) => x.bottleneck_star)?.bottleneck_star;
    if (lastBn) rows.push(['Bottleneck system', lastBn]);
    if (!prop.feasible) rows.push(['Status', '⚠ Constraint limit hit']);
  } else {
    rows.push(['Unique hosts', String(r.unique_stars)]);
  }
  rows.push(['Load / Solve', loadStr]);
  rows.push(['Max eclipse err', maxErr]);

  statsGrid.replaceChildren();
  for (const [key, value] of rows) {
    const a = document.createElement('div'), b = document.createElement('div');
    a.className = 'k'; b.className = 'v'; a.textContent = key; b.textContent = value;
    statsGrid.append(a, b);
  }
}

let fallbackNote = '';
async function generate(demo = false) {
  uploadError.classList.add('hidden');
  const useDefaultVideo = !demo && chosen.length === 0 && !chosenVideo && hasDefaultVideo;
  const useDemo = demo || (chosen.length === 0 && !chosenVideo && !hasDefaultVideo);
  const modeTxt = currentPropulsionMode === 'solar_sail' ? 'ACS3 solar sail' : 'NEXT-C ion thruster';
  setLoading(
    true,
    (chosenVideo || useDefaultVideo) && !useDemo
      ? `Solving ${modeTxt} trajectories for video frames…`
      : `Solving ${modeTxt} trajectories…`,
  );
  try {
    const fd = formOptions();
    let endpoint = '/api/solve';
    if (useDemo) {
      endpoint = '/api/solve-demo';
      fd.append('count', document.getElementById('demo-count').value);
    } else if (chosenVideo || useDefaultVideo) {
      endpoint = '/api/solve-video';
      if (chosenVideo) {
        fd.append('video', chosenVideo);
        if (chosenVideoIsSimulator) fd.append('direct_video', 'true');
      }
    } else {
      chosen.forEach((e) => fd.append('images', e.file));
    }
    const response = await fetch(endpoint, { method: 'POST', body: fd });
    const json = await response.json();
    if (!response.ok) throw new Error(typeof json.detail === 'string' ? json.detail : JSON.stringify(json.detail));
    if (json.saved_video_path && simRecordStatus) {
      simRecordStatus.textContent = `Saved & cached: ${json.saved_video_path}`;
    }
    if (json.bundle_url && json.demo_id) {
      await refreshCachedDemos();
      await loadCachedDemo(json.demo_id, Boolean(json.cached));
    } else {
      applySolved(json);
    }
  } catch (e) {
    showError(e.message);
    if (useDefaultVideo) { hasDefaultVideo = false; fallbackNote = e.message; }
  } finally {
    setLoading(false);
  }
  if (fallbackNote) {
    const why = fallbackNote; fallbackNote = '';
    renderUploads();
    await generate(true);
    showError(`Default video unavailable (${why}). Showing the built-in demo instead.`);
  }
}
btnSolve.addEventListener('click', () => generate());
btnDemo.addEventListener('click', () => generate(true));

let chartCache = null;
function drawInspector(t) {
  if (!appData || !inspectedCell) return;
  const [col, row] = inspectedCell, idx = row * appData.shape[1] + col;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cw = Math.round(deltaChart.clientWidth * dpr), ch = Math.round(deltaChart.clientHeight * dpr);
  if (cw > 8 && ch > 8 && (deltaChart.width !== cw || deltaChart.height !== ch)) {
    deltaChart.width = cw; deltaChart.height = ch;
  }
  const ctx = deltaChart.getContext('2d'), W = deltaChart.width, H = deltaChart.height;
  const isProp = appData.propulsionMode === 'solar_sail' || appData.propulsionMode === 'thruster';
  if (!chartCache || chartCache.idx !== idx) {
    const times = [0];
    const segStep = appData.timeline.length > 40 ? 1 : 10;
    for (const seg of appData.timeline) {
      for (let j = 0; j <= segStep; j++) times.push(seg.start + (seg.end - seg.start) * j / segStep);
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
  ctx.lineWidth = dpr; ctx.strokeStyle = 'rgba(157,176,255,.28)';
  const fts = appData.report.formation_times;
  const ftStep = Math.max(1, Math.ceil(fts.length / 24));
  for (let k = 0; k < fts.length; k += ftStep) {
    const time = fts[k];
    ctx.beginPath(); ctx.moveTo(toX(time), 0); ctx.lineTo(toX(time), H); ctx.stroke();
  }
  ctx.strokeStyle = '#9db0ff'; ctx.lineWidth = 1.5 * dpr; ctx.beginPath();
  chartCache.times.forEach((time, j) => {
    const x = toX(time), y = toY(chartCache.values[j]);
    j ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  ctx.strokeStyle = '#fff'; ctx.lineWidth = dpr;
  ctx.beginPath(); ctx.moveTo(toX(t), 0); ctx.lineTo(toX(t), H); ctx.stroke();
  ctx.fillStyle = 'rgba(226,232,255,.5)';
  ctx.font = `${Math.round(12.5 * dpr)}px Inter, system-ui, sans-serif`;
  ctx.fillText(`±${chartCache.bound.toFixed(3)}% ${isProp ? 'ω_sat' : 'ω'}`, 6 * dpr, H - 6 * dpr);

  const st = evolvedState(appData, t, idx);
  const doppler = dopplerStateAt(appData, t, idx);
  const info = starCache.get(`${appData.starIdx[idx]}_${appData.params.timelapse}`);
  inspCoord.textContent = `(${col}, ${row})`;
  inspReadout.textContent = `${info?.name || 'NASA host #' + appData.starIdx[idx]} · ${info?.planets[appData.planetLocal[idx]]?.name || 'Loading planet…'} · ${st.years.toFixed(2)} yr · ${st.turns.toLocaleString()} orbits`;

  if (isProp) {
    const pDays = (TAU / (st.omegaPlanetSi * 86400)).toFixed(4);
    const dwSatPct = ((st.omegaSatSi / st.omegaSatInitSi - 1) * 100).toFixed(4);
    planetTable.textContent = `NASA planet P (fixed): ${pDays} d
Satellite Δω_s: ${dwSatPct}% · θ_rel: ${st.theta.toFixed(4)} rad
Doppler: ${formatDopplerSpeed(doppler)} · T★ ${Math.round(doppler.teffRest)}→${Math.round(doppler.teffObs)} K
${timingReadout(appData, st, idx)}`;
  } else {
    const initial = appData.epochs[0].omega[idx];
    planetTable.textContent = `NASA catalogue P: ${(TAU / appData.catalogOmega[idx] * 365.25).toFixed(5)} d
Birth → current P: ${(TAU / initial * 365.25).toFixed(5)} → ${(TAU / st.omega * 365.25).toFixed(5)} d
ω: ${initial.toFixed(5)} → ${st.omega.toFixed(5)} rad/yr (Δω ${((st.omega / initial - 1) * 100).toFixed(6)}%)
Rel. speed (cam–star): ${formatDopplerSpeed(doppler)}
${timingReadout(appData, st, idx)}`;
  }
}

function updateEvolution(t) {
  if (!appData) return;
  const c = clockAt(appData, t), s = c.segment, e = c.epoch, j = s.image;
  const segDur = s.end - s.start;
  const totalImages = appData.report.image_count;
  const videoMode = (Boolean(appData.params.direct_video) || segDur < 0.25) && totalImages > 2 && s.kind !== 'sync' && s.kind !== 'hold';
  const warp = s.kind === 'migration' && !videoMode;
  document.getElementById('viewport-wrap').classList.remove('migrating');
  document.getElementById('viewport-wrap').classList.toggle('time-paused', !player.playing);
  document.getElementById('epoch-progress').style.width = '0%';

  if (evolutionEyebrow) {
    evolutionEyebrow.textContent = appData.propulsionMode === 'solar_sail'
      ? 'OUT OF SYNC · FIXED PLANETS · NASA ACS3 SOLAR SAIL SATELLITES'
      : appData.propulsionMode === 'thruster'
        ? 'OUT OF SYNC · FIXED PLANETS · NASA NEXT-C ION THRUSTER SATELLITES'
        : 'OUT OF SYNC · SAME PLANETS, NEW POSSIBILITIES';
  }

  const tel = e.telemetry;
  const pctDone = warp ? Math.round(c.u * 100) : 100;
  evolution.textContent = s.kind === 'sync'
    ? 'All systems in sync'
    : videoMode
      ? `Video playback · frame ${j + 1} / ${totalImages}`
      : warp
        ? `Manoeuvring · ${fmtDurationYears(e.duration_years)}`
        : s.kind === 'hold'
          ? `Image ${j + 1} formed`
          : `Image ${j + 1} is emerging`;

  if (s.kind === 'sync') {
    evolutionDetail.textContent = 'Paused at t = 0 · all planet–satellite relative phases synchronised at 0';
  } else if (videoMode) {
    const modeLabel = appData.propulsionMode === 'solar_sail' ? 'ACS3 solar sail' : 'NEXT-C thruster';
    evolutionDetail.textContent = `Accelerated to ${appData.params.video_fps} fps · ${modeLabel} · ${fmtDurationYears(appData.report.total_years)} total`;
  } else if (warp && tel) {
    const bn = tel.bottleneck_star ? ` · bottleneck ${tel.bottleneck_star}` : '';
    if (tel.propulsion_mode === 'solar_sail') {
      evolutionDetail.textContent = `ACS3 Solar Sail (${pctDone}% complete) · ${tel.manoeuvring_count.toLocaleString()} sats · Δω_s max ${tel.max_delta_omega_sat_pct.toFixed(2)}% · α ≤ ${tel.max_sail_angle_deg.toFixed(1)}° · a_tan ${tel.mean_a_tan_mm_s2.toFixed(3)} mm/s²${bn}`;
    } else {
      evolutionDetail.textContent = `NEXT-C Thruster ${(tel.thrust_n * 1000).toFixed(0)} mN (${pctDone}% complete) · ${tel.manoeuvring_count.toLocaleString()} sats · Δv ≤ ${tel.max_dv_ms.toFixed(1)} m/s · Xe rem ≥ ${tel.min_prop_remaining_kg.toFixed(2)} kg${bn}`;
    }
  } else if (s.kind === 'hold') {
    evolutionDetail.textContent = `Common clock paused · ${j + 1 < totalImages ? `next: image ${j + 2}` : 'sequence complete'}`;
  } else {
    evolutionDetail.textContent = `Fixed NASA planetary orbits · coasting satellites · image ${j + 1} of ${totalImages}`;
  }

  const rate = player.playing ? c.speed * player.speed : 0;
  evolutionTime.textContent = `${c.years.toLocaleString(undefined, { maximumFractionDigits: 2 })} years elapsed · ${formatRate(rate)} yr/s`;
  document.getElementById('epoch-progress').style.width = `${warp ? c.u * 100 : 0}%`;
  sequenceList.querySelectorAll('button').forEach((b) => b.classList.toggle('active', Number(b.dataset.frame) === j));
}

function formatRate(rate) {
  if (!Number.isFinite(rate) || rate === 0) return '0';
  const abs = Math.abs(rate);
  if (abs >= 0.01) return rate.toLocaleString(undefined, { maximumFractionDigits: 2 });
  const digits = Math.min(12, Math.max(2, -Math.floor(Math.log10(abs)) + 2));
  return rate.toFixed(digits);
}

function formatRealDate(baseYear, tSec, timelapse) {
  const baseMs = Date.UTC(baseYear, 5, 15, 0, 0, 0);
  const d = new Date(baseMs + tSec * timelapse * 1000);
  if (!Number.isFinite(d.getTime())) return `${Math.floor(baseYear + tSec * timelapse / (365.25 * 86400)).toLocaleString()} · model year`;
  const iso = d.toISOString();
  return iso.split('.')[0].replace('T', ' ') + ' UTC';
}

let lastFrame = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  player.tick(dt);
  stepTransition(now);

  if (appData) {
    const clock = clockAt(appData, player.t);
    const dateStr = formatRealDate(2026, clock.years * YEAR_SEC, 1);
    timeBadge.textContent = `Model date ${dateStr} · t = ${player.t.toFixed(2)} s`;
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
    catalogMeta = cfg.catalog;
    hasDefaultVideo = Boolean(cfg.has_default_video);
    cachedDemos = cfg.cached_demos || [];
    resSlider.value = cfg.default_res; resVal.textContent = cfg.default_res;
    tlSlider.value = Math.log10(cfg.params.timelapse); tlVal.textContent = `${cfg.params.timelapse}×`;
    for (const key of ['reveal', 'transition', 'hold']) {
      document.getElementById(`${key}-duration`).value = cfg.params[key];
    }
    setPropulsionModeUI(cfg.params.propulsion_mode || 'thruster');
    renderUploads();
    renderSavedDemos();
  } catch (e) {
    showError(e.message);
  }
  const rays = document.getElementById('warp-rays');
  for (let i = 0; i < 40; i++) {
    const ray = document.createElement('i');
    ray.style.setProperty('--angle', `${i * 137.508}deg`);
    ray.style.setProperty('--delay', `${-i * 0.13}s`);
    rays.append(ray);
  }
  requestAnimationFrame(frame);

  // Instant startup: if a pre-cached demo already exists in demos/, load it in < 0.5 s!
  if (cachedDemos.length > 0) {
    const preferred = cachedDemos.find((d) => d.source_kind === 'default_video')
      || cachedDemos.find((d) => d.propulsion_mode === currentPropulsionMode)
      || cachedDemos[0];
    await loadCachedDemo(preferred.id, true);
  } else {
    await generate();
  }
}
tlSlider.addEventListener('input', () => { tlVal.textContent = `${getTimelapse()}×`; });

// Top-bar workspace switcher & embedded HTML simulator video capture
const tabOrbit = document.getElementById('tab-orbit');
const tabSim = document.getElementById('tab-sim');
const appEl = document.getElementById('app');
const simView = document.getElementById('simulator-view');
const simToolbar = document.getElementById('sim-toolbar');
const simIframe = document.getElementById('sim-iframe');
const simFileInput = document.getElementById('sim-file-input');
const btnSimReload = document.getElementById('btn-sim-reload');
const btnSimRecord = document.getElementById('btn-sim-record');
const simRecordStatus = document.getElementById('sim-record-status');
const btnSimDownload = document.getElementById('btn-sim-download');

let simBlobUrl = null;
let simRecorder = null;
let simRecStream = null;
let simRecChunks = [];
let simRecTimer = null;
let simRecStart = 0;
let simDownloadUrl = null;

function setWorkspace(name) {
  const isSim = name === 'sim';
  tabOrbit.classList.toggle('active', !isSim);
  tabSim.classList.toggle('active', isSim);
  appEl.classList.toggle('hidden', isSim);
  simView.classList.toggle('hidden', !isSim);
  simToolbar.classList.toggle('hidden', !isSim);
  if (isSim) {
    player.setPlaying(false);
  }
}

tabOrbit.addEventListener('click', () => setWorkspace('orbit'));
tabSim.addEventListener('click', () => setWorkspace('sim'));

simFileInput.addEventListener('change', () => {
  const file = simFileInput.files?.[0];
  if (!file) return;
  if (simBlobUrl) URL.revokeObjectURL(simBlobUrl);
  simBlobUrl = URL.createObjectURL(file);
  simIframe.src = simBlobUrl;
  simRecordStatus.textContent = `Loaded ${file.name}`;
  simFileInput.value = '';
});

btnSimReload.addEventListener('click', () => {
  try {
    simIframe.contentWindow?.location.reload();
  } catch {
    simIframe.src = simIframe.src;
  }
});

function findLargestSimCanvas() {
  try {
    const doc = simIframe.contentDocument;
    if (!doc) return null;
    const canvases = [...doc.querySelectorAll('canvas')];
    let best = null;
    let bestArea = 0;
    for (const c of canvases) {
      const r = c.getBoundingClientRect();
      const area = r.width * r.height;
      if (area > bestArea && c.width > 0 && c.height > 0 && typeof c.captureStream === 'function') {
        best = c;
        bestArea = area;
      }
    }
    return best;
  } catch {
    return null;
  }
}

function pickRecorderMime() {
  const candidates = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];
  return candidates.find((m) => typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(m)) || '';
}

async function handoffSimVideo(blob, filename = 'simulator_capture.webm') {
  if (!blob || blob.size < 100) {
    simRecordStatus.textContent = 'Rendered video was empty.';
    return;
  }
  if (simDownloadUrl) URL.revokeObjectURL(simDownloadUrl);
  simDownloadUrl = URL.createObjectURL(blob);
  btnSimDownload.href = simDownloadUrl;
  btnSimDownload.download = filename;
  btnSimDownload.classList.remove('hidden');

  const videoFile = new File([blob], filename, { type: blob.type || 'video/webm' });
  for (const e of chosen) URL.revokeObjectURL(e.url);
  chosen.length = 0;
  chosenVideo = videoFile;
  chosenVideoIsSimulator = true;
  renderUploads();
  simRecordStatus.textContent = `Rendered ${(blob.size / 1024).toFixed(0)} KB · solving & caching…`;
  setWorkspace('orbit');
  await generate(false);
}

window.addEventListener('message', (ev) => {
  if (ev.data?.type === 'orbit-studio-video' && ev.data.blob instanceof Blob) {
    handoffSimVideo(ev.data.blob, ev.data.filename || 'orbit-studio-render.webm');
  }
});

async function startSimRecording() {
  const fps = Number(document.getElementById('video-fps')?.value || 30);
  let renderFn = null;
  try {
    if (typeof simIframe.contentWindow?.orbitStudioRender === 'function') {
      renderFn = simIframe.contentWindow.orbitStudioRender;
    }
  } catch {}
  if (renderFn) {
    btnSimRecord.disabled = true;
    btnSimRecord.classList.add('recording');
    btnSimRecord.textContent = 'Rendering…';
    try {
      const blob = await renderFn({
        fps,
        durationMs: 30000,
        holdMs: 1200,
        onProgress: (f, total) => {
          simRecordStatus.textContent = `Rendering · ${f} / ${total}`;
        },
      });
      await handoffSimVideo(blob, 'orbit-studio-render.webm');
    } finally {
      btnSimRecord.disabled = false;
      btnSimRecord.classList.remove('recording');
      btnSimRecord.textContent = '▶ Render & Illustrate in Orbit Pixels';
    }
    return;
  }

  const canvas = findLargestSimCanvas();
  let stream = null;
  if (canvas) {
    stream = canvas.captureStream(fps);
    simRecordStatus.textContent = 'Recording canvas · 0.0 s';
  } else if (navigator.mediaDevices?.getDisplayMedia) {
    simRecordStatus.textContent = 'Select this tab to record simulator…';
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: fps },
      audio: false,
      preferCurrentTab: true,
    });
  } else {
    simRecordStatus.textContent = 'No canvas found and screen capture unavailable.';
    return;
  }

  simRecStream = stream;
  simRecChunks = [];
  const mimeType = pickRecorderMime();
  simRecorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
  simRecorder.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) simRecChunks.push(ev.data);
  };
  simRecorder.onstop = async () => {
    clearInterval(simRecTimer);
    simRecTimer = null;
    if (simRecStream) {
      simRecStream.getTracks().forEach((tr) => tr.stop());
      simRecStream = null;
    }
    btnSimRecord.classList.remove('recording');
    btnSimRecord.textContent = '▶ Render & Illustrate in Orbit Pixels';
    const blob = new Blob(simRecChunks, { type: mimeType || 'video/webm' });
    simRecorder = null;
    await handoffSimVideo(blob, 'simulator_capture.webm');
  };

  simRecStart = performance.now();
  simRecorder.start(250);
  btnSimRecord.classList.add('recording');
  btnSimRecord.textContent = '■ Stop & Illustrate in Orbit Pixels';
  simRecTimer = setInterval(() => {
    const sec = ((performance.now() - simRecStart) / 1000).toFixed(1);
    simRecordStatus.textContent = `Recording · ${sec} s`;
  }, 100);
}

btnSimRecord.addEventListener('click', async () => {
  if (simRecorder && simRecorder.state === 'recording') {
    simRecorder.stop();
    return;
  }
  try {
    await startSimRecording();
  } catch (e) {
    simRecordStatus.textContent = `Capture cancelled: ${e.message}`;
  }
});

init();

/**
 * Main application controller for Real-Star Exoplanet Orbit Pixels:
 * - Upload + size check + Demo pair + Time-lapse & Star colour saturation controls
 * - Seamless perspective transition: Image -> ZoomingIn -> System3D -> ZoomingOut -> Image
 * - Live NASA star metadata cache & transit light-curve inspector
 */

import { evolvedState, clockAt, decodeResponse, dopplerStateAt, formatDopplerSpeed, timingReadout, TAU } from './kinematics.js';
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

let appData = null;
let catalogMeta = null;
let hasDefaultVideo = false;
let inspectedCell = null;
let viewState = 'image';
let anim = null;
let savedImageCam = null;
const starCache = new Map();

const player = new Player({ duration: 1.0 });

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

// Dynamic ordered uploads (multiple PNGs or a local video). Filenames are inserted as text, never as markup.
const VIDEO_RE = /\.(mp4|mov|webm|mkv|avi|m4v|gif)$/i;
const chosen = [];
let chosenVideo = null;
function renderUploads() {
  imageList.replaceChildren();
  if (chosenVideo) {
    const row = document.createElement('div'); row.className = 'image-row';
    const label = document.createElement('span');
    label.textContent = `🎬 ${chosenVideo.name} (local video)`;
    const b = document.createElement('button'); b.className = 'btn-small'; b.textContent = '×';
    b.title = 'Remove video'; b.setAttribute('aria-label', `Remove video: ${chosenVideo.name}`);
    b.onclick = () => { chosenVideo = null; renderUploads(); };
    row.append(label, b);
    imageList.append(row);
    btnSolve.textContent = 'Generate from video';
    return;
  }
  chosen.forEach((entry,i)=>{
    const row=document.createElement('div');row.className='image-row';
    const img=document.createElement('img');img.src=entry.url;img.alt=entry.file.name;
    const label=document.createElement('span');label.textContent=`${i+1}. ${entry.file.name}`;
    row.append(img,label);
    for(const [symbol,title,action] of [
      ['↑','Move image earlier',()=>{[chosen[i-1],chosen[i]]=[chosen[i],chosen[i-1]];}],
      ['↓','Move image later',()=>{[chosen[i+1],chosen[i]]=[chosen[i],chosen[i+1]];}],
      ['×','Remove image',()=>{URL.revokeObjectURL(entry.url);chosen.splice(i,1);}]
    ]) {
      const b=document.createElement('button');b.className='btn-small';b.textContent=symbol;
      b.title=title;b.setAttribute('aria-label',`${title}: ${entry.file.name}`);
      b.disabled=(symbol==='↑'&&i===0)||(symbol==='↓'&&i===chosen.length-1);
      b.onclick=()=>{action();renderUploads();};row.append(b);
    }
    imageList.append(row);
  });
  btnSolve.textContent = chosen.length
    ? `Generate ${chosen.length} image${chosen.length === 1 ? '' : 's'}`
    : (hasDefaultVideo ? 'Generate default video (output.mp4)' : 'Generate demo');
}
filesInput.addEventListener('change',()=>{
  uploadError.classList.add('hidden');
  for(const file of filesInput.files) {
    if(VIDEO_RE.test(file.name) || (file.type && file.type.startsWith('video/'))) {
      for (const e of chosen) URL.revokeObjectURL(e.url);
      chosen.length = 0;
      chosenVideo = file;
      break;
    }
    if(!/\.png$/i.test(file.name)) {showError('Please choose PNG images or a local video file (.mp4, .mov, .webm, .mkv, .gif).');continue;}
    chosenVideo = null;
    chosen.push({file,url:URL.createObjectURL(file)});
  }
  filesInput.value='';renderUploads();
});
resSlider.addEventListener('input',()=>{resVal.textContent=resSlider.value;});
resSlider.addEventListener('change',()=>generate());
function showError(message) {uploadError.textContent=message;uploadError.classList.remove('hidden');}
function setLoading(on,msg='Matching orbital phases within Kepler timing bounds…') {
  loadingText.textContent=msg;loadingOverlay.classList.toggle('hidden',!on);
  btnDemo.disabled=on;btnSolve.disabled=on;resSlider.disabled=on;
}
function formOptions() {
  const fd=new FormData();fd.append('res',resSlider.value);fd.append('timelapse',String(getTimelapse()));
  for(const key of ['reveal','transition','hold']) fd.append(key,document.getElementById(`${key}-duration`).value);
  const fpsEl = document.getElementById('video-fps');
  if (fpsEl) fd.append('video_fps', fpsEl.value);
  return fd;
}
function applySolved(json) {
  viewState='image';anim=null;savedImageCam=null;threeContainer.classList.remove('visible');
  threeContainer.classList.add('hidden');hud3d.classList.add('hidden');imageView.interactive=true;
  modePill.textContent='Image View · click any pixel to zoom into 3D';
  appData=decodeResponse(json);imageView.setData(appData);
  player.setTimeline(appData);
  renderStats(appData.report);
  inspectedCell=[Math.floor(appData.shape[1]/2),Math.floor(appData.shape[0]/2)];
  fetchStarInfo(appData.starIdx[inspectedCell[1]*appData.shape[1]+inspectedCell[0]]);
  for (const link of document.querySelectorAll('.timing-source')) link.href=appData.fit_source;
  chartCache=null;
  sequenceList.replaceChildren();
  appData.images.forEach((bytes,k)=>{
    const j = appData.thumbnailIndices[k] ?? k;
    const [H,W]=appData.shape,canvas=document.createElement('canvas');canvas.width=W;canvas.height=H;
    const ctx=canvas.getContext('2d'),im=ctx.createImageData(W,H);
    for(let i=0;i<W*H;i++) {im.data.set(bytes.subarray(i*3,i*3+3),i*4);im.data[i*4+3]=255;}
    ctx.putImageData(im,0,0);
    const b=document.createElement('button');b.className='sequence-frame';
    b.dataset.frame=String(j);
    b.title=`Seek to frame ${j+1}`;b.append(canvas,document.createTextNode(`${j+1}`));
    b.onclick=()=>{player.setPlaying(false);player.setTime(appData.report.formation_times[j]);};
    sequenceList.append(b);
  });
  player.setTime(0);player.setPlaying(true);
}
function renderStats(r) {
  const direct=appData.directFit.reduce((total,flag)=>total+flag,0);
  const rows=[['NASA catalogue',`${catalogMeta?.star_count.toLocaleString()} stars`],
    ['Grid',`${r.shape[1]} × ${r.shape[0]}`],['Unique real hosts',r.unique_stars],
    ['Timing sources',`${direct} actual · ${r.total_pixels-direct} analogue pixels`],
    ['Images',r.image_count],['Real periods',`${r.period_min_days.toFixed(2)}–${r.period_max_days.toFixed(1)} d`],
    ['Normal time-lapse',`${r.timelapse}×`],['Solve',`${r.solve_seconds.toFixed(2)} s`],
    ['Max transmission error',r.errors.reduce((a,e)=>Math.max(a,e.max),0).toExponential(2)]];
  statsGrid.replaceChildren();
  for(const [key,value] of rows){const a=document.createElement('div'),b=document.createElement('div');a.className='k';b.className='v';a.textContent=key;b.textContent=value;statsGrid.append(a,b);}
}
let fallbackNote='';
async function generate(demo=false) {
  uploadError.classList.add('hidden');
  const useDefaultVideo = !demo && chosen.length === 0 && !chosenVideo && hasDefaultVideo;
  const useDemo = demo || (chosen.length === 0 && !chosenVideo && !hasDefaultVideo);
  setLoading(true, (chosenVideo || useDefaultVideo) && !useDemo ? 'Extracting video frames & solving orbits…' : 'Matching orbital phases within Kepler timing bounds…');
  try {
    const fd=formOptions();
    let endpoint = '/api/solve';
    if(useDemo) {
      endpoint = '/api/solve-demo';
      fd.append('count',document.getElementById('demo-count').value);
    } else if(chosenVideo || useDefaultVideo) {
      endpoint = '/api/solve-video';
      if (chosenVideo) fd.append('video', chosenVideo);
    } else {
      chosen.forEach(e=>fd.append('images',e.file));
    }
    const response=await fetch(endpoint,{method:'POST',body:fd});
    const json=await response.json();
    if(!response.ok)throw new Error(typeof json.detail==='string'?json.detail:JSON.stringify(json.detail));
    if(json.saved_video_path && simRecordStatus) {
      simRecordStatus.textContent = `Saved: ${json.saved_video_path}`;
    }
    applySolved(json);
  } catch(e) {
    showError(e.message);
    // The bundled default video needs ffmpeg. If it cannot be decoded, fall back to the built-in demo pair instead of leaving an empty canvas.
    if (useDefaultVideo) {hasDefaultVideo=false;fallbackNote=e.message;}
  } finally {setLoading(false);}
  if (fallbackNote) {
    const why=fallbackNote;fallbackNote='';
    renderUploads();
    await generate(true);
    showError(`Default video unavailable (${why}). Showing the built-in demo instead.`);
  }
}
btnSolve.addEventListener('click',()=>generate());
btnDemo.addEventListener('click',()=>generate(true));

let chartCache=null;
function drawInspector(t) {
  if(!appData||!inspectedCell)return;
  const [col,row]=inspectedCell,idx=row*appData.shape[1]+col;
  // size the chart in device pixels so lines and the label stay sharp at any layout size
  const dpr=Math.min(2,window.devicePixelRatio||1),cw=Math.round(deltaChart.clientWidth*dpr),ch=Math.round(deltaChart.clientHeight*dpr);
  if(cw>8&&ch>8&&(deltaChart.width!==cw||deltaChart.height!==ch)){deltaChart.width=cw;deltaChart.height=ch;}
  const ctx=deltaChart.getContext('2d'),W=deltaChart.width,H=deltaChart.height;
  if(!chartCache||chartCache.idx!==idx) {
    const times=[0];
    const segStep=appData.timeline.length>40?1:12;
    for(const seg of appData.timeline)for(let j=0;j<=segStep;j++)times.push(seg.start+(seg.end-seg.start)*j/segStep);
    const values=times.map(ts=>(evolvedState(appData,ts,idx).omega/appData.epochs[0].omega[idx]-1)*100);
    const bound=values.reduce((a,v)=>Math.max(a,Math.abs(v)),.0001)*1.15;
    chartCache={idx,times,values,bound};
  }
  const toX=ts=>ts/appData.report.duration*W,toY=v=>H*.5-v/chartCache.bound*H*.4;
  ctx.clearRect(0,0,W,H);ctx.lineWidth=dpr;ctx.strokeStyle='rgba(157,176,255,.28)';
  const fts=appData.report.formation_times;
  const ftStep=Math.max(1,Math.ceil(fts.length/24));
  for(let k=0;k<fts.length;k+=ftStep){const time=fts[k];ctx.beginPath();ctx.moveTo(toX(time),0);ctx.lineTo(toX(time),H);ctx.stroke();}
  ctx.strokeStyle='#9db0ff';ctx.lineWidth=1.5*dpr;ctx.beginPath();
  chartCache.times.forEach((time,j)=>{const x=toX(time),y=toY(chartCache.values[j]);j?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();
  ctx.strokeStyle='#fff';ctx.lineWidth=dpr;ctx.beginPath();ctx.moveTo(toX(t),0);ctx.lineTo(toX(t),H);ctx.stroke();
  ctx.fillStyle='rgba(226,232,255,.5)';ctx.font=`${Math.round(12.5*dpr)}px Inter, system-ui, sans-serif`;ctx.fillText(`±${chartCache.bound.toFixed(5)}% ω`,6*dpr,H-6*dpr);
  const st=evolvedState(appData,t,idx),initial=appData.epochs[0].omega[idx];
  const doppler=dopplerStateAt(appData,t,idx);
  const info=starCache.get(`${appData.starIdx[idx]}_${appData.params.timelapse}`);
  inspCoord.textContent=`(${col}, ${row})`;
  inspReadout.textContent=`${info?.name||'NASA host #'+appData.starIdx[idx]} · ${info?.planets[appData.planetLocal[idx]].name||'Loading planet…'} · ${st.years.toFixed(3)} yr elapsed · ${st.turns.toLocaleString()} revolutions`;
  planetTable.textContent=`NASA catalogue P: ${(TAU/appData.catalogOmega[idx]*365.25).toFixed(5)} d
Birth → current P: ${(TAU/initial*365.25).toFixed(5)} → ${(TAU/st.omega*365.25).toFixed(5)} d
ω: ${initial.toFixed(5)} → ${st.omega.toFixed(5)} rad/yr
Δω: ${((st.omega/initial-1)*100).toFixed(6)}%
a: ${appData.physicalRadius[idx].toFixed(6)} → ${st.physicalRadius.toFixed(6)} R★
Optical radius: ${appData.R0[idx].toFixed(6)} → ${st.aRs.toFixed(6)}
θ: ${st.theta.toFixed(6)} rad
Rel. speed (cam–star): ${formatDopplerSpeed(doppler)}
T★ rest → obs: ${Math.round(doppler.teffRest)} → ${Math.round(doppler.teffObs)} K
${timingReadout(appData,st,idx)}`;
}
function updateEvolution(t) {
  if(!appData)return;
  const c=clockAt(appData,t),s=c.segment,e=c.epoch,j=s.image;
  const segDur = s.end - s.start;
  const totalImages = appData.report.image_count;
  const videoMode = segDur < 0.25 && totalImages > 2 && s.kind !== 'sync' && s.kind !== 'hold';
  const warp = s.kind === 'migration' && !videoMode;
  document.getElementById('viewport-wrap').classList.remove('migrating');
  document.getElementById('viewport-wrap').classList.toggle('time-paused',!player.playing);
  document.getElementById('epoch-progress').style.width='0%';
  evolution.textContent=s.kind==='sync'?'All systems in sync':
    videoMode?`Video playback · frame ${j+1} / ${totalImages}`:
    warp?`Fast-forwarding ${Math.round(e.duration_years).toLocaleString()} years`:
    s.kind==='hold'?`Image ${j+1} formed`:`Image ${j+1} is emerging`;
  const periodDelta=warp?100*Math.expm1(-e.q.reduce((a,b)=>Math.abs(b)>Math.abs(a)?b:a,0)*c.u):0;
  const radiusDelta=warp?100*Math.expm1(-2/3*e.q.reduce((a,b)=>Math.abs(b)>Math.abs(a)?b:a,0)*c.u):0;
  evolutionDetail.textContent=s.kind==='sync'?'Paused at t = 0 · all planetary systems synchronised at phase 0':
    videoMode?`Accelerated to ${appData.params.video_fps} fps · orbital eclipses & Doppler shifts`:
    warp?`Frequencies evolving within Kepler timing bounds · ${Math.round(e.duration_years*c.u).toLocaleString()} yr this transition · image ${j} → ${j+1} · ΔP up to ${Math.abs(periodDelta).toFixed(5)}% · Δa up to ${Math.abs(radiusDelta).toFixed(5)}%`:
    s.kind==='hold'?`Common clock paused · ${j+1<totalImages?`next: image ${j+2}`:'sequence complete'}`:
    `${j ? 'Resuming normal playback' : 'Normal playback'} · constant orbital periods · image ${j+1} of ${totalImages}`;
  const rate = player.playing ? c.speed * player.speed : 0;
  evolutionTime.textContent=`${c.years.toLocaleString(undefined,{maximumFractionDigits:2})} years elapsed · ${formatRate(rate)} yr/s`;
  document.getElementById('epoch-progress').style.width=`${warp?c.u*100:0}%`;
  sequenceList.querySelectorAll('button').forEach((b)=>b.classList.toggle('active',Number(b.dataset.frame)===j));
}

function formatRate(rate) {
  if (!Number.isFinite(rate) || rate === 0) return '0';
  const abs = Math.abs(rate);
  if (abs >= 0.01) return rate.toLocaleString(undefined, { maximumFractionDigits: 2 });
  const digits = Math.min(12, Math.max(2, -Math.floor(Math.log10(abs)) + 2));
  return rate.toFixed(digits);
}

function formatRealDate(baseYear, tSec, timelapse) {
  const baseMs = Date.UTC(baseYear, 5, 15, 0, 0, 0); // June 15 of observation year
  const d = new Date(baseMs + tSec * timelapse * 1000);
  if(!Number.isFinite(d.getTime()))return `${Math.floor(baseYear+tSec*timelapse/(365.25*86400)).toLocaleString()} · model year`;
  const iso = d.toISOString(); // YYYY-MM-DDTHH:MM:SS.sssZ
  return iso.split('.')[0].replace('T',' ')+' UTC';
}

let lastFrame = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  player.tick(dt);
  stepTransition(now);

  // One illustrative calendar origin for every view of the common clock.
  if (appData) {
    const clock=clockAt(appData,player.t);
    const dateStr = formatRealDate(2026, clock.years*365.25*86400, 1);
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
  setLoading(true);
  try {
    const cfg=await(await fetch('/api/config')).json();catalogMeta=cfg.catalog;
    hasDefaultVideo=Boolean(cfg.has_default_video);
    resSlider.value=cfg.default_res;resVal.textContent=cfg.default_res;
    tlSlider.value=Math.log10(cfg.params.timelapse);tlVal.textContent=`${cfg.params.timelapse}×`;
    for(const key of ['reveal','transition','hold'])document.getElementById(`${key}-duration`).value=cfg.params[key];
    renderUploads();
  }catch(e){showError(e.message);}
  const rays=document.getElementById('warp-rays');
  for(let i=0;i<40;i++){const ray=document.createElement('i');ray.style.setProperty('--angle',`${i*137.508}deg`);ray.style.setProperty('--delay',`${-i*.13}s`);rays.append(ray);}
  requestAnimationFrame(frame);await generate();
}
tlSlider.addEventListener('input',()=>{tlVal.textContent=`${getTimelapse()}×`;});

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
  renderUploads();
  simRecordStatus.textContent = `Rendered ${(blob.size / 1024).toFixed(0)} KB · sending to Orbit Pixels…`;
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
  // Prefer Orbit Studio's deterministic frame-by-frame renderer when available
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
        holdMs: 450,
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

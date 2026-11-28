/**
 * Three.js 3D single-system view:
 * Renders one pixel's sun and three coloured glass planets (!R, !G, !B) in
 * their concentric Kepler-like orbit lanes, with live 2D edge-on inset and
 * smooth transition to/from the 2D Image View.
 */

import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import { planetState } from './kinematics.js';

const PLANET_META = [
  { name: '!R', hex: 0x00e5ff, css: '#00e5ff', trans: [0, 1, 1] },
  { name: '!G', hex: 0xff3df0, css: '#ff3df0', trans: [1, 0, 1] },
  { name: '!B', hex: 0xffe600, css: '#ffe600', trans: [1, 1, 0] },
];

const EDGE_FOV = 8.0;
const ORBIT_FOV = 42.0;

function makeGlowTexture() {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(64, 64, 4, 64, 64, 64);
  g.addColorStop(0, 'rgba(255,255,255,1)');
  g.addColorStop(0.35, 'rgba(220,235,255,0.45)');
  g.addColorStop(1, 'rgba(10,16,48,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

function makeOrbitRing(colorHex) {
  const segs = 128;
  const pts = [];
  for (let i = 0; i <= segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.sin(a), 0, Math.cos(a)));
  }
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = new THREE.LineBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity: 0.45,
  });
  return new THREE.Line(geo, mat);
}

export class SystemView3D {
  constructor(container, { onRequestExit }) {
    this.container = container;
    this.onRequestExit = onRequestExit;
    this.insetCanvas = document.getElementById('inset-canvas');
    this.insetCtx = this.insetCanvas.getContext('2d');
    this.metricsEl = document.getElementById('hud-3d-metrics');
    this.titleEl = document.getElementById('hud-3d-title');

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0a1030);

    this.camera = new THREE.PerspectiveCamera(ORBIT_FOV, 1, 0.1, 200);
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 55;
    this.controls.target.set(0, 0, 0);

    this._buildScene();
    this._bindExitClick();

    this.data = null;
    this.cell = [0, 0];
    this.c1 = [0, 0, 0];
    this.c2 = [0, 0, 0];
  }

  _buildScene() {
    // Lights
    const sunLight = new THREE.PointLight(0xffffff, 4.5, 100, 0.5);
    this.scene.add(sunLight);
    this.scene.add(new THREE.AmbientLight(0x3a4d8f, 0.9));

    // Faint starfield
    const starGeo = new THREE.BufferGeometry();
    const starPos = new Float32Array(600 * 3);
    for (let i = 0; i < 600; i++) {
      const th = Math.random() * Math.PI * 2;
      const ph = Math.acos(2 * Math.random() - 1);
      const r = 60 + Math.random() * 40;
      starPos[i * 3 + 0] = r * Math.sin(ph) * Math.cos(th);
      starPos[i * 3 + 1] = r * Math.cos(ph);
      starPos[i * 3 + 2] = r * Math.sin(ph) * Math.sin(th);
    }
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    this.scene.add(new THREE.Points(
      starGeo,
      new THREE.PointsMaterial({ color: 0xb8ccff, size: 0.25, transparent: true, opacity: 0.6 }),
    ));

    // Sun (radius 1)
    const sunMesh = new THREE.Mesh(
      new THREE.SphereGeometry(1.0, 48, 32),
      new THREE.MeshBasicMaterial({ color: 0xffffff }),
    );
    this.scene.add(sunMesh);

    const glow = new THREE.Sprite(
      new THREE.SpriteMaterial({
        map: makeGlowTexture(),
        color: 0xdbe9ff,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    glow.scale.set(3.4, 3.4, 1);
    this.scene.add(glow);

    // 2x2 pixel square frame inscribed around the sun
    const sqPts = [
      new THREE.Vector3(-1, -1, 0), new THREE.Vector3(1, -1, 0),
      new THREE.Vector3(1, 1, 0), new THREE.Vector3(-1, 1, 0),
      new THREE.Vector3(-1, -1, 0),
    ];
    this.pixelFrame = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(sqPts),
      new THREE.LineBasicMaterial({ color: 0x4cc9f0, transparent: true, opacity: 0.45 }),
    );
    this.scene.add(this.pixelFrame);

    // Viewer line-of-sight arrow along +Z
    this.losArrow = new THREE.ArrowHelper(
      new THREE.Vector3(0, 0, 1),
      new THREE.Vector3(0, 0, 1.3),
      11.0,
      0x4cc9f0,
      0.8,
      0.45,
    );
    this.scene.add(this.losArrow);

    // 3 Glass planets + dynamic orbit rings
    this.planets = [];
    this.rings = [];
    for (let k = 0; k < 3; k++) {
      const m = PLANET_META[k];
      const mat = new THREE.MeshPhysicalMaterial({
        color: m.hex,
        emissive: m.hex,
        emissiveIntensity: 0.14,
        transparent: true,
        opacity: 0.72,
        transmission: 0.65,
        roughness: 0.15,
        metalness: 0.0,
        ior: 1.45,
        clearcoat: 1.0,
        clearcoatRoughness: 0.1,
      });
      const mesh = new THREE.Mesh(new THREE.SphereGeometry(1.0, 40, 28), mat);
      this.scene.add(mesh);
      this.planets.push(mesh);

      const ring = makeOrbitRing(m.hex);
      this.scene.add(ring);
      this.rings.push(ring);
    }
  }

  _bindExitClick() {
    let down = null;
    const el = this.renderer.domElement;
    el.addEventListener('pointerdown', (e) => {
      down = { x: e.clientX, y: e.clientY };
    });
    el.addEventListener('pointerup', (e) => {
      if (!down) return;
      const dist = Math.hypot(e.clientX - down.x, e.clientY - down.y);
      down = null;
      if (dist < 5) {
        this.onRequestExit?.();
      }
    });
  }

  setCell(data, col, row) {
    this.data = data;
    this.cell = [col, row];
    const [H, W] = data.shape;
    const idx = (row * W + col) * 3;
    this.c1 = [data.c1[idx], data.c1[idx + 1], data.c1[idx + 2]];
    this.c2 = [data.c2[idx], data.c2[idx + 1], data.c2[idx + 2]];
    this.titleEl.textContent = `Pixel (${col}, ${row})`;

    const rp = data.params.rp;
    for (let k = 0; k < 3; k++) {
      this.planets[k].scale.setScalar(rp);
    }
    const maxR = Math.max(...data.R0) * 1.15;
    this.losArrow.setLength(maxR + 2.0, 0.85, 0.45);
  }

  edgeOnDistance() {
    // Distance along +Z where the 2x2 pixel square matches the viewport height (or width) at EDGE_FOV
    const aspect = Math.max(0.1, this.container.clientWidth / Math.max(1, this.container.clientHeight));
    const halfH = aspect >= 1 ? 1.0 : 1.0 / aspect;
    return halfH / Math.tan((EDGE_FOV * Math.PI) / 360);
  }

  defaultOrbitPose() {
    const maxR = this.data ? Math.max(...this.data.R0) : 9.0;
    const dist = maxR * 2.55;
    const elev = 0.56; // ~32 deg
    const azim = 0.35;
    return {
      pos: new THREE.Vector3(
        dist * Math.cos(elev) * Math.sin(azim),
        dist * Math.sin(elev),
        dist * Math.cos(elev) * Math.cos(azim),
      ),
      fov: ORBIT_FOV,
    };
  }

  edgeOnPose() {
    return {
      pos: new THREE.Vector3(0, 0, Math.max(this.edgeOnDistance(), 12.0)),
      fov: EDGE_FOV,
    };
  }

  capturePose() {
    return {
      pos: this.camera.position.clone(),
      fov: this.camera.fov,
    };
  }

  applyPose(from, to, u) {
    // Smooth cubic ease-in-out
    const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
    this.camera.position.lerpVectors(from.pos, to.pos, e);
    this.camera.fov = from.fov + (to.fov - from.fov) * e;
    this.camera.lookAt(0, 0, 0);
    this.camera.updateProjectionMatrix();
    this.controls.target.set(0, 0, 0);
    // Fade in rings and arrow smoothly after leaving edge-on
    const show3d = Math.min(1, Math.max(0, (e - 0.08) / 0.5));
    for (const r of this.rings) r.material.opacity = 0.48 * show3d;
    this.losArrow.visible = show3d > 0.1;
    this.pixelFrame.material.opacity = 0.45 * show3d;
  }

  setInteractive(enabled) {
    this.controls.enabled = enabled;
    if (enabled) {
      for (const r of this.rings) r.material.opacity = 0.48;
      this.losArrow.visible = true;
      this.pixelFrame.material.opacity = 0.45;
    }
  }

  resize() {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  render(t) {
    if (!this.data) return;
    this.resize();
    const p = this.data.params;
    const st = planetState(t, this.c1, this.c2, this.data.R0, p.v0, p.ramp, p.t1);

    for (let k = 0; k < 3; k++) {
      this.planets[k].position.set(st.x[k], 0, st.Z[k]);
      this.rings[k].scale.setScalar(st.R[k]);
    }

    if (this.controls.enabled) {
      this.controls.update();
    }
    this.renderer.render(this.scene, this.camera);
    this._renderInset(st);
    this._updateMetrics(st);
  }

  _updateMetrics(st) {
    const tol = this.data.report.tol;
    const lines = PLANET_META.map((m, k) => {
      const sign = st.delta[k] >= 0 ? '+' : '';
      const pct = tol > 1e-9 ? Math.round((Math.abs(st.delta[k]) / tol) * 100) : 0;
      return `<div style="color:${m.css}">${m.name}: δ=${sign}${st.delta[k].toFixed(4)} (${pct}% tol) · R=${st.R[k].toFixed(2)}</div>`;
    });
    this.metricsEl.innerHTML = lines.join('');
  }

  _renderInset(st) {
    const ctx = this.insetCtx;
    const N = this.insetCanvas.width;
    const img = ctx.createImageData(N, N);
    const d = img.data;
    const p = this.data.params;
    const rp = p.rp;
    const rp2 = rp * rp;
    const bg = p.bg_linear;
    const alb = p.albedo;

    const ph = st.theta.map((th) => {
      const h = (1 - Math.cos(th)) * 0.5;
      return h * h * h;
    });
    const ord = [0, 1, 2].sort((a, b) => st.Z[a] - st.Z[b]);
    const linToSrgb = (c) => {
      c = Math.max(0, Math.min(1, c));
      return c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
    };

    for (let iy = 0; iy < N; iy++) {
      const py = 1.0 - ((iy + 0.5) / N) * 2.0;
      for (let ix = 0; ix < N; ix++) {
        const px = ((ix + 0.5) / N) * 2.0 - 1.0;
        const inSun = px * px + py * py < 1.0;
        let r = inSun ? 1 : bg[0];
        let g = inSun ? 1 : bg[1];
        let b = inSun ? 1 : bg[2];

        for (let o = 0; o < 3; o++) {
          const k = ord[o];
          const dx = px - st.x[k];
          if (dx * dx + py * py < rp2) {
            if (!(st.Z[k] < 0 && inSun)) {
              const tk = PLANET_META[k].trans;
              const u = Math.max(-1, Math.min(1, dx / rp));
              const gs = 0.5 - (0.5 * u * st.x[k]) / (Math.abs(st.x[k]) + 0.3);
              const gl = alb * ph[k] * gs;
              r = r * tk[0] + gl * tk[0];
              g = g * tk[1] + gl * tk[1];
              b = b * tk[2] + gl * tk[2];
            }
          }
        }
        const off = (iy * N + ix) * 4;
        d[off] = Math.round(linToSrgb(r) * 255);
        d[off + 1] = Math.round(linToSrgb(g) * 255);
        d[off + 2] = Math.round(linToSrgb(b) * 255);
        d[off + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }
}

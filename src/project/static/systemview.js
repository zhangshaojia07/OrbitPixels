/**
 * Three.js 3D Real-Star Planetary System View:
 * - Seamless PerspectiveCamera handoff from the 2D solar-eclipse pixel view
 *   at (0, 0, z_cam, fov = 2*atan(1/z_cam)) out to full 3D orbital view.
 * - Procedural limb-darkened granulated star + corona glow.
 * - True-scale primary exoplanet AND all real sibling exoplanets of that star,
 *   with procedural rocky/ice/gas surfaces, pitch-black night sides, orbit rings,
 *   and subtle target reticles so tiny real planets stay easy to spot.
 */

import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import { evolvedState, dopplerStateAt, formatDopplerSpeed, timingReadout, TAU } from './kinematics.js';

const ORBIT_FOV = 42.0;

const STAR_VERT = `
varying vec3 vNormalObj;
varying vec3 vNormalView;
varying vec3 vViewDir;
void main() {
  vNormalObj = normalize(normal);
  vNormalView = normalize(normalMatrix * normal);
  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  vViewDir = normalize(-mvPos.xyz);
  gl_Position = projectionMatrix * mvPos;
}
`;

const STAR_FRAG = `
uniform vec3 uColor;
uniform float uTime;
uniform float uSeed;
varying vec3 vNormalObj;
varying vec3 vNormalView;
varying vec3 vViewDir;

float hash3(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}
float noise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash3(i+vec3(0,0,0)), hash3(i+vec3(1,0,0)), f.x),
        mix(hash3(i+vec3(0,1,0)), hash3(i+vec3(1,1,0)), f.x), f.y),
    mix(mix(hash3(i+vec3(0,0,1)), hash3(i+vec3(1,0,1)), f.x),
        mix(hash3(i+vec3(0,1,1)), hash3(i+vec3(1,1,1)), f.x), f.y),
    f.z
  );
}
float fbm(vec3 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 3; i++) {
    v += a * noise3(p);
    p = p * 2.07 + vec3(1.7, 3.1, 2.3);
    a *= 0.5;
  }
  return v;
}

void main() {
  vec3 n = normalize(vNormalObj);
  float mu = clamp(dot(normalize(vNormalView), normalize(vViewDir)), 0.0, 1.0);
  float om = 1.0 - mu;

  // Keep star photosphere bright and gently tinted (no artificial chroma boost)
  vec3 vivid = mix(uColor, vec3(1.0), 0.30);

  // Subtle limb deepening + incandescent chromospheric rim (illustration style)
  float limb = 1.0 - 0.18 * om - 0.12 * om * om;

  // Fine-grained boiling convective granulation across the full photosphere
  vec3 drift = vec3(uSeed * 23.0, uTime * 0.055, uSeed * 11.0);
  vec3 w = vec3(
    noise3(n * 5.5 + drift),
    noise3(n * 5.5 + drift + vec3(5.2, 1.3, 2.8)),
    noise3(n * 5.5 + drift + vec3(2.1, 6.7, 4.4))
  );
  vec3 p = n + (w - 0.5) * 0.09;

  float g1 = noise3(p * 24.0 + drift * 0.6);
  float g2 = noise3(p * 52.0 - drift * 1.1);
  float g3 = noise3(p * 96.0 + vec3(0.0, uTime * 0.16, 0.0));
  float gran = g1 * 0.30 + g2 * 0.45 + g3 * 0.25;

  float ridge = 1.0 - abs(noise3(p * 32.0 + drift * 0.85) * 2.0 - 1.0);
  float cellFill = smoothstep(0.24, 0.76, gran);
  float brightCaps = smoothstep(0.62, 0.88, g2 * 0.6 + g3 * 0.4);
  float hotNetwork = pow(clamp(ridge, 0.0, 1.0), 3.2) * smoothstep(0.42, 0.80, g1);
  float macro = 0.84 + 0.16 * fbm(n * 3.2 + drift * 0.25);

  vec3 darkCol = pow(max(vivid, vec3(0.002)), vec3(1.55)) * 0.32;
  vec3 midCol = vivid * 0.94;
  vec3 hotCol = mix(vivid, vec3(1.0), 0.78);
  vec3 sparkCol = mix(vivid, vec3(1.0), 0.94);

  vec3 surf = mix(darkCol, midCol, cellFill);
  surf = mix(surf, hotCol, clamp(brightCaps * 0.80 + hotNetwork * 0.88, 0.0, 1.0));
  surf = mix(surf, sparkCol, smoothstep(0.78, 0.95, g3 * 0.55 + g2 * 0.45) * 0.58);
  surf *= macro;

  // Crisp glowing chromospheric rim right at the limb
  float rim = pow(om, 2.8) * 0.56 + pow(om, 7.0) * 0.42;
  vec3 col = clamp(surf * limb + mix(vivid, vec3(1.0), 0.52) * rim, 0.0, 1.0);
  // Linear -> sRGB
  col = pow(col, vec3(1.0 / 2.2));
  gl_FragColor = vec4(col, 1.0);
}
`;

const CORONA_VERT = `
varying vec2 vPos;
void main() {
  vPos = position.xy;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const CORONA_FRAG = `
uniform vec3 uColor;
uniform float uTime;
uniform float uSeed;
varying vec2 vPos;

float hash3(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}
float noise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash3(i+vec3(0,0,0)), hash3(i+vec3(1,0,0)), f.x),
        mix(hash3(i+vec3(0,1,0)), hash3(i+vec3(1,1,0)), f.x), f.y),
    mix(mix(hash3(i+vec3(0,0,1)), hash3(i+vec3(1,0,1)), f.x),
        mix(hash3(i+vec3(0,1,1)), hash3(i+vec3(1,1,1)), f.x), f.y),
    f.z
  );
}
float fbm(vec3 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 3; i++) {
    v += a * noise3(p);
    p = p * 2.07 + vec3(1.7, 3.1, 2.3);
    a *= 0.5;
  }
  return v;
}

void main() {
  float r = length(vPos);
  if (r > 4.7) discard;
  float d = max(r - 0.985, 0.0);
  float ang = atan(vPos.y, vPos.x);

  vec3 vivid = mix(uColor, vec3(1.0), 0.30);

  // Subtle spiral sweep for coronal helmet streamers & magnetic field rays
  float swirl = ang + d * 0.16;
  vec2 sDir = vec2(cos(swirl), sin(swirl));
  vec2 rDir = vec2(cos(ang), sin(ang));

  float rays = fbm(vec3(sDir * 4.2, uSeed * 19.0 + r * 1.1 - uTime * 0.42));
  float fineRays = noise3(vec3(sDir * 13.0, uSeed * 37.0 + r * 2.6 - uTime * 0.92));
  // Arching solar prominences & limb flares licking off the chromosphere
  float promNoise = noise3(vec3(rDir * 8.5, uSeed * 13.0 + uTime * 0.30));
  float promArch = pow(max(promNoise, 0.0), 2.5) * exp(-d * 4.8);

  float innerHalo = exp(-d * 9.2) * (0.76 + 0.32 * promNoise);
  float streamers = exp(-d * 1.45) * (0.12 + 0.42 * pow(max(rays, 0.0), 1.55)) * (0.55 + 0.80 * fineRays);
  float outerBloom = exp(-d * 0.82) * 0.16;
  float edgeFade = smoothstep(4.7, 2.4, r);

  float intensity = (innerHalo + promArch * 0.68 + streamers + outerBloom) * edgeFade;
  vec3 hotCol = mix(vivid, vec3(1.0), exp(-d * 8.5) * 0.65);
  vec3 col = pow(clamp(hotCol * intensity, 0.0, 1.0), vec3(1.0 / 2.2));
  gl_FragColor = vec4(col, clamp(intensity, 0.0, 1.0));
}
`;

const PLANET_VERT = `
varying vec3 vNormalObj;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;
void main() {
  vNormalObj = normalize(normal);
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const PLANET_FRAG = `
uniform vec3 uStarColor;
uniform float uPtype;
uniform float uTeqNorm;
uniform float uSeed;
varying vec3 vNormalObj;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;

float hash3(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}
float noise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash3(i+vec3(0,0,0)), hash3(i+vec3(1,0,0)), f.x),
        mix(hash3(i+vec3(0,1,0)), hash3(i+vec3(1,1,0)), f.x), f.y),
    mix(mix(hash3(i+vec3(0,0,1)), hash3(i+vec3(1,0,1)), f.x),
        mix(hash3(i+vec3(0,1,1)), hash3(i+vec3(1,1,1)), f.x), f.y),
    f.z
  );
}
float fbm(vec3 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 3; i++) {
    v += a * noise3(p);
    p = p * 2.07 + vec3(1.7, 3.1, 2.3);
    a *= 0.5;
  }
  return v;
}

void main() {
  vec3 n = normalize(vWorldNormal);
  vec3 nObj = normalize(vNormalObj);
  vec3 toStar = normalize(-vWorldPos);
  vec3 viewDir = normalize(cameraPosition - vWorldPos);
  float ndotl = max(dot(n, toStar), 0.0);

  vec3 col = vec3(0.0); // pitch-black night side (darker than dark-blue space!)
  if (ndotl > 0.001) {
    vec3 albedo;
    if (uPtype < 0.5) {
      float h = fbm(nObj * 4.5 + uSeed * 17.0);
      albedo = mix(vec3(0.28, 0.24, 0.20), vec3(0.58, 0.50, 0.42), h);
    } else if (uPtype < 1.5) {
      float band = 0.5 + 0.5 * sin(nObj.y * 10.0 + fbm(nObj * 3.0 + uSeed * 13.0) * 2.5);
      albedo = mix(vec3(0.18, 0.42, 0.65), vec3(0.45, 0.72, 0.88), band);
    } else {
      float band = 0.5 + 0.5 * sin(nObj.y * 14.0 + fbm(nObj * 3.5 + uSeed * 19.0) * 3.2);
      albedo = mix(vec3(0.52, 0.34, 0.20), vec3(0.84, 0.72, 0.54), band);
    }
    col += albedo * uStarColor * (ndotl * 1.15);
  }
  if (uPtype < 0.5 && uTeqNorm > 0.55) {
    float crack = smoothstep(0.68, 0.82, fbm(nObj * 6.0 + uSeed * 29.0));
    col += vec3(0.85, 0.20, 0.03) * crack * (uTeqNorm - 0.55) * 0.45;
  }
  if (uPtype >= 0.5) {
    float rim = pow(1.0 - max(dot(n, viewDir), 0.0), 4.5);
    float backlit = smoothstep(0.0, 0.6, max(dot(-viewDir, toStar), 0.0));
    col += uStarColor * rim * backlit * 0.42;
  }
  col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
  gl_FragColor = vec4(col, 1.0);
}
`;

function makeOrbitRing(radius, colorHex, opacity = 0.42) {
  const segs = 160;
  const pts = [];
  for (let i = 0; i <= segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.sin(a) * radius, 0, Math.cos(a) * radius));
  }
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity });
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
    this.scene.background = new THREE.Color(0x050817);

    this.camera = new THREE.PerspectiveCamera(ORBIT_FOV, 1, 0.001, 5000);
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0, 0, 0);

    this.dynamicGroup = new THREE.Group();
    this.scene.add(this.dynamicGroup);

    this._buildStaticScene();
    this._bindExitClick();

    this.data = null;
    this.cell = [0, 0];
    this.starInfo = null;
    this.primaryOrbit = null;
    this.bodies = [];
    this.show3dFactor = 0;
  }

  _buildStaticScene() {
    // Faint starfield
    const starGeo = new THREE.BufferGeometry();
    const starPos = new Float32Array(700 * 3);
    for (let i = 0; i < 700; i++) {
      const th = Math.random() * Math.PI * 2;
      const ph = Math.acos(2 * Math.random() - 1);
      const r = 800 + Math.random() * 600;
      starPos[i * 3 + 0] = r * Math.sin(ph) * Math.cos(th);
      starPos[i * 3 + 1] = r * Math.cos(ph);
      starPos[i * 3 + 2] = r * Math.sin(ph) * Math.sin(th);
    }
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    this.scene.add(new THREE.Points(
      starGeo,
      new THREE.PointsMaterial({ color: 0xb8ccff, size: 2.2, transparent: true, opacity: 0.65 }),
    ));

    // Procedural Star sphere (radius = 1)
    this.starMat = new THREE.ShaderMaterial({
      vertexShader: STAR_VERT,
      fragmentShader: STAR_FRAG,
      uniforms: {
        uColor: { value: new THREE.Color(1, 0.9, 0.7) },
        uTime: { value: 0 },
        uSeed: { value: 0.5 },
      },
    });
    this.starMesh = new THREE.Mesh(new THREE.SphereGeometry(1.0, 96, 64), this.starMat);
    this.scene.add(this.starMesh);

    // Animated billboarded Solar Corona (prominences + radial coronal streamers)
    this.coronaMat = new THREE.ShaderMaterial({
      vertexShader: CORONA_VERT,
      fragmentShader: CORONA_FRAG,
      uniforms: {
        uColor: { value: new THREE.Color(1, 0.9, 0.7) },
        uTime: { value: 0 },
        uSeed: { value: 0.5 },
      },
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.starCorona = new THREE.Mesh(new THREE.PlaneGeometry(9.6, 9.6), this.coronaMat);
    this.scene.add(this.starCorona);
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
      if (dist < 5) this.onRequestExit?.();
    });
  }

  _clearDynamic() {
    while (this.dynamicGroup.children.length > 0) {
      const ch = this.dynamicGroup.children.pop();
      ch.geometry?.dispose?.();
      ch.material?.dispose?.();
    }
    this.bodies = [];
  }

  setSystem(data, col, row, starInfo, t=0) {
    this.data = data;
    this.cell = [col, row];
    this.starInfo = starInfo;
    const [H, W] = data.shape;
    const idx = row * W + col;
    const o4 = idx * 4;
    this.index=idx;
    const birth=evolvedState(data,t,idx);
    const doppler=dopplerStateAt(data,t,idx);

    const phi = data.orbit[o4];
    const omega = data.orbit[o4 + 1];
    const aRs = birth.aRs;
    const rpRs = data.orbit[o4 + 3];
    const starRgb = doppler.rgb;
    const seed = data.star[o4 + 3];
    const zCam = birth.zCam;
    const primaryLocal = data.planetLocal[idx];

    this.primaryOrbit = { phi, omega, aRs, rpRs, zCam, starRgb, seed, primaryLocal };

    this.starMat.uniforms.uColor.value.setRGB(starRgb[0], starRgb[1], starRgb[2]);
    this.starMat.uniforms.uSeed.value = seed;
    this.coronaMat.uniforms.uColor.value.setRGB(starRgb[0], starRgb[1], starRgb[2]);
    this.coronaMat.uniforms.uSeed.value = seed;

    this._clearDynamic();
    this.satellite = null;

    const planets = starInfo?.planets || [
      { name: 'Primary', a: aRs, rp: rpRs, per: 0, rade: 0, teq: 800, ptype: Math.round(data.meta[o4 + 1]), omega, sib_phi: phi },
    ];

    let maxA = aRs;
    planets.forEach((pl, k) => {
      const isPrimary = k === primaryLocal;
      const pPhi = 0;
      const pOm = isPrimary ? omega : pl.omega;
      const rawA = pl.a_vis ?? pl.a;
      const rawRp = pl.rp_vis ?? pl.rp;
      const siblingCamera=data.meta[o4];
      const maxSa = siblingCamera * Math.max(0.35, 1.0 - rawRp / 0.45);
      const pA = isPrimary ? aRs : Math.max(1.6, Math.min(rawA, maxSa, siblingCamera - 0.8));
      const pRp = isPrimary ? rpRs : rawRp;
      if (pA > maxA) maxA = pA;

      const mat = new THREE.ShaderMaterial({
        vertexShader: PLANET_VERT,
        fragmentShader: PLANET_FRAG,
        uniforms: {
          uStarColor: { value: new THREE.Color(starRgb[0], starRgb[1], starRgb[2]) },
          uPtype: { value: pl.ptype },
          uTeqNorm: { value: Math.max(0, Math.min(1, ((pl.teq || 500) - 300) / 2200)) },
          uSeed: { value: seed + k * 0.37 },
        },
      });
      const mesh = new THREE.Mesh(new THREE.SphereGeometry(pRp, 40, 28), mat);
      this.dynamicGroup.add(mesh);

      const ring = makeOrbitRing(pA, isPrimary ? 0x4cc9f0 : 0x6b7db3, isPrimary ? 0.55 : 0.28);
      if(!isPrimary)ring.rotation.x=-Math.PI/2;
      this.dynamicGroup.add(ring);

      const sibDir = isPrimary ? (data.orbitDir ? data.orbitDir[idx] : 1) : (Math.random() < 0.5 ? -1 : 1);
      this.bodies.push({ pl, isPrimary, phi: pPhi, omega: pOm, a: pA, rp: pRp, dir: sibDir, mesh, ring });

      // Gas giants host an orbiting exomoon matching shaders.js
      if (isPrimary && pl.ptype >= 2) {
        const moonMat = new THREE.ShaderMaterial({
          vertexShader: PLANET_VERT,
          fragmentShader: PLANET_FRAG,
          uniforms: {
            uStarColor: { value: new THREE.Color(starRgb[0], starRgb[1], starRgb[2]) },
            uPtype: { value: 0.0 },
            uTeqNorm: { value: 0.1 },
            uSeed: { value: seed + 0.71 },
          },
        });
        const moonMesh = new THREE.Mesh(new THREE.SphereGeometry(pRp * 0.24, 24, 18), moonMat);
        this.dynamicGroup.add(moonMesh);
        this.exomoon = { mesh: moonMesh, parentIdx: this.bodies.length - 1, aMoon: pRp * 2.35, seed };
      }
    });
    if (!this.bodies.some((b) => b.isPrimary && b.pl.ptype >= 2)) {
      this.exomoon = null;
    }

    // Observation satellite (Solar Sail or Ion Thruster) in 3D view
    if (data.propulsionMode === 'solar_sail' || data.propulsionMode === 'thruster') {
      const satOrbitR = Math.max(aRs * 1.48, maxA * 1.15);
      const satRing = makeOrbitRing(satOrbitR, data.propulsionMode === 'solar_sail' ? 0xfbbf24 : 0x38bdf8, 0.42);
      this.dynamicGroup.add(satRing);

      const satGroup = new THREE.Group();
      const satScale = Math.max(0.22, Math.min(0.65, aRs * 0.05));
      const busMat = new THREE.MeshBasicMaterial({ color: 0xe2e8f0, transparent: true, opacity: 0 });
      const bus = new THREE.Mesh(new THREE.BoxGeometry(satScale * 0.5, satScale * 0.35, satScale * 0.5), busMat);
      satGroup.add(bus);

      let sailMesh = null;
      let plumeMesh = null;
      if (data.propulsionMode === 'solar_sail') {
        // ACS3 reflective square composite solar sail diamond
        const sailGeo = new THREE.PlaneGeometry(satScale * 3.4, satScale * 3.4);
        const sailMat = new THREE.MeshBasicMaterial({
          color: 0xfde68a,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0,
        });
        sailMesh = new THREE.Mesh(sailGeo, sailMat);
        sailMesh.rotation.z = Math.PI / 4;
        satGroup.add(sailMesh);
      } else {
        // NEXT-C ion thruster spacecraft: solar arrays + glowing cyan xenon plume
        const panelMat = new THREE.MeshBasicMaterial({ color: 0x3b82f6, side: THREE.DoubleSide, transparent: true, opacity: 0 });
        const panel = new THREE.Mesh(new THREE.PlaneGeometry(satScale * 3.2, satScale * 0.55), panelMat);
        panel.rotation.x = Math.PI / 2;
        satGroup.add(panel);

        const plumeGeo = new THREE.ConeGeometry(satScale * 0.28, satScale * 1.8, 12);
        plumeGeo.rotateZ(Math.PI / 2);
        const plumeMat = new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          transparent: true,
          opacity: 0,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        });
        plumeMesh = new THREE.Mesh(plumeGeo, plumeMat);
        plumeMesh.position.x = -satScale * 1.1;
        satGroup.add(plumeMesh);
      }
      this.dynamicGroup.add(satGroup);
      this.satellite = {
        group: satGroup,
        ring: satRing,
        baseRadius: satOrbitR,
        sailMesh,
        plumeMesh,
        mode: data.propulsionMode,
      };
      if (satOrbitR > maxA) maxA = satOrbitR;
    }

    this.maxOrbit = maxA;
    this.controls.minDistance = Math.max(1.5, rpRs * 2.5);
    this.controls.maxDistance = Math.max(60, maxA * 6.0);

    // Update NASA card header
    if (starInfo) {
      this.titleEl.textContent = `${starInfo.name} · Pixel (${col}, ${row})`;
    } else {
      this.titleEl.textContent = `Pixel (${col}, ${row})`;
    }
    this._renderStaticCard();
  }

  _renderStaticCard() {
    if (!this.starInfo || !this.primaryOrbit) return;
    const s = this.starInfo;
    const p = s.planets[this.primaryOrbit.primaryLocal] || s.planets[0];
    const sibCount = Math.max(0, s.planets.length - 1);
    const typeNames = ['Rocky / Terrestrial', 'Ice Giant / Mini-Neptune', 'Gas Giant'];
    const distStr = s.dist != null ? `${s.dist} pc` : '—';
    const sibLine = sibCount > 0
      ? `<div>Siblings: ${sibCount} (${s.planets.filter((_, k) => k !== this.primaryOrbit.primaryLocal).map((x) => x.name).slice(0, 3).join(', ')}${sibCount > 3 ? '…' : ''})</div>`
      : `<div>Siblings: none known</div>`;

    const moonStr = p.ptype >= 2 ? ' + illustrative exomoon' : '';

    const massStr = s.st_mass != null ? `${s.st_mass.toFixed(2)} M☉` : '—';
    const lumStr = s.lum_lsun != null ? `${s.lum_lsun.toPrecision(3)} L☉ (${s.lum_src === 'reported' ? 'NASA' : 'SB-derived'})` : '—';

    this.metricsEl.innerHTML = `
      <div style="color:#4cc9f0;font-weight:600">${p.name} (${typeNames[p.ptype] || 'Planet'}${moonStr})</div>
      <div>Star: ${s.teff} K · ${s.st_rad} R☉ · ${massStr} · ${lumStr}</div>
      <div id="hud-doppler" style="color:#ffd166;font-weight:600"></div>
      <div style="color:#a7f3d0">${s.src} · ${distStr}</div>
      <div>Size: ${p.rade} R⊕ · R_p/R★ = ${p.rp.toFixed(4)}</div>
      <div>Orbit (fixed): P = ${p.per.toFixed(2)} d · a = ${p.a.toFixed(2)} R★</div>
      ${sibLine}
      <div id="hud-live-alpha" style="color:#ffe600"></div>
    `;
  }

  eclipsePose() {
    // Exact perspective camera matching the 2D Image View pixel
    const zCam = this.primaryOrbit ? this.primaryOrbit.zCam : 10.0;
    const aspect = Math.max(0.1, this.container.clientWidth / Math.max(1, this.container.clientHeight));
    const halfH = aspect >= 1 ? 1.0 : 1.0 / aspect;
    const fovRad = 2.0 * Math.atan(halfH / zCam);
    return {
      pos: new THREE.Vector3(0, 0, zCam),
      fov: Math.max(0.4, (fovRad * 180) / Math.PI),
    };
  }

  defaultOrbitPose() {
    const span = Math.min(Math.max(this.primaryOrbit ? this.primaryOrbit.aRs * 1.4 : 8, 5.5), 140);
    const dist = span * 2.1;
    const elev = 0.52;
    const azim = 0.42;
    return {
      pos: new THREE.Vector3(
        dist * Math.cos(elev) * Math.sin(azim),
        dist * Math.sin(elev),
        dist * Math.cos(elev) * Math.cos(azim),
      ),
      fov: ORBIT_FOV,
    };
  }

  capturePose() {
    return { pos: this.camera.position.clone(), fov: this.camera.fov };
  }

  applyPose(from, to, u) {
    const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
    this.camera.position.lerpVectors(from.pos, to.pos, e);
    this.camera.fov = from.fov + (to.fov - from.fov) * e;
    this.camera.near = Math.max(0.001, Math.min(0.2, this.camera.position.length() * 0.002));
    this.camera.far = Math.max(2000, this.camera.position.length() * 15);
    this.camera.lookAt(0, 0, 0);
    this.camera.updateProjectionMatrix();
    this.controls.target.set(0, 0, 0);
    this.show3dFactor = Math.min(1, Math.max(0, (e - 0.1) / 0.5));
  }

  setInteractive(enabled) {
    this.controls.enabled = enabled;
    if (enabled) this.show3dFactor = 1.0;
  }

  resize() {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  render(t) {
    if (!this.data || !this.primaryOrbit) return;
    this.resize();
    const animTime = performance.now() * 0.001;
    this.starMat.uniforms.uTime.value = animTime;
    this.coronaMat.uniforms.uTime.value = animTime;

    const state=evolvedState(this.data,t,this.index);
    const doppler=dopplerStateAt(this.data,t,this.index);
    const [sr, sg, sb] = doppler.rgb;
    this.primaryOrbit.starRgb = doppler.rgb;
    this.starMat.uniforms.uColor.value.setRGB(sr, sg, sb);
    this.coronaMat.uniforms.uColor.value.setRGB(sr, sg, sb);
    const normalSeconds=state.years/this.data.params.years_per_second;
    const oldZ=this.primaryOrbit.zCam;
    this.primaryOrbit.aRs=state.aRs;this.primaryOrbit.zCam=state.zCam;
    if(Math.abs(this.camera.position.x)+Math.abs(this.camera.position.y)<1e-6) {
      this.camera.position.z*=state.zCam/oldZ;
      const ep=this.eclipsePose();this.camera.fov=ep.fov;this.camera.updateProjectionMatrix();
    }
    for (const b of this.bodies) {
      const th = b.isPrimary ? state.theta : b.dir * ((b.omega*normalSeconds)%TAU);
      if(b.isPrimary) {
        b.mesh.position.set(state.aRs*Math.sin(th),0,state.aRs*Math.cos(th));
        b.ring.scale.setScalar(state.aRs/b.a);
      } else {
        b.mesh.position.set(b.a*Math.sin(th),b.a*Math.cos(th),0);
      }
      b.mesh.material.uniforms.uStarColor.value.setRGB(sr, sg, sb);
      b.ring.material.opacity = (b.isPrimary ? 0.55 : 0.28) * this.show3dFactor;
    }
    if (this.exomoon) {
      const parent = this.bodies[this.exomoon.parentIdx];
      const thm = (normalSeconds*0.35)%TAU;
      const am = this.exomoon.aMoon;
      this.exomoon.mesh.material.uniforms.uStarColor.value.setRGB(sr, sg, sb);
      this.exomoon.mesh.position.set(
        parent.mesh.position.x + am * Math.sin(thm),
        am * 0.18 * Math.sin(thm * 1.1),
        parent.mesh.position.z + am * Math.cos(thm),
      );
    }

    if (this.satellite && state.omegaSatSi != null) {
      const sat = this.satellite;
      // Satellite orbits along the observation line-of-sight (+Z in the co-rotating relative frame,
      // gently showing radial migration ratio r_sat / r_sat_init when tilted in 3D).
      const rScale = state.rSatInitAu > 0 ? Math.max(0.7, Math.min(1.5, state.rSatAu / state.rSatInitAu)) : 1.0;
      const rVis = sat.baseRadius * rScale;
      const satTh = (state.omegaSatSi * state.years * 365.25 * 86400) % TAU;
      sat.group.position.set(rVis * Math.sin(satTh), 0, rVis * Math.cos(satTh));
      sat.group.rotation.y = satTh + (sat.mode === 'solar_sail' ? ((state.sailAngleDeg || 0) * Math.PI) / 180 : 0);
      sat.ring.scale.setScalar(rScale);
      sat.ring.material.opacity = 0.42 * this.show3dFactor;
      sat.group.traverse((obj) => {
        if (!obj.isMesh || !obj.material) return;
        if (obj === sat.plumeMesh) {
          obj.material.opacity = (state.activeBurn ? 0.85 : 0.15) * this.show3dFactor;
        } else if (obj === sat.sailMesh) {
          obj.material.opacity = 0.82 * this.show3dFactor;
        } else {
          obj.material.opacity = 0.95 * this.show3dFactor;
        }
      });
    }

    if (this.controls.enabled) {
      this.controls.update();
    }
    this.starCorona.quaternion.copy(this.camera.quaternion);
    this.renderer.render(this.scene, this.camera);

    const st = state;
    const dopplerEl = document.getElementById('hud-doppler');
    if (dopplerEl) {
      dopplerEl.textContent = `Rel. speed (cam–star): ${formatDopplerSpeed(doppler)} · T★ ${Math.round(doppler.teffRest)} → ${Math.round(doppler.teffObs)} K`;
    }
    const liveEl = document.getElementById('hud-live-alpha');
    if (liveEl) {
      if (st.omegaSatSi != null) {
        liveEl.textContent = `θ_rel ${st.theta.toFixed(4)} rad · ${st.years.toFixed(2)} yr elapsed\n${timingReadout(this.data, st, this.index)}`;
      } else {
        const initial = this.data.epochs[0].omega[this.index];
        liveEl.textContent = `P birth/current: ${(TAU / initial * 365.25).toFixed(4)} / ${(TAU / st.omega * 365.25).toFixed(4)} d · ω ${initial.toFixed(3)} → ${st.omega.toFixed(3)} rad/yr · Δω ${((st.omega / initial - 1) * 100).toFixed(5)}% · a ${this.data.physicalRadius[this.index].toFixed(5)} → ${st.physicalRadius.toFixed(5)} R★ · θ ${st.theta.toFixed(4)} · ${st.years.toFixed(2)} yr elapsed\n${timingReadout(this.data, st, this.index)}`;
      }
    }
    this._renderInset(t);
  }

  _renderInset(t) {
    const ctx = this.insetCtx;
    const N = this.insetCanvas.width;
    const img = ctx.createImageData(N, N);
    const d = img.data;
    const o = this.primaryOrbit;
    const bg = this.data.params.bg_linear;
    const srgb = o.starRgb;
    const linToSrgb = (c) => {
      c = Math.max(0, Math.min(1, c));
      return c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
    };

    // Project ALL bodies (primary + siblings + exomoon) identically to shaders.js
    const discs = [];
    for (const b of this.bodies) {
      const p = b.mesh.position;
      if (p.z < o.zCam - 0.05) {
        const dz = Math.max(o.zCam - p.z, 1e-4);
        const s = o.zCam / dz;
        discs.push({ x: p.x * s, y: p.y * s, r2: (b.rp * s) ** 2, inFront: p.z > 0 });
      }
    }
    if (this.exomoon) {
      const mp = this.exomoon.mesh.position;
      if (mp.z < o.zCam - 0.05) {
        const dz = Math.max(o.zCam - mp.z, 1e-4);
        const s = o.zCam / dz;
        const mr = o.rpRs * 0.24 * s;
        discs.push({ x: mp.x * s, y: mp.y * s, r2: mr * mr, inFront: mp.z > 0 });
      }
    }

    for (let iy = 0; iy < N; iy++) {
      const py = 1.0 - ((iy + 0.5) / N) * 2.0;
      for (let ix = 0; ix < N; ix++) {
        const px = ((ix + 0.5) / N) * 2.0 - 1.0;
        const r2 = px * px + py * py;
        const inStar = r2 < 1.0;
        let r = bg[0], g = bg[1], b = bg[2];
        if (inStar) {
          const mu = Math.sqrt(Math.max(0, 1.0 - r2));
          const limb = 1.0 - 0.34 * (1 - mu) - 0.20 * (1 - mu) * (1 - mu);
          const mixCore = 0.20 * mu * mu;
          r = (srgb[0] * (1 - mixCore) + mixCore) * limb;
          g = (srgb[1] * (1 - mixCore) + mixCore) * limb;
          b = (srgb[2] * (1 - mixCore) + mixCore) * limb;
        }
        for (let k = 0; k < discs.length; k++) {
          const di = discs[k];
          const dx = px - di.x;
          const dy = py - di.y;
          if (dx * dx + dy * dy < di.r2 && (di.inFront || !inStar)) {
            r = 0; g = 0; b = 0;
            break;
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

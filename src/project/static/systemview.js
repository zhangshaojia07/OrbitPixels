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
import { evolvedState, clockAt, timingReadout, TAU } from './kinematics.js';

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
  float limb = 1.0 - 0.34 * om - 0.20 * om * om;

  // Domain-warped multi-scale cellular plasma granulation
  vec3 drift = vec3(uSeed * 23.0, uTime * 0.06, uSeed * 11.0);
  vec3 w = vec3(
    fbm(n * 4.8 + drift),
    fbm(n * 4.8 + drift + vec3(5.2, 1.3, 2.8)),
    fbm(n * 4.8 + drift + vec3(2.1, 6.7, 4.4))
  );
  vec3 p = n + (w - 0.5) * 0.22;

  float c1 = 1.0 - abs(noise3(p * 18.0 + drift * 0.7) * 2.0 - 1.0);
  float c2 = 1.0 - abs(noise3(p * 38.0 - drift * 1.1) * 2.0 - 1.0);
  float fine = noise3(p * 64.0 + vec3(0.0, uTime * 0.12, 0.0));
  float cells = c1 * 0.50 + c2 * 0.34 + fine * 0.16;

  float granules = smoothstep(0.28, 0.88, cells);
  float filaments = pow(clamp(c1 * c2, 0.0, 1.0), 2.1);
  float spot = smoothstep(0.16, 0.27, fbm(n * 3.4 + vec3(uSeed * 41.0, 0.0, uTime * 0.018)));

  vec3 darkCol = pow(max(uColor, vec3(0.001)), vec3(1.65)) * 0.42;
  vec3 midCol = uColor * 0.96;
  vec3 hotCol = mix(uColor, vec3(1.0), 0.74);

  vec3 surf = mix(darkCol, midCol, granules);
  surf = mix(surf, hotCol, clamp(filaments * 1.35 + smoothstep(0.75, 0.95, cells) * 0.45, 0.0, 1.0));
  surf *= mix(0.35, 1.0, spot);

  // Incandescent chromospheric rim right at the limb
  float chromo = pow(om, 3.0) * 0.42;
  vec3 col = clamp(surf * limb + mix(uColor, vec3(1.0), 0.38) * chromo, 0.0, 1.0);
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
  if (r > 3.6) discard;
  float d = max(r - 0.98, 0.0);
  vec2 dir = vPos / max(r, 1e-4);
  vec3 rayCoord = vec3(dir * 3.8, uSeed * 19.0);

  // Swirling coronal streamers & outward-flowing plasma plumes
  float rays = fbm(rayCoord + vec3(0.0, 0.0, r * 1.15 - uTime * 0.35));
  float fine = noise3(vec3(dir * 10.0, uSeed * 37.0 + r * 2.4 - uTime * 0.72));
  float prom = pow(max(noise3(vec3(dir * 7.0, uSeed * 13.0 + uTime * 0.25)), 0.0), 2.4);

  float innerRim = exp(-d * 6.5) * (0.58 + 0.42 * prom);
  float streamers = exp(-d * 1.75) * (0.14 + 0.34 * pow(max(rays, 0.0), 1.5)) * (0.65 + 0.65 * fine);
  float outerHalo = exp(-d * 1.05) * 0.14;
  float edgeFade = smoothstep(3.6, 2.1, r);

  float intensity = (innerRim + streamers + outerHalo) * edgeFade;
  vec3 hotCol = mix(uColor, vec3(1.0), exp(-d * 7.5) * 0.58);
  vec3 col = pow(clamp(hotCol * intensity, 0.0, 1.0), vec3(1.0 / 2.2));
  gl_FragColor = vec4(col, clamp(intensity, 0.0, 1.0));
}
`;

const WIND_VERT = `
attribute vec3 aDir;
attribute float aPhase;
attribute float aSpeed;
attribute float aSize;
uniform float uTime;
uniform float uSpan;
varying float vAlpha;
varying float vHot;

void main() {
  float prog = fract(aPhase + uTime * aSpeed);
  float r = 1.06 + pow(prog, 1.35) * uSpan;
  // Gentle Parker-spiral twist around the stellar spin axis
  float twist = (r - 1.06) * 0.075;
  float ct = cos(twist);
  float st = sin(twist);
  vec3 d = vec3(aDir.x * ct - aDir.z * st, aDir.y, aDir.x * st + aDir.z * ct);
  vec3 pos = d * r;

  float fadeIn = smoothstep(0.0, 0.12, prog);
  float fadeOut = 1.0 - smoothstep(0.42, 1.0, prog);
  vAlpha = fadeIn * fadeOut;
  vHot = 1.0 - smoothstep(0.0, 0.35, prog);

  vec4 mvPos = modelViewMatrix * vec4(pos, 1.0);
  gl_PointSize = clamp(aSize * (160.0 / max(-mvPos.z, 1.0)), 1.5, 14.0);
  gl_Position = projectionMatrix * mvPos;
}
`;

const WIND_FRAG = `
uniform vec3 uColor;
uniform float uOpacity;
varying float vAlpha;
varying float vHot;

void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  float glow = exp(-r2 * 4.5);
  vec3 col = mix(uColor, vec3(1.0), 0.35 + 0.45 * vHot);
  col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
  gl_FragColor = vec4(col, glow * vAlpha * uOpacity);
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

function makeReticleTexture(colorStr) {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d');
  ctx.strokeStyle = colorStr;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(32, 32, 22, 0, Math.PI * 2);
  ctx.stroke();
  return new THREE.CanvasTexture(c);
}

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
    this.scene.background = new THREE.Color(0x0a1030);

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
    this.reticlePrimaryTex = makeReticleTexture('#4cc9f0');
    this.reticleSibTex = makeReticleTexture('rgba(255,255,255,0.55)');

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
    this.starCorona = new THREE.Mesh(new THREE.PlaneGeometry(7.2, 7.2), this.coronaMat);
    this.scene.add(this.starCorona);

    // 3D Streaming Solar Wind particles (radial outflow with subtle Parker spiral)
    const windCount = 900;
    const windGeo = new THREE.BufferGeometry();
    const wPos = new Float32Array(windCount * 3);
    const wDir = new Float32Array(windCount * 3);
    const wPhase = new Float32Array(windCount);
    const wSpeed = new Float32Array(windCount);
    const wSize = new Float32Array(windCount);
    for (let i = 0; i < windCount; i++) {
      const az = Math.random() * Math.PI * 2;
      // Slightly denser near the equatorial plane while covering all 3D angles
      const u = Math.random() * 2 - 1;
      const sinLat = Math.sign(u) * Math.pow(Math.abs(u), 1.45);
      const cosLat = Math.sqrt(Math.max(0, 1 - sinLat * sinLat));
      wDir[i * 3 + 0] = cosLat * Math.cos(az);
      wDir[i * 3 + 1] = sinLat;
      wDir[i * 3 + 2] = cosLat * Math.sin(az);
      wPhase[i] = Math.random();
      wSpeed[i] = 0.08 + Math.random() * 0.14;
      wSize[i] = 0.8 + Math.random() * 2.2;
    }
    windGeo.setAttribute('position', new THREE.BufferAttribute(wPos, 3));
    windGeo.setAttribute('aDir', new THREE.BufferAttribute(wDir, 3));
    windGeo.setAttribute('aPhase', new THREE.BufferAttribute(wPhase, 1));
    windGeo.setAttribute('aSpeed', new THREE.BufferAttribute(wSpeed, 1));
    windGeo.setAttribute('aSize', new THREE.BufferAttribute(wSize, 1));
    this.windMat = new THREE.ShaderMaterial({
      vertexShader: WIND_VERT,
      fragmentShader: WIND_FRAG,
      uniforms: {
        uColor: { value: new THREE.Color(1, 0.9, 0.7) },
        uTime: { value: 0 },
        uSpan: { value: 12.0 },
        uOpacity: { value: 0.42 },
      },
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.solarWind = new THREE.Points(windGeo, this.windMat);
    this.solarWind.frustumCulled = false;
    this.scene.add(this.solarWind);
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

    const phi = data.orbit[o4];
    const omega = data.orbit[o4 + 1];
    const aRs = birth.aRs;
    const rpRs = data.orbit[o4 + 3];
    const starRgb = [data.star[o4], data.star[o4 + 1], data.star[o4 + 2]];
    const seed = data.star[o4 + 3];
    const zCam = birth.zCam;
    const primaryLocal = data.planetLocal[idx];

    this.primaryOrbit = { phi, omega, aRs, rpRs, zCam, starRgb, seed, primaryLocal };

    this.starMat.uniforms.uColor.value.setRGB(starRgb[0], starRgb[1], starRgb[2]);
    this.starMat.uniforms.uSeed.value = seed;
    this.coronaMat.uniforms.uColor.value.setRGB(starRgb[0], starRgb[1], starRgb[2]);
    this.coronaMat.uniforms.uSeed.value = seed;
    this.windMat.uniforms.uColor.value.setRGB(starRgb[0], starRgb[1], starRgb[2]);

    this._clearDynamic();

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

      // Subtle reticle so tiny true-scale planets remain easy to spot when zoomed out
      const reticle = new THREE.Sprite(
        new THREE.SpriteMaterial({
          map: isPrimary ? this.reticlePrimaryTex : this.reticleSibTex,
          transparent: true,
          opacity: 0,
          depthTest: false,
        }),
      );
      this.dynamicGroup.add(reticle);

      this.bodies.push({ pl, isPrimary, phi: pPhi, omega: pOm, a: pA, rp: pRp, mesh, ring, reticle });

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

    this.maxOrbit = maxA;
    this.windMat.uniforms.uSpan.value = Math.max(8.0, Math.min(28.0, maxA * 1.45));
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

    this.metricsEl.innerHTML = `
      <div style="color:#4cc9f0;font-weight:600">${p.name} (${typeNames[p.ptype] || 'Planet'}${moonStr})</div>
      <div>Star: ${s.teff} K · ${s.st_rad} R☉ · ${distStr}</div>
      <div style="color:#a7f3d0">${s.src}</div>
      <div>Size: ${p.rade} R⊕ · R_p/R★ = ${p.rp.toFixed(4)}</div>
      <div>Orbit: P = ${p.per.toFixed(2)} d · a = ${p.a.toFixed(2)} R★</div>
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
    this.windMat.uniforms.uTime.value = animTime;
    this.windMat.uniforms.uOpacity.value = 0.22 + 0.34 * this.show3dFactor;

    const state=evolvedState(this.data,t,this.index);
    const normalSeconds=state.years/this.data.params.years_per_second;
    const oldZ=this.primaryOrbit.zCam;
    this.primaryOrbit.aRs=state.aRs;this.primaryOrbit.zCam=state.zCam;
    if(Math.abs(this.camera.position.x)+Math.abs(this.camera.position.y)<1e-6) {
      this.camera.position.z*=state.zCam/oldZ;
      const ep=this.eclipsePose();this.camera.fov=ep.fov;this.camera.updateProjectionMatrix();
    }
    const camDist = this.camera.position.length();
    for (const b of this.bodies) {
      const th = b.isPrimary ? state.theta : (b.omega*normalSeconds)%TAU;
      if(b.isPrimary) {
        b.mesh.position.set(state.aRs*Math.sin(th),0,state.aRs*Math.cos(th));
        b.ring.scale.setScalar(state.aRs/b.a);
      } else {
        b.mesh.position.set(b.a*Math.sin(th),b.a*Math.cos(th),0);
      }
      b.ring.material.opacity = (b.isPrimary ? 0.55 : 0.28) * this.show3dFactor;
      b.reticle.position.copy(b.mesh.position);
      const rScale = Math.max(b.rp * 3.2, camDist * 0.032);
      b.reticle.scale.set(rScale, rScale, 1);
      b.reticle.material.opacity = (b.isPrimary ? 0.85 : 0.45) * this.show3dFactor;
    }
    if (this.exomoon) {
      const parent = this.bodies[this.exomoon.parentIdx];
      const thm = (normalSeconds*0.35)%TAU;
      const am = this.exomoon.aMoon;
      this.exomoon.mesh.position.set(
        parent.mesh.position.x + am * Math.sin(thm),
        am * 0.18 * Math.sin(thm * 1.1),
        parent.mesh.position.z + am * Math.cos(thm),
      );
    }

    if (this.controls.enabled) {
      this.controls.update();
    }
    this.starCorona.quaternion.copy(this.camera.quaternion);
    this.renderer.render(this.scene, this.camera);

    const o = this.primaryOrbit;
    const st = state;
    const liveEl = document.getElementById('hud-live-alpha');
    if (liveEl) {
      const initial=this.data.epochs[0].omega[this.index];
      liveEl.textContent = `P birth/current: ${(TAU/initial*365.25).toFixed(4)} / ${(TAU/st.omega*365.25).toFixed(4)} d · ω ${initial.toFixed(3)} → ${st.omega.toFixed(3)} rad/yr · Δω ${((st.omega/initial-1)*100).toFixed(5)}% · a ${this.data.physicalRadius[this.index].toFixed(5)} → ${st.physicalRadius.toFixed(5)} R★ · θ ${st.theta.toFixed(4)} · ${st.years.toFixed(2)} yr elapsed\n${timingReadout(this.data,st,this.index)}`;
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

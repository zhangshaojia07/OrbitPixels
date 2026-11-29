/* Glass engine: a page block cut into thick smoked-glass shards (three.js r169).
   1 world unit = 1 CSS px at z = 0. Used by the Facet hero and by the Orbit Pixels page.

   const g = createGlass({ canvas, getBlock, textures, onProject });
     getBlock()  -> {x,y,w,h}  CSS px rect of the page block
     textures    -> { nav: HTMLCanvasElement, panel: HTMLCanvasElement } printed on the shards (optional)
     onProject   -> (matrix3d string) called every frame so a DOM layer can ride on the tilted block
   g.shatter(), g.assemble(), g.redraw(), g.state, g.sliver(show) ...                                     */
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const easeInCubic = (t) => t * t * t;
const easeOutBack = (t) => { const c1 = 1.55, c3 = c1 + 1; return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2); };

/* ---------- cut pattern (panel-normalised, x right, y down) ---------- */
const P = {
  TL: [0, 0], TR: [1, 0], BL: [0, 1], BR: [1, 1],
  tAB: [.22, 0], tBC: [.515, 0], tCE: [.84, 0], bAD: [.34, 1], bDE: [.865, 1],
  J0: [.385, .72], J1: [.48, .62], J2: [.716, .49],
};
const CELLS = [
  ["TL", "tAB", "J0", "bAD", "BL"],   // A (hero)
  ["tAB", "tBC", "J1", "J0"],          // B
  ["tBC", "tCE", "J2", "J1"],          // C
  ["J0", "J1", "J2", "bDE", "bAD"],    // D
  ["tCE", "TR", "BR", "bDE", "J2"],    // E
];
const MOVABLE = { tAB: "x", tBC: "x", tCE: "x", bAD: "x", bDE: "x", J0: "xy", J1: "xy", J2: "xy" };
const SEED = { tAB: [11, 0], tBC: [14, 1.7], tCE: [17, 3.1], bAD: [13, 4.4], bDE: [19, 5.9], J0: [12, 2.2], J1: [16, 3.6], J2: [10, 5.1] };

/* ---------- 2D helpers ---------- */
function insetPolygon(pts, d) {
  let area = 0; pts.forEach((p, i) => { const q = pts[(i + 1) % pts.length]; area += p[0] * q[1] - q[0] * p[1]; });
  const sgn = area > 0 ? 1 : -1;
  return pts.map((p, i) => {
    const a = pts[(i - 1 + pts.length) % pts.length], b = pts[(i + 1) % pts.length];
    const norm = (u, v) => { const l = Math.hypot(v[0] - u[0], v[1] - u[1]) || 1; return [(v[0] - u[0]) / l, (v[1] - u[1]) / l]; };
    const d1 = norm(a, p), d2 = norm(p, b);
    const n1 = [-d1[1] * sgn, d1[0] * sgn], n2 = [-d2[1] * sgn, d2[0] * sgn];
    const k = d / (1 + n1[0] * n2[0] + n1[1] * n2[1]);
    return [p[0] + (n1[0] + n2[0]) * k, p[1] + (n1[1] + n2[1]) * k];
  });
}
function roundedShape(pts, r) {
  const s = new THREE.Shape(), n = pts.length, seg = [];
  for (let i = 0; i < n; i++) {
    const p = pts[i], a = pts[(i - 1 + n) % n], b = pts[(i + 1) % n];
    const la = Math.hypot(a[0] - p[0], a[1] - p[1]), lb = Math.hypot(b[0] - p[0], b[1] - p[1]), rr = Math.min(r, la / 2.2, lb / 2.2);
    seg.push({ p, in: [p[0] + (a[0] - p[0]) / la * rr, p[1] + (a[1] - p[1]) / la * rr], out: [p[0] + (b[0] - p[0]) / lb * rr, p[1] + (b[1] - p[1]) / lb * rr] });
  }
  s.moveTo(seg[0].out[0], seg[0].out[1]);
  for (let i = 1; i <= n; i++) { const c = seg[i % n]; s.lineTo(c.in[0], c.in[1]); s.quadraticCurveTo(c.p[0], c.p[1], c.out[0], c.out[1]); }
  return s;
}
function homography(src, dst) { // 4 point pairs -> 3x3 (h33 = 1)
  const A = [], b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
  }
  for (let c = 0; c < 8; c++) {
    let m = c; for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[m][c])) m = r;
    [A[c], A[m]] = [A[m], A[c]]; [b[c], b[m]] = [b[m], b[c]];
    for (let r = c + 1; r < 8; r++) { const f = A[r][c] / A[c][c]; for (let k = c; k < 8; k++) A[r][k] -= f * A[c][k]; b[r] -= f * b[c]; }
  }
  const h = new Array(8);
  for (let r = 7; r >= 0; r--) { let s = b[r]; for (let k = r + 1; k < 8; k++) s -= A[r][k] * h[k]; h[r] = s / A[r][r]; }
  return h;
}

const DEFAULT_PATTERN = { points: P, cells: CELLS, movable: MOVABLE, seeds: SEED, drift: { x: 0.03, y: 0.05 }, push: { r: 0.6, amt: 0.05 }, transpose: true };
export function createGlass({ canvas, getBlock, textures = null, onProject = null, onPiece = null, glow = true, startAway = true, isFlat = null, tiltScale = 1, lift = [50, 32], tip = 0.24,
  pattern: patternIn = DEFAULT_PATTERN, glassColor = 0x17171b, background = 0x050507, glowColor = [0.42, 0.37, 0.62], iridescence = 0.55, env = 0.42, coat = 0.7, spec = 0.7, keyLight = 1.1 }) {
  let pattern = patternIn;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.setClearColor(background, 1);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(background);
  const pm = new THREE.PMREMGenerator(renderer);
  const envTex = pm.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = envTex; scene.environmentIntensity = env;
  const key = new THREE.DirectionalLight(0xdfe8ff, keyLight); scene.add(key);
  const camera = new THREE.PerspectiveCamera(30, 1, 10, 8000);

  const block = new THREE.Group(); scene.add(block);
  const uniforms = { uPointer: { value: new THREE.Vector2(-9999, -9999) }, uGlow: { value: 0 }, uS: { value: 1 } };

  function glassMaterial({ iri = null, withGlow = true } = {}) {
    const m = new THREE.MeshPhysicalMaterial({
      color: glassColor, roughness: 0.36, clearcoat: coat, clearcoatRoughness: 0.12, specularIntensity: spec,
      iridescence: iri == null ? iridescence : iri, iridescenceIOR: 1.3, iridescenceThicknessRange: [250, 650], envMap: envTex, envMapIntensity: env,
    });
    if (withGlow) m.onBeforeCompile = (sh) => {
      sh.uniforms.uPointer = uniforms.uPointer; sh.uniforms.uGlow = uniforms.uGlow; sh.uniforms.uS = uniforms.uS;
      sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vWP;")
        .replace("#include <begin_vertex>", "#include <begin_vertex>\nvWP = (modelMatrix * vec4(transformed, 1.0)).xyz;");
      sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec3 vWP;\nuniform vec2 uPointer; uniform float uGlow; uniform float uS;")
        .replace("#include <opaque_fragment>", `float gd = distance(vWP.xy, uPointer) / (300.0 * uS);\noutgoingLight += vec3(${glowColor.map((v) => v.toFixed(3)).join(',')}) * .16 * exp(-1.6 * gd * gd) * uGlow;\n#include <opaque_fragment>`);
    };
    return m;
  }

  /* ---------- pieces: 0 = nav slab, 1.. = the pattern's cells ---------- */
  const pieces = [];
  const texMap = {};
  function makePiece(i) {
    const mat = glassMaterial();
    const mesh = new THREE.Mesh(new THREE.BufferGeometry(), mat);
    const grp = new THREE.Group(); grp.add(mesh); block.add(grp);
    let txt = null;
    if (textures) {
      txt = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, toneMapped: false, map: texMap[i === 0 ? "nav" : "panel"] }));
      txt.renderOrder = 5; grp.add(txt);
    }
    return { grp, mesh, txt, mat, nav: i === 0, cx: 0, cy: 0, hw: 1, hh: 1, lift: 0, lv: 0, tx: 0, txv: 0, ty: 0, tyv: 0, fly: 0, vel: [0, 0, 0], axis: new THREE.Vector3(1, 0, 0), spin: 2.5, delay: 0, hover: 0, clip: "" };
  }
  if (textures) for (const k of ["nav", "panel"]) { const t = new THREE.CanvasTexture(textures[k]); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; texMap[k] = t; }
  function buildPieces() {
    pieces.forEach((p) => { block.remove(p.grp); p.mesh.geometry.dispose(); p.mat.dispose(); if (p.txt) p.txt.geometry.dispose(); });
    pieces.length = 0;
    for (let i = 0; i < 1 + pattern.cells.length; i++) pieces.push(makePiece(i));
  }
  buildPieces();

  /* ---------- state ---------- */
  let W = innerWidth, H = innerHeight, S = 1, B = getBlock();
  const pointer = { x: -9999, y: -9999, nx: 0, ny: 0, inside: false, glow: 0 };
  const tilt = { ry: 0, rx: 0, ty: 0, tx: 0 };
  let flat = false, flatT = 0;
  let hovered = -1, time0 = performance.now() / 1000, lastBuild = -1, running = true;
  let mode = startAway ? "away" : "in", modeT = 0, busy = false, reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const api = { state: () => mode, pieces, scene, camera, renderer, hovered: () => hovered };

  function layout() {
    W = innerWidth; H = innerHeight; B = getBlock(); S = B.w / 1730;
    renderer.setSize(W, H, false); camera.aspect = W / H;
    const z = (H / 2) / Math.tan(THREE.MathUtils.degToRad(15)); camera.position.set(0, 0, z); camera.far = z * 4; camera.updateProjectionMatrix();
    key.position.set(-W * 0.6, H * 0.8, z * 0.7);
    block.position.set(B.x + B.w / 2 - W / 2, -(B.y + B.h / 2 - H / 2), 0);
    uniforms.uS.value = S;
  }

  function points(t, pt) {
    const navH = B.h * 0.108, gap = 14 * S, pw = B.w, ph = B.h - navH - gap, portrait = pattern.transpose && H > W * 1.05;
    const out = {}, { points: PT, movable, seeds, drift, push } = pattern;
    for (const k in PT) {
      let [x, y] = PT[k];
      if (movable[k]) {
        const [per, ph0] = seeds[k], w = (t * 2 * Math.PI) / per + ph0;
        x += Math.sin(w) * drift.x; if (movable[k] === "xy") y += Math.sin(w * 0.83 + 1.3) * drift.y;
        if (pt && pt.inside) {
          const px = portrait ? pt.ny : pt.nx, py = portrait ? pt.nx : pt.ny;
          const dx = x - px, dy = y - py, d = Math.hypot(dx, dy);
          if (d < push.r && d > 1e-4) { const f = push.amt * smooth(0, 1, 1 - d / push.r) * pt.glow; x += (dx / d) * f; if (movable[k] === "xy") y += (dy / d) * f; }
        }
      }
      out[k] = portrait ? [y, x] : [x, y];
    }
    return { pts: out, pw, ph, navH, gap, portrait };
  }

  function rebuild(t) {
    const cfg = points(t, pointer), { pts, pw, ph, navH, gap } = cfg, r = 20 * S, depth = 13 * S, bev = 2.6 * S;
    const panelTop = navH + gap;
    const polys = [[[0, 0], [pw, 0], [pw, navH], [0, navH]]]; // nav in block px
    pattern.cells.forEach((c) => polys.push(c.map((k) => [pts[k][0] * pw, panelTop + pts[k][1] * ph])));
    polys.forEach((poly, i) => {
      const p = pieces[i];
      const inner = insetPolygon(poly, gap / 2 + bev);
      p.clip = "polygon(" + insetPolygon(poly, gap / 2 + bev + 1.5 * S).map((q) => q[0].toFixed(1) + "px " + q[1].toFixed(1) + "px").join(",") + ")";
      let cx = 0, cy = 0; poly.forEach((q) => { cx += q[0]; cy += q[1]; }); cx /= poly.length; cy /= poly.length;
      const loc = inner.map((q) => [q[0] - cx, -(q[1] - cy)]); // y up
      const shape = roundedShape(loc, r);
      const g = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: true, bevelThickness: bev, bevelSize: bev, bevelSegments: 3, curveSegments: 6 });
      g.translate(0, 0, -(depth + bev));
      p.mesh.geometry.dispose(); p.mesh.geometry = g;
      p.cx = cx - B.w / 2; p.cy = -(cy - B.h / 2);
      let mnx = 1e9, mxx = -1e9, mny = 1e9, mxy = -1e9; loc.forEach((q) => { mnx = Math.min(mnx, q[0]); mxx = Math.max(mxx, q[0]); mny = Math.min(mny, q[1]); mxy = Math.max(mxy, q[1]); });
      p.hw = (mxx - mnx) / 2; p.hh = (mxy - mny) / 2;
      if (p.txt) {
        const tg = new THREE.ShapeGeometry(roundedShape(loc, r), 6), pos = tg.attributes.position, uv = tg.attributes.uv;
        const rectX = 0, rectY = p.nav ? 0 : panelTop, rw = pw, rh = p.nav ? navH : ph;
        for (let k = 0; k < pos.count; k++) {
          const bx = pos.getX(k) + cx, by = cy - pos.getY(k);
          uv.setXY(k, (bx - rectX) / rw, 1 - (by - rectY) / rh);
        }
        p.txt.geometry.dispose(); p.txt.geometry = tg;
      }
    });
    lastBuild = t;
  }

  /* ---------- shatter / assemble ---------- */
  function planFlight() {
    pieces.forEach((p, i) => {
      const ang = Math.atan2(p.cy, p.cx) + (Math.random() - .5) * .6, sp = (0.9 + Math.random() * 0.8) * B.w * 0.55;
      p.vel = [Math.cos(ang) * sp, Math.sin(ang) * sp * 0.6 - B.h * 0.35, (420 + Math.random() * 380) * S];
      p.axis.set(Math.random() - .5, Math.random() - .5, Math.random() - .5).normalize();
      p.spin = 2.0 + Math.random() * 1.6;
    });
  }
  const DUR = 0.72, GRAV = 1.2;
  function flightOf(i, t, dir) {
    const delay = dir === "out" ? i * 0.045 : i * 0.03;
    const u = clamp((t - delay) / DUR, 0, 1);
    return dir === "out" ? easeInCubic(u) : 1 - easeOutBack(u);
  }
  api.shatter = () => { if (busy || mode !== "in") return; planFlight(); mode = "out"; modeT = 0; busy = true; };
  let pendingAssemble = false;
  api.assemble = () => { if (mode === "out" || (busy && mode !== "away")) { pendingAssemble = true; return; } if (mode !== "away") return; mode = "back"; modeT = 0; busy = true; };
  api.setPattern = (pt) => { pattern = pt; buildPieces(); planFlight(); lastBuild = -1; if (mode === "away") pieces.forEach((p) => (p.fly = 1)); };
  api.redraw = () => { Object.values(texMap).forEach((t) => (t.needsUpdate = true)); };
  api.relayout = () => { layout(); lastBuild = -1; };
  api.setPointer = (x, y, inside) => {
    pointer.x = x; pointer.y = y; pointer.inside = inside;
    pointer.nx = (x - B.x) / B.w; pointer.ny = (y - (B.y + B.h * 0.108 + 14 * S)) / (B.h - B.h * 0.108 - 14 * S);
  };
  if (startAway) { planFlight(); }
  layout();

  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(), tmpQ = new THREE.Quaternion(), tmpE = new THREE.Euler(), tmpV = new THREE.Vector3();
  const frame = (now) => {
    if (!running) return;
    const t = now / 1000, dt = Math.min(0.05, t - (frame.last || t)); frame.last = t;
    modeT += dt;
    /* global tilt */
    const px = pointer.inside ? clamp((pointer.x / W) * 2 - 1, -1, 1) : 0, py = pointer.inside ? clamp((pointer.y / H) * 2 - 1, -1, 1) : 0;
    const k = 1 - Math.exp(-dt / 0.3);
    flatT += dt; if (flatT > 0.033) { flatT = 0; flat = !!(isFlat && pointer.inside && isFlat(pointer.x, pointer.y)); }
    tilt.ty = flat ? 0 : THREE.MathUtils.degToRad((px * 7 - 1.2) * tiltScale); tilt.tx = flat ? 0 : THREE.MathUtils.degToRad((py * 5.5 - 0.8) * tiltScale);
    tilt.ry += (tilt.ty - tilt.ry) * k; tilt.rx += (tilt.tx - tilt.rx) * k;
    if (reduced) { tilt.ry = tilt.ty * .3; tilt.rx = tilt.tx * .3; }
    block.rotation.set(tilt.rx, tilt.ry, 0);
    pointer.glow += ((pointer.inside ? 1 : 0) - pointer.glow) * (1 - Math.exp(-dt / 0.18));
    uniforms.uGlow.value = glow ? pointer.glow : 0;
    /* pointer in world space (z = 0 plane) for the glass glow */
    uniforms.uPointer.value.set(pointer.x - W / 2, -(pointer.y - H / 2));
    /* geometry */
    if (lastBuild < 0 || t - lastBuild > 1 / 45) rebuild(t);
    /* hover pick */
    if (mode === "in" && !busy && pointer.inside) {
      ndc.set((pointer.x / W) * 2 - 1, -(pointer.y / H) * 2 + 1); ray.setFromCamera(ndc, camera);
      block.updateMatrixWorld(true);
      const hit = ray.intersectObjects(pieces.map((p) => p.mesh), false)[0];
      hovered = hit ? pieces.findIndex((p) => p.mesh === hit.object) : -1;
    } else hovered = -1;
    /* per-piece motion */
    pieces.forEach((p, i) => {
      const hov = i === hovered && !reduced;
      const target = hov ? (p.nav ? lift[1] : lift[0]) * S : 0;
      let ttx = 0, tty = 0;
      if (hov && !(pattern.noTip && pattern.noTip.includes(i))) {
        const wp = tmpV.set(p.cx, p.cy, 0).applyMatrix4(block.matrixWorld);
        const dx = clamp((pointer.x - W / 2 - wp.x) / p.hw, -1, 1), dyUp = clamp((-(pointer.y - H / 2) - wp.y) / p.hh, -1, 1);
        tty = dx * tip; ttx = -dyUp * tip;
      }
      const spring = (x, v, tg) => { const a = 170 * (tg - x) - 19 * v; v += a * dt; return [x + v * dt, v]; };
      [p.lift, p.lv] = spring(p.lift, p.lv, target); [p.tx, p.txv] = spring(p.tx, p.txv, ttx); [p.ty, p.tyv] = spring(p.ty, p.tyv, tty);
      p.hover += ((hov ? 1 : 0) - p.hover) * (1 - Math.exp(-dt / 0.12));
      p.mat.iridescence = iridescence + 0.3 * p.hover; p.mat.envMapIntensity = env * (1 + 0.9 * p.hover);
      /* flight */
      let f = 0;
      if (mode === "out") f = flightOf(i, modeT, "out"); else if (mode === "away") f = 1; else if (mode === "back") f = flightOf(i, modeT, "back");
      p.fly = f;
      const gx = p.vel[0] * f, gy = p.vel[1] * f - GRAV * B.h * 0.5 * f * f, gz = p.vel[2] * f;
      tmpQ.setFromAxisAngle(p.axis, p.spin * f);
      p.grp.position.set(p.cx + gx, p.cy + gy, p.lift + gz);
      p.grp.quaternion.copy(tmpQ).multiply(new THREE.Quaternion().setFromEuler(tmpE.set(p.tx, p.ty, 0)));
    });
    if (busy) {
      const total = DUR + pieces.length * 0.045 + 0.05;
      if (modeT > total) { mode = mode === "out" ? "away" : "in"; busy = false; api.onSettled && api.onSettled(mode); if (pendingAssemble && mode === "away") { pendingAssemble = false; mode = "back"; modeT = 0; busy = true; } }
    }
    /* DOM layer homography */
    block.updateMatrixWorld(true); camera.updateMatrixWorld(true);
    if (onProject) {
      const proj = [[-B.w / 2, B.h / 2], [B.w / 2, B.h / 2], [B.w / 2, -B.h / 2], [-B.w / 2, -B.h / 2]].map(([x, y]) => {
        const v = tmpV.set(x, y, 0).applyMatrix4(block.matrixWorld).project(camera); return [(v.x + 1) / 2 * W, (1 - v.y) / 2 * H];
      });
      const h = homography([[0, 0], [B.w, 0], [B.w, B.h], [0, B.h]], proj);
      onProject(`matrix3d(${h[0]},${h[3]},0,${h[6]},${h[1]},${h[4]},0,${h[7]},0,0,1,0,${h[2]},${h[5]},0,1)`, mode, busy);
    }
    if (onPiece) {
      pieces.forEach((p, i) => {
        const c = [[-B.w / 2, B.h / 2], [B.w / 2, B.h / 2], [B.w / 2, -B.h / 2], [-B.w / 2, -B.h / 2]].map(([x, y]) => {
          const v = tmpV.set(x - p.cx, y - p.cy, 0).applyMatrix4(p.grp.matrixWorld).project(camera); return [(v.x + 1) / 2 * W, (1 - v.y) / 2 * H];
        });
        const h = homography([[0, 0], [B.w, 0], [B.w, B.h], [0, B.h]], c);
        onPiece(i, `matrix3d(${h[0]},${h[3]},0,${h[6]},${h[1]},${h[4]},0,${h[7]},0,0,1,0,${h[2]},${h[5]},0,1)`, p.clip, mode === "away");
      });
    }
    api.onFrame && api.onFrame(dt, mode, busy);
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  addEventListener("resize", () => api.relayout());
  addEventListener("pointermove", (e) => api.setPointer(e.clientX, e.clientY, true), { passive: true });
  document.addEventListener("pointerleave", () => { pointer.inside = false; });
  addEventListener("blur", () => { pointer.inside = false; });
  api.setBlockVisible = (v) => (block.visible = v);
  api.THREE = THREE; api.glassMaterial = glassMaterial;
  api.dispose = () => { running = false; renderer.dispose(); };
  return api;
}
export { THREE };

/* Orbit Pixels: glass skin behaviours. Cosmetic only; never touches app state.
   glass.js draws the shards (three.js, vendored in ./vendor). Each block of content lives on its own layer
   (.lay) which is mapped onto its shard every frame, so lifting, tilting and shattering carry the content with the glass. */
import { createGlass, THREE } from "./glass.js";

const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const safe = (fn) => { try { fn(); } catch (e) { console.warn("[fx]", e); } };
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
const hasGL = (() => { try { return !!document.createElement("canvas").getContext("webgl2"); } catch { return false; } })();
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const until = (fn, ms = 6000) => new Promise((res) => { const t0 = performance.now(); (function poll() { if (fn() || performance.now() - t0 > ms) res(); else setTimeout(poll, 40); })(); });

/* Cut patterns are drawn for the layout: every block of content sits on its own shard and no rim runs through text.
   Coordinates are panel-normalised (x right, y down). */
const ORBIT_PATTERN = {
  points: { TL: [0, 0], TR: [1, 0], BL: [0, 1], BR: [1, 1], T1: [0.706, 0], M1: [0.722, 0.43], E1: [1, 0.43], B1: [0.734, 0.835], D0: [0, 0.830], D1: [1, 0.842] },
  cells: [["TL", "T1", "M1", "B1", "D0"], ["T1", "TR", "E1", "M1"], ["M1", "E1", "D1", "B1"], ["D0", "D1", "BR", "BL"]],
  movable: { T1: "x", M1: "x", B1: "x" }, seeds: { T1: [14, 0.4], M1: [17, 2.2], B1: [12, 4.1] },
  drift: { x: 0.004, y: 0 }, push: { r: 0.5, amt: 0.01 }, transpose: false,
  noTip: [1],                       // the live render must not tip: app.js maps the pointer through getBoundingClientRect
};
const SIM_PATTERN = {
  points: { TL: [0, 0], TR: [1, 0], BL: [0, 1], BR: [1, 1] }, cells: [["TL", "TR", "BR", "BL"]],
  movable: {}, seeds: {}, drift: { x: 0, y: 0 }, push: { r: 0.5, amt: 0 }, transpose: false, noTip: [1],
};
const LAYERS = { orbit: ["lay-nav", "lay-a", "lay-b", "lay-c", "lay-d"], sim: ["lay-nav", "lay-sim"] };

// The page block fills most of the window; the Simulator workspace gets an even larger one.
let simMode = false, glass = null;
const getBlock = () => {
  const W = innerWidth, H = innerHeight, small = W < 700;
  const mx = small ? 12 : W * (simMode ? 0.016 : 0.03), my = small ? 12 : H * (simMode ? 0.026 : 0.045);
  return { x: mx, y: my, w: W - mx * 2, h: H - my * 2 };
};
const side = $("#side-panel"), back = $("#back");
const root = document.documentElement;
function sizeLayer() {
  const B = getBlock();
  root.style.setProperty("--bw", B.w + "px"); root.style.setProperty("--bh", B.h + "px"); root.style.setProperty("--S", B.w / 1730 + "px");
  if (!glass) $$(".lay").forEach((l) => { l.style.left = B.x + "px"; l.style.top = B.y + "px"; });
}
sizeLayer(); addEventListener("resize", sizeLayer);

const openSecond = (focus) => {
  side.classList.remove("off"); side.classList.add("on"); back.style.display = "block";
  if (focus === "about") setTimeout(() => $("#card-about")?.scrollIntoView({ behavior: "smooth", block: "start" }), 400);
  if (focus === "demos") setTimeout(() => $("#card-demos")?.scrollIntoView({ behavior: "smooth", block: "start" }), 400);
};
const closeSecond = () => { side.classList.add("off"); side.classList.remove("on"); back.style.display = "none"; };

if (reduce || !hasGL) {
  /* static mode: flat block, plain overlay for the second view */
  root.classList.add("static");
  $$(".lay").forEach((l) => (l.style.visibility = "visible"));
  $$("[data-open]").forEach((b) => b.addEventListener("click", () => openSecond(b.dataset.open)));
  back.addEventListener("click", closeSecond);
  addEventListener("keydown", (e) => { if (e.key === "Escape") closeSecond(); });
  side.style.background = "#050507";
  const simView = $("#simulator-view");
  if (simView) new MutationObserver(() => { document.body.classList.toggle("sim", !simView.classList.contains("hidden")); }).observe(simView, { attributes: true, attributeFilter: ["class"] });
} else {
  await document.fonts.ready;
  $$(".lay").forEach((l) => { l.style.left = "0px"; l.style.top = "0px"; }); // each matrix3d already carries the position
  const els = Object.fromEntries($$(".lay").map((l) => [l.id, l]));
  let layerSet = LAYERS.orbit;
  glass = createGlass({
    canvas: $("#glass"), getBlock, startAway: true, textures: null, pattern: ORBIT_PATTERN,
    // no tilt while the pointer is over the live render / simulator, so app.js pointer maths (getBoundingClientRect) stays exact
    isFlat: (x, y) => { const el = document.elementFromPoint(x, y); return !!(el && el.closest && el.closest("#viewport-wrap,#simulator-view")); },
    onPiece: (i, matrix, clip, away) => {
      const el = els[layerSet[i]]; if (!el) return;
      el.style.transform = matrix; el.style.clipPath = clip; el.style.visibility = away || !clip ? "hidden" : "visible";
    },
  });
  addEventListener("resize", () => glass.relayout());
  const simView = $("#simulator-view");
  const applyWorkspace = () => {
    const on = !simView.classList.contains("hidden"); if (on === simMode) return;
    simMode = on; document.body.classList.toggle("sim", on); sizeLayer();
    layerSet = on ? LAYERS.sim : LAYERS.orbit; glass.setPattern(on ? SIM_PATTERN : ORBIT_PATTERN); glass.relayout();
  };
  if (simView) new MutationObserver(applyWorkspace).observe(simView, { attributes: true, attributeFilter: ["class"] });
  setTimeout(() => glass.assemble(), 120); // load: the page flies in

  /* ----- the Back sliver: a thin smoked-glass shard ----- */
  const { scene } = glass, mat = glass.glassMaterial({ iri: 0.35, withGlow: false });
  const sliver = new THREE.Group(); scene.add(sliver); sliver.scale.setScalar(0.0001);
  let mesh = null, sT = 0, sGoal = 0, hoverBack = false;
  const buildSliver = () => {
    const W = innerWidth, H = innerHeight, k = W / 1918;
    const f = [[.147, .243], [.252, .169], [.287, .277], [.151, .258]].map(([x, y]) => [x * W - W / 2, -(y * H - H / 2)]);
    const cx = f.reduce((a, p) => a + p[0], 0) / 4, cy = f.reduce((a, p) => a + p[1], 0) / 4, loc = f.map(([x, y]) => [x - cx, y - cy]);
    const s = new THREE.Shape(), r = 7 * k, n = 4;
    for (let i = 0; i < n; i++) {
      const p = loc[i], a = loc[(i + n - 1) % n], b = loc[(i + 1) % n], la = Math.hypot(a[0] - p[0], a[1] - p[1]), lb = Math.hypot(b[0] - p[0], b[1] - p[1]);
      const i1 = [p[0] + (a[0] - p[0]) / la * r, p[1] + (a[1] - p[1]) / la * r], o1 = [p[0] + (b[0] - p[0]) / lb * r, p[1] + (b[1] - p[1]) / lb * r];
      if (i === 0) s.moveTo(i1[0], i1[1]); else s.lineTo(i1[0], i1[1]); s.quadraticCurveTo(p[0], p[1], o1[0], o1[1]);
    }
    s.closePath();
    const g = new THREE.ExtrudeGeometry(s, { depth: 11 * k, bevelEnabled: true, bevelThickness: 2.4 * k, bevelSize: 2.4 * k, bevelSegments: 3, curveSegments: 6 });
    g.translate(0, 0, -13 * k);
    if (mesh) { mesh.geometry.dispose(); mesh.geometry = g; } else { mesh = new THREE.Mesh(g, mat); sliver.add(mesh); }
    sliver.position.set(cx, cy, 0);
  };
  buildSliver(); addEventListener("resize", buildSliver);
  back.addEventListener("mouseenter", () => (hoverBack = true)); back.addEventListener("mouseleave", () => (hoverBack = false));
  let last = performance.now();
  glass.onFrame = () => {
    const now = performance.now(), dt = (now - last) / 1000; last = now;
    sT += (sGoal - sT) * (1 - Math.exp(-dt / 0.14)); sliver.scale.setScalar(Math.max(0.0001, sT)); sliver.visible = sT > 0.002;
    const wob = Math.sin(now / 1000 * 6.4) * 0.035 + Math.sin(now / 1000 * 5.1 + 1.3) * 0.03, tip = hoverBack ? 0.14 : 0;
    sliver.rotation.set(0.08 + wob * 0.6 - tip * 0.6, -0.16 + wob * 0.5 + tip * 0.5, 0);
  };

  /* ----- switching workspace (Orbit Pixels / Simulator): the glass breaks with its content, the workspace swaps while everything is
           off screen, and the glass reassembles at the new size ----- */
  let swapping = false;
  ["#tab-orbit", "#tab-sim"].forEach((sel) => {
    const tab = $(sel); if (!tab) return;
    tab.addEventListener("click", async (e) => {
      if (tab._pass) { tab._pass = false; return; }
      if (swapping || tab.classList.contains("active") || glass.state() !== "in") return;
      e.stopImmediatePropagation(); swapping = true; glass.shatter();
      await until(() => glass.state() === "away");
      tab._pass = true; tab.click(); await until(() => simMode === !$("#simulator-view").classList.contains("hidden"), 600);
      await new Promise((r) => setTimeout(r, 120)); glass.assemble(); swapping = false;
    }, true);
  });

  /* ----- shatter to the second view, and back ----- */
  const shatter = (focus) => {
    if (glass.state() !== "in") return; glass.shatter();
    setTimeout(() => { openSecond(focus); sGoal = 1; }, 280);
  };
  const reassemble = () => { closeSecond(); sGoal = 0; setTimeout(() => glass.assemble(), 200); };
  $$("[data-open]").forEach((b) => b.addEventListener("click", (e) => { e.preventDefault(); shatter(b.dataset.open); }));
  back.addEventListener("click", reassemble);
  addEventListener("keydown", (e) => { if (e.key === "Escape" && side.classList.contains("on")) reassemble(); });
  ["#btn-solve", "#btn-demo"].forEach((s) => { const b = $(s); if (b) b.addEventListener("click", () => setTimeout(reassemble, 350)); });
  addEventListener("orbit:close-panel", () => { if (side.classList.contains("on")) reassemble(); });
}

/* ---------- BlurText: headline words blur in ---------- */
safe(() => {
  const el = $("#evolution-status"); if (!el) return; let last = el.textContent, busy = false;
  const render = (text) => {
    busy = true; obs.disconnect(); el.textContent = "";
    text.split(/(\s+)/).forEach((w, i) => {
      if (/^\s+$/.test(w)) { el.appendChild(document.createTextNode(" ")); return; }
      const s = document.createElement("span"); s.className = "bt-w"; s.textContent = w; el.appendChild(s);
      if (!reduce) s.animate([{ filter: "blur(10px)", opacity: 0, transform: "translateY(-24px)" }, { filter: "blur(5px)", opacity: .5, transform: "translateY(3px)", offset: .5 }, { filter: "blur(0px)", opacity: 1, transform: "none" }], { duration: 900, delay: (i / 2) * 90, easing: "cubic-bezier(.33,1,.68,1)", fill: "backwards" });
    });
    busy = false; observe();
  };
  const obs = new MutationObserver(() => { if (busy) return; const t = el.textContent; if (t === last) return; last = t; render(t); });
  const observe = () => obs.observe(el, { childList: true, characterData: true, subtree: true }); render(last);
});
/* caption detail: mask slide */
safe(() => {
  const el = $("#evolution-detail"); if (!el || reduce) return; let last = el.textContent;
  const obs = new MutationObserver(() => {
    const next = el.textContent; if (next === last) return; const prev = last; last = next; obs.disconnect();
    el.textContent = ""; const o = document.createElement("span"), n = document.createElement("span"); o.textContent = prev; n.textContent = next; el.append(o, n);
    const opt = { duration: 650, easing: "cubic-bezier(.2,.8,.2,1)", fill: "both" };
    n.animate([{ transform: "translateY(105%)" }, { transform: "translateY(0)" }], opt); o.animate([{ transform: "translateY(0)" }, { transform: "translateY(-105%)" }], opt).onfinish = () => o.remove(); observe();
  });
  const observe = () => obs.observe(el, { childList: true, characterData: true, subtree: true }); observe();
});
/* CountUp for the ledger */
safe(() => {
  const grid = $("#stats-grid"); if (!grid || reduce) return;
  const run = (el) => {
    if (el.dataset.cu) return; el.dataset.cu = "1";
    const m = /^(\D*)(\d[\d,]*(?:\.\d+)?)(\D*)$/.exec(el.textContent.trim()); if (!m) return; const num = parseFloat(m[2].replace(/,/g, "")); if (!(num >= 10)) return;
    const dec = (m[2].split(".")[1] || "").length, comma = m[2].includes(","), t0 = performance.now();
    const fmt = (v) => { let s = v.toFixed(dec); if (comma) { const [i, f] = s.split("."); s = i.replace(/\B(?=(\d{3})+(?!\d))/g, ",") + (f ? "." + f : ""); } return m[1] + s + m[3]; };
    const tick = (now) => { const p = clamp((now - t0) / 1300, 0, 1); el.textContent = fmt(num * (1 - Math.pow(1 - p, 3))); if (p < 1) requestAnimationFrame(tick); else el.textContent = m[0]; }; requestAnimationFrame(tick);
  };
  new MutationObserver(() => $$(".v", grid).forEach(run)).observe(grid, { childList: true }); $$(".v", grid).forEach(run);
});
/* the shelf: formed images stand on a curved arc */
safe(() => {
  const list = $("#sequence-list"); if (!list) return;
  const layout = () => {
    const fr = $$(".sequence-frame", list); if (!fr.length) return; let a = fr.findIndex((f) => f.classList.contains("active")); if (a < 0) a = 0;
    fr.forEach((f, i) => {
      const r = i - a, ar = Math.abs(r), o = ar < 1 ? 1 - ar : 0, x = Math.sign(r) * (ar * 40 + (ar >= 1 ? 26 : ar * 26)), z = -ar * 46 + o * 34;
      f.style.transform = `translate3d(${x}px,${Math.min(ar, 6) * 2}px,${z}px) rotateY(${Math.sign(r) * Math.min(1, ar) * 62 * (1 - o)}deg) scale(${(1 / (1 + ar * .12)) * (1 + o * .28)})`;
      f.style.filter = `brightness(${1 - Math.min(.5, ar * .11)})`; f.style.zIndex = 100 - Math.round(ar * 10);
    });
  };
  new MutationObserver(layout).observe(list, { childList: true, subtree: true, attributes: true, attributeFilter: ["class"] }); layout();
});
/* 3D view opens like ink spreading from the pixel you clicked */
safe(() => {
  const wrap = $("#viewport-wrap"), tc = $("#three-container"); if (!wrap || !tc) return; let pt = null;
  wrap.addEventListener("pointerdown", (e) => { const r = wrap.getBoundingClientRect(); pt = [e.clientX - r.left, e.clientY - r.top]; }, true);
  new MutationObserver(() => {
    if (tc.classList.contains("hidden") || reduce) return; const r = wrap.getBoundingClientRect(), [x, y] = pt || [r.width / 2, r.height / 2], far = Math.hypot(Math.max(x, r.width - x), Math.max(y, r.height - y)) * 1.05;
    tc.animate([{ clipPath: `circle(0px at ${x}px ${y}px)` }, { clipPath: `circle(${far}px at ${x}px ${y}px)` }], { duration: 950, easing: "cubic-bezier(.76,0,.18,1)" });
  }).observe(tc, { attributes: true, attributeFilter: ["class"] });
});

/* errors / notices from app.js are mirrored as a toast on the main page (the old sidebar is now the second view) */
safe(() => {
  const err = $("#upload-error"); if (!err) return;
  const toast = document.createElement("div"); toast.id = "toast"; document.body.appendChild(toast); let tm = 0;
  const show = () => {
    if (err.classList.contains("hidden") || !err.textContent.trim()) return;
    toast.textContent = err.textContent; toast.classList.add("on"); clearTimeout(tm); tm = setTimeout(() => toast.classList.remove("on"), 9000);
  };
  new MutationObserver(show).observe(err, { attributes: true, attributeFilter: ["class"], childList: true, characterData: true, subtree: true });
});

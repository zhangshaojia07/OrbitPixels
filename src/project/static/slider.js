/* Wake slider: a vanilla port of the "WakeSlider" from React Bits (MIT + Commons Clause).
   Progressive enhancement: every <input type="range"> keeps working (value, min/max/step, 'input' and 'change' events,
   programmatic changes). The native control is hidden and replaced by the bar slider. */
(() => {
  "use strict";
  const SETTLE = 9.23, FULL_SPEED = 320, MIN_REACH = 1.5, FLAT = 0.002;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const smooth = (s) => s * s * (3 - 2 * s);
  const BAR = 5, GAP = 3;

  function enhance(input, o = {}) {
    if (input.dataset.wake) return; input.dataset.wake = "1";
    const opt = { reach: 5, skew: 0.6, glide: 0.3, smoothing: 100, sensitivity: 1, ...o };
    const root = document.createElement("div"); root.className = "wake";
    const track = document.createElement("div"); track.className = "wake-track";
    const handle = document.createElement("button"); handle.type = "button"; handle.className = "wake-handle"; handle.setAttribute("role", "slider");
    root.append(track); track.append(handle);
    input.before(root); input.classList.add("wake-native"); input.tabIndex = -1;
    const lab = input.labels && input.labels[0];
    handle.setAttribute("aria-label", (lab && lab.textContent.trim()) || input.getAttribute("aria-label") || "Value");

    let bars = [], crests = [], nBars = 0;
    const num = (k, d) => { const v = parseFloat(input[k]); return Number.isFinite(v) ? v : d; };
    const range = () => ({ min: num("min", 0), max: num("max", 100), step: num("step", 1) });
    const pctOf = () => { const { min, max } = range(); return max > min ? ((parseFloat(input.value) - min) / (max - min)) * 100 : 0; };
    const snap = (v) => {
      const { min, max, step } = range(); if (!(max > min)) return min; if (!(step > 0)) return clamp(v, min, max);
      const n = Math.round((v - min) / step); return +clamp(min + n * step, min, max).toFixed(6);
    };

    let head = pctOf(), vel = 0, speed = 0, sv = 0, target = head, raf = 0, last = 0, lastAmp = 0, rest = 0.34;
    const w0 = SETTLE / opt.glide, wv = 2000 / opt.smoothing;

    const paint = (force) => {
      if (!nBars) return;
      const h = (head / 100) * (nBars - 1), v = reduce ? 0 : speed;
      const amp = smooth(clamp((Math.abs(v) * opt.sensitivity) / FULL_SPEED, 0, 1)), dir = Math.sign(v) || 1;
      const r = MIN_REACH + (opt.reach - MIN_REACH) * amp, behind = r * (1 + opt.skew), ahead = r * (1 - 0.5 * opt.skew);
      const lit = Math.round(h), flat = !force && amp < FLAT && lastAmp < FLAT;
      for (let i = 0; i < nBars; i++) {
        const el = bars[i]; if (!el) continue;
        const on = i <= lit ? "true" : "false"; if (el.dataset.on !== on) el.dataset.on = on;
        if (flat) continue;
        const d = i - h, R = d * dir < 0 ? behind : ahead, lift = Math.abs(d) < R ? amp * Math.cos((Math.PI * d) / (2 * R)) ** 2 : 0;
        el.style.transform = `scaleY(${rest + lift * (1 - rest)})`; crests[i].style.opacity = String(lift);
      }
      lastAmp = amp;
    };
    const build = () => {
      rest = parseFloat(getComputedStyle(root).getPropertyValue("--wk-rest")) || 0.34;
      const w = track.clientWidth || 200, n = Math.max(10, Math.floor((w + GAP) / (BAR + GAP)));
      if (n === nBars) return; nBars = n;
      bars.forEach((b) => b.remove()); bars = []; crests = [];
      for (let i = 0; i < n; i++) {
        const b = document.createElement("span"); b.className = "wake-bar"; const c = document.createElement("span"); c.className = "wake-crest";
        b.append(c); track.insertBefore(b, handle); bars.push(b); crests.push(c);
      }
      paint(true);
    };
    const tick = (now) => {
      raf = 0; const dt = Math.min(0.05, (now - last) / 1000 || 0.016); last = now;
      if (reduce) { head = target; vel = 0; speed = 0; sv = 0; }
      else {
        const n = 4, h = dt / n;
        for (let i = 0; i < n; i++) {
          vel += (w0 * w0 * (target - head) - 2 * w0 * vel) * h; head += vel * h;
          sv += (wv * wv * (vel - speed) - 2.5 * wv * sv) * h; speed += sv * h;
        }
      }
      paint(false);
      if (Math.abs(vel) > 0.02 || Math.abs(target - head) > 0.02 || Math.abs(speed) > 0.5 || Math.abs(sv) > 0.5) raf = requestAnimationFrame(tick);
      else { head = target; vel = speed = sv = 0; paint(true); }
    };
    const wake = () => { if (!raf) { last = performance.now(); raf = requestAnimationFrame(tick); } };

    let pid = null, dragged = false;
    const commitX = (x) => {
      const r = track.getBoundingClientRect(); if (!r.width) return;
      const { min, max } = range(), val = snap(min + clamp((x - r.left) / r.width, 0, 1) * (max - min));
      if (String(val) !== String(parseFloat(input.value))) { input.value = val; input.dispatchEvent(new Event("input", { bubbles: true })); dragged = true; }
      target = pctOf(); wake();
    };
    track.addEventListener("pointerdown", (e) => {
      if (input.disabled || pid !== null) return; pid = e.pointerId; dragged = false;
      try { track.setPointerCapture(pid); } catch (_) {}
      root.removeAttribute("data-instant"); handle.focus({ preventScroll: true }); commitX(e.clientX);
    });
    track.addEventListener("pointermove", (e) => { if (e.pointerId === pid) commitX(e.clientX); });
    const end = (e) => {
      if (e.pointerId !== pid) return;
      try { track.releasePointerCapture(pid); } catch (_) {}
      pid = null; if (dragged) input.dispatchEvent(new Event("change", { bubbles: true }));
    };
    track.addEventListener("pointerup", end); track.addEventListener("pointercancel", end);
    handle.addEventListener("keydown", (e) => {
      if (input.disabled) return; const { min, max, step } = range(), cur = parseFloat(input.value) || 0;
      const k = { ArrowRight: cur + step, ArrowUp: cur + step, ArrowLeft: cur - step, ArrowDown: cur - step, PageUp: cur + step * 10, PageDown: cur - step * 10, Home: min, End: max }[e.key];
      if (k === undefined) return; e.preventDefault(); root.setAttribute("data-instant", "true");
      input.value = snap(k); input.dispatchEvent(new Event("input", { bubbles: true })); input.dispatchEvent(new Event("change", { bubbles: true }));
      target = head = pctOf(); vel = speed = sv = 0; paint(true);
    });

    // keep in sync with values and state the app changes in code
    let lastVal = input.value, lastDis = input.disabled, lastMax = input.max;
    const sync = () => {
      if (input.value !== lastVal || input.max !== lastMax) { lastVal = input.value; lastMax = input.max; target = pctOf(); wake(); }
      if (input.disabled !== lastDis) { lastDis = input.disabled; root.toggleAttribute("aria-disabled", lastDis); }
      const r = range(); handle.setAttribute("aria-valuemin", r.min); handle.setAttribute("aria-valuemax", r.max); handle.setAttribute("aria-valuenow", parseFloat(input.value));
    };
    setInterval(sync, 160); sync();
    new ResizeObserver(build).observe(track); build(); target = head = pctOf(); paint(true);
  }

  const init = (scope = document) => scope.querySelectorAll('input[type="range"]').forEach((i) => enhance(i));
  window.WakeSlider = { enhance, init };
  const go = () => { init(); new MutationObserver(() => init()).observe(document.body, { childList: true, subtree: true }); };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", go); else go();
})();

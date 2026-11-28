/**
 * WebGL2 Image (grid) view: renders all pixel planetary systems analytically
 * on the GPU, supports pan/zoom/hover/click, and runs an off-screen readPixels
 * self-check against the solver's targets.
 */

import { profileUniforms } from './kinematics.js';
import { VERT_SRC, FRAG_SRC } from './shaders.js';

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(s));
  }
  return s;
}

export class ImageView {
  constructor(canvas, { onHover, onClickCell }) {
    this.canvas = canvas;
    this.onHover = onHover;
    this.onClickCell = onClickCell;

    const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: false });
    if (!gl) throw new Error('WebGL2 is required');
    this.gl = gl;

    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT_SRC));
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FRAG_SRC));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(prog));
    }
    this.prog = prog;
    this.vao = gl.createVertexArray();

    this.u = {};
    for (const name of [
      'u_c1', 'u_c2', 'u_grid', 'u_cam', 'u_viewport',
      'u_v0', 'u_t', 'u_s1', 'u_beta', 'u_A', 'u_B',
      'u_R0', 'u_rp', 'u_albedo', 'u_bg', 'u_hover', 'u_linear_out',
    ]) {
      this.u[name] = gl.getUniformLocation(prog, name);
    }

    this.texC1 = null;
    this.texC2 = null;
    this.data = null;
    this.hover = [-1, -1];

    // Camera in grid coordinates: center (cx, cy), half-height halfH
    this.cam = { cx: 0.5, cy: 0.5, halfH: 0.55 };
    this.homeCam = { cx: 0.5, cy: 0.5, halfH: 0.55 };
    this.interactive = true;

    this._bindEvents();
  }

  _makeFloatTex(W, H, rgbFloat32) {
    const gl = this.gl;
    const rgba = new Float32Array(W * H * 4);
    for (let i = 0; i < W * H; i++) {
      rgba[i * 4 + 0] = rgbFloat32[i * 3 + 0];
      rgba[i * 4 + 1] = rgbFloat32[i * 3 + 1];
      rgba[i * 4 + 2] = rgbFloat32[i * 3 + 2];
      rgba[i * 4 + 3] = 1.0;
    }
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, W, H, 0, gl.RGBA, gl.FLOAT, rgba);
    return tex;
  }

  setData(data) {
    const gl = this.gl;
    if (this.texC1) gl.deleteTexture(this.texC1);
    if (this.texC2) gl.deleteTexture(this.texC2);
    this.data = data;
    const [H, W] = data.shape;
    this.texC1 = this._makeFloatTex(W, H, data.c1);
    this.texC2 = this._makeFloatTex(W, H, data.c2);
    this.resetCamera();
  }

  resetCamera() {
    if (!this.data) return;
    const [H, W] = this.data.shape;
    const aspect = Math.max(0.1, this.canvas.clientWidth / Math.max(1, this.canvas.clientHeight));
    const halfH = Math.max(H / 2, (W / 2) / aspect) * 1.06;
    this.homeCam = { cx: W / 2, cy: H / 2, halfH };
    this.cam = { ...this.homeCam };
  }

  cellZoomCamera(col, row) {
    // Camera framed tightly around cell (col, row) so the 2x2 sun square fills the smaller viewport axis
    const aspect = Math.max(0.1, this.canvas.clientWidth / Math.max(1, this.canvas.clientHeight));
    const halfH = aspect >= 1 ? 0.5 : 0.5 / aspect;
    return { cx: col + 0.5, cy: row + 0.5, halfH };
  }

  _getHalfW() {
    const aspect = Math.max(0.1, this.canvas.clientWidth / Math.max(1, this.canvas.clientHeight));
    return this.cam.halfH * aspect;
  }

  screenToGrid(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const nx = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ny = ((clientY - rect.top) / rect.height) * 2 - 1;
    const halfW = this._getHalfW();
    return [this.cam.cx + nx * halfW, this.cam.cy + ny * this.cam.halfH];
  }

  _bindEvents() {
    let down = null;
    let dragged = false;

    this.canvas.addEventListener('pointerdown', (e) => {
      if (!this.interactive || !this.data) return;
      down = { x: e.clientX, y: e.clientY, cx: this.cam.cx, cy: this.cam.cy };
      dragged = false;
      this.canvas.setPointerCapture(e.pointerId);
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (!this.interactive || !this.data) return;
      if (down) {
        const dx = e.clientX - down.x;
        const dy = e.clientY - down.y;
        if (Math.hypot(dx, dy) > 5) dragged = true;
        if (dragged) {
          const rect = this.canvas.getBoundingClientRect();
          const halfW = this._getHalfW();
          this.cam.cx = down.cx - (dx / rect.width) * 2 * halfW;
          this.cam.cy = down.cy - (dy / rect.height) * 2 * this.cam.halfH;
        }
      }
      const [gx, gy] = this.screenToGrid(e.clientX, e.clientY);
      const [H, W] = this.data.shape;
      const col = Math.floor(gx);
      const row = Math.floor(gy);
      if (col >= 0 && col < W && row >= 0 && row < H) {
        if (this.hover[0] !== col || this.hover[1] !== row) {
          this.hover = [col, row];
          this.onHover?.(col, row);
        }
      } else if (this.hover[0] !== -1) {
        this.hover = [-1, -1];
        this.onHover?.(-1, -1);
      }
    });

    this.canvas.addEventListener('pointerup', (e) => {
      if (!down) return;
      const wasDrag = dragged;
      down = null;
      if (!wasDrag && this.interactive && this.data) {
        const [gx, gy] = this.screenToGrid(e.clientX, e.clientY);
        const [H, W] = this.data.shape;
        const col = Math.floor(gx);
        const row = Math.floor(gy);
        if (col >= 0 && col < W && row >= 0 && row < H) {
          this.onClickCell?.(col, row);
        }
      }
    });

    this.canvas.addEventListener('wheel', (e) => {
      if (!this.interactive || !this.data) return;
      e.preventDefault();
      const [gx, gy] = this.screenToGrid(e.clientX, e.clientY);
      const factor = Math.exp(e.deltaY * 0.0014);
      const [H, W] = this.data.shape;
      const maxHalfH = Math.max(H, W) * 1.2;
      const newHalfH = Math.max(0.45, Math.min(maxHalfH, this.cam.halfH * factor));
      const ratio = newHalfH / this.cam.halfH;
      this.cam.cx = gx + (this.cam.cx - gx) * ratio;
      this.cam.cy = gy + (this.cam.cy - gy) * ratio;
      this.cam.halfH = newHalfH;
    }, { passive: false });
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  render(t) {
    this.resize();
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    if (!this.data) {
      gl.clearColor(0.02, 0.03, 0.09, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      return;
    }
    this._draw(t, this.cam.cx, this.cam.cy, this._getHalfW(), this.cam.halfH,
      this.canvas.width, this.canvas.height, false);
  }

  _draw(t, cx, cy, halfW, halfH, vw, vh, linearOut) {
    const gl = this.gl;
    const p = this.data.params;
    const [H, W] = this.data.shape;
    const uni = profileUniforms(t, p.ramp, p.t1);

    gl.useProgram(this.prog);
    gl.bindVertexArray(this.vao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texC1);
    gl.uniform1i(this.u.u_c1, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.texC2);
    gl.uniform1i(this.u.u_c2, 1);

    gl.uniform2f(this.u.u_grid, W, H);
    gl.uniform4f(this.u.u_cam, cx, cy, halfW, halfH);
    gl.uniform2f(this.u.u_viewport, vw, vh);
    gl.uniform1f(this.u.u_v0, p.v0);
    gl.uniform1f(this.u.u_t, t);
    gl.uniform1f(this.u.u_s1, uni.s1);
    gl.uniform1f(this.u.u_beta, uni.beta);
    gl.uniform1f(this.u.u_A, uni.A);
    gl.uniform1f(this.u.u_B, uni.B);
    gl.uniform3fv(this.u.u_R0, this.data.R0);
    gl.uniform1f(this.u.u_rp, p.rp);
    gl.uniform1f(this.u.u_albedo, p.albedo);
    gl.uniform3fv(this.u.u_bg, p.bg_linear);
    gl.uniform2f(this.u.u_hover, this.hover[0], this.hover[1]);
    gl.uniform1i(this.u.u_linear_out, linearOut ? 1 : 0);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  /**
   * Off-screen WebGL readPixels self-check at t=15 and t=30.
   * Renders each cell at `ppc` x `ppc` pixels, averages them, unmaps, and
   * returns the 99.9th-percentile sRGB error (in 0..255) against the target images.
   */
  selfCheck() {
    if (!this.data) return null;
    const gl = this.gl;
    const [H, W] = this.data.shape;
    const ppc = Math.max(4, Math.min(8, Math.floor(1024 / Math.max(W, H))));
    const fw = W * ppc;
    const fh = H * ppc;

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, fw, fh, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);

    const buf = new Uint8Array(fw * fh * 4);
    const { lo, scale } = this.data;
    const mode = this.data.params.mode;

    const evalAt = (T, targetU8) => {
      gl.viewport(0, 0, fw, fh);
      this._draw(T, W / 2, H / 2, W / 2, H / 2, fw, fh, true);
      gl.readPixels(0, 0, fw, fh, gl.RGBA, gl.UNSIGNED_BYTE, buf);

      const errs = new Float32Array(W * H * 3);
      let idx = 0;
      const linToSrgb = (c) => {
        c = Math.max(0, Math.min(1, c));
        return c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
      };
      for (let row = 0; row < H; row++) {
        // readPixels y=0 is bottom of framebuffer, which corresponds to row = H-1
        const fyBase = (H - 1 - row) * ppc;
        for (let col = 0; col < W; col++) {
          let r = 0, g = 0, b = 0;
          for (let dy = 0; dy < ppc; dy++) {
            const yOff = (fyBase + dy) * fw;
            for (let dx = 0; dx < ppc; dx++) {
              const p = (yOff + col * ppc + dx) * 4;
              r += buf[p];
              g += buf[p + 1];
              b += buf[p + 2];
            }
          }
          const inv = 1 / (ppc * ppc * 255);
          const avg = [r * inv, g * inv, b * inv];
          const base = (row * W + col) * 3;
          for (let c = 0; c < 3; c++) {
            const unmapped = mode === 'disc' ? avg[c] : (avg[c] - lo[c]) / scale;
            const srgb = linToSrgb(unmapped) * 255;
            errs[idx++] = Math.abs(srgb - targetU8[base + c]);
          }
        }
      }
      errs.sort();
      return errs[Math.min(errs.length - 1, Math.floor(errs.length * 0.999))];
    };

    const e15 = evalAt(this.data.params.t1, this.data.img1);
    const e30 = evalAt(this.data.params.t2, this.data.img2);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(fb);
    gl.deleteTexture(tex);
    return { err15_p999: e15, err30_p999: e30 };
  }
}

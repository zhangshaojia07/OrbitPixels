/**
 * WebGL2 Image (grid) view: ray-traces every pixel's real star + real exoplanet
 * in true solar-eclipse perspective on the GPU, with pan/zoom/hover/click.
 */

import { clockAt, dopplerBlendAt, updateOrbitTextures, updateStarTexture } from './kinematics.js';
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
      'u_orbit', 'u_star', 'u_meta',
      'u_grid', 'u_cam', 'u_viewport', 'u_t', 'u_bg', 'u_hover',
    ]) {
      this.u[name] = gl.getUniformLocation(prog, name);
    }

    this.textures = [];
    this.data = null;
    this.hover = [-1, -1];
    this.cam = { cx: 0.5, cy: 0.5, halfH: 0.55 };
    this.homeCam = { cx: 0.5, cy: 0.5, halfH: 0.55 };
    this.interactive = true;

    this._bindEvents();
  }

  _makeRGBA32F(W, H, float32Arr) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, W, H, 0, gl.RGBA, gl.FLOAT, float32Arr);
    return tex;
  }

  setData(data) {
    const gl = this.gl;
    for (const t of this.textures) gl.deleteTexture(t);
    this.data = data;
    const [H, W] = data.shape;
    this.texOrbit = this._makeRGBA32F(W, H, data.orbit);
    this.texStar = this._makeRGBA32F(W, H, data.star);
    this.texMeta = this._makeRGBA32F(W, H, data.meta);
    this.textures = [this.texOrbit, this.texStar, this.texMeta];
    this.orbitBuffer=new Float32Array(data.orbit);
    this.starBuffer=new Float32Array(data.star);
    this.metaBuffer=new Float32Array(data.meta);
    this.lastTime=null;
    this.lastOrbitKey=null;
    this.lastStarKey=null;
    this.resetCamera();
  }

  resetCamera() {
    if (!this.data) return;
    const [H, W] = this.data.shape;
    const aspect = Math.max(0.1, this.canvas.clientWidth / Math.max(1, this.canvas.clientHeight));
    const halfH = Math.max(H / 2, (W / 2) / aspect) * 1.05;
    this.homeCam = { cx: W / 2, cy: H / 2, halfH };
    this.cam = { ...this.homeCam };
  }

  cellZoomCamera(col, row) {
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
    return [this.cam.cx + nx * this._getHalfW(), this.cam.cy + ny * this.cam.halfH];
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

    const [H, W] = this.data.shape;
    const clk = clockAt(this.data, t);
    const orbitKey = `${clk.epochIdx}:${clk.u.toFixed(6)}`;
    if (orbitKey !== this.lastOrbitKey) {
      updateOrbitTextures(this.data, t, this.orbitBuffer, this.metaBuffer);
      for (const [tex, buffer] of [[this.texOrbit, this.orbitBuffer], [this.texMeta, this.metaBuffer]]) {
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, W, H, gl.RGBA, gl.FLOAT, buffer);
      }
      this.lastOrbitKey = orbitKey;
    }
    const starKey = dopplerBlendAt(this.data, t).key;
    if (starKey !== this.lastStarKey && updateStarTexture(this.data, t, this.starBuffer)) {
      gl.bindTexture(gl.TEXTURE_2D, this.texStar);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, W, H, gl.RGBA, gl.FLOAT, this.starBuffer);
      this.lastStarKey = starKey;
    }
    this.lastTime = t;
    gl.useProgram(this.prog);
    gl.bindVertexArray(this.vao);

    const binds = [
      [this.texOrbit, this.u.u_orbit],
      [this.texStar, this.u.u_star],
      [this.texMeta, this.u.u_meta],
    ];
    binds.forEach(([tex, loc], i) => {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(loc, i);
    });

    gl.uniform2f(this.u.u_grid, W, H);
    gl.uniform4f(this.u.u_cam, this.cam.cx, this.cam.cy, this._getHalfW(), this.cam.halfH);
    gl.uniform2f(this.u.u_viewport, this.canvas.width, this.canvas.height);
    gl.uniform1f(this.u.u_t, 0);
    gl.uniform3fv(this.u.u_bg, this.data.params.bg_linear);
    gl.uniform2f(this.u.u_hover, this.hover[0], this.hover[1]);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}

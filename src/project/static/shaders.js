export const VERT_SRC = `#version 300 es
precision highp float;
const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 v_uv;
void main() {
  vec2 p = POS[gl_VertexID];
  v_uv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

export const FRAG_SRC = `#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_c1;
uniform sampler2D u_c2;
uniform vec2 u_grid;       // (W, H)
uniform vec4 u_cam;        // (cx, cy, halfW, halfH) in grid coords (y down)
uniform vec2 u_viewport;   // (width, height) in px
uniform float u_v0;
uniform float u_t;
uniform float u_s1;
uniform float u_beta;
uniform float u_A;
uniform float u_B;
uniform vec3 u_R0;
uniform float u_rp;
uniform float u_albedo;
uniform vec3 u_bg;         // linear dark blue
uniform vec2 u_hover;      // hovered cell (col, row) or (-1, -1)
uniform int u_linear_out;  // 1 when doing off-screen readPixels self-check

vec3 transColor(int k) {
  if (k == 0) return vec3(0.0, 1.0, 1.0);
  if (k == 1) return vec3(1.0, 0.0, 1.0);
  return vec3(1.0, 1.0, 0.0);
}

float glowShape(float px, float xk, float rp) {
  float u = clamp((px - xk) / rp, -1.0, 1.0);
  return 0.5 - 0.5 * u * xk / (abs(xk) + 0.3);
}

vec3 shadePoint(vec2 p, vec3 xk, vec3 Z, vec3 ph) {
  bool inSun = dot(p, p) < 1.0;
  vec3 col = inSun ? vec3(1.0) : u_bg;

  // Sort 3 planets back-to-front by Z
  int o0 = 0, o1 = 1, o2 = 2;
  if (Z[o0] > Z[o1]) { int tmp = o0; o0 = o1; o1 = tmp; }
  if (Z[o1] > Z[o2]) { int tmp = o1; o1 = o2; o2 = tmp; }
  if (Z[o0] > Z[o1]) { int tmp = o0; o0 = o1; o1 = tmp; }

  int ord[3] = int[3](o0, o1, o2);
  float rp2 = u_rp * u_rp;

  for (int r = 0; r < 3; r++) {
    int k = ord[r];
    float dx = p.x - xk[k];
    if (dx * dx + p.y * p.y < rp2) {
      if (!(Z[k] < 0.0 && inSun)) {
        vec3 tk = transColor(k);
        float g = u_albedo * ph[k] * glowShape(p.x, xk[k], u_rp);
        col = col * tk + g * tk;
      }
    }
  }
  return col;
}

vec3 linearToSrgb(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), c));
}

void main() {
  // v_uv.y is 0 at bottom, 1 at top -> flip to grid coords (y down)
  vec2 ndc = vec2(v_uv.x * 2.0 - 1.0, (1.0 - v_uv.y) * 2.0 - 1.0);
  vec2 g = u_cam.xy + ndc * u_cam.zw;

  if (g.x < 0.0 || g.y < 0.0 || g.x >= u_grid.x || g.y >= u_grid.y) {
    fragColor = vec4(0.02, 0.03, 0.09, 1.0);
    return;
  }

  ivec2 cell = ivec2(floor(g));
  vec2 frac = fract(g);
  vec2 local = vec2(frac.x * 2.0 - 1.0, (1.0 - frac.y) * 2.0 - 1.0);

  vec3 c1 = texelFetch(u_c1, cell, 0).rgb;
  vec3 c2 = texelFetch(u_c2, cell, 0).rgb;
  vec3 om = u_v0 + c1 * u_s1 + c2 * u_beta;
  vec3 th = u_v0 * u_t + c1 * u_A + c2 * u_B;
  vec3 R = u_R0 * pow(vec3(u_v0) / om, vec3(2.0 / 3.0));
  vec3 xk = R * sin(th);
  vec3 Z = R * cos(th);
  vec3 halfOneMinusCos = (1.0 - cos(th)) * 0.5;
  vec3 ph = halfOneMinusCos * halfOneMinusCos * halfOneMinusCos;

  float pxPerCell = u_viewport.x / (2.0 * u_cam.z);
  vec3 col = vec3(0.0);

  if (pxPerCell < 3.0 && u_linear_out == 0) {
    // Stratified 4x4 average over the entire cell to prevent aliasing
    for (int iy = 0; iy < 4; iy++) {
      for (int ix = 0; ix < 4; ix++) {
        vec2 p = vec2((float(ix) + 0.5) * 0.5 - 1.0, (float(iy) + 0.5) * 0.5 - 1.0);
        col += shadePoint(p, xk, Z, ph);
      }
    }
    col /= 16.0;
  } else {
    // 2x2 supersampling within fragment footprint
    vec2 stepLocal = vec2(2.0 * u_cam.z / u_viewport.x, 2.0 * u_cam.w / u_viewport.y) * 0.5;
    vec2 offs[4] = vec2[4](
      vec2(-0.5, -0.5), vec2(0.5, -0.5),
      vec2(-0.5,  0.5), vec2(0.5,  0.5)
    );
    for (int i = 0; i < 4; i++) {
      vec2 p = clamp(local + offs[i] * stepLocal, vec2(-0.999), vec2(0.999));
      col += shadePoint(p, xk, Z, ph);
    }
    col *= 0.25;
  }

  vec3 outCol = (u_linear_out == 1) ? clamp(col, 0.0, 1.0) : linearToSrgb(col);

  // Subtle hover outline
  if (u_linear_out == 0 && pxPerCell >= 4.0 &&
      int(u_hover.x) == cell.x && int(u_hover.y) == cell.y) {
    float edge = min(min(frac.x, 1.0 - frac.x), min(frac.y, 1.0 - frac.y));
    float border = 1.5 / pxPerCell;
    if (edge < border) {
      outCol = mix(outCol, vec3(0.3, 0.85, 1.0), 0.85);
    }
  }

  fragColor = vec4(outCol, 1.0);
}
`;

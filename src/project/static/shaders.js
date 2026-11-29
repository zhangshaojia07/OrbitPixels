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

uniform sampler2D u_orbit;  // (phi, omega, a_vis, rp_vis)
uniform sampler2D u_star;   // (star_r, star_g, star_b, seed)
uniform sampler2D u_meta;   // (z_cam, ptype, teq_norm, has_sib)
uniform sampler2D u_sib1;   // (phi_s, omega_s, a_s_vis, rp_s_vis)
uniform vec2 u_grid;        // (W, H)
uniform vec4 u_cam;         // (cx, cy, halfW, halfH) in grid coords (y down)
uniform vec2 u_viewport;    // (width, height) in px
uniform float u_t;
uniform float u_moon_phase;
uniform vec3 u_bg;          // linear dark blue universe
uniform vec2 u_hover;       // hovered cell (col, row) or (-1, -1)

const float PI = 3.14159265359;

// Fast 3D hash & value noise for procedural granulation, sunspots & planetary bands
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
    mix(mix(hash3(i + vec3(0,0,0)), hash3(i + vec3(1,0,0)), f.x),
        mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), f.x), f.y),
    mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), f.x),
        mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), f.x), f.y),
    f.z
  );
}

float fbm(vec3 p) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 3; i++) {
    v += a * noise3(p);
    p = p * 2.07 + vec3(1.7, 3.1, 2.3);
    a *= 0.5;
  }
  return v;
}

// Analytic circle-circle overlap area (eliminates zoomed-out flashing!)
float lensArea(float d, float r1, float r2) {
  d = abs(d);
  if (d <= abs(r1 - r2)) {
    float r = min(r1, r2);
    return PI * r * r;
  }
  if (d >= r1 + r2) return 0.0;
  float c1 = clamp((d * d + r1 * r1 - r2 * r2) / (2.0 * d * r1), -1.0, 1.0);
  float c2 = clamp((d * d + r2 * r2 - r1 * r1) / (2.0 * d * r2), -1.0, 1.0);
  float k = max(0.0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2));
  return r1 * r1 * acos(c1) + r2 * r2 * acos(c2) - 0.5 * sqrt(k);
}

// Cancellation-free perpendicular ray-sphere intersection (razor sharp in float32!)
float hitSphere(vec3 ro, vec3 rd, vec3 center, float radius) {
  vec3 oc = center - ro;
  float tca = dot(oc, rd);
  if (tca < 0.0) return -1.0;
  vec3 perp = oc - rd * tca;
  float d2 = dot(perp, perp);
  float r2 = radius * radius;
  if (d2 > r2) return -1.0;
  float thc = sqrt(r2 - d2);
  float t0 = tca - thc;
  return (t0 > 0.0) ? t0 : (tca + thc);
}

vec3 shadeStar(vec3 n, vec3 viewDir, vec3 starRgb, float seed, bool detailed) {
  float mu = clamp(dot(n, viewDir), 0.0, 1.0);
  float om = 1.0 - mu;
  float limb = 1.0 - 0.34 * om - 0.20 * om * om;
  if (!detailed) {
    vec3 coreCol = mix(starRgb, vec3(1.0), 0.20 * mu * mu);
    return coreCol * limb;
  }

  // Domain-warped multi-scale cellular plasma granulation
  vec3 drift = vec3(seed * 23.0, u_t * 0.035, seed * 11.0);
  vec3 w = vec3(
    fbm(n * 4.8 + drift),
    fbm(n * 4.8 + drift + vec3(5.2, 1.3, 2.8)),
    fbm(n * 4.8 + drift + vec3(2.1, 6.7, 4.4))
  );
  vec3 p = n + (w - 0.5) * 0.20;

  float c1 = 1.0 - abs(noise3(p * 16.0 + drift * 0.65) * 2.0 - 1.0);
  float c2 = 1.0 - abs(noise3(p * 34.0 - drift * 1.05) * 2.0 - 1.0);
  float fine = noise3(p * 56.0 + vec3(0.0, u_t * 0.075, 0.0));
  float cells = c1 * 0.52 + c2 * 0.33 + fine * 0.15;

  float granules = smoothstep(0.28, 0.88, cells);
  float filaments = pow(clamp(c1 * c2, 0.0, 1.0), 2.1);
  float spot = smoothstep(0.16, 0.27, fbm(n * 3.4 + vec3(seed * 41.0, 0.0, u_t * 0.012)));

  // Saturated deeper intergranular lanes + incandescent hot plasma filaments
  vec3 darkCol = pow(max(starRgb, vec3(0.001)), vec3(1.65)) * 0.42;
  vec3 midCol = starRgb * 0.96;
  vec3 hotCol = mix(starRgb, vec3(1.0), 0.72);

  vec3 surf = mix(darkCol, midCol, granules);
  surf = mix(surf, hotCol, clamp(filaments * 1.3 + smoothstep(0.76, 0.96, cells) * 0.42, 0.0, 1.0));
  surf *= mix(0.35, 1.0, spot);

  // Subtle incandescent chromospheric rim at the limb
  float chromo = pow(om, 3.2) * 0.34;
  return surf * limb + mix(starRgb, vec3(1.0), 0.35) * chromo;
}

vec3 shadePlanet(vec3 hitPos, vec3 n, vec3 viewDir, vec3 starRgb, float ptype, float teqNorm, float seed, bool detailed) {
  vec3 toStar = normalize(-hitPos);
  float ndotl = max(dot(n, toStar), 0.0);
  vec3 col = vec3(0.0); // pitch-black night side (darker than dark-blue space!)

  if (detailed) {
    if (ndotl > 0.001) {
      vec3 albedo;
      if (ptype < 0.5) {
        float h = fbm(n * 4.5 + seed * 17.0);
        albedo = mix(vec3(0.28, 0.24, 0.20), vec3(0.55, 0.48, 0.40), h);
      } else if (ptype < 1.5) {
        float band = 0.5 + 0.5 * sin(n.y * 10.0 + fbm(n * 3.0 + seed * 13.0) * 2.5);
        albedo = mix(vec3(0.18, 0.42, 0.65), vec3(0.45, 0.72, 0.88), band);
      } else {
        float band = 0.5 + 0.5 * sin(n.y * 14.0 + fbm(n * 3.5 + seed * 19.0) * 3.2);
        albedo = mix(vec3(0.52, 0.34, 0.20), vec3(0.84, 0.72, 0.54), band);
      }
      col += albedo * starRgb * (ndotl * 0.9);
    }
    if (ptype < 0.5 && teqNorm > 0.55) {
      float crack = smoothstep(0.68, 0.82, fbm(n * 6.0 + seed * 29.0));
      col += vec3(0.85, 0.20, 0.03) * crack * (teqNorm - 0.55) * 0.45;
    }
    if (ptype >= 0.5) {
      float rim = pow(1.0 - max(dot(n, viewDir), 0.0), 5.0);
      float backlit = smoothstep(0.0, 0.6, max(dot(-viewDir, toStar), 0.0));
      col += starRgb * rim * backlit * 0.38;
    }
  }
  return col;
}

vec3 traceRay(vec2 p, vec3 ro, float tanHalf, vec3 pPos, float rp, vec3 sPos, float srp, bool hasSib,
              vec3 mPos, float mrp, bool hasMoon,
              vec3 starRgb, float seed, float ptype, float teqNorm, bool detailed) {
  vec3 rd = normalize(vec3(p.x * tanHalf, p.y * tanHalf, -1.0));
  float tStar = hitSphere(ro, rd, vec3(0.0), 1.0);
  float tPlan = hitSphere(ro, rd, pPos, rp);
  float tSib  = hasSib  ? hitSphere(ro, rd, sPos, srp) : -1.0;
  float tMoon = hasMoon ? hitSphere(ro, rd, mPos, mrp) : -1.0;

  float tBest = 1e9;
  int kind = 0;
  if (tStar > 0.0 && tStar < tBest) { tBest = tStar; kind = 1; }
  if (tPlan > 0.0 && tPlan < tBest) { tBest = tPlan; kind = 2; }
  if (tSib  > 0.0 && tSib  < tBest) { tBest = tSib;  kind = 3; }
  if (tMoon > 0.0 && tMoon < tBest) { tBest = tMoon; kind = 4; }

  if (kind == 2) {
    vec3 hp = ro + rd * tBest;
    return shadePlanet(hp, normalize(hp - pPos), -rd, starRgb, ptype, teqNorm, seed, detailed);
  }
  if (kind == 3) {
    vec3 hp = ro + rd * tBest;
    return shadePlanet(hp, normalize(hp - sPos), -rd, starRgb, 0.0, 0.2, seed + 0.37, detailed);
  }
  if (kind == 4) {
    vec3 hp = ro + rd * tBest;
    return shadePlanet(hp, normalize(hp - mPos), -rd, starRgb, 0.0, 0.1, seed + 0.71, detailed);
  }
  if (kind == 1) {
    vec3 hp = ro + rd * tBest;
    return shadeStar(normalize(hp), -rd, starRgb, seed, detailed);
  }

  vec3 col = u_bg;
  if (detailed) {
    float r = length(p);
    float d = max(r - 1.0, 0.0);
    float ang = atan(p.y, p.x);
    vec3 rayDir = vec3(cos(ang), sin(ang), 0.0);
    float rays = fbm(rayDir * 4.5 + vec3(seed * 19.0, 0.0, r * 1.8 - u_t * 0.22));
    float wind = noise3(rayDir * 11.0 + vec3(seed * 31.0, r * 3.2 - u_t * 0.55, 0.0));
    float innerCorona = exp(-d * 7.5) * (0.45 + 0.28 * rays);
    float streamers = exp(-d * 2.8) * (0.12 + 0.26 * pow(max(rays, 0.0), 1.6)) * (0.7 + 0.6 * wind);
    vec3 coronaCol = mix(starRgb, vec3(1.0), exp(-d * 10.0) * 0.50);
    col += coronaCol * (innerCorona + streamers);
  }
  return col;
}

vec3 analyticCell(vec3 pPos, float rp, vec3 sPos, float srp, bool hasSib, float zCam, vec3 starRgb) {
  float alpha = 1.0;
  if (pPos.z > 0.0) {
    float dz = max(zCam - pPos.z, 1e-4);
    float xProj = pPos.x * (zCam / dz);
    float rProj = rp * (zCam / dz);
    alpha *= clamp(1.0 - lensArea(xProj, 1.0, rProj) / PI, 0.0, 1.0);
  }
  if (hasSib && sPos.z > 0.0 && sPos.z < zCam - 0.05) {
    float dzs = max(zCam - sPos.z, 1e-4);
    float xsProj = sPos.x * (zCam / dzs);
    float rsProj = srp * (zCam / dzs);
    alpha *= clamp(1.0 - lensArea(xsProj, 1.0, rsProj) / PI, 0.0, 1.0);
  }
  // Average limb-darkened star disc (mean limb factor ~ 0.855) over inscribed circle (pi/4) + dark-blue corners
  float starFrac = PI * 0.25;
  vec3 starMean = mix(starRgb, vec3(1.0), 0.10) * 0.855;
  return starMean * (alpha * starFrac) + u_bg * (1.0 - starFrac);
}

vec3 linearToSrgb(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), c));
}

void main() {
  vec2 ndc = vec2(v_uv.x * 2.0 - 1.0, (1.0 - v_uv.y) * 2.0 - 1.0);
  vec2 g = u_cam.xy + ndc * u_cam.zw;

  if (g.x < 0.0 || g.y < 0.0 || g.x >= u_grid.x || g.y >= u_grid.y) {
    fragColor = vec4(0.02, 0.03, 0.09, 1.0);
    return;
  }

  ivec2 cell = ivec2(floor(g));
  vec2 frac = fract(g);
  vec2 local = vec2(frac.x * 2.0 - 1.0, (1.0 - frac.y) * 2.0 - 1.0);

  vec4 orb  = texelFetch(u_orbit, cell, 0);
  vec4 star = texelFetch(u_star, cell, 0);
  vec4 meta = texelFetch(u_meta, cell, 0);

  float phi = orb.x, om = orb.y, aRs = orb.z, rpRs = orb.w;
  vec3 starRgb = star.rgb;
  float seed = star.a;
  float zCam = meta.x, ptype = meta.y, teqNorm = meta.z;
  bool hasSib = meta.w > 0.5;

  float th = phi + om * u_t;
  vec3 pPos = vec3(aRs * sin(th), 0.0, aRs * cos(th));
  vec3 sPos = vec3(0.0);
  float srp = 0.0;
  if (hasSib) {
    vec4 sib = texelFetch(u_sib1, cell, 0);
    float ths = sib.x + sib.y * u_t;
    sPos = vec3(sib.z * sin(ths), sib.z * cos(ths), 0.0);
    srp = sib.w;
  }

  float pxPerCell = u_viewport.x / (2.0 * u_cam.z);
  vec3 col;

  if (pxPerCell < 4.5) {
    // Pure analytic eclipse brightness -> zero flashing & zero aliasing at 128x128!
    col = analyticCell(pPos, rpRs, sPos, srp, hasSib, zCam, starRgb);
  } else {
    bool detailed = pxPerCell >= 10.0;
    bool hasMoon = detailed && ptype >= 1.5;
    vec3 mPos = vec3(0.0);
    float mrp = 0.0;
    if (hasMoon) {
      float thm = u_moon_phase;
      float am = rpRs * 2.35;
      mPos = pPos + vec3(am * sin(thm), am * 0.18 * sin(thm * 1.1), am * cos(thm));
      mrp = rpRs * 0.24;
    }

    vec3 ro = vec3(0.0, 0.0, zCam);
    float tanHalf = 1.0 / zCam;
    vec2 stepLocal = vec2(2.0 * u_cam.z / u_viewport.x, 2.0 * u_cam.w / u_viewport.y) * 0.5;
    vec2 offs[4] = vec2[4](
      vec2(-0.5, -0.5), vec2(0.5, -0.5),
      vec2(-0.5,  0.5), vec2(0.5,  0.5)
    );
    vec3 traced = vec3(0.0);
    for (int i = 0; i < 4; i++) {
      vec2 p = clamp(local + offs[i] * stepLocal, vec2(-0.999), vec2(0.999));
      traced += traceRay(p, ro, tanHalf, pPos, rpRs, sPos, srp, hasSib, mPos, mrp, hasMoon, starRgb, seed, ptype, teqNorm, detailed);
    }
    traced *= 0.25;

    float blend = smoothstep(4.5, 9.5, pxPerCell);
    if (blend < 0.999) {
      vec3 ana = analyticCell(pPos, rpRs, sPos, srp, hasSib, zCam, starRgb);
      col = mix(ana, traced, blend);
    } else {
      col = traced;
    }
  }

  vec3 outCol = linearToSrgb(col);

  if (pxPerCell >= 4.0 && int(u_hover.x) == cell.x && int(u_hover.y) == cell.y) {
    float edge = min(min(frac.x, 1.0 - frac.x), min(frac.y, 1.0 - frac.y));
    float border = 1.5 / pxPerCell;
    if (edge < border) {
      outCol = mix(outCol, vec3(0.3, 0.85, 1.0), 0.85);
    }
  }

  fragColor = vec4(outCol, 1.0);
}
`;

// Ambient occlusion and the single deferred lighting pass every opaque surface goes through.
import { fullscreenPipeline, group, layout, texture } from './gpu.ts';
import { FRAME_WGSL, GBUFFER_WGSL, LIGHT_WGSL } from './wgsl.ts';
import type { Engine } from './engine.ts';

/** shadeSurface(): complete lighting for one surface point. Shared by the deferred pass and forward transparents. */
export const SHADE_WGSL = /* wgsl */ `
/** rel = CURVED camera-relative position; screenAO from GTAO (1 if unknown); contact = extra sun occlusion (1 = none). Returns radiance before aerial perspective. */
/** Mirror image for smooth water: rgb + weight. The deferred pass replaces it with a screen-space trace. */
var<private> gMirror: vec4f = vec4f(0.0);
fn shadeSurface(s: Surface, rel: vec3f, rot: f32, screenAO: f32, contact: f32) -> vec3f {
  let dist = max(length(rel), 1e-4); let V = -rel / dist; let fl = uncurve(rel); let w = F.camPos + fl; let L = F.sunDir;
  var N = s.normal; let nl = dot(N, L); let nv = clamp(dot(N, V), 0.02, 1.0);
  let muS = L.y + dot(fl.xz, L.xz) / EARTH_R; let sunT = F.sunColor * sunTransmittance(max(w.y, 0.0), muS);
  let ts = terrainShade(w); var ao = s.ao * screenAO; let backlit = s.model == SM_FOLIAGE || s.model == SM_CLOTH;
  var vis = 0.0; if (nl > 0.0 || backlit || s.model == SM_SNOW) { vis = sunVisibility(fl, select(N, -N, nl < 0.0), rot) * contact; }
  let E = sunT * vis; let alb = s.albedo;
  if (s.model == SM_EMISSIVE) { return alb * s.custom.z * 64.0; }

  // ambient light
  var amb = shIrradiance(N) * mix(1.0, ts.y, 0.92);
  // the part of the sky hidden by terrain is not black: it is sunlit rock, snow and grass throwing light back into the shade
  amb += (1.0 - ts.y) * F.groundAlbedo * (sunT * max(L.y, 0.0) * 0.62 / PI + shIrradiance(vec3f(0.0, 1.0, 0.0))) * (0.75 - 0.25 * N.y);
  var cab = select(0.0, 1.0, s.model == SM_INTERIOR);
  if (F.user[0].w > 0.5 && cab < 0.5) { let q = fl - F.user[0].xyz; let m = max(abs(dot(q, F.user[1].xyz)), max(abs(dot(q, F.user[2].xyz)), abs(dot(q, F.user[3].xyz)))); cab = mix(1.0, 0.88, smoothstep(0.02, 0.25, luma(F.interior.rgb))) * (1.0 - smoothstep(0.86, 1.03, m)); } // a closed, dark hold lets no sky in at all
  if (cab > 0.0) { amb = mix(amb, F.interior.rgb * (0.75 + 0.25 * N.y), F.interior.w * cab); }
  let aoMB = max(vec3f(ao), ((ao * (2.0404 * alb - 0.3324) + (-4.7951 * alb + 0.6417)) * ao + (2.7552 * alb + 0.6903)) * ao); // multi-bounce AO

  if (s.model == SM_WATER) {
    let variance = s.custom.y / 8.0 + 0.0004; let a = sqrt(2.0 * variance); let rough = sqrt(a);
    let f = 0.02 + 0.98 * pow(1.0 - nv, 5.0) * exp(-2.69 * a) / (1.0 + 22.7 * pow(a, 1.5)); // mean Fresnel of a rough sea (Bruneton 2010)
    var R = reflect(-V, N); R.y = abs(R.y) + 0.01; R = normalize(R);
    let refl = mix(envSpecular(R, rough * 0.8), gMirror.rgb, gMirror.w) * f; let up = vec3f(0.0, 1.0, 0.0);
    // light wanders sideways inside the water, so cast shadows only take part of the glow away
    let Eb = mix(sunT * min(cloudShadow(w), ts.x), E, 0.62);
    let body = alb * (Eb * max(L.y, 0.0) * 0.32 * 0.96 + shIrradiance(up) * mix(1.0, ts.y, 0.8) * 0.96) * (1.0 - f);
    let foam = s.custom.x * vec3f(0.78) * (E * max(mix(L.y, nl, 0.6), 0.0) / PI + shIrradiance(up) * ts.y);
    return mix(body + refl + E * specGGX(N, V, L, rough, vec3f(0.02)), foam, clamp(s.custom.x, 0.0, 1.0));
  }

  let f0 = mix(vec3f(0.08 * s.custom.x), alb, s.metallic);
  let F0 = select(f0, vec3f(0.04), s.model == SM_FOLIAGE || s.model == SM_CLOTH || s.model == SM_SNOW); let dif = alb * (1.0 - s.metallic);
  var c = dif * amb * aoMB;
  let R = reflect(-V, N); let so = clamp(pow(nv + ao, exp2(-16.0 * s.roughness - 1.0)) - 1.0 + ao, 0.0, 1.0) * mix(1.0, ts.y, 0.7);
  var specAmb = envSpecular(R, s.roughness); if (cab > 0.0) { specAmb = mix(specAmb, F.interior.rgb, F.interior.w * 0.85 * cab); }
  c += specAmb * envBRDF(F0, s.roughness, nv) * so;

  let dl = max(nl, 0.0);
  switch (s.model) {
    case SM_FOLIAGE: {
      let wrap = clamp((nl + 0.35) / 1.35, 0.0, 1.0); c += E * dif * wrap / PI; let bk = clamp(-nl * 0.8 + 0.2, 0.0, 1.0); let fwd = pow(clamp(dot(-V, L), 0.0, 1.0), 5.0);
      c += E * s.custom * (bk * 0.9 + fwd * 1.6) / PI + s.custom * shIrradiance(-N) * ao * 0.5; c += E * specGGX(N, V, L, s.roughness, F0) * 0.6;
    }
    case SM_CLOTH: {
      let t = s.custom.y; let wrap = clamp((nl + 0.18) / 1.18, 0.0, 1.0); c += E * dif * wrap / PI * (1.0 - 0.35 * t);
      let fz = pow(clamp(1.0 - nv, 0.0, 1.0), 3.0); c += s.custom.x * mix(vec3f(0.5), alb, 0.6) * fz * (E * 0.18 * clamp(nl + 0.4, 0.0, 1.0) + amb * ao * 0.7);
      let tint = pow(max(alb, vec3f(1e-3)), vec3f(1.25)); c += t * tint * (E * max(-nl, 0.0) * 0.62 / PI + shIrradiance(-N) * 0.45); c += E * specGGX(N, V, L, s.roughness, F0);
    }
    case SM_SNOW: {
      let wrap = clamp((nl + 0.28) / 1.28, 0.0, 1.0); c += E * dif * mix(vec3f(dl), vec3f(wrap) * vec3f(0.9, 0.97, 1.0), 0.35) / PI; let h = normalize(V + L);
      let g = hash33(floor(w * 260.0)); let sp = step(0.9965, g.x) * pow(max(dot(normalize(g * 2.0 - 1.0 + N * 1.2), h), 0.0), 90.0); c += E * sp * s.custom.x * 6.0 * smoothstep(60.0, 8.0, dist); c += E * specGGX(N, V, L, max(s.roughness, 0.45), vec3f(0.028));
    }
    case SM_SKIN: {
      let wr = clamp((nl + 0.3) / 1.3, 0.0, 1.0); c += E * dif * mix(vec3f(dl), vec3f(wr) * vec3f(1.0, 0.72, 0.6) + vec3f(0.0, dl, dl) * vec3f(0.0, 0.28, 0.4), s.custom.x) / PI; c += E * specGGX(N, V, L, s.roughness, vec3f(0.028));
    }
    default: {
      let cc = s.custom.y; var base = dif / PI * dl + specGGX(N, V, L, s.roughness, F0);
      if (cc > 0.0) { let fc = cc * (0.04 + 0.96 * pow(1.0 - nv, 5.0)); c = c * (1.0 - fc) + mix(envSpecular(R, 0.06), F.interior.rgb, F.interior.w * cab) * fc * so; base = base * (1.0 - fc) + cc * specGGX(N, V, L, 0.09, vec3f(0.04)); }
      c += E * base; c += alb * s.custom.z * 64.0;
    }
  }
  return c;
}
`;

const AO = /* wgsl */ `
@group(1) @binding(0) var gB: texture_2d<f32>;
@group(1) @binding(1) var gDepth: texture_depth_2d;
fn relAt(p: vec2i) -> vec3f { let q = clamp(p, vec2i(0), vec2i(F.renderSize) - 1); return relFromDepth((vec2f(q) + 0.5) * F.invRenderSize, textureLoad(gDepth, q, 0)); }
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  let px = vec2i(i.pos.xy) * 2; let depth = textureLoad(gDepth, px, 0); if (depth <= 0.0) { return vec4f(1.0); }
  let P = relAt(px); let dist = length(P); let V = -P / dist; let N = octDecode(textureLoad(gB, px, 0).xy);
  let R = max(0.7, dist * 0.022); let pxPerM = F.renderSize.y * 0.5 / (F.tanHalfFovY * linearDepth(depth)); let rp = clamp(R * pxPerM, 4.0, 72.0);
  let bn = blueNoise(i.pos.xy); var occ = 0.0; const DIRS = 2; const STEPS = 5;
  for (var d = 0; d < DIRS; d++) {
    let a = PI * (f32(d) + bn.x) / f32(DIRS); let dir = vec2f(cos(a), sin(a)); let dv = F.camRight * dir.x - F.camUp * dir.y; // screen y points down
    let od = dv - V * dot(dv, V); let ax = normalize(cross(od, V)); let pn = N - ax * dot(N, ax); let pl = max(length(pn), 1e-4); let sg = sign(dot(od, pn)); let n = sg * acos(clamp(dot(pn, V) / pl, -1.0, 1.0));
    var h = vec2f(-1.0);
    for (var s = 0; s < 2; s++) { let sd = f32(s * 2 - 1);
      for (var k = 0; k < STEPS; k++) {
        let t = (f32(k) + bn.y) / f32(STEPS); let q = vec2i(vec2f(px) + sd * dir * (1.5 + t * t * rp)); let D = relAt(q) - P; let l2 = dot(D, D); let l = sqrt(l2);
        let c = dot(D / max(l, 1e-5), V); let f = clamp(1.0 - l / R, 0.0, 1.0); h[s] = max(h[s], mix(-1.0, c, f));
      } }
    let h0 = n + max(-acos(clamp(h.x, -1.0, 1.0)) - n, -PI * 0.5); let h1 = n + min(acos(clamp(h.y, -1.0, 1.0)) - n, PI * 0.5);
    occ += pl * 0.25 * ((-cos(2.0 * h0 - n) + cos(n) + 2.0 * h0 * sin(n)) + (-cos(2.0 * h1 - n) + cos(n) + 2.0 * h1 * sin(n)));
  }
  return vec4f(clamp(occ / f32(DIRS), 0.0, 1.0));
}`;

const AO_BLUR = /* wgsl */ `
@group(1) @binding(0) var aoIn: texture_2d<f32>;
@group(1) @binding(1) var gDepth: texture_depth_2d;
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  let p = vec2i(i.pos.xy); let m = vec2i(textureDimensions(aoIn)) - 1; let z0 = linearDepth(textureLoad(gDepth, p * 2, 0)); var s = 0.0; var w = 0.0;
  for (var y = -2; y <= 1; y++) { for (var x = -2; x <= 1; x++) { let q = clamp(p + vec2i(x, y), vec2i(0), m); let z = linearDepth(textureLoad(gDepth, q * 2, 0)); let k = exp(-abs(z - z0) / (0.02 * z0 + 0.02)); s += textureLoad(aoIn, q, 0).r * k; w += k; } }
  return vec4f(s / max(w, 1e-4));
}`;

const LIGHTING = /* wgsl */ `
@group(2) @binding(0) var gA: texture_2d<f32>;
@group(2) @binding(1) var gB: texture_2d<f32>;
@group(2) @binding(2) var gC: texture_2d<f32>;
@group(2) @binding(3) var gDepth: texture_depth_2d;
@group(2) @binding(4) var aoTex: texture_2d<f32>;
@group(2) @binding(5) var lastTex: texture_2d<f32>; // previous finished frame, linear HDR
/** Screen-space reflection for water near the camera. rel and R in curved camera space. */
fn mirror(rel: vec3f, N: vec3f, V: vec3f, noise: f32) -> vec4f {
  // far out one pixel holds many waves: the mean surface decides what is mirrored, the waves only smear it up and down
  let dist = length(rel); let calm = smoothstep(90.0, 600.0, dist); let sw = (F.camPos + rel).xz; let sq = vec2f(sw.x * 0.030 + F.time * 0.10, sw.y * 0.075 - F.time * 0.06); let near2 = 1.0 - smoothstep(500.0, 1600.0, dist);
  let swell = vec2f(vnoise(sq) + 0.7 * near2 * vnoise(sq * 2.7 + 5.1), vnoise(sq.yx * 1.3 + 9.7) + 0.7 * near2 * vnoise(sq.yx * 3.1 + 2.3)) * 0.011; // slow undulation, so that edges wander
  var R = reflect(-V, normalize(mix(N, vec3f(swell.x, 1.0, swell.y), calm * 0.96))); R.y = max(R.y, 0.004); R = normalize(R); let far = clamp(dist * 9.0 + 300.0, 300.0, 6000.0); var t0 = 0.0; const N_ = 20; var hit = -1.0; let jit = mix(noise, 0.5, step(0.25, calm));
  for (var i = 1; i <= N_; i++) {
    let k = (f32(i) - jit) / f32(N_); let t = far * k * k; let c = F.viewProj * vec4f(rel + R * t, 1.0); if (c.w <= F.near) { break; } let uv = c.xy / c.w * vec2f(0.5, -0.5) + 0.5; if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { break; }
    let d = textureLoad(gDepth, vec2i(uv * F.renderSize), 0); if (d > 0.0) { let z = linearDepth(d); let over = c.w - z; if (over > 0.0 && over < max(c.w * 0.10, (t - t0) * 1.6)) { var a = t0; var b = t; // refine
        for (var j = 0; j < 5; j++) { let m = 0.5 * (a + b); let q = F.viewProj * vec4f(rel + R * m, 1.0); let u = q.xy / q.w * vec2f(0.5, -0.5) + 0.5; if (q.w > linearDepth(textureLoad(gDepth, vec2i(u * F.renderSize), 0))) { b = m; } else { a = m; } } hit = b; break; } }
    t0 = t;
  }
  if (hit < 0.0) { return vec4f(0.0); }
  let p = rel + R * hit; if (uncurve(p).y < uncurve(rel).y + 0.35 + 0.0006 * hit) { return vec4f(0.0); } // that was the sea itself
  let q = F.prevViewProj * vec4f(p + F.camDelta, 1.0); let u = q.xy / q.w * vec2f(0.5, -0.5) + 0.5; let e = min(min(u.x, 1.0 - u.x), min(u.y, 1.0 - u.y)); if (q.w <= 0.0 || e <= 0.0) { return vec4f(0.0); }
  if (calm < 0.05) { return vec4f(min(textureSampleLevel(lastTex, sLinear, u, 0.0).rgb, vec3f(60.0)), smoothstep(0.0, 0.08, e)); }
  let spread = calm * 0.075 * hit / (dist + hit) / F.tanHalfFovY; var s = vec3f(0.0); var w = 0.0;
  for (var j = 0; j < 8; j++) { let o = (f32(j) + 0.5) / 8.0 * 2.0 - 1.0; /* fixed taps: any jitter here comes back as dots after sharpening */ let v = vec2f(u.x, u.y + o * spread * 0.5); if (v.y <= 0.0 || v.y >= 1.0) { continue; } let d = textureLoad(gDepth, vec2i(v * F.renderSize), 0); if (d > 0.0 && linearDepth(d) < q.w * 0.55) { continue; } // somebody in front of the scene
    let k = exp(-2.2 * o * o); s += min(textureSampleLevel(lastTex, sLinear, v, 0.0).rgb, vec3f(60.0)) * k; w += k; }
  if (w <= 0.0) { return vec4f(0.0); } return vec4f(s / w, smoothstep(0.0, 0.08, e));
}
/** Short screen-space march toward the sun: grass, straps, fingers, window reveals. */
fn contactShadow(rel: vec3f, dist: f32, noise: f32) -> f32 {
  if (dist > 400.0) { return 1.0; }
  let len = 0.06 + dist * 0.03; const N = 10;
  for (var i = 0; i < N; i++) {
    let p = rel + F.sunDir * len * (f32(i) + noise + 0.15) / f32(N); let c = F.viewProj * vec4f(p, 1.0); if (c.w <= F.near) { break; }
    let uv = c.xy / c.w * vec2f(0.5, -0.5) + 0.5; if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { break; }
    let z = linearDepth(textureLoad(gDepth, vec2i(uv * F.renderSize), 0)); let dz = c.w - z; let th = 0.05 + dist * 0.012;
    if (dz > 0.002 * dist + 0.004 && dz < th) { return 1.0 - smoothstep(400.0, 250.0, dist) * (1.0 - f32(i) / f32(N) * 0.5); }
  }
  return 1.0;
}
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  let p = vec2i(i.pos.xy); let depth = textureLoad(gDepth, p, 0); let uv = i.pos.xy * F.invRenderSize;
  if (depth <= 0.0) {
    let d = viewDir(uv); let s = skyRadiance(d); var c = s.rgb; let ground = hitsGround(max(F.camPos.y, 1.0), d.y);
    if (ground) { c += F.groundAlbedo * (F.sunColor * sunTransmittance(0.0, F.sunDir.y) * max(F.sunDir.y, 0.0) / PI + shIrradiance(vec3f(0.0, 1.0, 0.0))) * s.a; } else { c += sunDisc(d); }
    return vec4f(min(c, vec3f(24000.0)), 0.0); // alpha = coverage of blended surfaces drawn later
  }
  let a = textureLoad(gA, p, 0); let b = textureLoad(gB, p, 0); let cc = textureLoad(gC, p, 0); let rel = relFromDepth(uv, depth); let dist = length(rel);
  let s = Surface(a.rgb, octDecode(b.xy), b.z, b.w, cc.x, u32(a.a * 255.0 + 0.5), cc.yzw, vec2f(0.0)); let bn = blueNoise(i.pos.xy);
  // depth-aware upsample of the half-resolution AO
  let hp = i.pos.xy * 0.5 - 0.5; let hb = vec2i(floor(hp)); let hm = vec2i(textureDimensions(aoTex)) - 1; var ao = 0.0; var aw = 0.0; let z0 = linearDepth(depth);
  for (var k = 0; k < 4; k++) { let o = vec2i(k & 1, k >> 1); let q = clamp(hb + o, vec2i(0), hm); let f = abs(vec2f(1.0) - vec2f(o) - fract(hp)); let z = linearDepth(textureLoad(gDepth, q * 2, 0)); let wt = f.x * f.y * exp(-abs(z - z0) / (0.01 * z0 + 0.01)) + 1e-5; ao += textureLoad(aoTex, q, 0).r * wt; aw += wt; }
  var contact = 1.0; if (dot(s.normal, F.sunDir) > 0.0) { contact = contactShadow(rel, dist, bn.z); }
  // only where the mirror is worth its cost: grazing views, not looking straight down into the water
  if (s.model == SM_WATER && F.camPos.y < 900.0 && dist < 5000.0 && -rel.y < dist * 0.42) { gMirror = mirror(rel, s.normal, -rel / dist, bn.w) * smoothstep(900.0, 500.0, F.camPos.y); }
  let c = shadeSurface(s, rel, bn.y * TAU, ao / aw, contact); let ap = aerial(uv, dist);
  return vec4f(min(c * ap.trans + ap.scatter, vec3f(24000.0)), 0.0);
}`;

export class Lighting {
  private ao!: GPURenderPipeline; private blur!: GPURenderPipeline; private light!: GPURenderPipeline;
  private aoL!: GPUBindGroupLayout; private blurL!: GPUBindGroupLayout; private lightL!: GPUBindGroupLayout;
  private aoA!: GPUTexture; private aoB!: GPUTexture;
  private gAO!: GPUBindGroup; private gBlur!: GPUBindGroup; private gLight!: GPUBindGroup[];
  constructor(private e: Engine) {}
  async init() {
    const { gpu, layouts } = this.e;
    this.aoL = layout(gpu, 'ao', [{ tex: 'f' }, { tex: 'f', type: 'depth' }]);
    this.blurL = layout(gpu, 'ao blur', [{ tex: 'f' }, { tex: 'f', type: 'depth' }]);
    this.lightL = layout(gpu, 'lighting', [{ tex: 'f' }, { tex: 'f' }, { tex: 'f' }, { tex: 'f', type: 'depth' }, { tex: 'f' }, { tex: 'f' }]);
    [this.ao, this.blur, this.light] = await Promise.all([
      fullscreenPipeline(gpu, 'gtao', [layouts.frame, this.aoL], FRAME_WGSL + AO, 'r8unorm'),
      fullscreenPipeline(gpu, 'gtao blur', [layouts.frame, this.blurL], FRAME_WGSL + AO_BLUR, 'r8unorm'),
      fullscreenPipeline(gpu, 'lighting', [layouts.frame, layouts.light, this.lightL], FRAME_WGSL + LIGHT_WGSL + GBUFFER_WGSL + SHADE_WGSL + LIGHTING, 'rgba16float'),
    ]);
  }
  resize() {
    const { gpu, targets: t, renderW, renderH } = this.e; this.aoA?.destroy(); this.aoB?.destroy();
    const w = Math.ceil(renderW / 2), h = Math.ceil(renderH / 2);
    this.aoA = texture(gpu, 'ao a', w, h, 'r8unorm'); this.aoB = texture(gpu, 'ao b', w, h, 'r8unorm');
    this.gAO = group(gpu, 'ao', this.aoL, [t.normal, t.depth]); this.gBlur = group(gpu, 'ao blur', this.blurL, [this.aoA, t.depth]);
    this.gLight = [0, 1].map((i) => group(gpu, 'lighting', this.lightL, [t.albedo, t.normal, t.misc, t.depth, this.aoB, this.e.post.history(i)]));
  }
  run(enc: GPUCommandEncoder) {
    const { e } = this; const t = e.timer;
    const pass = (label: string, view: GPUTexture, pipe: GPURenderPipeline, groups: GPUBindGroup[]) => {
      const p = enc.beginRenderPass({ label, colorAttachments: [{ view: view.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [1, 1, 1, 1] }], ...t.pass(label) });
      p.setPipeline(pipe); groups.forEach((g, i) => p.setBindGroup(i, g)); p.draw(3); p.end();
    };
    if (e.quality.ao) { pass('ao', this.aoA, this.ao, [e.groups.frame, this.gAO]); pass('ao', this.aoB, this.blur, [e.groups.frame, this.gBlur]); }
    else { const p = enc.beginRenderPass({ colorAttachments: [{ view: this.aoB.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [1, 1, 1, 1] }] }); p.end(); }
    pass('lighting', e.targets.hdr, this.light, [e.groups.frame, e.groups.light, this.gLight[e.post.lastIndex]]);
  }
}

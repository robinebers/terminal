// Physically based atmosphere (after Hillaire 2020): transmittance + multiple-scattering LUTs (once per site), sky-view LUT and
// aerial-perspective froxels with mountain and cloud shadows (every frame), environment cube + SH for image-based lighting.
import { computePipeline, group, layout, STORAGE_TEX, texture, type GPU } from './gpu.ts';
import { FRAME_WGSL, LIGHT_WGSL } from './wgsl.ts';
import type { Engine } from './engine.ts';

export const AP = { w: 64, h: 36, d: 48 };
const ENV_SIZE = 128;
const ENV_PRE_MIPS = 6;

const MEDIUM = /* wgsl */ `
struct Medium { r: vec3f, m: vec3f, ext: vec3f };
fn medium(hIn: f32) -> Medium {
  let h = max(hIn, 0.0); let dr = exp(-h / F.rayleighH); let dm = exp(-h / F.mieH); let dz = max(0.0, 1.0 - abs(h - 25000.0) / 15000.0);
  let r = F.rayleigh * dr; let m = F.mieS * dm; return Medium(r, m, r + m + F.mieA * dm + F.ozone * dz);
}
fn phaseR(c: f32) -> f32 { return 3.0 / (16.0 * PI) * (1.0 + c * c); }
fn phaseM(c: f32) -> f32 { // two-lobe Cornette-Shanks: a tight forward glow plus a broad base
  let g = F.mieG; let g2 = g * g; let a = 3.0 / (8.0 * PI) * (1.0 - g2) * (1.0 + c * c) / ((2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
  let k = -0.18; let k2 = k * k; let b = 3.0 / (8.0 * PI) * (1.0 - k2) * (1.0 + c * c) / ((2.0 + k2) * pow(max(1.0 + k2 - 2.0 * k * c, 1e-4), 1.5));
  return mix(b, a, 0.86);
}
fn multiScat(h: f32, muS: f32) -> vec3f { return textureSampleLevel(multiScatTex, sLinear, vec2f(muS * 0.5 + 0.5, sqrt(clamp(h / ATM_H, 0.0, 1.0))) * (31.0 / 32.0) + 0.5 / 32.0, 0.0).rgb; }
`;

const TRANSMITTANCE = /* wgsl */ `
@group(2) @binding(0) var dst: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let u = f32(id.x) / 255.0; let v = f32(id.y) / 63.0;
  let H2 = ATM_H * (2.0 * EARTH_R + ATM_H); let H = sqrt(H2); let rho = H * v; let r = sqrt(rho * rho + EARTH_R * EARTH_R); let h = rho * rho / (r + EARTH_R);
  let dMin = ATM_H - h; let dMax = rho + H; let d = max(dMin + u * (dMax - dMin), 1.0);
  let mu = clamp((H2 - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0);
  var od = vec3f(0.0); let N = 64;
  for (var i = 0; i < N; i++) { // denser samples at the low end where air is thick
    let a = f32(i) / f32(N); let b = f32(i + 1) / f32(N); let t0 = d * a * a; let t1 = d * b * b;
    od += medium(altAlong(h, mu, 0.5 * (t0 + t1))).ext * (t1 - t0);
  }
  textureStore(dst, id.xy, vec4f(exp(-od), 1.0));
}`;

const MULTISCAT = /* wgsl */ `
@group(2) @binding(0) var dst: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let uv = vec2f(id.xy) / 31.0; let muS = uv.x * 2.0 - 1.0; let h = max(uv.y * uv.y * ATM_H, 1.0);
  let sun = vec3f(sqrt(max(1.0 - muS * muS, 0.0)), muS, 0.0); var L = vec3f(0.0); var f = vec3f(0.0); let K = 8;
  for (var i = 0; i < K; i++) { for (var j = 0; j < K; j++) {
    let ph = TAU * (f32(i) + 0.5) / f32(K); let ct = 1.0 - 2.0 * (f32(j) + 0.5) / f32(K); let st = sqrt(1.0 - ct * ct);
    let d = vec3f(st * cos(ph), ct, st * sin(ph)); let ground = hitsGround(h, d.y); let r = EARTH_R + h;
    var tMax = raySphereTop(h, d.y); if (ground) { tMax = -r * d.y - sqrt(max(r * r * (d.y * d.y - 1.0) + EARTH_R * EARTH_R, 0.0)); }
    var T = vec3f(1.0); let nu = dot(d, sun); let N = 24; var prev = 0.0;
    for (var s = 0; s < N; s++) {
      let a = (f32(s) + 1.0) / f32(N); let t1 = tMax * a * a; let t = mix(prev, t1, 0.5); let dt = t1 - prev; prev = t1;
      let hh = max(altAlong(h, d.y, t), 0.0); let m = medium(hh); let sT = exp(-m.ext * dt); let ms = (r * muS + t * nu) / (EARTH_R + hh);
      let sca = m.r + m.m; let inS = sca * sunTransmittance(hh, ms) / (4.0 * PI);
      L += T * (inS - inS * sT) / max(m.ext, vec3f(1e-9)); f += T * (sca - sca * sT) / max(m.ext, vec3f(1e-9)); T *= sT;
    }
    if (ground) { let ms = (r * muS + tMax * nu) / EARTH_R; L += T * sunTransmittance(0.0, ms) * max(ms, 0.0) * F.groundAlbedo / PI; }
  } }
  let n = f32(K * K); textureStore(dst, id.xy, vec4f((L / n) / (1.0 - f / n), 1.0));
}`;

const SKYVIEW = /* wgsl */ `
@group(2) @binding(0) var dst: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let u = f32(id.x) / 191.0; let v = (f32(id.y) + 0.5) / 128.0; let h = max(F.camPos.y, 1.0); let r = EARTH_R + h;
  let vH = sqrt(max(r * r - EARTH_R * EARTH_R, 0.0)); let beta = acos(clamp(vH / r, 0.0, 1.0)); let zh = PI - beta; var vz: f32;
  if (v < 0.5) { let c = 1.0 - 2.0 * v; vz = zh * (1.0 - c * c); } else { let c = 2.0 * v - 1.0; vz = zh + beta * c * c; }
  let az = u * u * PI; let sh2 = normalize(F.sunDir.xz + vec2f(1e-6, 0.0)); let side = vec2f(-sh2.y, sh2.x);
  let hd = sh2 * cos(az) + side * sin(az); let d = vec3f(hd.x * sin(vz), cos(vz), hd.y * sin(vz));
  let ground = v >= 0.5; var tMax = raySphereTop(h, d.y);
  if (ground) { tMax = max(-r * d.y - sqrt(max(r * r * (d.y * d.y - 1.0) + EARTH_R * EARTH_R, 0.0)), 0.0); }
  let nu = dot(d, F.sunDir); let pr = phaseR(nu); let pm = phaseM(nu); var L = vec3f(0.0); var T = vec3f(1.0); let N = 48; var prev = 0.0;
  for (var i = 0; i < N; i++) {
    let a = (f32(i) + 1.0) / f32(N); let t1 = tMax * select(a * a, a, ground); let t = mix(prev, t1, 0.5); let dt = t1 - prev; prev = t1;
    let hh = max(altAlong(h, d.y, t), 0.0); let m = medium(hh); let ms = (r * F.sunDir.y + t * nu) / (EARTH_R + hh);
    let sT = exp(-m.ext * dt); let S = (m.r * pr + m.m * pm) * sunTransmittance(hh, ms) + (m.r + m.m) * multiScat(hh, ms);
    L += T * (S - S * sT) / max(m.ext, vec3f(1e-9)); T *= sT;
  }
  textureStore(dst, id.xy, vec4f(L * F.sunColor, dot(T, vec3f(1.0 / 3.0))));
}`;

const AERIAL = /* wgsl */ `
@group(2) @binding(0) var dstS: texture_storage_3d<rgba16float, write>;
@group(2) @binding(1) var dstT: texture_storage_3d<rgba16float, write>;
fn mistAt(w: vec3f) -> f32 {
  if (F.mist.z <= 0.0 || w.y > F.mist.y + 60.0) { return 0.0; }
  let n = 0.55 + 0.75 * vnoise3(vec3f(w.x + F.time * 1.2, w.y * 2.6, w.z) * F.mist.w) + 0.4 * vnoise3(vec3f(w.x, w.y * 2.6, w.z + F.time * 0.8) * F.mist.w * 2.7);
  return F.mist.z * clamp(n, 0.0, 1.6) * smoothstep(F.mist.y, mix(F.mist.x, F.mist.y, 0.35), w.y) * smoothstep(F.mist.x - 40.0, F.mist.x + 10.0, w.y);
}
@compute @workgroup_size(8, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  let uv = (vec2f(id.xy) + 0.5) / vec2f(${AP.w}.0, ${AP.h}.0); let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let d = normalize(F.camFwd + F.camRight * (ndc.x * F.tanHalfFovY * F.aspect) + F.camUp * (ndc.y * F.tanHalfFovY));
  let h = max(F.camPos.y, 1.0); let r = EARTH_R + h; let nu = dot(d, F.sunDir); let pr = phaseR(nu); let pm = phaseM(nu);
  let jit = blueNoise(vec2f(id.xy)).x; var L = vec3f(0.0); var T = vec3f(1.0); var t0 = 0.0; let D = ${AP.d};
  for (var k = 0; k < D; k++) {
    let t1 = F.apMaxDist * sq((f32(k) + 0.5) / f32(D)); let sub = select(1, 2, k > 6);
    for (var s = 0; s < sub; s++) {
      let dt = (t1 - t0) / f32(sub); let t = t0 + (f32(s) + mix(0.5, jit, 0.7)) * dt; let hh = altAlong(h, d.y, t);
      if (hh < -200.0) { continue; }
      let m = medium(hh); let ms = (r * F.sunDir.y + t * nu) / (EARTH_R + max(hh, 0.0));
      let w = F.camPos + uncurve(d * t); var vis = 1.0;
      if (t < 90000.0) { vis = terrainShade(w).x; if (t < 40000.0) { vis *= mix(1.0, cloudShadow(w), 0.85); } }
      let mist = mistAt(w); let ext = m.ext + mist; let sT = exp(-ext * dt); let Ts = sunTransmittance(max(hh, 0.0), ms);
      let ambient = shIrradiance(vec3f(0.0, 1.0, 0.0)) / F.sunColor * 0.5;
      let S = (m.r * pr + m.m * pm) * Ts * vis + (m.r + m.m) * multiScat(max(hh, 0.0), ms) * mix(0.55, 1.0, vis) + mist * (Ts * vis * phaseM(nu) + ambient * 0.32);
      L += T * (S - S * sT) / max(ext, vec3f(1e-9)); T *= sT;
    }
    t0 = t1;
    textureStore(dstS, vec3u(id.xy, u32(k)), vec4f(L * F.sunColor, 1.0)); textureStore(dstT, vec3u(id.xy, u32(k)), vec4f(T, 1.0));
  }
}`;

const CUBE_DIR = /* wgsl */ `
fn cubeDir(face: u32, uv: vec2f) -> vec3f {
  let p = uv * 2.0 - 1.0;
  switch (face) {
    case 0u: { return normalize(vec3f(1.0, -p.y, -p.x)); } case 1u: { return normalize(vec3f(-1.0, -p.y, p.x)); }
    case 2u: { return normalize(vec3f(p.x, 1.0, p.y)); } case 3u: { return normalize(vec3f(p.x, -1.0, -p.y)); }
    case 4u: { return normalize(vec3f(p.x, -p.y, 1.0)); } default: { return normalize(vec3f(-p.x, -p.y, -1.0)); }
  }
}`;

/** Ground colour as seen by reflections: albedo from the imagery clipmap, lit by sun and sky. */
export const ENV_GROUND = /* wgsl */ `
fn envRadiance(dir: vec3f) -> vec3f {
  let s = skyRadiance(dir); var c = s.rgb;
  if (hitsGround(max(F.camPos.y, 1.0), dir.y)) {
    let gy = select(F.groundLevel, terrainHeight(F.camPos.xz, 3.0), F.terrainInfo.x > 1.0);
    let t = clamp((F.camPos.y - gy + 2.0) / max(-dir.y, 0.004), 1.0, 220000.0); let w = F.camPos.xz + dir.xz * t; var alb = F.groundAlbedo;
    if (F.terrainInfo.x > 1.0) {
      let l = terrainLevel(w); let tex = 2.0 * F.terrainInfo.y * exp2(l) / F.terrainInfo.w; let mip = clamp(log2(max(t * 0.02 / tex, 1.0)), 0.0, 9.0);
      alb = textureSampleLevel(colorTex, sLinear, levelUV(w, l), i32(l), mip).rgb;
      let wat = textureSampleLevel(auxTex, sLinear, levelUV(w, l), i32(l), max(mip - 1.0, 0.0)).r; alb = mix(alb, vec3f(0.012, 0.045, 0.06), smoothstep(0.48, 0.55, wat));
    }
    let E = F.sunColor * sunTransmittance(gy, F.sunDir.y) * max(F.sunDir.y, 0.0) / PI + shIrradiance(vec3f(0.0, 1.0, 0.0));
    c += alb * E * s.a;
  }
  return c;
}`;

const ENV_BASE = /* wgsl */ `
@group(2) @binding(0) var dst: texture_storage_2d_array<rgba16float, write>;
struct EnvP { face: u32, count: u32, size: f32, pad: f32 };
@group(2) @binding(1) var<uniform> P: EnvP;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let uv = (vec2f(id.xy) + 0.5) / P.size; let f = (P.face + id.z) % 6u;
  textureStore(dst, id.xy, f, vec4f(min(envRadiance(cubeDir(f, uv)), vec3f(400.0)), 1.0));
}`;

const ENV_MIP = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d_array<f32>;
@group(0) @binding(1) var dst: texture_storage_2d_array<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(dst))) { return; }
  let p = vec2i(id.xy) * 2; let l = i32(id.z);
  textureStore(dst, id.xy, id.z, 0.25 * (textureLoad(src, p, l, 0) + textureLoad(src, p + vec2i(1, 0), l, 0) + textureLoad(src, p + vec2i(0, 1), l, 0) + textureLoad(src, p + vec2i(1, 1), l, 0)));
}`;

const ENV_PREFILTER = /* wgsl */ `
const PI = 3.14159265359;
@group(0) @binding(0) var src: texture_cube<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var dst: texture_storage_2d_array<rgba16float, write>;
struct PP { rough: f32, size: f32, face: u32, count: u32 };
@group(0) @binding(3) var<uniform> P: PP;
${CUBE_DIR}
fn basis(n: vec3f) -> mat3x3f { let s = select(-1.0, 1.0, n.z >= 0.0); let a = -1.0 / (s + n.z); let b = n.x * n.y * a; return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n); }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= P.size || f32(id.y) >= P.size) { return; }
  let f = (P.face + id.z) % 6u; let n = cubeDir(f, (vec2f(id.xy) + 0.5) / P.size);
  if (P.rough < 0.001) { textureStore(dst, id.xy, f, textureSampleLevel(src, samp, n, 0.0)); return; }
  let B = basis(n); let a = P.rough * P.rough; let a2 = a * a; var sum = vec3f(0.0); var w = 0.0; let N = 40u;
  for (var i = 0u; i < N; i++) {
    let x = vec2f((f32(i) + 0.5) / f32(N), f32(reverseBits(i)) * 2.3283064365386963e-10); let ct = sqrt((1.0 - x.x) / (1.0 + (a2 - 1.0) * x.x)); let st = sqrt(1.0 - ct * ct); let ph = 6.2831853 * x.y;
    let h = vec3f(st * cos(ph), st * sin(ph), ct); let l = vec3f(2.0 * h.z * h.x, 2.0 * h.z * h.y, 2.0 * h.z * h.z - 1.0); if (l.z <= 0.0) { continue; }
    let d = h.z * h.z * (a2 - 1.0) + 1.0; let pdf = a2 / (PI * d * d) * 0.25; let omS = 1.0 / (f32(N) * pdf); let omP = 4.0 * PI / (6.0 * ${ENV_SIZE}.0 * ${ENV_SIZE}.0);
    sum += textureSampleLevel(src, samp, B * l, clamp(0.5 * log2(omS / omP) + 0.7, 0.0, 6.0)).rgb * l.z; w += l.z;
  }
  textureStore(dst, id.xy, f, vec4f(sum / max(w, 1e-4), 1.0));
}`;

const SH_PROJECT = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> sh: array<vec4f, 9>;
${CUBE_DIR}
@compute @workgroup_size(1) fn main() {
  var c: array<vec3f, 9>; var wSum = 0.0; let S = 16;
  for (var f = 0; f < 6; f++) { for (var y = 0; y < S; y++) { for (var x = 0; x < S; x++) {
    let uv = (vec2f(f32(x), f32(y)) + 0.5) / f32(S); let p = uv * 2.0 - 1.0; let q = 1.0 + dot(p, p); let w = 1.0 / (q * sqrt(q)); wSum += w;
    let n = cubeDir(u32(f), uv); let L = textureLoad(src, vec2i(x, y), f, 0).rgb * w;
    c[0] += L * 0.0795775; c[1] += L * (0.159155 * n.y); c[2] += L * (0.159155 * n.z); c[3] += L * (0.159155 * n.x);
    c[4] += L * (0.298416 * n.x * n.y); c[5] += L * (0.298416 * n.y * n.z); c[6] += L * (0.0248680 * (3.0 * n.z * n.z - 1.0)); c[7] += L * (0.298416 * n.x * n.z); c[8] += L * (0.0746038 * (n.x * n.x - n.y * n.y));
  } } }
  for (var i = 0; i < 9; i++) { sh[i] = vec4f(c[i] * (12.5663706 / wSum), 0.0); }
}`;

/** Per clipmap level: how high the mountain shadow reaches above the ground, how far its caster is, and how much sky is visible. */
const TERRAIN_SHADE = /* wgsl */ `
@group(2) @binding(0) var dst: texture_storage_2d_array<rgba16float, write>;
struct TS { level: f32, y0: u32, res: f32, pad: f32 };
@group(2) @binding(1) var<uniform> P: TS;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let px = vec2u(id.x, id.y + P.y0); let half = F.terrainInfo.y * exp2(P.level); let texel = 2.0 * half / P.res;
  let w = (vec2f(px) + 0.5) * texel - half; let h0 = heightAtLevel(w, P.level); let sd = F.sunDir; let hl = max(length(sd.xz), 1e-4); let dir = sd.xz / hl; let slope = sd.y / hl;
  var top = -1e9; var occ = 1.0; var s = texel * 1.5; let sMax = min(9000.0 / max(slope, 0.03), 160000.0); let grow = pow(sMax / s, 1.0 / 90.0);
  for (var i = 0; i < 90; i++) {
    let p = w + dir * s; let c = heightAtLevel(p, max(terrainLevel(p), P.level)) - s * slope - s * s * F.halfInvR; if (c > top) { top = c; occ = s; }
    s *= grow;
  }
  var sky = 0.0; let A = 10; let rot = blueNoiseStatic(vec2f(px)).x;
  for (var a = 0; a < A; a++) {
    let an = TAU * (f32(a) + rot) / f32(A); let dd = vec2f(cos(an), sin(an)); var tanMax = 0.0; var q = texel * 1.5;
    for (var k = 0; k < 14; k++) { let p = w + dd * q; tanMax = max(tanMax, (heightAtLevel(p, max(terrainLevel(p), P.level)) - h0) / q); q *= 1.75; }
    sky += 1.0 / (1.0 + tanMax * tanMax);
  }
  textureStore(dst, px, i32(P.level), vec4f(clamp(top - h0, -3000.0, 9000.0), occ, sky / f32(A), 0.0));
}`;

export class Atmosphere {
  readonly transmittance: GPUTexture;
  readonly multiScat: GPUTexture;
  readonly skyView: GPUTexture;
  readonly apS: GPUTexture;
  readonly apT: GPUTexture;
  readonly envSrc: GPUTexture;
  readonly env: GPUTexture;
  readonly shBuf: GPUBuffer;
  readonly terrainShade: GPUTexture;
  private p!: Record<'trans' | 'multi' | 'sky' | 'aerial' | 'envBase' | 'envMip' | 'envPre' | 'sh' | 'shade', GPUComputePipeline>;
  private g!: Record<string, GPUBindGroup>;
  private mipG: GPUBindGroup[] = [];
  private preG: GPUBindGroup[] = [];
  private envU: GPUBuffer; private preU: GPUBuffer[] = [];
  private face = 0;
  private gpu: GPU;
  static readonly SHADE_RES = 1024;

  constructor(private e: Engine, shadeLayers: number) {
    const gpu = (this.gpu = e.gpu);
    const f: GPUTextureFormat = 'rgba16float';
    this.transmittance = texture(gpu, 'transmittance', 256, 64, f, { usage: STORAGE_TEX });
    this.multiScat = texture(gpu, 'multiscat', 32, 32, f, { usage: STORAGE_TEX });
    this.skyView = texture(gpu, 'skyview', 192, 128, f, { usage: STORAGE_TEX });
    this.apS = texture(gpu, 'ap scatter', AP.w, AP.h, f, { usage: STORAGE_TEX, dim: '3d', layers: AP.d });
    this.apT = texture(gpu, 'ap transmittance', AP.w, AP.h, f, { usage: STORAGE_TEX, dim: '3d', layers: AP.d });
    this.envSrc = texture(gpu, 'env source', ENV_SIZE, ENV_SIZE, f, { usage: STORAGE_TEX | GPUTextureUsage.RENDER_ATTACHMENT, layers: 6, mips: 7 });
    this.env = texture(gpu, 'env prefiltered', ENV_SIZE, ENV_SIZE, f, { usage: STORAGE_TEX, layers: 6, mips: ENV_PRE_MIPS });
    this.terrainShade = texture(gpu, 'terrain shade', shadeLayers > 1 ? Atmosphere.SHADE_RES : 4, shadeLayers > 1 ? Atmosphere.SHADE_RES : 4, f, { usage: STORAGE_TEX, layers: shadeLayers });
    this.shBuf = gpu.device.createBuffer({ label: 'sh', size: 144, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.envU = gpu.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  async init() {
    const { gpu, e } = this;
    const L = e.layouts;
    const head = FRAME_WGSL + LIGHT_WGSL;
    const one = layout(gpu, 'lut out', [{ stex: 'c', format: 'rgba16float' }]);
    const two3 = layout(gpu, 'ap out', [{ stex: 'c', format: 'rgba16float', dim: '3d' }, { stex: 'c', format: 'rgba16float', dim: '3d' }]);
    const arr = layout(gpu, 'array out', [{ stex: 'c', format: 'rgba16float', dim: '2d-array' }, { uniform: 'c' }]);
    const mip = layout(gpu, 'env mip', [{ tex: 'c', dim: '2d-array' }, { stex: 'c', format: 'rgba16float', dim: '2d-array' }]);
    const pre = layout(gpu, 'env prefilter', [{ tex: 'c', dim: 'cube' }, { sampler: 'c' }, { stex: 'c', format: 'rgba16float', dim: '2d-array' }, { uniform: 'c' }]);
    const shL = layout(gpu, 'sh', [{ tex: 'c', dim: '2d-array' }, { rwstorage: 'c' }]);
    // LUT passes write textures that also live in the light group, so each pass gets a light group with that slot stubbed (see Engine.lightGroupExcept).
    const lay = [L.frame, L.light];
    const [trans, multi, sky, aerial, envBase, envMip, envPre, sh, shade] = await Promise.all([
      computePipeline(gpu, 'transmittance', [...lay, one], head + MEDIUM + TRANSMITTANCE),
      computePipeline(gpu, 'multiscat', [...lay, one], head + MEDIUM + MULTISCAT),
      computePipeline(gpu, 'skyview', [...lay, one], head + MEDIUM + SKYVIEW),
      computePipeline(gpu, 'aerial', [...lay, two3], head + MEDIUM + AERIAL),
      computePipeline(gpu, 'env base', [...lay, arr], head + CUBE_DIR + ENV_GROUND + ENV_BASE),
      computePipeline(gpu, 'env mip', [mip], ENV_MIP),
      computePipeline(gpu, 'env prefilter', [pre], ENV_PREFILTER),
      computePipeline(gpu, 'sh', [shL], SH_PROJECT),
      computePipeline(gpu, 'terrain shade', [...lay, arr], head + TERRAIN_SHADE),
    ]);
    this.p = { trans, multi, sky, aerial, envBase, envMip, envPre, sh, shade };
    const lvl = (t: GPUTexture, m: number, dimension: GPUTextureViewDimension = '2d-array') => t.createView({ baseMipLevel: m, mipLevelCount: 1, dimension });
    this.g = {
      trans: group(gpu, 'trans', one, [this.transmittance]), multi: group(gpu, 'multi', one, [this.multiScat]), sky: group(gpu, 'sky', one, [this.skyView]),
      aerial: group(gpu, 'aerial', two3, [this.apS, this.apT]), envBase: group(gpu, 'envBase', arr, [lvl(this.envSrc, 0), this.envU]),
      sh: group(gpu, 'sh', shL, [lvl(this.envSrc, 3), this.shBuf]),
    };
    for (let m = 1; m < 7; m++) this.mipG.push(group(gpu, 'envmip' + m, mip, [lvl(this.envSrc, m - 1), lvl(this.envSrc, m)]));
    for (let m = 0; m < ENV_PRE_MIPS; m++) {
      const u = gpu.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.preU.push(u);
      this.preG.push(group(gpu, 'envpre' + m, pre, [this.envSrc.createView({ dimension: 'cube' }), e.samplers.linear, lvl(this.env, m), u]));
    }
    this.shadeLayout = arr;
  }
  private shadeLayout!: GPUBindGroupLayout;

  /** Site-constant LUTs. Call after the frame uniforms hold the site's atmosphere and sun. */
  bakeStatic(enc: GPUCommandEncoder) {
    const run = (p: GPUComputePipeline, g: GPUBindGroup, light: GPUBindGroup, x: number, y: number) => {
      const c = enc.beginComputePass(); c.setPipeline(p); c.setBindGroup(0, this.e.groups.frame); c.setBindGroup(1, light); c.setBindGroup(2, g); c.dispatchWorkgroups(x, y); c.end();
    };
    run(this.p.trans, this.g.trans, this.e.lightGroupExcept('transmittance'), 32, 8);
    run(this.p.multi, this.g.multi, this.e.lightGroupExcept('multiScat'), 4, 4);
  }

  /** Mountain shadows + sky visibility for the current sun. Heavy (about a second in total), sliced to keep the GPU responsive. */
  async bakeTerrainShade(layers: number) {
    const { gpu } = this; const R = Atmosphere.SHADE_RES; const rows = 256;
    const light = this.e.lightGroupExcept('terrainShade');
    for (let l = 0; l < layers; l++) for (let y0 = 0; y0 < R; y0 += rows) {
      const u = gpu.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
      const m = u.getMappedRange(); new Float32Array(m).set([l, 0, R, 0]); new Uint32Array(m)[1] = y0; u.unmap();
      const enc = gpu.device.createCommandEncoder(); const c = enc.beginComputePass();
      c.setPipeline(this.p.shade); c.setBindGroup(0, this.e.groups.frame); c.setBindGroup(1, light);
      c.setBindGroup(2, group(gpu, 'shade', this.shadeLayout, [this.terrainShade.createView({ dimension: '2d-array' }), u]));
      c.dispatchWorkgroups(R / 8, rows / 8); c.end(); gpu.queue.submit([enc.finish()]);
      await gpu.queue.onSubmittedWorkDone(); u.destroy();
    }
  }

  private phase = 0;
  /** Per frame. `all` refreshes the whole environment cube (after a cut or at start); otherwise one face over two frames: render + mips, then filter. */
  update(enc: GPUCommandEncoder, all: boolean, envHook?: (face: number, count: number) => void) {
    const { gpu, e } = this; const t = e.timer;
    let c = enc.beginComputePass({ label: 'skyview', ...t.pass('atmosphere') });
    c.setPipeline(this.p.sky); c.setBindGroup(0, e.groups.frame); c.setBindGroup(1, e.lightGroupExcept('skyView')); c.setBindGroup(2, this.g.sky); c.dispatchWorkgroups(24, 16); c.end();
    c = enc.beginComputePass({ label: 'aerial', ...t.pass('atmosphere') });
    c.setPipeline(this.p.aerial); c.setBindGroup(0, e.groups.frame); c.setBindGroup(1, e.lightGroupExcept('ap')); c.setBindGroup(2, this.g.aerial); c.dispatchWorkgroups(AP.w / 8, AP.h / 4); c.end();
    const face = all ? 0 : this.face, count = all ? 6 : 1; const render = all || this.phase === 0, filter = all || this.phase === 1;
    this.phase ^= 1; if (filter) this.face = (this.face + 1) % 6;
    if (render) {
    gpu.queue.writeBuffer(this.envU, 0, new Uint32Array([face, count, 0, 0])); gpu.queue.writeBuffer(this.envU, 8, new Float32Array([ENV_SIZE]));
    c = enc.beginComputePass({ label: 'env base', ...t.pass('env') });
    c.setPipeline(this.p.envBase); c.setBindGroup(0, e.groups.frame); c.setBindGroup(1, e.lightGroupExcept('env')); c.setBindGroup(2, this.g.envBase); c.dispatchWorkgroups(ENV_SIZE / 8, ENV_SIZE / 8, count); c.end();
    envHook?.(face, count);
    c = enc.beginComputePass({ label: 'env mips', ...t.pass('env') }); c.setPipeline(this.p.envMip);
    this.mipG.forEach((g, i) => { c.setBindGroup(0, g); const s = Math.max(1, Math.ceil((ENV_SIZE >> (i + 1)) / 8)); c.dispatchWorkgroups(s, s, 6); }); c.end();
    }
    if (!filter) return;
    c = enc.beginComputePass({ label: 'env filter', ...t.pass('env') }); c.setPipeline(this.p.sh); c.setBindGroup(0, this.g.sh); c.dispatchWorkgroups(1);
    c.setPipeline(this.p.envPre);
    this.preG.forEach((g, m) => {
      const size = ENV_SIZE >> m; const d = new ArrayBuffer(16); new Float32Array(d).set([(m / (ENV_PRE_MIPS - 1)) ** 2, size]); new Uint32Array(d).set([face, count], 2);
      gpu.queue.writeBuffer(this.preU[m], 0, d); c.setBindGroup(0, g); const s = Math.ceil(size / 8); c.dispatchWorkgroups(s, s, count);
    });
    c.end();
  }
}

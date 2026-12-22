// Everything the clouds need is synthesised at start-up: a tiling 3D noise, the high-cloud sheets and one signed-distance volume per
// cloud layer. Cumulus are modelled the way they grow (clusters of thermals, each a stack of bubbles with smaller bubbles on top);
// stratus and valley fog are displaced slabs.
import { clamp, rng, type V3 } from '../../engine/math.ts';
import type { CloudLayerDef } from '../../sites/types.ts';

export const NOISE = 128;
export const VOL = { xy: 384, z: 48 };
export const SHEET = 1024;
export const WEATHER = 256;

const HASH = /* wgsl */ `
const PI = 3.14159265359; const TAU = 6.28318530718;
fn pcg3(vin: vec3u) -> vec3u { var v = vin * 1664525u + 1013904223u; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v = v ^ (v >> vec3u(16u)); v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; return v; }
fn h3(p: vec3i, per: vec3i, s: i32) -> vec3f { let q = ((p % per) + per) % per; return vec3f(pcg3(vec3u(q + vec3i(s * 131, s * 57, s * 17)))) / 4294967296.0; }
/** paraboloid domes with creases between them: the cauliflower basis */
fn domes(p: vec3f, f: i32, s: i32) -> f32 {
  let q = p * f32(f); let i = vec3i(floor(q)); let r = fract(q); var d = 1.2;
  for (var z = -1; z <= 1; z++) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let o = vec3i(x, y, z); let v = vec3f(o) + 0.5 + 0.86 * (h3(i + o, vec3i(f), s) - 0.5) - r; d = min(d, dot(v, v)); } } }
  return 1.0 - d;
}
fn grad(c: vec3i, per: vec3i, s: i32, r: vec3f) -> f32 { return dot(h3(c, per, s) * 2.0 - 1.0, r); }
fn perlin(q: vec3f, per: vec3i, s: i32) -> f32 {
  let i = vec3i(floor(q)); let f = q - floor(q); let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let a = mix(grad(i, per, s, f), grad(i + vec3i(1, 0, 0), per, s, f - vec3f(1.0, 0.0, 0.0)), u.x); let b = mix(grad(i + vec3i(0, 1, 0), per, s, f - vec3f(0.0, 1.0, 0.0)), grad(i + vec3i(1, 1, 0), per, s, f - vec3f(1.0, 1.0, 0.0)), u.x);
  let c = mix(grad(i + vec3i(0, 0, 1), per, s, f - vec3f(0.0, 0.0, 1.0)), grad(i + vec3i(1, 0, 1), per, s, f - vec3f(1.0, 0.0, 1.0)), u.x); let d = mix(grad(i + vec3i(0, 1, 1), per, s, f - vec3f(0.0, 1.0, 1.0)), grad(i + vec3i(1), per, s, f - vec3f(1.0)), u.x);
  return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}
fn pf(p: vec3f, f: i32, s: i32) -> f32 { return perlin(p * f32(f), vec3i(f), s); }
/** 2D periodic fbm, p in tiles */
fn fbm2p(p: vec2f, f0: i32, oct: i32, s: i32) -> f32 { var f = f0; var a = 1.0; var r = 0.0; var n = 0.0; for (var i = 0; i < oct; i++) { r += a * perlin(vec3f(p * f32(f), 0.37 + f32(i)), vec3i(f, f, 64), s + i); n += a; a *= 0.5; f *= 2; } return r / n; }
fn domes2(p: vec2f, f: i32, s: i32) -> f32 {
  let q = p * f32(f); let i = vec2i(floor(q)); let r = fract(q); var d = 1.2;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let o = vec2i(x, y); let v = vec2f(o) + 0.5 + 0.86 * (h3(vec3i(i + o, 5), vec3i(f, f, 64), s).xy - 0.5) - r; d = min(d, dot(v, v)); } }
  return 1.0 - d;
}
`;

/** r: large domes (4,8,16 per tile), g: small domes (8,16,32), b: curled wisps, a: soft perlin */
export const NOISE_WGSL = HASH + /* wgsl */ `
@group(0) @binding(0) var dst: texture_storage_3d<rgba8unorm, write>;
@compute @workgroup_size(8, 8, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = (vec3f(id) + 0.5) / ${NOISE}.0;
  let w4 = domes(p, 4, 1); let w8 = domes(p, 8, 2); let w16 = domes(p, 16, 3); let w32 = domes(p, 32, 4);
  let warp = vec3f(pf(p, 4, 11), pf(p, 4, 12), pf(p, 4, 13)) * 0.11; let c = p + warp;
  let ridge = (1.0 - abs(pf(c, 6, 21)) * 2.6) * 0.55 + (1.0 - abs(pf(c + warp, 12, 22)) * 2.6) * 0.3 + (1.0 - abs(pf(c, 24, 23)) * 2.6) * 0.15;
  let soft = pf(p, 4, 31) * 0.55 + pf(p, 8, 32) * 0.3 + pf(p, 16, 33) * 0.15;
  let big = w4 * 0.58 + w8 * 0.28 + w16 * 0.14; let small = w8 * 0.55 + w16 * 0.29 + w32 * 0.16;
  textureStore(dst, id, clamp(vec4f((big - 0.25) / 0.75, (small - 0.25) / 0.75, ridge, soft * 1.35 + 0.5), vec4f(0.0), vec4f(1.0)));
}`;
export const MIP3_WGSL = /* wgsl */ `
@group(0) @binding(0) var src: texture_3d<f32>;
@group(0) @binding(1) var dst: texture_storage_3d<rgba8unorm, write>;
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= textureDimensions(dst))) { return; } var s = vec4f(0.0);
  for (var i = 0u; i < 8u; i++) { s += textureLoad(src, id * 2u + vec3u(i & 1u, (i >> 1u) & 1u, i >> 2u), 0); } textureStore(dst, id, s * 0.125);
}`;

/** High clouds as 2D optical-depth maps. r: cirrus (x axis = along the wind), g: altocumulus, b: altocumulus toward the sun, a: thin cirrus veil */
export const SHEET_WGSL = HASH + /* wgsl */ `
@group(0) @binding(0) var dst: texture_storage_2d<rgba8unorm, write>;
struct S { sun: vec2f, cover: f32, seed: f32, thr: f32, a: f32, b: f32, c: f32 };
@group(0) @binding(1) var<uniform> U: S;
fn flow(p: vec2f) -> vec2f { // mostly along x, bent by slow eddies
  let e = 0.004; let s = i32(U.seed); let a = fbm2p(p, 3, 2, 70 + s); let dx = fbm2p(p + vec2f(e, 0.0), 3, 2, 70 + s) - a; let dy = fbm2p(p + vec2f(0.0, e), 3, 2, 70 + s) - a;
  return normalize(vec2f(1.0, 0.0) + vec2f(dy, -dx) / e * 0.07);
}
fn alto(p: vec2f) -> f32 { // mackerel sky: rounded cloudlets of changing size, in loose bands that bend and break
  let s = i32(U.seed); let bend = vec2f(fbm2p(p, 3, 3, 90 + s), fbm2p(p, 3, 3, 91 + s)); let w = p + bend * 0.075 + vec2f(fbm2p(p, 11, 2, 96 + s), fbm2p(p, 11, 2, 97 + s)) * 0.014;
  let size = fbm2p(p, 4, 3, 98 + s); let big = domes2(w, 47, 92 + s); let mid = domes2(w, 76, 93 + s); let small = domes2(w, 121, 89 + s); let c = mix(mix(big, mid, smoothstep(-0.2, 0.0, size)), small, smoothstep(0.02, 0.22, size));
  let bands = sin((w.x * 7.0 + w.y * 5.0) * TAU + bend.x * 16.0 + bend.y * 9.0); let ragged = fbm2p(p, 26, 3, 88 + s); let cover = smoothstep(-0.07, 0.20, fbm2p(p, 4, 4, 94 + s) - U.thr * 0.62 + ragged * 0.08);
  return smoothstep(0.0, 1.0, (c + ragged * 0.22 + bands * 0.16 - mix(1.10, 0.74, cover)) / 0.34) * smoothstep(0.0, 0.35, cover);
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = (vec2f(id.xy) + 0.5) / ${SHEET}.0; let s = i32(U.seed); var q = p; var tuft = 0.0; var fib = 0.0; var wt = 0.0; let N = 56;
  for (var k = 0; k < N; k++) { // convolve along streamlines: heads trail into fibres
    q -= flow(q) * 0.0042; let a = f32(k) / f32(N); let w = (1.0 - a) * (1.0 - a);
    let head = max(fbm2p(q, 7, 3, 40 + s) + 0.12, 0.0); tuft += head * head * w * 4.2; fib += (fbm2p(q, 90, 2, 50 + s) + 0.55 * fbm2p(q, 210, 1, 55 + s)) * w; wt += w;
  }
  tuft /= wt; fib = fib / wt * 5.5; let patch_ = smoothstep(-0.04, 0.24, fbm2p(p, 3, 4, 60 + s) - U.a);
  let ci = clamp(tuft * (1.0 + fib * 1.1) * patch_ * 1.8 + patch_ * 0.06 * (0.6 + fib), 0.0, 1.0); let veil = clamp(patch_ * (0.55 + 0.9 * fbm2p(p, 6, 4, 65 + s) + fib * 0.4), 0.0, 1.0);
  let ac = alto(p); var od = 0.0; for (var k = 1; k <= 6; k++) { od += alto(p + U.sun * f32(k) * f32(k)); }
  textureStore(dst, id.xy, vec4f(ci, ac, clamp(od / 6.0, 0.0, 1.0), veil));
}`;

/** Voxelises one layer: r = signed distance to the undisplaced surface (m, negative inside), g = softness (0 crisp … 1 wispy). */
export const FIELD_WGSL = HASH + /* wgsl */ `
struct G { kind: u32, clouds: u32, z0: u32, seed: u32, tile: f32, y0: f32, hv: f32, scale: f32, base: f32, top: f32, thr: f32, cap: f32 };
struct Cloud { c: vec4f, d: vec4f, e: vec4f }; // c: x, z, bounding radius, y of its centre; d: first sphere, count, softness, base altitude; e: smooth-union radius
@group(0) @binding(0) var<uniform> U: G;
@group(0) @binding(1) var<storage, read> clouds: array<Cloud>;
@group(0) @binding(2) var<storage, read> spheres: array<vec4f>; // x, z relative to the cloud, altitude, radius
@group(0) @binding(3) var<storage, read_write> out: array<u32>;
fn torus(d: vec2f) -> vec2f { return d - round(d / U.tile) * U.tile; }
fn slab(p: vec3f) -> vec2f {
  let t = p.xz / U.tile; let s = i32(U.seed); let H = U.top - U.base; let f = max(2, i32(round(U.tile / U.scale)));
  let cov = fbm2p(t, max(2, f / 5), 4, s) - U.thr; let body = clamp(cov * 4.5, -0.6, 1.0);
  if (U.kind == 1u) { // stratocumulus: rolling, lumpy tops with holes
    let w = t + vec2f(fbm2p(t, f, 2, s + 9), fbm2p(t, f, 2, s + 10)) * (0.35 / f32(f));
    let vary = smoothstep(-0.18, 0.18, fbm2p(t, max(2, f / 4), 3, s + 8)); let cell = mix(domes2(w, max(2, f / 2), s + 3), domes2(w + 0.37, f * 2 + 1, s + 4), vary) * 0.6 + domes2(w, f, s + 5) * 0.27 + domes2(w, f * 3, s + 12) * 0.13 * vary + fbm2p(t, f * 2, 3, s + 14) * 0.45; let roll = fbm2p(t, max(2, f / 4), 4, s + 6) * 1.5;
    let top = U.base + H * (body * 0.52 + (cell - 0.45) * 0.85 * clamp(body + 0.35, 0.0, 1.0) + roll * 0.5); let bot = U.base + H * 0.10 * fbm2p(t, f, 2, s + 7);
    return vec2f(max((p.y - top) * 0.62, (bot - p.y) * 0.9), clamp(0.55 - body * 0.7, 0.05, 0.8));
  }
  let swell = fbm2p(t, f, 3, s + 3); let top = U.base + H * (body * 0.75 + swell * 0.85); // fog bank: smooth, thinning at the rim
  return vec2f((p.y - top) * 0.55, 1.0);
}
@compute @workgroup_size(8, 8, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  var p = vec3f((f32(id.x) + 0.5) / ${VOL.xy}.0 * U.tile, U.y0 + (f32(id.z) + 0.5) / ${VOL.z}.0 * U.hv, (f32(id.y) + 0.5) / ${VOL.xy}.0 * U.tile); var r = vec2f(U.cap, 0.3);
  if (U.kind == 0u) {
    // turbulence bends the bubbles out of round; stronger aloft, where thermals are sheared
    let f = max(2, i32(round(U.tile / U.scale * 1.7))); let t = p / U.tile; let up = 0.35 + 0.65 * clamp((p.y - U.base) / (U.top - U.base) * 2.0, 0.0, 1.0);
    let w1 = vec3f(perlin(t * f32(f), vec3i(f), 61), 0.55 * perlin(t * f32(f), vec3i(f), 62), perlin(t * f32(f), vec3i(f), 63)); let w2 = vec3f(perlin(t * f32(f * 3), vec3i(f * 3), 64), 0.7 * perlin(t * f32(f * 3), vec3i(f * 3), 65), perlin(t * f32(f * 3), vec3i(f * 3), 66));
    var bend = (w1 * 0.24 + w2 * 0.055) * U.scale * up; bend.y *= smoothstep(0.05, 0.6, (p.y - U.base) / (U.top - U.base)); p += bend; // bases stay level
    for (var i = 0u; i < U.clouds; i++) {
      let c = clouds[i]; let o = torus(p.xz - c.c.xy); let v = vec3f(o.x, p.y - c.c.w, o.y); let far = length(v) - c.c.z; if (far > r.x) { continue; }
      if (far > c.c.z * 0.6 + 60.0) { r = vec2f(min(r.x, far), c.d.z); continue; }
      var d = 1e6; let k = c.e.x; let a = u32(c.d.x); let b = a + u32(c.d.y);
      for (var j = a; j < b; j++) { let q = spheres[j]; let e = length(vec3f(o.x - q.x, p.y - q.z, o.y - q.y)) - q.w; let h = max(k - abs(d - e), 0.0) / k; d = min(d, e) - h * h * k * 0.25; }
      let bed = c.d.w - p.y; let kb = min(k * 0.35, 14.0); let h = max(kb - abs(d - bed), 0.0) / kb; d = max(d, bed) + h * h * kb * 0.25; // flat condensation level, rounded rim
      if (d < r.x) { r = vec2f(d, c.d.z); }
    }
    r.x *= 0.7; // the warp stretches distances
  } else { r = slab(p); }
  out[(id.z * ${VOL.xy}u + id.y) * ${VOL.xy}u + id.x] = pack2x16float(vec2f(clamp(r.x, -3000.0, U.cap), r.y));
}`;

/** Min-filtered 4³ reduction, stored as mip 2 of the field: long skips read this half-megabyte instead of the full volume. */
export const COARSE = 4;
export const FIELD_MIP_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(8, 8, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  var m = 1e9; var s = 0.0; for (var z = 0u; z < 4u; z++) { for (var y = 0u; y < 4u; y++) { for (var x = 0u; x < 4u; x++) { let q = id * 4u + vec3u(x, y, z); let v = unpack2x16float(src[(q.z * ${VOL.xy}u + q.y) * ${VOL.xy}u + q.x]); m = min(m, v.x); s += v.y; } } }
  dst[(id.z * ${VOL.xy / 4}u + id.y) * ${Math.ceil(VOL.xy / 256) * 64}u + id.x] = pack2x16float(vec2f(m, s / 64.0));
}`;

export interface CloudInfo { x: number; z: number; r: number; base: number; top: number; soft: number }
export interface Primitives { clouds: Float32Array<ArrayBuffer>; spheres: Float32Array<ArrayBuffer>; list: CloudInfo[] }

/** Cumulus population of one tile. Sizes are long-tailed (many small, few big), positions clustered. */
export function growCumulus(def: CloudLayerDef, tile: number, kept: number, wind: V3): Primitives {
  const R = rng(def.seed * 7919 + 13), H = def.top - def.base, S = def.scale; const clouds: number[] = [], spheres: number[] = [], list: CloudInfo[] = [];
  const want = (def.coverage / kept) * tile * tile; let area = 0;
  // cluster centres: cloud streets along the wind with ragged gaps
  const wl = Math.hypot(wind[0], wind[2]) || 1, wx = wind[0] / wl, wz = wind[2] / wl; const nc = Math.max(3, Math.round((tile / S) ** 2 / 34));
  const hubs = Array.from({ length: nc }, () => [R() * tile, R() * tile, 0.5 + R()]); const gauss = () => Math.sqrt(-2 * Math.log(1 - R())) * Math.cos(6.2832 * R());
  const torus = (d: number) => d - Math.round(d / tile) * tile;
  for (let tries = 0; area < want && tries < 4000 && spheres.length < 4 * 22000; tries++) {
    const u = R(); const r = S * (0.13 + 0.62 * u ** 2.6) * (tries < 3 ? 1.25 : 1); const hub = hubs[Math.floor(R() * nc)]; const along = gauss() * S * 3.2 * hub[2], across = gauss() * S * 1.1 * hub[2]; const lone = R() < 0.22;
    const x = lone ? R() * tile : (((hub[0] + wx * along - wz * across) % tile) + tile) % tile, z = lone ? R() * tile : (((hub[1] + wz * along + wx * across) % tile) + tile) % tile;
    if (list.some((c) => Math.hypot(torus(c.x - x), torus(c.z - z)) < (c.r + r) * 0.72)) continue;
    const el = 1 + R() * 0.8, touch = list.filter((c) => Math.hypot(torus(c.x - x), torus(c.z - z)) < c.r * 1.35 + r * el * 1.3); if (touch.some((c) => c.soft !== touch[0].soft)) continue; const th = R() * 6.2832, ca = Math.cos(th), sa = Math.sin(th); const big = clamp((r / S - 0.13) / 0.5); const soft = touch.length ? touch[0].soft : clamp(0.62 - big * 1.5 + (R() - 0.5) * 0.4, 0.04, 0.95); // clouds that touch live and die together
    const h = H * clamp(0.16 + 0.84 * big ** 0.8 * (0.75 + 0.35 * R()), 0.12, 1); const base = def.base + (R() - 0.5) * Math.min(40, H * 0.08); const lean = 0.10 + 0.2 * R();
    const first = spheres.length / 4; let maxR = 0, topY = 0;
    const put = (sx: number, sy: number, sz: number, sr: number) => { const m = Math.max(sr, (tile / VOL.xy) * 1.15); spheres.push(sx, sz, sy, m); maxR = Math.max(maxR, Math.hypot(sx, sz) + m); topY = Math.max(topY, sy + m); };
    const spot = (k: number): [number, number] => { const a = R() * 6.2832, q = Math.sqrt(R()) * k; const px = Math.cos(a) * q * r * el, pz = (Math.sin(a) * q * r) / el; return [px * ca - pz * sa, px * sa + pz * ca]; };
    // foot: wide lenses whose centres lie below the condensation level, so that flanks lean inwards from the very base
    const nb = 6 + Math.round(8 * big); for (let i = 0; i < nb; i++) { const [sx, sz] = spot(0.8); const edge = Math.hypot(sx, sz) / r; const sr = r * (0.42 - 0.16 * edge + 0.16 * R()); put(sx, base + Math.min(h * 0.32, sr * 0.55) - sr * 0.62, sz, sr); }
    // turrets of different age: young ones are slim and tall with small tight buds, old ones broad, low and slumped downwind
    const nt = 3 + Math.round(4 + 9 * big);
    for (let i = 0; i < nt; i++) {
      const age = i === 0 ? 0.25 : R(); const [sx, sz] = spot(i < 2 ? 0.22 : 0.3 + 0.42 * age); const off = Math.hypot(sx, sz) / r; const ht = h * clamp(1.04 - 0.75 * off * off) * (i === 0 ? 1 : (0.45 + 0.6 * R()) * (1 - 0.35 * age)); const r0 = Math.min(r * (0.2 + 0.2 * age + 0.1 * R() + 0.16 * (1 - big)), ht * 0.62); let sr = r0, y = base + sr * 0.15; const slump = lean * (0.6 + 1.6 * age);
      for (let g = 0; g < 16; g++) {
        const dy = y - base, q = clamp(dy / Math.max(ht, 1)); const ox = sx + wx * slump * dy, oz = sz + wz * slump * dy; put(ox + (R() - 0.5) * sr * 0.6, y, oz + (R() - 0.5) * sr * 0.6, sr);
        const kids = Math.round(2 + 4 * big + 2 * R()); for (let c = 0; c < kids; c++) { // smaller bubbles budding from the flanks and, mostly, the crown
          const a = R() * 6.2832, up = -0.1 + 1.1 * R() ** (1.2 - 0.5 * q), ho = Math.sqrt(Math.max(0, 1 - Math.min(1, up * up))); const cr = sr * (0.26 + 0.3 * R()); put(ox + Math.cos(a) * ho * sr * 0.9, y + up * sr * 0.9, oz + Math.sin(a) * ho * sr * 0.9, cr);
        }
        if (y + sr >= base + ht || y + sr > def.top + H * 0.06) break; sr = r0 * (1 - (0.3 + 0.2 * (1 - age) * big) * q) * (0.86 + 0.24 * R()); y += sr * (0.6 + 0.3 * R()); if (y > base + ht) break;
      }
    }
    // fractus: torn scraps around the foot and a few let go by the flanks
    const nf = Math.round(2 + 5 * big + 2 * R()); for (let i = 0; i < nf; i++) { const a = R() * 6.2832, q = r * (0.95 + 0.55 * R()); const lx = Math.cos(a) * q * el, lz = (Math.sin(a) * q) / el; const fx = lx * ca - lz * sa, fz = lx * sa + lz * ca, fy = base + (i % 3 ? 0.05 : 0.35) * h * R(), fr = r * (0.035 + 0.045 * R()), dir = R() * 6.2832, n = 2 + Math.floor(R() * 3); for (let j = 0; j < n; j++) { const u = (j - (n - 1) / 2) * fr * 1.7 + (R() - 0.5) * fr, m = fr * (0.55 + 0.6 * R()); put(fx + Math.cos(dir) * u, fy + (R() - 0.4) * fr * 0.9, fz + Math.sin(dir) * u, m); } }
    const yc = (base + topY) / 2, half = (topY - base) / 2 + 10; const n = spheres.length / 4 - first; let br = 0; for (let i = first; i < first + n; i++) br = Math.max(br, Math.hypot(spheres[i * 4], spheres[i * 4 + 1], Math.max(0, Math.abs(spheres[i * 4 + 2] - yc) - 0)) + spheres[i * 4 + 3]);
    clouds.push(x, z, Math.min(br, Math.hypot(maxR, half)), yc, first, n, soft, base, clamp(r * 0.05, 4, 60), 0, 0, 0); list.push({ x, z, r: maxR * 0.8, base, top: topY, soft }); area += Math.PI * r * r * 0.95;
  }
  return { clouds: Float32Array.from(clouds.length ? clouds : new Array<number>(12).fill(0)), spheres: Float32Array.from(spheres.length ? spheres : [0, 0, 0, 1]), list };
}

/** Periodic 2D fbm on the CPU, equalised so that value = area fraction below it. Thins clouds over tens of km and hides the tiling. */
export function weatherMap(seed: number): Uint8Array<ArrayBuffer> {
  const n = WEATHER, v = new Float32Array(n * n); const R = rng(seed * 31 + 5);
  for (let o = 0, f = 4, a = 1; o < 3; o++, f *= 2, a *= 0.45) {
    const g = Float32Array.from({ length: f * f }, () => R() * 2 - 1); const s = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const px = (x / n) * f, py = (y / n) * f, i = px | 0, j = py | 0, u = s(px - i), w = s(py - j), i1 = (i + 1) % f, j1 = (j + 1) % f;
      v[y * n + x] += a * ((g[j * f + i] * (1 - u) + g[j * f + i1] * u) * (1 - w) + (g[j1 * f + i] * (1 - u) + g[j1 * f + i1] * u) * w);
    }
  }
  const idx = Uint32Array.from({ length: n * n }, (_, i) => i).sort((p, q) => v[p] - v[q]); const out = new Uint8Array(n * n); idx.forEach((k, r) => { out[k] = Math.floor((r / (n * n)) * 256); }); return out;
}

/** threshold t such that a fraction `c` of a perlin fbm (σ ≈ 0.16) lies above it */
export const quantile = (c: number) => { const p = clamp(c, 0.01, 0.99); const t = Math.sqrt(-2 * Math.log(p < 0.5 ? p : 1 - p)); const z = t - (2.30753 + 0.27061 * t) / (1 + 0.99229 * t + 0.04481 * t * t); return (p < 0.5 ? z : -z) * 0.16; };

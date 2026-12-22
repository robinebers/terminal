// Boats under way and their wakes. A boat's position is a function of time on a baked course; its wake is a ribbon laid along the same course behind it,
// so it can never detach. The ribbon blends foam, aeration and roughness into the sea already in the G-buffer, and replaces normals with Kelvin waves.
import type { Engine } from '../../engine/engine.ts';
import { buffer, group, layout } from '../../engine/gpu.ts';
import { quat, rng, type V3 } from '../../engine/math.ts';
import { onPath, type LifeData } from './data.ts';
import type { Kit } from './kit.ts';
import { Rigid, type Item } from './rigid.ts';
import { decalPipeline } from './traffic.ts';

const SEG = 88;
interface Spec { beam: number; len: number; /** wake length in seconds of travel */ sec: number; cap: number; foam: number; kelvin: number; trim: number; heel: number; bob: number; tint: V3[] }
const W: V3 = [0.8, 0.8, 0.79]; const SPEC: Record<string, Spec> = {
  yacht: { beam: 7.2, len: 36, sec: 135, cap: 170, foam: 0.9, kelvin: 1, trim: 0.9, heel: 0.4, bob: 0.05, tint: [[1, 1, 1]] }, cruiser: { beam: 3.6, len: 12.5, sec: 90, cap: 120, foam: 1, kelvin: 0.8, trim: 3.4, heel: 1, bob: 0.1, tint: [W, W, [0.5, 0.52, 0.55]] }, rib: { beam: 2.7, len: 9.2, sec: 66, cap: 90, foam: 1, kelvin: 0.6, trim: 3.8, heel: 1.2, bob: 0.12, tint: [[0.08, 0.085, 0.09], [0.6, 0.12, 0.02], [0.3, 0.31, 0.32]] },
  jetski: { beam: 1.1, len: 2.9, sec: 44, cap: 45, foam: 1, kelvin: 0.5, trim: 6, heel: 1.9, bob: 0.13, tint: [[0.75, 0.05, 0.03], [0.04, 0.14, 0.5], [0.75, 0.6, 0.03], [0.7, 0.7, 0.7]] }, ferry: { beam: 4, len: 11, sec: 60, cap: 26, foam: 0.55, kelvin: 0.6, trim: 0.5, heel: 0.3, bob: 0.03, tint: [[0.03, 0.16, 0.3]] }, dhow: { beam: 6.4, len: 24, sec: 90, cap: 60, foam: 0.6, kelvin: 0.8, trim: 0.3, heel: 0.3, bob: 0.06, tint: [W] },
  sail: { beam: 3.4, len: 13.5, sec: 55, cap: 40, foam: 0.3, kelvin: 0.5, trim: 0.2, heel: -1, bob: 0.05, tint: [W] }, felucca: { beam: 3.1, len: 11, sec: 45, cap: 22, foam: 0.25, kelvin: 0.4, trim: 0.2, heel: -0.8, bob: 0.03, tint: [W, [0.62, 0.72, 0.78], [0.8, 0.7, 0.5]] }, riverboat: { beam: 6.2, len: 34, sec: 70, cap: 45, foam: 0.6, kelvin: 0.7, trim: 0.1, heel: 0, bob: 0.01, tint: [W] }, cargo: { beam: 21, len: 140, sec: 320, cap: 420, foam: 0.8, kelvin: 1.1, trim: 0, heel: 0, bob: 0, tint: [W] }, container: { beam: 32, len: 230, sec: 320, cap: 500, foam: 0.9, kelvin: 1.1, trim: 0, heel: 0, bob: 0, tint: [W] },
};
const WAKE = /* wgsl */ `
struct Bt { p: vec4u, s: vec4f, g: vec4f, k: vec4f }; // first, count, closed, water level (f32) | spacing, s, lateral, speed | beam, length, wake length, half-width cap | foam, kelvin, seed, arm slope
@group(2) @binding(0) var<storage, read> boats: array<Bt>;
@group(2) @binding(1) var<storage, read> nodes: array<vec4f>;
struct WO { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) q: vec2f, @location(2) t: vec2f, @location(3) @interpolate(flat) id: u32 };
fn nd(B: Bt, i: i32) -> vec2f { let n = i32(B.p.y); return nodes[B.p.x + u32(select(clamp(i, 0, n - 1), ((i % n) + n) % n, B.p.z == 1u))].xy; }
fn arms(d: f32, B: Bt) -> f32 { return B.g.x * 0.42 + max(d + B.g.y * 0.45, 0.0) * B.k.w; }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) id: u32) -> WO {
  let B = boats[id]; let c = array<vec2f, 6>(vec2f(-1.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(-1.0, 0.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0))[vi % 6u]; let u = (f32(vi / 6u) + c.y) / ${SEG}.0; let d = -0.5 * B.g.y + pow(u, 1.75) * (B.g.z + 0.5 * B.g.y);
  let x = (B.s.y - d) / B.s.x; let i = i32(floor(x)); let f = x - f32(i); let a = nd(B, i - 1); let b = nd(B, i); let e = nd(B, i + 1); let g = nd(B, i + 2);
  let p = 0.5 * ((2.0 * b) + (e - a) * f + (2.0 * a - 5.0 * b + 4.0 * e - g) * f * f + (3.0 * b - a - 3.0 * e + g) * f * f * f); let t = normalize((e - a) + 2.0 * (2.0 * a - 5.0 * b + 4.0 * e - g) * f + 3.0 * (3.0 * b - a - 3.0 * e + g) * f * f); let r = vec2f(-t.y, t.x);
  let hw = min(B.g.w, arms(d, B) * 1.22 + B.g.x * 0.8 + 1.0); let w = p + r * (B.s.z + c.x * hw); let rel = vec3f(w.x - F.camPos.x, 0.02 + bitcast<f32>(B.p.w) - F.camPos.y, w.y - F.camPos.z); var o: WO; o.pos = F.viewProj * vec4f(curve(rel) * (1.0 - 0.0016), 1.0); o.rel = rel; o.q = vec2f(d, c.x * hw); o.t = t; o.id = id; return o;
}
fn foot(rel: vec3f) -> f32 { let a = dpdx(rel.xz); let b = dpdy(rel.xz); return sqrt(max(dot(a, a), dot(b, b))); }
`;
const FOAM = WAKE + /* wgsl */ `
struct FO { @location(0) a: vec4f, @location(2) c: vec4f };
@fragment fn fs(i: WO) -> FO {
  let B = boats[i.id]; let d = i.q.x; let x = abs(i.q.y); let V = B.s.w; let len = B.g.y; let bm = B.g.x; let w = F.camPos.xz + i.rel.xz; let ft = foot(i.rel); let age = max(d, 0.0) / V; let aft = max(d - len * 0.42, 0.0);
  let hcT = bm * 0.46 * (1.0 + 0.62 * pow(aft / max(bm, 2.6), 0.44)); let hc = max(hcT, ft * 0.62); let thin = sqrt(hcT / hc);
  // most of the ribbon is open water between the trail and the arms: leave before any noise is computed
  let edge = arms(d, B); let band = max(0.22 + bm * 0.03 + max(d + len * 0.45, 0.0) * 0.028, ft * 0.5); if (x > hc * 1.6 && abs(x - edge) > band * 4.0) { discard; }
  var lace = 0.55; if (ft < 5.0) { // finer than a pixel beyond that
    let k1 = clamp(1.5 - ft * 1.4, 0.0, 1.0); let k2 = clamp(1.5 - ft * 0.28, 0.0, 1.0); var n1 = 0.0; if (k1 > 0.0) { var n0 = 0.0; if (ft < 0.3) { n0 = fbm2(w * 4.6 + B.k.z * 13.0, 2) * clamp(1.5 - ft * 5.0, 0.0, 1.0); } n1 = (fbm2(w * 1.7 + n0 * 0.6 + B.k.z * 31.0, 3) + 0.5 * n0) * k1; }
    let n2 = fbm2(w * 0.27 + B.k.z * 17.0, 3) * k2; let st = fbm2(vec2f((d - B.s.y) * 0.013, i.q.y * 3.4 / hcT), 3) * clamp(1.5 - ft * 0.5, 0.0, 1.0); let ridge = 1.0 - smoothstep(0.0, 0.34, abs(n1 * 1.1 + n2 * 0.5)); lace = clamp(mix(0.52, ridge, k1 * 0.75) + 0.45 * n2 + 0.7 * st, 0.0, 1.5); }
  let stern = smoothstep(len * 0.36, len * 0.52, d); let core = smoothstep(hc * 1.08, hc * 0.62, x) * stern; let rim = exp(-sq((x - hc * 0.9) / (hc * 0.2))) * stern;
  let e1 = exp(-age / 3.2); let e2 = exp(-age / 17.0); let e3 = exp(-age / 60.0); let tail = smoothstep(B.g.z, B.g.z * 0.55, d);
  var cov = core * (e1 * 1.1 * (0.72 + 0.4 * lace) + e2 * 0.60 * lace + e3 * 0.22 * lace) + rim * (e2 * 0.42 + e3 * 0.10) * lace;
  let xa = arms(d, B); let df = max(d + len * 0.45, 0.0); let wa = max(0.22 + bm * 0.03 + df * 0.028, ft * 0.5); let hull = smoothstep(-len * 0.5, -len * 0.36, d); cov += exp(-sq((x - xa) / wa)) * exp(-df / (len * 1.9 + V * 1.8)) * hull * (0.35 + 0.8 * lace) * clamp(V / 9.0, 0.35, 1.15); cov += exp(-sq((x - xa * 0.98) / (wa * 1.7))) * exp(-df / (V * 34.0)) * hull * (0.13 + 0.12 * smoothstep(0.8, 4.0, ft)) * lace;
  cov += smoothstep(bm * 0.62, bm * 0.44, x) * hull * (1.0 - stern) * 0.75 * clamp(V / 12.0, 0.2, 1.0) * lace; cov = clamp(cov * B.k.x * tail * thin * (1.0 + 0.9 * smoothstep(0.8, 4.0, ft)), 0.0, 0.97);
  let slick = clamp((smoothstep(hc * 1.5, hc * 0.7, x) * stern * (e2 * 0.75 + e3 * 0.42) + cov * 0.3) * tail * B.k.x, 0.0, 0.9);
  var o: FO; o.a = vec4f(0.055, 0.245, 0.255, slick * 0.62); o.c = vec4f(0.0, 1.0, 0.34, cov); return o;
}`;
const KELVIN = WAKE + /* wgsl */ `
fn ripple(w: vec2f, l: f32, a: f32, t: f32) -> vec2f { return vnoise2d(w / l + vec2f(t * 0.8, t * 0.5) / l).yz * a; }
@fragment fn fs(i: WO) -> @location(1) vec4f {
  let B = boats[i.id]; let len = B.g.y; let V = B.s.w; let d = i.q.x + len * 0.42; let x = abs(i.q.y); let ft = foot(i.rel); let w = F.camPos.xz + i.rel.xz; let r = sqrt(d * d + x * x); if (d < 0.5) { discard; }
  let ta = min(x / d, 0.3535); let sq8 = sqrt(max(1.0 - 8.0 * ta * ta, 0.0)); let k0 = 9.81 / (V * V); let fr = V / sqrt(9.81 * len); var g = vec2f(0.0); var en = 0.0; let inside = smoothstep(0.375, 0.335, x / d);
  for (var j = 0; j < 2; j++) { // 0 divergent, 1 transverse system
    let tt = select((1.0 - sq8), (1.0 + sq8), j == 0) / max(4.0 * ta, 1e-3); let c = 1.0 / sqrt(1.0 + tt * tt); let s = tt * c; let k = k0 / (c * c); let lam = TAU / k; let ph = k0 * (d + x * tt) / c;
    let arm = exp(-sq((x / d - B.k.w) / (0.05 + 0.03 / max(fr, 0.4)))); let amp = select(0.09 * smoothstep(1.0, 0.45, fr) * exp(-r / (len * 5.0)), 0.17 * (0.2 + arm), j == 0) * exp(-r / (V * 26.0 + len * 1.5)) * sqrt(len / (len + r)) * smoothstep(0.6, 2.2, lam);
    let lod = clamp(1.35 - 2.2 * ft / lam, 0.0, 1.0) * inside; g += vec2f(c, s) * cos(ph) * amp * lod; en += amp * lod; }
  let hc = B.g.x * 0.5 * (1.0 + 0.62 * pow(max(d - len, 0.0) / B.g.x, 0.44)); let tb = smoothstep(hc * 1.2, hc * 0.6, x) * smoothstep(len * 0.8, len, d) * exp(-d / (V * 20.0)); en = (en * B.k.y * 11.0 + tb) * smoothstep(B.g.z, B.g.z * 0.5, d) * smoothstep(0.0, len * 0.15, d); if (en < 0.02 || en < ign(i.pos.xy)) { discard; }
  let sd = sign(i.q.y); let rt = vec2f(-i.t.y, i.t.x); var sl = (i.t * g.x + rt * sd * g.y) * B.k.y; sl += (ripple(w, 2.6, 0.016, F.time) * clamp(1.4 - ft, 0.0, 1.0) + ripple(w.yx + 9.0, 0.7, 0.022, F.time) * clamp(1.4 - ft * 3.5, 0.0, 1.0)) * (0.8 + 1.0 * tb);
  return vec4f(octEncode(normalize(vec3f(-sl.x, 1.0, -sl.y))), 0.05, 0.0);
}`;

export interface Boat { item: Item; path: number; s0: number; lat: number; v: number; spec: Spec; kind: string; seed: number; len: number; /** current state */ pos: V3; heading: number; heel: number; trim: number }

export class Sea {
  readonly boats: Boat[] = []; private buf!: GPUBuffer; private g!: GPUBindGroup; private pF!: GPURenderPipeline; private pK!: GPURenderPipeline; private rec!: ArrayBuffer; private F!: Float32Array; private U!: Uint32Array; time = 0; shown = 0; waves = 0; private recs = new Float32Array(0); private P = new Float32Array(20); ready = false; private d!: LifeData; private lv = 0;
  async init(e: Engine, kit: Kit, d: LifeData, r: Rigid) {
    this.d = d; this.lv = d.level; const R = rng(17); for (let i = 0; i < d.movers.length; i += 8) { const k = d.movers[i + 4]; if (k < 99) continue; const kind = d.boats[k - 100], spec = SPEC[kind], path = d.movers[i]; const p = d.paths[path]; const seed = R(); const item = r.add(kit, kind, [0, 0, 0], [0, 0, 0, 1], { fixed: false, far: 32000, tint: spec.tint[Math.floor(R() * spec.tint.length)] }); this.boats.push({ item, path, s0: d.movers[i + 1], lat: d.movers[i + 2] * 0.5, v: d.movers[i + 3] * (0.92 + 0.16 * R()), spec, kind, seed, len: p[2] * (p[3] ? p[1] : p[1] - 1), pos: [0, 0, 0], heading: 0, heel: 0, trim: 0 }); }
    for (const [x, z, h, kind, k] of d.berths) r.add(kit, kind, [x, d.level, z], quat.axisAngle([0, 1, 0], -h), { fixed: true, scale: k, far: kind === 'cruise' ? 30000 : 9000, bob: kind === 'cruise' ? 0 : 0.04, tint: kind === 'yacht' ? [1, 1, 1] : (SPEC[kind]?.tint[0] ?? W) });
    if (!this.boats.length) return; const { gpu } = e; const n = this.boats.length; this.rec = new ArrayBuffer(64 * n); this.F = new Float32Array(this.rec); this.U = new Uint32Array(this.rec); this.recs = new Float32Array(16 * n); this.buf = buffer(gpu, 'life boats', this.rec.byteLength, GPUBufferUsage.STORAGE);
    const L = layout(gpu, 'life wake', [{ storage: 'vf' }, { storage: 'v' }]); this.g = group(gpu, 'life wake', L, [this.buf, buffer(gpu, 'life courses', d.nodes, GPUBufferUsage.STORAGE)]); [this.pF, this.pK] = await Promise.all([decalPipeline(e, 'wake foam', FOAM, [L], 'water'), decalPipeline(e, 'wake waves', KELVIN, [L], 'normal')]); this.ready = true;
  }
  update(e: Engine, dt: number) {
    if (!this.ready) return; this.time += dt; const t = this.time, T = this.d, o = new Float64Array(4), o2 = new Float64Array(4); const cam = e.camera.pos; let k = 0; const P = this.P; Rigid.planes(e, P); const near: number[] = [], far: number[] = []; const recs = this.recs;
    for (let bi = 0; bi < this.boats.length; bi++) { const b = this.boats[bi];
      const p = T.paths[b.path], s = (((b.s0 + b.v * t) % b.len) + b.len) % b.len; onPath(T, b.path, s, b.lat, o); const S = b.spec; const px = o[0], pz = o[1], tx = o[2], tz = o[3]; onPath(T, b.path, s + 14, b.lat, o2); const curv = (tx * o2[3] - tz * o2[2]) / 14; // + = turning right
      b.pos[0] = px; b.pos[2] = pz; const w = t * 0.9 + b.seed * 40; b.pos[1] = this.lv + Math.sin(w * 1.3) * S.bob; b.heading = Math.atan2(tx, -tz); const heel = Math.max(-0.5, Math.min(0.5, (curv * b.v * b.v) / 9.81)) * S.heel * 0.8 + Math.sin(w) * 0.012 * (S.bob * 20); const trim = S.trim * 0.01745 + Math.sin(w * 1.7 + 1) * 0.1 * S.bob;
      b.heel = heel; b.trim = trim; b.item.pos[0] = px; b.item.pos[1] = b.pos[1] + (S.trim > 2 ? S.len * 0.018 : 0); b.item.pos[2] = pz; b.item.quat = quat.mul(quat.axisAngle([0, 1, 0], -b.heading), quat.mul(quat.axisAngle([1, 0, 0], trim), quat.axisAngle([0, 0, 1], -heel))); if (e.cut) b.item.prevPos = null;
      const ch = cam[1] - this.lv, d = Math.hypot(px - cam[0], ch, pz - cam[2]); if (d > 26000) continue; const R = S.sec * b.v * 0.5 + 60, wx = px - tx * (R - 60) - cam[0], wz = pz - tz * (R - 60) - cam[2], wy = -ch - (wx * wx + wz * wz) / 12742000; let vis = true; for (let q = 0; q < 20; q += 4) if (P[q] * wx + P[q + 1] * wy + P[q + 2] * wz < -R * 1.15) { vis = false; break; } if (!vis) continue; (Math.max(d - R, ch) < Math.max(1600, S.len * 45) ? near : far).push(k); const a = k * 16; this.U[a] = p[0]; this.U[a + 1] = p[1]; this.U[a + 2] = p[3]; this.F[a + 3] = this.lv; const F = this.F; F[a + 4] = p[2]; F[a + 5] = s; F[a + 6] = b.lat; F[a + 7] = b.v; F[a + 8] = S.beam; F[a + 9] = S.len; F[a + 10] = S.sec * b.v; F[a + 11] = S.cap; const fr = b.v / Math.sqrt(9.81 * S.len); F[a + 12] = S.foam; F[a + 13] = S.kelvin; F[a + 14] = b.seed; F[a + 15] = 0.345 * Math.min(1, Math.pow(0.55 / fr, 0.6)); k++;
    }
    // boats whose bow waves can be resolved come first: the wave pass draws only those
    let o3 = 0; for (const l of [near, far]) for (const i of l) recs.set(this.F.subarray(i * 16, i * 16 + 16), o3++ * 16); this.waves = near.length; this.shown = k; if (k) e.gpu.queue.writeBuffer(this.buf, 0, recs as BufferSource, 0, k * 16);
  }
  gbuffer(p: GPURenderPassEncoder) { if (!this.ready || !this.shown) return; p.setBindGroup(2, this.g); if (this.waves) { p.setPipeline(this.pK); p.draw(SEG * 6, this.waves); } p.setPipeline(this.pF); p.draw(SEG * 6, this.shown); }
}

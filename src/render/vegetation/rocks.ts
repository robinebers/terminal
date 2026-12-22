// Rocks and rubble: riprap, talus, river stones. Every variant shares one geodesic topology, so each detail level is a single instanced draw with the
// vertices pulled from a storage buffer. Patches of 64 rocks (biggest first) are culled and thinned on the CPU. Data: tools/geo/veg_rocks.py.
import type { Engine, FrameInfo, ShadowView } from '../../engine/engine.ts';
import { buffer, computePipeline, group, layout } from '../../engine/gpu.ts';
import { clamp, v3 } from '../../engine/math.ts';
import { loadGz } from '../../engine/textures.ts';
import { FRAME_WGSL } from '../../engine/wgsl.ts';
import { sandTone, SNOW, TONE } from './shaders.ts';

const CHUNK = 64, CAPS = [600, 5000, 40000], SH_CAP = 24000, STRIDE = 12;
interface RockLook { /** stone albedo (linear) */ stone: [number, number, number]; /** share of the imagery colour */ img: number; /** angular stones are squared, quarried blocks */ squared?: boolean; /** how closely a stone takes the colour of the ground under it */ match?: number; /** sand film on top faces */ dust?: number; /** ground texture layer: 0 cliff_side, 1 rock_face_03 */ layer: number; /** hue and brightness spread between rocks */ vary: number; /** sea level for the wet line, or -1e4 */ sea: number }
const LOOK: Record<string, RockLook> = {
  palm: { stone: [0.43, 0.40, 0.345], img: 0.25, vary: 0.35, layer: 1, sea: 0 }, canyon: { stone: [0.40, 0.285, 0.195], img: 0.35, vary: 1, layer: 0, sea: -1e4 },
  everest: { stone: [0.33, 0.305, 0.27], img: 0.3, vary: 0.6, layer: 1, sea: -1e4 }, giza: { stone: [0.55, 0.475, 0.36], img: 0.3, vary: 0.1, dust: 0.5, match: 0.85, squared: true, layer: 1, sea: -1e4 }, alps: { stone: [0.40, 0.385, 0.35], img: 0.22, vary: 0.4, layer: 1, sea: -1e4 },
};

const COMMON = /* wgsl */ `
struct Rock { p: vec3f, size: f32, q: vec4f, col: vec3f, wet: f32 }; // p centre, q rotation, wet: altitude of the water next to it; the sign of size marks moss
struct RU { layer: f32, img: f32, pxPerM: f32, variants: f32, stone: vec4f, cut: vec4f, sand: vec4f }; // cut: smallest size in pixels, shadow pass texel
fn rot(q: vec4f, v: vec3f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
`;
/** once at load: the colour of the ground under each rock */
const TINT = COMMON + TONE + /* wgsl */ `
@group(1) @binding(0) var<storage, read_write> rocks: array<Rock>;
@group(1) @binding(1) var<uniform> R: RU;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * 65535u * 64u; if (i >= arrayLength(&rocks)) { return; } let w = rocks[i].p.xz; let L = terrainLevel(w); let texel = 2.0 * F.terrainInfo.y * exp2(L) / F.terrainInfo.w;
  var c = textureSampleLevel(colorTex, sLinear, levelUV(w, L), i32(L), max(log2(3.0 / texel), 0.0)).rgb; c = groundTone(c, R.sand); let s = R.stone.rgb; let l = clamp(luma(c) / max(luma(s), 0.01), 0.45, 1.35); let hue = c / max(luma(c), 0.01) * luma(s);
  if (rocks[i].wet < -25000.0) { rocks[i].col = vec3f(0.095, 0.064, 0.040); return; }
  if (rocks[i].wet < -15000.0) { rocks[i].col = c; return; }
  var col = mix(s, hue, R.img) * mix(1.0, l, 0.45);
  if (R.cut.w > 0.0) { let h = hash22(vec2f(f32(i), 71.0)); var own = c; if (h.x < 0.12) { own = vec3f(0.96, 0.95, 0.92) * luma(c) * 0.82; } else if (h.x < 0.22 && abs(rocks[i].size) < 0.45) { own = c * vec3f(0.84, 0.60, 0.46); } col = mix(col, own, R.cut.w); }
  rocks[i].col = clamp(col, vec3f(0.03), vec3f(0.55));
}`;
const DRAW = COMMON + SNOW + /* wgsl */ `
@group(2) @binding(0) var<storage, read> rocks: array<Rock>;
@group(2) @binding(1) var<uniform> R: RU;
@group(2) @binding(2) var<storage, read> verts: array<u32>;
@group(2) @binding(3) var detA: texture_2d_array<f32>;
@group(2) @binding(4) var detN: texture_2d_array<f32>;
@group(3) @binding(0) var<storage, read> vis: array<u32>;
override FIRST: u32 = 0u; override PER: u32 = 642u; override TOTAL: u32 = 746u; override TEX: bool = true;
struct Vert { p: vec3f, ao: f32, n: vec3f };
fn vert(id: u32, vi: u32, kind: u32) -> Vert { let o = (kind * TOTAL + FIRST + vi) * 3u; let a = unpack2x16snorm(verts[o]); let w = verts[o + 1u]; return Vert(vec3f(a, unpack2x16snorm(w).x), f32(w >> 16u) / 65535.0, octDecode(unpack2x16snorm(verts[o + 2u]))); }
fn kindOf(id: u32) -> u32 { return vis[id] >> 24u; }
struct V { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) n: vec3f, @location(2) lp: vec3f, @location(3) ao: f32, @location(4) @interpolate(flat) id: u32 };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> V {
  let id = vis[ii] & 0xffffffu; let K = rocks[id]; let v = vert(id, vi, kindOf(ii)); let size = abs(K.size); let c = K.p - F.camPos; let px = size * R.pxPerM / max(length(c), 0.1); let fade = smoothstep(R.cut.x, R.cut.x * 1.5, px); // small in the picture: shrinks into the ground instead of popping
  let l = v.p * size * 0.5; let rel = c + rot(K.q, l) * fade - vec3f(0.0, (1.0 - fade) * size * 0.2, 0.0); var o: V; o.pos = relToClip(rel); o.rel = rel; o.n = rot(K.q, v.n); o.lp = l; o.ao = v.ao; o.id = id; return o;
}
@fragment fn fs(i: V) -> GBufOut {
  let K = rocks[i.id]; let size = abs(K.size); let r = hash22(vec2f(f32(i.id), 3.0)); var s = surfaceDefault(); var n = normalize(i.n); let fn_ = normalize(cross(dpdy(i.rel), dpdx(i.rel))); let face = select(-fn_, fn_, dot(fn_, i.rel) < 0.0);
  if (K.wet < -15000.0 && K.wet > -25000.0) { let hh = i.lp.y / (0.065 * size); if (blueNoise(i.pos.xy).w > smoothstep(0.12, 0.85, hh)) { discard; } let rip = vnoise2d((F.camPos.xz + i.rel.xz) * vec2f(5.0, 11.0)).yz * 0.05; s.albedo = K.col; s.normal = normalize(n + vec3f(rip.x, 0.0, rip.y)); s.roughness = 0.95; s.ao = 1.0; s.custom = vec3f(0.12, 0.0, 0.0); s.velocity = velocityUV(relToClipNJ(i.rel), prevRelToClip(i.rel + F.camDelta)); return packGBuffer(s); }
  let h = (r.y - 0.5) * R.stone.w; var col = K.col * (1.0 + (r.x - 0.45) * (0.35 + 0.5 * R.stone.w)) * vec3f(1.0 + h * 0.34, 1.0 - h * 0.06, 1.0 - h * 0.42); var rough = 0.88; var ao = i.ao;
  if (TEX) {
    n = normalize(mix(n, face, 0.4)); let inv = vec4f(-K.q.xyz, K.q.w); let ln = abs(rot(inv, n)); let b = pow(ln, vec3f(6.0)); let bs = b / (b.x + b.y + b.z); let u = blueNoise(i.pos.xy).x; let p = i.lp / clamp(size, 0.5, 2.2) + r.xyx * 7.0;
    var uv = p.xy; var ax = 2; if (u < bs.x) { uv = p.zy; ax = 0; } else if (u < bs.x + bs.y) { uv = p.xz; ax = 1; }
    let la = i32(R.layer); let avg = textureSampleLevel(detA, sLinear, vec2f(0.5), la, 8.0).rgb; let gx = dpdx(i.lp) / clamp(size, 0.5, 2.2); let gy = dpdy(i.lp) / clamp(size, 0.5, 2.2); let g = select(select(vec4f(gx.xz, gy.xz), vec4f(gx.zy, gy.zy), ax == 0), vec4f(gx.xy, gy.xy), ax == 2);
    let a = textureSampleGrad(detA, sRepeat, uv, la, g.xy, g.zw); let q = textureSampleGrad(detN, sRepeat, uv, la, g.xy, g.zw); let t = (q.xy - 0.5) * 2.0; let d = select(select(vec3f(t.x, 0.0, t.y), vec3f(0.0, t.y, t.x), ax == 0), vec3f(t.x, t.y, 0.0), ax == 2);
    n = normalize(n + rot(K.q, d) * 0.7); let k = a.rgb / avg; col *= mix(vec3f(luma(k)), k, 0.2); ao *= mix(1.0, q.w, 0.7); rough = clamp(mix(0.88, q.z, 0.5), 0.6, 1.0);
  } else { n = normalize(mix(n, face, 0.6)); }
  let w = F.camPos + i.rel; let up = (w.y - K.p.y) / size; ao *= smoothstep(-0.42, 0.22, up) * 0.75 + 0.25; col *= mix(0.62, 1.0, smoothstep(-0.35, 0.1, up)); // gaps and the buried foot are dark
  if (R.cut.z > 0.0) { col = mix(col, mix(K.col, R.stone.rgb, 0.3 * (1.0 - R.cut.w)), smoothstep(0.5, 0.95, n.y + 0.2 * vnoise(w.xz * 1.9)) * R.cut.z); }
  if (K.size < 0.0) { let m = smoothstep(0.35, 0.8, n.y + 0.4 * vnoise(w.xz * 2.7)); col = mix(col, vec3f(0.055, 0.085, 0.02) * (0.7 + 0.6 * r.x), m * 0.85); }
  s.custom = vec3f(0.25, 0.0, 0.0); let edge = w.y - K.wet + 0.18 * vnoise(w.xz * 1.3); let wet = 1.0 - smoothstep(0.32, 0.62, edge); if (K.wet > -1e3 && wet > 0.0) { let algae = 1.0 - smoothstep(0.02, 0.30, edge); col = mix(col * mix(1.0, 0.42, wet), vec3f(0.030, 0.034, 0.016), algae * 0.6); rough = mix(rough, 0.34, wet); s.custom.x = mix(0.25, 0.55, wet); }
  s.albedo = clamp(col, vec3f(0.01), vec3f(0.7)); s.normal = n; s.roughness = specularAA(n, rough); s.ao = clamp(ao, 0.0, 1.0); s.velocity = velocityUV(relToClipNJ(i.rel), prevRelToClip(i.rel + F.camDelta)); snowOn(&s, curve(i.rel), 1.0); return packGBuffer(s);
}`;
const SHADOW = COMMON + DRAW.slice(DRAW.indexOf('@group(2) @binding(0)'), DRAW.indexOf('struct V { @builtin')).replace(/.*det[AN].*\n/g, '') + /* wgsl */ `
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f { let id = vis[ii] & 0xffffffu; let K = rocks[id]; return relToShadow(K.p - F.camPos + rot(K.q, vert(id, vi, kindOf(ii)).p * abs(K.size) * 0.5)); }`;

const hash = (i: number, k: number) => { let h = Math.imul(i + 1, 374761393) ^ Math.imul(k, 668265263); h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; };
const head = <T>(b: ArrayBuffer): { j: T; o: number } => { const n = new Uint32Array(b, 0, 1)[0]; return { j: JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))) as T, o: 4 + n }; };

export class Rocks {
  /** dev: skip all work */ hidden = false; count = 0; /** rocks drawn per detail level */ drawn = [0, 0, 0]; private ready = false; private n = 0; private D!: Float32Array; private kind!: Uint8Array; private K!: Float32Array; private big!: Float32Array; private lists = CAPS.map((c) => new Uint32Array(c)); private shList = new Uint32Array(SH_CAP); private shN = [0, 0, 0];
  private buf!: GPUBuffer; private vb!: GPUBuffer; private ibs: GPUBuffer[] = []; private tris: number[] = []; private u!: GPUBuffer; private vis: GPUBuffer[] = []; private shVis: GPUBuffer[] = []; private g2!: GPUBindGroup; private g2s!: GPUBindGroup; private g3: GPUBindGroup[] = []; private g3s: GPUBindGroup[] = []; private pipes: GPURenderPipeline[] = []; private sh!: GPURenderPipeline; private tex: GPUTexture[] = []; private ud = new Float32Array(16);

  async init(e: Engine) {
    const id = e.site.id, L = LOOK[id]; if (!L || !e.pack) return; const { gpu } = e; let mb: ArrayBuffer, pb: ArrayBuffer; try { [mb, pb] = await Promise.all([loadGz('assets/vegetation/rocks.bin.gz'), loadGz(`data/${id}/veg_rocks.bin.gz`)]); } catch (x) { console.warn('rocks: none for', id, String(x)); return; }
    const M = head<{ variants: number[]; lods: { verts: number; tris: number }[] }>(mb), P = head<{ count: number; half: number; y0: number }>(pb); const n = (this.count = P.j.count), nV = M.j.variants.length, total = M.j.lods.reduce((a, l) => a + l.verts, 0); const ST = GPUBufferUsage.STORAGE;
    const X = new Uint16Array(pb, P.o, n), Z = new Uint16Array(pb, P.o + n * 2, n), Y = new Uint16Array(pb, P.o + n * 4, n), N = new Int8Array(pb, P.o + n * 6, n * 2), S = new Uint8Array(pb, P.o + n * 8, n), G = new Uint8Array(pb, P.o + n * 9, n); const byKind = [0, 1, 2, 3].map((k) => M.j.variants.map((v, i) => (v === (k === 0 && L.squared ? 4 : k) ? i : -1)).filter((i) => i >= 0));
    const T = new Float32Array(n * STRIDE); this.D = T; this.kind = new Uint8Array(n); this.n = Math.ceil(n / CHUNK); this.K = new Float32Array(this.n * 4); this.big = new Float32Array(this.n); const h = P.j.half; const from = ((e.site.wind[0]?.from ?? 0) * Math.PI) / 180, leeYaw = Math.atan2(-Math.cos(from), -Math.sin(from)) / 2;
    for (let i = 0; i < n; i++) {
      const o = i * STRIDE, x = (X[i] / 65535) * 2 * h - h, z = (Z[i] / 65535) * 2 * h - h, y = P.j.y0 + Y[i] / 50, size = 0.05 * 1.024 ** S[i], k = G[i] & 3, set = byKind[k]; this.kind[i] = set[Math.floor(hash(i, 1) * set.length)];
      // slabs and big blocks lie on the slope, loose stones any way up
      const nx = N[i] / 127, nz = N[n + i] / 127, ny = Math.sqrt(Math.max(0.05, 1 - nx * nx - nz * nz)); const yaw = k === 3 ? leeYaw + (hash(i, 2) - 0.5) * 0.12 : hash(i, 2) * Math.PI; let q = [0, Math.sin(yaw), 0, Math.cos(yaw)]; const mul = (a: number[], b: number[]) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
      const t = k === 3 ? 0 : k === 1 ? 0.16 : size > 2.4 ? 0.3 : k === 2 ? 0.8 : 1.3, a = (hash(i, 3) - 0.5) * t, b = (hash(i, 4) - 0.5) * t; q = mul([Math.sin(a), 0, Math.sin(b), Math.sqrt(Math.max(0, 1 - Math.sin(a) ** 2 - Math.sin(b) ** 2))], q); const w = Math.sqrt((1 + ny) / 2); q = mul([nz / (2 * w), 0, -nx / (2 * w), w], q); const l = Math.hypot(...q);
      T.set([x, y, z, G[i] & 8 ? -size : size, q[0] / l, q[1] / l, q[2] / l, q[3] / l, ...L.stone, k === 3 ? -2e4 : G[i] & 16 ? -3e4 : L.sea > -1e3 ? L.sea : G[i] & 4 ? e.pack.heightAt(x, z) : -1e4], o);
    }
    for (let c = 0; c < this.n; c++) { const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; let m = 0; for (let i = c * CHUNK; i < Math.min(n, (c + 1) * CHUNK); i++) { const o = i * STRIDE, s = Math.abs(T[o + 3]); m = Math.max(m, s); for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], T[o + k] - s / 2); hi[k] = Math.max(hi[k], T[o + k] + s / 2); } } this.K.set([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2], c * 4); this.big[c] = m; }
    this.buf = buffer(gpu, 'rocks', T, ST); const vBytes = nV * total * 12; this.vb = buffer(gpu, 'rock verts', new Uint8Array(mb, M.o, vBytes), ST); let io = M.o + vBytes; for (const l of M.j.lods) { this.ibs.push(buffer(gpu, 'rock idx', new Uint8Array(mb, io, l.tris * 6), GPUBufferUsage.INDEX)); this.tris.push(l.tris); io += l.tris * 6; }
    this.u = buffer(gpu, 'rock u', 64, GPUBufferUsage.UNIFORM); this.ud.set([L.layer, L.img, 700, nV, ...L.stone, L.vary, 3, 0, L.dust ?? 0, L.match ?? 0, ...sandTone(e)]); gpu.queue.writeBuffer(this.u, 0, this.ud);
    const names = ['5', '6']; const [a, d] = await Promise.all([e.tex.loadArray(names.map((x) => `assets/ground/${x}_a.webp`), { srgb: true }), e.tex.loadArray(names.map((x) => `assets/ground/${x}_n.webp`))]); this.tex.push(a, d); const arr = { dimension: '2d-array' as const };
    const TL = layout(gpu, 'rock tint', [{ rwstorage: 'c' }, { uniform: 'c' }]), L2 = layout(gpu, 'rocks', [{ storage: 'vf' }, { uniform: 'vf' }, { storage: 'v' }, { tex: 'f', dim: '2d-array' }, { tex: 'f', dim: '2d-array' }]), LS = layout(gpu, 'rocks shadow', [{ storage: 'v' }, { uniform: 'v' }, { storage: 'v' }]), L3 = layout(gpu, 'rock vis', [{ storage: 'v' }]);
    this.g2 = group(gpu, 'rocks', L2, [this.buf, this.u, this.vb, a.createView(arr), d.createView(arr)]); this.g2s = group(gpu, 'rocks shadow', LS, [this.buf, this.u, this.vb]); this.vis = CAPS.map((c) => buffer(gpu, 'rock vis', c * 4, ST)); this.shVis = [0, 1, 2].map(() => buffer(gpu, 'rock shadow vis', SH_CAP * 4, ST)); this.g3 = this.vis.map((b) => group(gpu, 'rock vis', L3, [b])); this.g3s = this.shVis.map((b) => group(gpu, 'rock shadow vis', L3, [b]));
    let first = 0; const C = M.j.lods.map((l) => { const c = { FIRST: first, PER: l.verts, TOTAL: total }; first += l.verts; return c; }); const gp = (l: number) => e.gbufferPipeline({ label: 'rocks', code: DRAW, layouts: [L2, L3], cull: 'back', constants: { ...C[l], TEX: l < 2 ? 1 : 0 } });
    const [tint, p0, p1, p2, sh] = await Promise.all([computePipeline(gpu, 'rock tint', [e.layouts.frame, TL], FRAME_WGSL + TINT), gp(0), gp(1), gp(2), e.shadowPipeline({ label: 'rock shadow', code: SHADOW, layouts: [LS, L3], cull: 'none', constants: C[2] })]);
    const enc = gpu.device.createCommandEncoder(), p = enc.beginComputePass(); p.setPipeline(tint); p.setBindGroup(0, e.groups.frame); p.setBindGroup(1, group(gpu, 'rock tint', TL, [this.buf, this.u])); p.dispatchWorkgroups(Math.ceil(n / 64)); p.end(); gpu.queue.submit([enc.finish()]);
    this.pipes = [p0, p1, p2]; this.sh = sh; this.ready = true;
  }

  update(e: Engine, f: FrameInfo, P: Float64Array) {
    this.drawn = [0, 0, 0]; this.shN = [0, 0, 0]; if (!this.ready || this.hidden) return; const c = e.camera.pos, q = e.quality.vegetation, K = this.K, T = this.D, w = e.gpu.queue; const pxPerM = (e.renderH * 0.5) / Math.tan(e.camera.fovY / 2), cut = [6, 4.5, 3.2, 2.4][q], hero = [320, 200, 130, 90][q], mid = [70, 48, 34, 26][q]; const [A, B, C] = this.lists, D = this.drawn;
    for (let i = 0; i < this.n; i++) {
      const o = i * 4, x = K[o] - c[0], y = K[o + 1] - c[1], z = K[o + 2] - c[2], r = K[o + 3], d = Math.max(Math.sqrt(x * x + y * y + z * z) - r, 0.3), ppm = pxPerM / d; if (this.big[i] * ppm < cut) continue; let ok = true; for (let k = 0; k < 20 && ok; k += 4) ok = P[k] * x + P[k + 1] * y + P[k + 2] * z > -r; if (!ok) continue;
      const a = i * CHUNK, b = Math.min(this.count, a + CHUNK);
      if (this.big[i] * ppm < mid) { for (let j = a; j < b; j++) { if (Math.abs(T[j * STRIDE + 3]) * ppm < cut || D[2] >= CAPS[2]) break; C[D[2]++] = j | (this.kind[j] << 24); } continue; } // sorted by size: a far patch is its first few rocks
      for (let j = a; j < b; j++) { const s = Math.abs(T[j * STRIDE + 3]), X = T[j * STRIDE] - c[0], Y = T[j * STRIDE + 1] - c[1], Z = T[j * STRIDE + 2] - c[2], px = (s * pxPerM) / Math.max(Math.sqrt(X * X + Y * Y + Z * Z), 0.3); if (px < cut) continue; let vis = true; for (let k = 0; k < 20 && vis; k += 4) vis = P[k] * X + P[k + 1] * Y + P[k + 2] * Z > -s; if (!vis) continue; const id = j | (this.kind[j] << 24); if (px > hero && D[0] < CAPS[0]) A[D[0]++] = id; else if (px > mid && D[1] < CAPS[1]) B[D[1]++] = id; else if (D[2] < CAPS[2]) C[D[2]++] = id; }
    }
    this.lists.forEach((l, i) => { if (D[i]) w.writeBuffer(this.vis[i], 0, l as BufferSource, 0, D[i]); }); this.ud[2] = pxPerM; this.ud[8] = cut; w.writeBuffer(this.u, 0, this.ud);
    const Z = e.sunDir, X = v3.norm(v3.cross([0, 1, 0], Z)), Y = v3.cross(Z, X);
    for (const v of f.staticDue) { // shadows: only what covers a few texels
      const min = v.texel * 3.2, cx = v3.dot(v.center, X), cy = v3.dot(v.center, Y); let m = 0; for (let i = 0; i < this.n && m < SH_CAP; i++) { if (this.big[i] < min) continue; const o = i * 4, a = K[o], b = K[o + 1], g = K[o + 2], r = K[o + 3] + v.radius; if (Math.abs(a * X[0] + b * X[1] + g * X[2] - cx) > r || Math.abs(a * Y[0] + b * Y[1] + g * Y[2] - cy) > r) continue; for (let j = i * CHUNK; j < Math.min(this.count, (i + 1) * CHUNK) && m < SH_CAP; j++) { if (Math.abs(T[j * STRIDE + 3]) < min) break; if (T[j * STRIDE + 11] < -15000) continue; this.shList[m++] = j | (this.kind[j] << 24); } }
      this.shN[v.index] = m; if (m) w.writeBuffer(this.shVis[v.index], 0, this.shList as BufferSource, 0, m);
    }
  }
  gbuffer(p: GPURenderPassEncoder) { if (!this.ready || this.hidden) return; p.setBindGroup(2, this.g2); for (let i = 0; i < 3; i++) { if (!this.drawn[i]) continue; p.setPipeline(this.pipes[i]); p.setBindGroup(3, this.g3[i]); p.setIndexBuffer(this.ibs[i], 'uint16'); p.drawIndexed(this.tris[i] * 3, this.drawn[i]); } }
  shadow(p: GPURenderPassEncoder, v: ShadowView) { if (!this.ready || this.hidden || !this.shN[v.index]) return; p.setPipeline(this.sh); p.setBindGroup(2, this.g2s); p.setBindGroup(3, this.g3s[v.index]); p.setIndexBuffer(this.ibs[2], 'uint16'); p.drawIndexed(this.tris[2] * 3, this.shN[v.index]); }
  destroy() { for (const b of [this.buf, this.vb, this.u, ...this.ibs, ...this.vis, ...this.shVis]) b?.destroy(); for (const t of this.tex) t.destroy(); void clamp; }
}

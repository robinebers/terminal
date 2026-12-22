// Instanced characters. A pose is a set of global joint rotations in model axes plus joint positions (rest pose = no rotation), solved on the CPU and
// skinned in the vertex shader; the previous pose is kept for motion vectors.
import type { Engine, ShadowView } from '../../engine/engine.ts';
import { buffer, group, layout, shader } from '../../engine/gpu.ts';
import type { V3 } from '../../engine/math.ts';
import { FRAME_WGSL } from '../../engine/wgsl.ts';
import { KIT_WGSL, KV_WGSL, SKIN_VB, type Kit, type KitMesh } from './kit.ts';
import { Rigid } from './rigid.ts';

export class Actor {
  pos: V3 = [0, 0, 0]; yaw = 0; /** nose up / bank, radians, for birds */ pitch = 0; roll = 0; scale = 1; visible = true; shadow = true; far = 900; tint: V3 = [1, 1, 1];
  /** global joint rotations (quaternions) and joint positions in model space */ readonly q: Float32Array; readonly x: Float32Array; dist = 1e9; seen = false; /** sun reaches this spot, refreshed now and then */ lit = 1; litAt = -1e9; /** animals and riders: draw a true silhouette shadow, anchored at this actor */ cast: Actor | null = null; prev: { pos: V3; yaw: number; pitch: number; roll: number } | null = null; off = 0; /** palette written this frame */ fresh = true;
  constructor(readonly kit: Kit, readonly mesh: KitMesh, readonly rest: Float32Array, readonly n: number, public layer: number, public animate: (a: Actor, t: number, dt: number) => void) { this.q = new Float32Array(n * 4); this.x = Float32Array.from(rest); for (let i = 0; i < n; i++) this.q[i * 4 + 3] = 1; }
}
const COMMON = /* wgsl */ `
struct AI { a: vec4f, b: vec4f, c: vec4f, pa: vec4f, pb: vec4f, pc: vec4f, t: vec4f, k: vec4f }; // rows cur, rows prev, tint + fade, palette offsets + layer
@group(2) @binding(0) var<storage, read> act: array<AI>;
@group(2) @binding(1) var<storage, read> pal: array<vec4f>;
@group(2) @binding(2) var tex: texture_2d_array<f32>;
@group(2) @binding(3) var nrmT: texture_2d_array<f32>;
struct Rw { a: vec4f, b: vec4f, c: vec4f };
fn bone(o: u32, j: vec4u, w: vec4f) -> Rw { var r = Rw(vec4f(0.0), vec4f(0.0), vec4f(0.0)); for (var i = 0u; i < 4u; i++) { if (w[i] <= 0.0) { continue; } let k = o + j[i] * 3u; r.a += pal[k] * w[i]; r.b += pal[k + 1u] * w[i]; r.c += pal[k + 2u] * w[i]; } return r; }
fn app(r: Rw, p: vec4f) -> vec3f { return vec3f(dot(r.a, p), dot(r.b, p), dot(r.c, p)); }
`;
const MAIN = KIT_WGSL + COMMON + /* wgsl */ `
@vertex fn vs(v: KV, @location(5) j: vec4u, @location(6) w: vec4f, @builtin(instance_index) ii: u32) -> KO {
  let I = act[ii]; let R = Rw(I.a, I.b, I.c); let Q = Rw(I.pa, I.pb, I.pc); let b = bone(u32(I.k.x), j, w); let b0 = bone(u32(I.k.y), j, w); let p = app(b, vec4f(v.p, 1.0)); let p0 = app(b0, vec4f(v.p, 1.0)); let n = app(R, vec4f(app(b, vec4f(v.n.xyz, 0.0)), 0.0));
  var o = kitOut(app(R, vec4f(p, 1.0)), app(Q, vec4f(p0, 1.0)), n, v, I.t); o.k.y = select(0.0, I.k.z, o.k.y > 0.5); return o; }
@fragment fn fs(i: KO, @builtin(front_facing) f: bool) -> GBufOut { let t = textureSample(tex, sRepeat, i.uv, i32(i.k.y)); let nm = textureSample(nrmT, sRepeat, i.uv, i32(i.k.y)).xyz * 2.0 - 1.0; if (t.a < 0.34 || i.k.z < ign(i.pos.xy)) { discard; } var s = kitSurface(i, f, t); if (i.k.y > 0.5) { s.normal = perturbNormal(s.normal, i.rel, i.uv, normalize(vec3f(nm.xy * 1.5, max(nm.z, 0.1)))); s.ao *= clamp(0.55 + 0.5 * nm.z, 0.6, 1.0); } return packGBuffer(s); }`;
const SHADOW = KV_WGSL + COMMON + /* wgsl */ `
@vertex fn vs(v: KV, @location(5) j: vec4u, @location(6) w: vec4f, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f { let I = act[ii]; return relToShadow(app(Rw(I.a, I.b, I.c), vec4f(app(bone(u32(I.k.x), j, w), vec4f(v.p, 1.0)), 1.0))); }`;
const TW = 96, TH = 256, COLS = 16, TILES = 32, HALF = 3.2, REACH = 17.2; // silhouette tiles: metres across the light, metres along the ground from -HALF
/** the shape an animal and its rider throw on level ground, seen from above: x across the sun, y away from it */
const SIL = KV_WGSL + COMMON + /* wgsl */ `
@group(3) @binding(0) var<storage, read> anchor: array<vec4f>;
struct SO { @builtin(position) pos: vec4f, @location(0) q: vec2f };
@vertex fn vs(v: KV, @location(5) j: vec4u, @location(6) w: vec4f, @builtin(instance_index) ii: u32) -> SO {
  let I = act[ii]; var o: SO; if (I.k.w < 0.5) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; } let t = u32(I.k.w) - 1u; let p = app(Rw(I.a, I.b, I.c), vec4f(app(bone(u32(I.k.x), j, w), vec4f(v.p, 1.0)), 1.0)) - anchor[t].xyz; let S = normalize(-F.sunDir.xz + vec2f(1e-5)); let T = vec2f(-S.y, S.x); let run = length(F.sunDir.xz) / max(F.sunDir.y, 0.06);
  o.q = vec2f(dot(p.xz, T) / ${HALF}, (dot(p.xz, S) + p.y * run + ${HALF}) / ${REACH} * 2.0 - 1.0); let c = (vec2f(f32(t % ${COLS}u), f32(t / ${COLS}u)) + o.q * 0.5 + 0.5) / vec2f(${COLS}.0, ${TILES / COLS}.0); o.pos = vec4f(c.x * 2.0 - 1.0, 1.0 - c.y * 2.0, 0.5, 1.0); return o; }
@fragment fn fs(i: SO) -> @location(0) vec4f { if (max(abs(i.q.x), abs(i.q.y)) > 0.985) { discard; } return vec4f(1.0); }`;
/** soft elongated ground shadow for characters outside the player's dynamic shadow cascade */
const BLOB = /* wgsl */ `
struct BI { p: vec4f, k: vec4f }; // rel foot + half width | height, strength, animal, silhouette tile + 1
@group(2) @binding(0) var<storage, read> blobs: array<BI>;
@group(2) @binding(1) var sil: texture_2d<f32>;
struct BO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) k: vec4f, @location(2) @interpolate(flat) tile: f32 };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BO {
  let B = blobs[ii]; let q = vi / 6u; let c = array<vec2f, 6>(vec2f(-1.0, 0.0), vec2f(-1.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 0.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0))[vi % 6u]; let v = (f32(q) + c.y) / 4.0; let S = normalize(-F.sunDir.xz + vec2f(1e-5)); let T = vec2f(-S.y, S.x); let len = min(B.k.x * length(F.sunDir.xz) / max(F.sunDir.y, 0.06), 14.0); let tl = B.k.w; let hw = select(B.p.w, ${HALF - 0.1}, tl > 0.5); let a = select(-hw * 0.6 + v * (len + hw * 0.8), -${HALF} + v * min(${REACH}, len + ${HALF * 2}), tl > 0.5);
  let w = B.p.xz + F.camPos.xz + S * a + T * c.x * (hw + 0.1); let y = terrainHeight(w, 0.0) - F.camPos.y + 0.03; let rel = vec3f(w.x - F.camPos.x, y, w.y - F.camPos.z); var o: BO; o.pos = F.viewProj * vec4f(curve(rel) * (1.0 - 0.0015), 1.0); o.uv = vec2f(c.x * (hw + 0.1), a / max(len, 0.1)); o.k = vec4f(hw, B.k.y, B.k.z, len); o.tile = tl; if (tl > 0.5) { o.uv = vec2f(c.x * (hw + 0.1), a); } return o; }
@fragment fn fs(i: BO) -> @location(0) vec4f {
  if (i.tile > 0.5) { // five taps, softer towards the far end: the sun is half a degree wide
    let t = u32(i.tile) - 1u; let q = vec2f(i.uv.x / ${HALF} * 0.5 + 0.5, (i.uv.y + ${HALF}) / ${REACH}); let ft = max(fwidth(i.uv.x), fwidth(i.uv.y) * 0.5); let r = 0.03 + 0.011 * max(i.uv.y, 0.0) + ft * 0.35; var s = 0.0; for (var k = 0; k < 9; k++) { let g = vec2f(f32(k % 3) - 1.0, f32(k / 3) - 1.0) * r; let p = clamp(q + vec2f(g.x / ${HALF * 2}, g.y * 1.6 / ${REACH}), vec2f(0.012), vec2f(0.988)); s += textureSampleLevel(sil, sLinear, (vec2f(f32(t % ${COLS}u), f32(t / ${COLS}u)) + p) / vec2f(${COLS}.0, ${TILES / COLS}.0), 0.0).r; } return vec4f(vec3f(mix(1.0, 0.38, s / 9.0 * i.k.y)), 1.0); }
  let x = abs(i.uv.x) / i.k.x; let v = i.uv.y; let animal = i.k.z; let person = mix(0.42 + 0.2 * v, 0.95, smoothstep(0.45, 0.55, v) * smoothstep(0.86, 0.78, v)) * smoothstep(1.02, 0.95, v); let prof = mix(max(person, 0.36 * smoothstep(1.0, 0.95, v)), 1.0 - 0.55 * smoothstep(0.8, 1.0, v), animal); let pen = 0.10 + 0.20 * max(v, 0.0); return vec4f(vec3f(mix(1.0, 0.38, smoothstep(prof + pen, prof - pen, x) * smoothstep(-0.6 * i.k.x / i.k.w, 0.25 * i.k.x / i.k.w, v) * smoothstep(1.05, 0.95, v) * i.k.y)), 1.0); }`;

const FL = 32;
interface Draw { cast: boolean; kit: Kit; m: KitMesh; lod: number; first: number; count: number }
export class Skins {
  readonly actors: Actor[] = []; stats = { tris: 0, draws: 0, posed: 0 }; private L!: GPUBindGroupLayout; private pipe!: GPURenderPipeline; private sh!: GPURenderPipeline; private pb!: GPURenderPipeline; private tex!: GPUTextureView; private nrm!: GPUTextureView; private buf!: GPUBuffer; private pal!: GPUBuffer; private g!: GPUBindGroup; private D!: Float32Array; private P = new Float32Array(20); private pd!: Float32Array; private draws: Draw[] = []; private blobB!: GPUBuffer; private blobG!: GPUBindGroup; private blobs = new Float32Array(8 * 256); private nb = 0; ready = false; private palN = 0; private pSil!: GPURenderPipeline; private sil!: GPUTexture; private silV!: GPUTextureView; private anch!: GPUBuffer; private anchG!: GPUBindGroup; private anchD = new Float32Array(4 * TILES); private tiles = 0; /** soft shadows for things that are not actors: x, y, z, half width, height, strength */ extra: number[][] = [];
  /** 0 … 1 direct sun at a ground point */ sunAt: (x: number, y: number, z: number) => number = () => 1;

  async init(e: Engine, tex: GPUTexture, nrm: GPUTexture) {
    this.nrm = nrm.createView({ dimension: '2d-array' }); this.tex = tex.createView({ dimension: '2d-array' }); this.L = layout(e.gpu, 'life skin', [{ storage: 'v' }, { storage: 'v' }, { tex: 'f', dim: '2d-array' }, { tex: 'f', dim: '2d-array' }]); const BL = layout(e.gpu, 'life blobs', [{ storage: 'v' }, { tex: 'f' }]), AL = layout(e.gpu, 'life anchors', [{ storage: 'v' }]); const { decalPipeline } = await import('./traffic.ts');
    this.sil = e.gpu.device.createTexture({ label: 'life silhouettes', size: [TW * COLS, (TH * TILES) / COLS], format: 'r8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }); this.silV = this.sil.createView();
    [this.pipe, this.sh, this.pb] = await Promise.all([e.gbufferPipeline({ label: 'life skin', code: MAIN, layouts: [this.L], buffers: [SKIN_VB], cull: 'none' }), e.shadowPipeline({ label: 'life skin shadow', code: SHADOW, layouts: [this.L], buffers: [SKIN_VB], cull: 'none' }), decalPipeline(e, 'life blob', BLOB, [BL], 'multiply')]);
    this.blobB = buffer(e.gpu, 'life blobs', this.blobs.byteLength, GPUBufferUsage.STORAGE); this.blobG = group(e.gpu, 'life blobs', BL, [this.blobB, this.silV]);
    this.anch = buffer(e.gpu, 'life anchors', this.anchD.byteLength, GPUBufferUsage.STORAGE); this.anchG = group(e.gpu, 'life anchors', AL, [this.anch]); const m = shader(e.gpu, 'life silhouettes', FRAME_WGSL + SIL); const d = e.gpu.device;
    this.pSil = await d.createRenderPipelineAsync({ label: 'life silhouettes', layout: d.createPipelineLayout({ bindGroupLayouts: [e.layouts.frame, e.layouts.empty, this.L, AL] }), vertex: { module: m, entryPoint: 'vs', buffers: [SKIN_VB] }, fragment: { module: m, entryPoint: 'fs', targets: [{ format: 'r8unorm' }] }, primitive: { topology: 'triangle-list', cullMode: 'none' } });
  }
  /** call when all actors are added */
  finish(e: Engine) { let o = 0; for (const a of this.actors) { a.off = o; o += a.n * 6; } this.palN = o; if (!o) return; this.pd = new Float32Array(o * 4); this.pal = buffer(e.gpu, 'life palette', this.pd.byteLength, GPUBufferUsage.STORAGE); this.D = new Float32Array(FL * this.actors.length * 3); this.buf = buffer(e.gpu, 'life actors', this.D.byteLength, GPUBufferUsage.STORAGE); this.g = group(e.gpu, 'life skin', this.L, [this.buf, this.pal, this.tex, this.nrm]); this.ready = true; }
  add(a: Actor) { this.actors.push(a); return a; }

  private root(D: Float32Array, o: number, pos: V3, yaw: number, pitch: number, roll: number, s: number, cam: V3) { // yaw about Y (heading clockwise), then pitch about X, roll about -Z
    const cy = Math.cos(yaw), sy = -Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), cr = Math.cos(-roll), sr = Math.sin(-roll); D[o] = (cy * cr + sy * sp * sr) * s; D[o + 1] = (-cy * sr + sy * sp * cr) * s; D[o + 2] = sy * cp * s; D[o + 3] = pos[0] - cam[0]; D[o + 4] = cp * sr * s; D[o + 5] = cp * cr * s; D[o + 6] = -sp * s; D[o + 7] = pos[1] - cam[1]; D[o + 8] = (-sy * cr + cy * sp * sr) * s; D[o + 9] = (sy * sr + cy * sp * cr) * s; D[o + 10] = cy * cp * s; D[o + 11] = pos[2] - cam[2];
  }
  private palette(a: Actor) { // M = T(x) R T(-rest); cur block then prev block
    const P = this.pd, n = a.n; let o = a.off * 4; const half = n * 12; P.copyWithin(o + half, o, o + half); const q = a.q, x = a.x, r = a.rest;
    for (let j = 0; j < n; j++, o += 12) { const i = j * 4, k = j * 3; const X = q[i], Y = q[i + 1], Z = q[i + 2], W = q[i + 3]; const a0 = 1 - 2 * (Y * Y + Z * Z), a1 = 2 * (X * Y - Z * W), a2 = 2 * (X * Z + Y * W), b0 = 2 * (X * Y + Z * W), b1 = 1 - 2 * (X * X + Z * Z), b2 = 2 * (Y * Z - X * W), c0 = 2 * (X * Z - Y * W), c1 = 2 * (Y * Z + X * W), c2 = 1 - 2 * (X * X + Y * Y); const rx = r[k], ry = r[k + 1], rz = r[k + 2];
      P[o] = a0; P[o + 1] = a1; P[o + 2] = a2; P[o + 3] = x[k] - (a0 * rx + a1 * ry + a2 * rz); P[o + 4] = b0; P[o + 5] = b1; P[o + 6] = b2; P[o + 7] = x[k + 1] - (b0 * rx + b1 * ry + b2 * rz); P[o + 8] = c0; P[o + 9] = c1; P[o + 10] = c2; P[o + 11] = x[k + 2] - (c0 * rx + c1 * ry + c2 * rz); }
  }
  update(e: Engine, t: number, dt: number, prevCam: V3) {
    if (!this.ready) return; const P = this.P; Rigid.planes(e, P); const cam = e.camera.pos; const px = e.renderH / (2 * Math.tan(e.camera.fovY / 2)); this.nb = 0; this.stats.posed = 0; const f = e.shadowFocus, dr = e.dynRadius[1] * 0.86; const items: { a: Actor; lod: number }[] = []; this.tiles = 0; const tile = new Map<Actor, number>(); let lo = 1e9, hi = -1;
    for (const a of this.actors) {
      a.seen = false; if (!a.visible) { a.prev = null; continue; } const x = a.pos[0] - cam[0], y = a.pos[1] - cam[1] + a.mesh.center[1], z = a.pos[2] - cam[2]; const d = (a.dist = Math.hypot(x, y, z)); if (d > a.far) { a.prev = null; continue; } const r = a.mesh.radius * a.scale * 1.2; const size = (r * px) / Math.max(d, 0.3); if (size < 0.7) { a.prev = null; continue; }
      const nf = (a.pos[0] - f[0]) ** 2 + (a.pos[2] - f[2]) ** 2; let ok = true; for (let q = 0; q < 20; q += 4) if (P[q] * x + P[q + 1] * y + P[q + 2] * z < -r) { ok = false; break; }
      if (!ok && nf > dr * dr) { a.prev = null; continue; } if (e.cut) a.prev = null; a.animate(a, t, dt); this.stats.posed++; this.palette(a); if (!a.prev || a.fresh) { const o = a.off * 4, h = a.n * 12; this.pd.copyWithin(o + h, o, o + h); a.fresh = false; } lo = Math.min(lo, a.off); hi = Math.max(hi, a.off + a.n * 6); a.seen = ok;
      items.push({ a, lod: size > 150 ? 0 : size > 34 ? 1 : 2 });
      if (a.shadow && t - a.litAt > 3) { a.litAt = t + (a.off % 17) * 0.1; a.lit = this.sunAt(a.pos[0], a.pos[1] + 1, a.pos[2]); }
      if (a.cast === a && a.shadow && a.lit > 0 && nf > dr * dr && ok && this.nb < 256 && this.tiles < TILES && size > 5) { const t = this.tiles++; tile.set(a, t + 1); this.anchD.set([x, a.pos[1] - cam[1], z, 0], t * 4); this.blobs.set([x, a.pos[1] - cam[1], z, 1, a.mesh.hi[1] * a.scale * (a.mesh.name === 'camel' ? 1.35 : 1), a.lit * Math.min(1, (a.far - d) / (a.far * 0.2)), 1, t + 1], this.nb++ * 8); continue; }
      if (a.cast && a.cast !== a && tile.has(a.cast)) continue;
      if (a.shadow && a.lit > 0 && nf > dr * dr && ok && this.nb < 256) { const o = this.nb++ * 8, B = this.blobs; const quad = a.mesh.center[1] * 2 < a.mesh.radius * 1.1; const s = a.scale; B[o] = x; B[o + 1] = a.pos[1] - cam[1]; B[o + 2] = z; const w = Math.abs(Math.sin(a.yaw - Math.atan2(-e.sunDir[0], e.sunDir[2]))); B[o + 3] = quad ? (0.35 + w * 1.1) * s : 0.30 * s; B[o + 4] = a.mesh.hi[1] * s; B[o + 5] = a.lit * Math.min(1, (a.far - d) / (a.far * 0.2)); B[o + 6] = quad ? 1 : 0; B[o + 7] = 0; }
    }
    for (const v of this.extra) { const x = v[0] - cam[0], y = v[1] - cam[1], z = v[2] - cam[2]; if (this.nb < 256 && Math.hypot(x, y, z) < 1500 && (v[0] - f[0]) ** 2 + (v[2] - f[2]) ** 2 > dr * dr) this.blobs.set([x, y, z, v[3], v[4], v[5], 1, 0], this.nb++ * 8); }
    items.sort((p, q) => (p.a.mesh === q.a.mesh ? p.lod - q.lod : p.a.mesh.lods[0][0] + p.a.kit.head.vertices * 1e7 - q.a.mesh.lods[0][0] - q.a.kit.head.vertices * 1e7)); this.draws.length = 0; const D = this.D; let k = 0;
    for (const it of items) { const a = it.a, o = k * FL; const pr = a.prev; this.root(D, o, a.pos, a.yaw, a.pitch, a.roll, a.scale, cam); if (pr) this.root(D, o + 12, pr.pos, pr.yaw, pr.pitch, pr.roll, a.scale, prevCam); else this.root(D, o + 12, a.pos, a.yaw, a.pitch, a.roll, a.scale, prevCam); D[o + 24] = a.tint[0]; D[o + 25] = a.tint[1]; D[o + 26] = a.tint[2]; D[o + 27] = Math.min(2, Math.max(0, (a.far - a.dist) / (a.far * 0.1))); D[o + 28] = a.off; D[o + 29] = a.off + a.n * 3; D[o + 30] = a.layer; D[o + 31] = (a.cast && tile.get(a.cast)) || 0;
      const l = this.draws[this.draws.length - 1]; const lod = Math.min(it.lod, a.mesh.lods.length - 1); if (l && l.m === a.mesh && l.lod === lod) { l.count++; l.cast ||= !!a.cast; } else this.draws.push({ cast: !!a.cast, kit: a.kit, m: a.mesh, lod, first: k, count: 1 }); k++; if (!a.prev) a.prev = { pos: [0, 0, 0], yaw: 0, pitch: 0, roll: 0 }; a.prev.pos[0] = a.pos[0]; a.prev.pos[1] = a.pos[1]; a.prev.pos[2] = a.pos[2]; a.prev.yaw = a.yaw; a.prev.pitch = a.pitch; a.prev.roll = a.roll; }
    if (k) { e.gpu.queue.writeBuffer(this.buf, 0, D as BufferSource, 0, k * FL); e.gpu.queue.writeBuffer(this.pal, lo * 16, this.pd as BufferSource, lo * 4, (hi - lo) * 4); } if (this.nb) e.gpu.queue.writeBuffer(this.blobB, 0, this.blobs as BufferSource, 0, this.nb * 8);
  }
  /** silhouettes of the animals outside the dynamic shadow cascades; before the G-buffer */
  silhouettes(e: Engine, enc: GPUCommandEncoder) { if (!this.ready || !this.tiles) return; e.gpu.queue.writeBuffer(this.anch, 0, this.anchD as BufferSource, 0, this.tiles * 4); const p = enc.beginRenderPass({ label: 'life silhouettes', colorAttachments: [{ view: this.silV, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] }); p.setPipeline(this.pSil); p.setBindGroup(0, e.groups.frame); p.setBindGroup(1, e.groups.empty); p.setBindGroup(3, this.anchG); const all = this.draws; this.draws = all.filter((d) => d.cast); this.run(p, 1); this.draws = all; p.end(); }
  private run(p: GPURenderPassEncoder, bias: number) { let kit: Kit | null = null; p.setBindGroup(2, this.g); for (const d of this.draws) { if (d.kit !== kit) { kit = d.kit; p.setVertexBuffer(0, kit.vb); p.setIndexBuffer(kit.ib, 'uint16'); } const [f, c, b] = d.m.lods[Math.min(d.m.lods.length - 1, d.lod + bias)]; p.drawIndexed(c, d.count, f, b, d.first); if (!bias) { this.stats.tris += (c / 3) * d.count; this.stats.draws++; } } }
  /** ground shadows, after the terrain */
  decals(p: GPURenderPassEncoder) { if (this.ready && this.nb) { p.setPipeline(this.pb); p.setBindGroup(2, this.blobG); p.draw(24, this.nb); } }
  gbuffer(p: GPURenderPassEncoder) { this.stats.tris = this.stats.draws = 0; if (!this.ready) return; if (this.draws.length) { p.setPipeline(this.pipe); this.run(p, 0); } }
  shadow(p: GPURenderPassEncoder, v: ShadowView) { if (!this.ready || v.kind !== 'dynamic' || !this.draws.length) return; p.setPipeline(this.sh); this.run(p, 1); }
}

// ---------------------------------------------------------------- quaternion scratch maths on flat arrays
export const setAA = (q: Float32Array, i: number, x: number, y: number, z: number, a: number) => { const s = Math.sin(a / 2); q[i] = x * s; q[i + 1] = y * s; q[i + 2] = z * s; q[i + 3] = Math.cos(a / 2); };
/** q[i] = Ry(yaw) Rx(pitch) Rz(roll): yaw > 0 turns left, pitch > 0 looks up, roll > 0 tilts left */
export const setEuler = (q: Float32Array, i: number, yaw: number, pitch: number, roll: number) => { const a = Math.sin(yaw / 2), b = Math.cos(yaw / 2), c = Math.sin(pitch / 2), d = Math.cos(pitch / 2), e = Math.sin(roll / 2), f = Math.cos(roll / 2); q[i] = b * c * f + a * d * e; q[i + 1] = a * d * f - b * c * e; q[i + 2] = b * d * e - a * c * f; q[i + 3] = b * d * f + a * c * e; };
export const mulTo = (o: Float32Array, i: number, a: Float32Array, j: number, b: Float32Array, k: number) => { const ax = a[j], ay = a[j + 1], az = a[j + 2], aw = a[j + 3], bx = b[k], by = b[k + 1], bz = b[k + 2], bw = b[k + 3]; o[i] = aw * bx + ax * bw + ay * bz - az * by; o[i + 1] = aw * by - ax * bz + ay * bw + az * bx; o[i + 2] = aw * bz + ax * by - ay * bx + az * bw; o[i + 3] = aw * bw - ax * bx - ay * by - az * bz; };
/** place joint c under parent p: x[c] = x[p] + q[p] * (rest[c] - rest[p]) */
export const attach = (A: Actor, c: number, p: number) => { const q = A.q, r = A.rest, x = A.x, i = p * 4; const vx = r[c * 3] - r[p * 3], vy = r[c * 3 + 1] - r[p * 3 + 1], vz = r[c * 3 + 2] - r[p * 3 + 2]; const X = q[i], Y = q[i + 1], Z = q[i + 2], W = q[i + 3]; const tx = 2 * (Y * vz - Z * vy), ty = 2 * (Z * vx - X * vz), tz = 2 * (X * vy - Y * vx); x[c * 3] = x[p * 3] + vx + W * tx + Y * tz - Z * ty; x[c * 3 + 1] = x[p * 3 + 1] + vy + W * ty + Z * tx - X * tz; x[c * 3 + 2] = x[p * 3 + 2] + vz + W * tz + X * ty - Y * tx; };
/** shortest rotation taking direction a (rest) to b */
export const arc = (q: Float32Array, i: number, ax: number, ay: number, az: number, bx: number, by: number, bz: number) => { const la = Math.hypot(ax, ay, az) || 1, lb = Math.hypot(bx, by, bz) || 1; ax /= la; ay /= la; az /= la; bx /= lb; by /= lb; bz /= lb; const d = ax * bx + ay * by + az * bz; const x = ay * bz - az * by, y = az * bx - ax * bz, z = ax * by - ay * bx, w = 1 + d; const l = Math.hypot(x, y, z, w) || 1; q[i] = x / l; q[i + 1] = y / l; q[i + 2] = z / l; q[i + 3] = w / l; };
/** Two-bone IK: root joint a (already placed), mid b, end c reaches T with the elbow / knee pushed towards pole. */
export function limb(A: Actor, a: number, b: number, c: number, tx: number, ty: number, tz: number, px: number, py: number, pz: number) {
  const r = A.rest, x = A.x, q = A.q; const D = (i: number, j: number) => Math.hypot(r[i * 3] - r[j * 3], r[i * 3 + 1] - r[j * 3 + 1], r[i * 3 + 2] - r[j * 3 + 2]); const l1 = D(a, b), l2 = D(b, c); const ax = x[a * 3], ay = x[a * 3 + 1], az = x[a * 3 + 2]; let dx = tx - ax, dy = ty - ay, dz = tz - az; let d = Math.hypot(dx, dy, dz) || 1e-4; const m = Math.min(d, (l1 + l2) * 0.998); dx /= d; dy /= d; dz /= d; d = Math.max(m, Math.abs(l1 - l2) * 1.02); const k = (l1 * l1 - l2 * l2 + d * d) / (2 * d), h = Math.sqrt(Math.max(l1 * l1 - k * k, 0)); const dp = px * dx + py * dy + pz * dz; let ex = px - dx * dp, ey = py - dy * dp, ez = pz - dz * dp; const el = Math.hypot(ex, ey, ez) || 1; ex /= el; ey /= el; ez /= el;
  const mx = ax + dx * k + ex * h, my = ay + dy * k + ey * h, mz = az + dz * k + ez * h; const nx = ax + dx * d, ny = ay + dy * d, nz = az + dz * d; arc(q, a * 4, r[b * 3] - r[a * 3], r[b * 3 + 1] - r[a * 3 + 1], r[b * 3 + 2] - r[a * 3 + 2], mx - ax, my - ay, mz - az); arc(q, b * 4, r[c * 3] - r[b * 3], r[c * 3 + 1] - r[b * 3 + 1], r[c * 3 + 2] - r[b * 3 + 2], nx - mx, ny - my, nz - mz); x[b * 3] = mx; x[b * 3 + 1] = my; x[b * 3 + 2] = mz; x[c * 3] = nx; x[c * 3 + 1] = ny; x[c * 3 + 2] = nz;
}

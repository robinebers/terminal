// Everything on rails: thousands of cars, trains, cabins. A compute pass moves each vehicle along its baked path (position is a pure function of
// time), culls it, picks a LOD and appends it to that mesh's indirect draw. Far vehicles become a two-triangle roof plus a road shadow.
import type { Engine } from '../../engine/engine.ts';
import { buffer, computePipeline, group, layout, Struct } from '../../engine/gpu.ts';
import { FRAME_WGSL } from '../../engine/wgsl.ts';
import type { V3 } from '../../engine/math.ts';
import { KIT_WGSL, RIGID_VB, type Kit } from './kit.ts';
import { Rigid } from './rigid.ts';
import type { LifeData } from './data.ts';

const TU = new Struct('TrU', { planes: 'array<vec4f,5>', cam: 'vec4f', prevCam: 'vec4f', t: 'vec4f', lod: 'vec4f' }); // cam: camera; t: time, previous time, movers, sun-march on; lod: pixels per metre at 1 m, pixels below which a car is dropped (coarser near the ground, where far streets hide behind houses), shadow strength, -
const COMMON = /* wgsl */ `
struct Path { first: u32, count: u32, spacing: f32, closed: u32, flags: u32, a: u32, b: u32, c: u32 };
struct Mover { path: f32, s0: f32, lat: f32, v: f32, kind: f32, seed: f32, extra: f32, pad: f32 };
struct Xf { p: vec4f, f: vec4f, q: vec4f, g: vec4f }; // current rel + fade, forward + kind; previous rel + sun, previous forward + seed
`;
const CS = FRAME_WGSL + TU.wgsl + COMMON + /* wgsl */ `
@group(1) @binding(0) var<uniform> U: TrU;
@group(1) @binding(1) var<storage, read> nodes: array<vec4f>;
@group(1) @binding(2) var<storage, read> paths: array<Path>;
@group(1) @binding(3) var<storage, read> movers: array<Mover>;
@group(1) @binding(4) var<storage, read> kinds: array<vec4f>; // half length, half width, height, first slot
@group(1) @binding(5) var<storage, read_write> xf: array<Xf>;
@group(1) @binding(6) var<storage, read_write> list: array<u32>;
@group(1) @binding(7) var<storage, read_write> args: array<atomic<u32>>; // 5 words per slot
@group(1) @binding(8) var<storage, read> bases: array<u32>;
struct At { p: vec3f, f: vec3f, fade: f32 };
fn cr(a: vec3f, b: vec3f, c: vec3f, d: vec3f, t: f32) -> vec3f { return 0.5 * ((2.0 * b) + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t + (3.0 * b - a - 3.0 * c + d) * t * t * t); }
fn dcr(a: vec3f, b: vec3f, c: vec3f, d: vec3f, t: f32) -> vec3f { return 0.5 * ((c - a) + 2.0 * (2.0 * a - 5.0 * b + 4.0 * c - d) * t + 3.0 * (3.0 * b - a - 3.0 * c + d) * t * t); }
fn nodeAt(P: Path, i: i32) -> vec4f { let n = i32(P.count); var k = i; if (P.closed == 1u) { k = ((i % n) + n) % n; } else { k = clamp(i, 0, n - 1); } return nodes[P.first + u32(k)]; }
/** lane centre right of the path axis */
fn lane(w: f32, l: f32) -> f32 { if (w > 199.0) { return l; } if (w > 99.0) { let n = w - 100.0; return (0.5 + min(l, n - 1.0)) * 2.95; } return (min(l, max(w - 1.0, 0.0)) - (w - 1.0) * 0.5) * 3.6; }
fn along(M: Mover, P: Path, t: f32) -> At {
  let len = P.spacing * f32(select(P.count - 1u, P.count, P.closed == 1u)); var s = M.s0 + M.v * t; var back = 1.0; var fade = 1.0;
  if ((P.flags & 2u) != 0u) { let m = s - floor(s / (2.0 * len)) * 2.0 * len; if (m > len) { s = 2.0 * len - m; back = -1.0; } else { s = m; } } else { s = s - floor(s / len) * len; if (P.closed == 0u) { fade = clamp(min(s, len - s) / 14.0, 0.0, 1.0); } }
  let u = s / P.spacing; let i = i32(floor(u)); let f = u - f32(i); let a = nodeAt(P, i - 1); let b = nodeAt(P, i); let c = nodeAt(P, i + 1); let d = nodeAt(P, i + 2);
  let A = vec3f(a.x, 0.0, a.y); let B = vec3f(b.x, 0.0, b.y); let C = vec3f(c.x, 0.0, c.y); let D = vec3f(d.x, 0.0, d.y); var p = cr(A, B, C, D, f); let tan = normalize(dcr(A, B, C, D, f)); let w = mix(b.w, c.w, f); let r = vec3f(-tan.z, 0.0, tan.x); p += r * lane(w, M.lat);
  var yb = b.z; var yc = c.z; var pitch = 0.0; if (yb < -9000.0 && yc < -9000.0) { p.y = terrainHeight(p.xz, 0.0); let e = 1.6; pitch = terrainHeight(p.xz + tan.xz * e, 0.0) - terrainHeight(p.xz - tan.xz * e, 0.0); pitch /= 2.0 * e; }
  else { if (yb < -9000.0) { yb = terrainHeight(b.xy, 0.0); } if (yc < -9000.0) { yc = terrainHeight(c.xy, 0.0); } p.y = mix(yb, yc, f); pitch = (yc - yb) / P.spacing; }
  if ((P.flags & 4u) != 0u) { pitch = 0.0; } return At(p, normalize(vec3f(tan.x, pitch, tan.z)) * select(1.0, back, (P.flags & 4u) == 0u && back < 0.0 && M.kind < 13.5), fade);
}
fn push(slot: u32, id: u32) { let k = atomicAdd(&args[slot * 5u + 1u], 1u); list[bases[slot] + k] = id; }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let id = g.x; if (id >= u32(U.t.z)) { return; } let M = movers[id]; let P = paths[u32(M.path)];
  { // one node fetch rejects most vehicles before the spline and the terrain are touched
    let len = P.spacing * f32(P.count - 1u); var s = M.s0 + M.v * U.t.x; let m = s - floor(s / (2.0 * len)) * 2.0 * len; s = select(s - floor(s / len) * len, select(m, 2.0 * len - m, m > len), (P.flags & 2u) != 0u); let n = nodes[P.first + min(u32(s / P.spacing), P.count - 1u)]; let gy = select(n.z, terrainHeight(n.xy, 2.0), n.z < -9000.0); let r = vec3f(n.x, gy, n.y) - U.cam.xyz; let d = length(r); if (U.lod.x * 4.5 / max(d - 60.0, 1.0) < U.lod.y) { return; } let y = r.y - dot(r.xz, r.xz) * F.halfInvR; for (var i = 0; i < 5; i++) { if (dot(U.planes[i].xyz, vec3f(r.x, y, r.z)) < -48.0) { return; } }
  }
  let A = along(M, P, U.t.x); let K = kinds[u32(M.kind)]; let rel = A.p - U.cam.xyz; let d = length(rel); if (A.fade <= 0.0) { return; }
  let r = K.x + 1.0; let yc = rel.y - dot(rel.xz, rel.xz) * F.halfInvR; for (var i = 0; i < 5; i++) { if (dot(U.planes[i].xyz, vec3f(rel.x, yc, rel.z)) < -r - 9.0) { return; } }
  let px = U.lod.x * K.x / max(d, 1.0); if (px < 0.2) { return; }
  let B = along(M, P, U.t.y); var sun = 1.0;
  if (U.t.w > 0.5 && d < 2600.0) { let h = normalize(F.sunDir); for (var i = 1; i <= 10; i++) { let s = 12.0 * pow(1.8, f32(i)); let q = A.p + h * s; if (terrainHeight(q.xz, 2.0) > q.y + 4.0) { sun = 0.0; break; } } }
  xf[id] = Xf(vec4f(rel, A.fade), vec4f(A.f, M.kind), vec4f(B.p - U.prevCam.xyz, sun), vec4f(B.f, M.seed + M.extra * 2.0)); let s0 = u32(K.w);
  if (px > 34.0) { push(s0, id); } else if (px > 13.0) { push(s0 + 1u, id); } else if (px > 3.4 || M.kind > 13.5) { push(s0 + 2u, id); } else { push(U_IMP, id); }
  if (px > 0.5 && sun * U.lod.z > 0.02 && (P.flags & 4u) == 0u) { push(U_SHD, id); }
}`;

const HEAD = COMMON + TU.wgsl + /* wgsl */ `
@group(2) @binding(0) var<storage, read> xf: array<Xf>;
@group(2) @binding(1) var<storage, read> list: array<u32>;
@group(2) @binding(2) var<storage, read> kinds: array<vec4f>;
@group(2) @binding(3) var<uniform> U: TrU;
@group(3) @binding(0) var<uniform> base: vec4u;
/** linear paint colours in the proportions of the local fleet */
fn paint(seed: f32, kind: f32) -> vec3f {
  let e = floor(seed / 2.0); let s = fract(seed); if (e == 2.0) { return vec3f(0.86, 0.55, 0.01); } // post bus
  if (kind > 13.5) { if (kind == 19.0) { return vec3f(0.62, 0.05, 0.03); } if (kind == 20.0) { return vec3f(0.80, 0.80, 0.78); } return vec3f(0.8); }
  if (kind > 10.5) { return mix(vec3f(0.80), vec3f(0.10, 0.22, 0.42), step(0.72, s)); }
  if (s < 0.40) { return vec3f(0.80, 0.80, 0.78); } if (s < 0.52) { return vec3f(0.42, 0.43, 0.45); } if (s < 0.66) { return vec3f(0.13, 0.135, 0.145); } if (s < 0.80) { return vec3f(0.022, 0.022, 0.026); }
  if (s < 0.86) { return vec3f(0.62, 0.55, 0.42); } if (s < 0.91) { return vec3f(0.33, 0.022, 0.02); } if (s < 0.95) { return vec3f(0.03, 0.07, 0.20); } if (s < 0.975) { return vec3f(0.20, 0.13, 0.08); } return vec3f(0.55, 0.30, 0.02);
}
struct B3 { r: vec3f, u: vec3f, b: vec3f };
fn basis(f: vec3f) -> B3 { let r = normalize(vec3f(-f.z, 0.0, f.x)); return B3(r, cross(r, f), -f); }
`;
const MAIN = KIT_WGSL + HEAD + /* wgsl */ `
@group(3) @binding(1) var kitTex: texture_2d_array<f32>;
@vertex fn vs(v: KV, @builtin(instance_index) ii: u32) -> KO { let X = xf[list[base.x + ii]]; let flip = select(1.0, -1.0, u32(X.g.w * 0.5) == 1u); let a = basis(X.f.xyz); let b = basis(X.g.xyz); let p = vec3f(v.p.x * flip, v.p.y, v.p.z * flip); let n = vec3f(v.n.x * flip, v.n.y, v.n.z * flip);
  return kitOut(X.p.xyz + a.r * p.x + a.u * p.y + a.b * p.z, X.q.xyz + b.r * p.x + b.u * p.y + b.b * p.z, a.r * n.x + a.u * n.y + a.b * n.z, v, vec4f(paint(X.g.w, X.f.w), X.p.w)); }
@fragment fn fs(i: KO, @builtin(front_facing) f: bool) -> GBufOut { let t = textureSample(kitTex, sRepeat, i.uv, i32(i.k.y)); if (i.k.z < 1.0 && i.k.z < ign(i.pos.xy)) { discard; } return packGBuffer(kitSurface(i, f, t)); }`;
const IMP = HEAD + /* wgsl */ `
struct IO { @builtin(position) pos: vec4f, @location(0) cur: vec4f, @location(1) prv: vec4f, @location(2) uv: vec2f, @location(3) @interpolate(flat) c: vec3f, @location(4) @interpolate(flat) n: vec3f };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> IO {
  let X = xf[list[base.x + ii]]; let K = kinds[u32(X.f.w)]; let c = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0))[vi]; let a = basis(X.f.xyz); let b = basis(X.g.xyz);
  let mn = 0.62 * length(X.p.xyz) / U.lod.x; let hw = max(K.y, mn); let hl = max(K.x, mn); let up = vec3f(0.0, K.z * 0.8, 0.0); let rel = X.p.xyz + a.r * c.x * hw + a.b * c.y * hl + up; let prel = X.q.xyz + b.r * c.x * hw + b.b * c.y * hl + up; var o: IO; o.pos = relToClip(rel); o.cur = relToClipNJ(rel); o.prv = prevRelToClip(prel); o.uv = c;
  let cover = min(1.0, (K.x * K.y) / (hw * hl)); o.c = mix(vec3f(0.09), paint(X.g.w, X.f.w), 0.35 + 0.65 * cover); let s = fract(X.g.w * 7.31); o.n = normalize(vec3f((s - 0.5) * 0.10, 1.0, (fract(s * 17.0) - 0.5) * 0.10) + a.b * -0.02); return o; }
@fragment fn fs(i: IO) -> GBufOut { var s = surfaceDefault(); let glass = step(abs(abs(i.uv.y + 0.08) - 0.42), 0.13); s.albedo = mix(i.c, vec3f(0.03), glass); s.normal = i.n; s.roughness = mix(0.3, 0.1, glass); s.custom = vec3f(0.5, 0.7, 0.0); s.velocity = velocityUV(i.cur, i.prv); return packGBuffer(s); }`;
/** soft road shadow: multiplies the albedo already in the G-buffer */
const SHD = HEAD + /* wgsl */ `
struct SO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) k: vec3f };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SO {
  let X = xf[list[base.x + ii]]; let K = kinds[u32(X.f.w)]; let c = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0))[vi]; let sh = normalize(-F.sunDir.xz + vec2f(1e-5)); let S = vec3f(sh.x, 0.0, sh.y); let T = vec3f(-S.z, 0.0, S.x); let f = X.f.xyz; let r = vec3f(-f.z, 0.0, f.x);
  let half = abs(dot(f, T)) * K.x + abs(dot(r, T)) * K.y; let depth = abs(dot(f, S)) * K.x + abs(dot(r, S)) * K.y; let len = min(K.z * 0.82 * length(F.sunDir.xz) / max(F.sunDir.y, 0.05), 16.0); let g = 0.25; let d = length(X.p.xyz); let along = select(-depth, depth + len + g, c.y > 0.0); let rel = X.p.xyz + T * c.x * (half + g) + S * along + vec3f(0.0, 0.05, 0.0);
  var o: SO; let q = F.viewProj * vec4f(curve(rel) * (1.0 - 0.0012), 1.0); o.pos = q; o.uv = vec2f(c.x * (half + g), along); o.k = vec3f(half, depth + len, X.q.w * U.lod.z * X.p.w * smoothstep(0.5, 1.4, U.lod.x * K.x / d)); return o; }
@fragment fn fs(i: SO) -> @location(0) vec4f { let e = smoothstep(i.k.x + 0.25, i.k.x - 0.25, abs(i.uv.x)) * smoothstep(i.k.y + 0.25, i.k.y - 0.6, i.uv.y); return vec4f(vec3f(mix(1.0, 0.36, e * i.k.z)), 1.0); }`;

export class Traffic {
  private cp!: GPUComputePipeline; private pMain!: GPURenderPipeline; private pImp!: GPURenderPipeline; private pShd!: GPURenderPipeline; private gC!: GPUBindGroup; private gV!: GPUBindGroup; private gB: GPUBindGroup[] = []; private u!: GPUBuffer; private args!: GPUBuffer; private argsInit!: GPUBuffer; private slots = 0; private n = 0; private kit!: Kit; private lastT = 0; ready = false; time = 0; /** sparse path points (x, y, z) for the nearest-road distance; how far each slot can be used */ private probe = new Float32Array(0); private reach = new Float32Array(0); private dmin = 0; private tick = 0; private pxm = 1000;
  get count() { return this.n; }
  /** debugging: what the last frame drew, read back from the GPU */
  async counts(e: Engine) { const b = e.gpu.device.createBuffer({ size: this.slots * 20, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); const enc = e.gpu.device.createCommandEncoder(); enc.copyBufferToBuffer(this.args, 0, b, 0, this.slots * 20); e.gpu.queue.submit([enc.finish()]); await b.mapAsync(GPUMapMode.READ); const a = new Uint32Array(b.getMappedRange()); const o = { near: 0, mid: 0, low: 0, far: 0, shadow: 0, tris: 0 }; const nk = (this.slots - 2) / 3; for (let s = 0; s < this.slots; s++) { const n = a[s * 5 + 1]; o.tris += (a[s * 5] / 3) * n; if (s === nk * 3) o.far = n; else if (s > nk * 3) o.shadow = n; else o[(['near', 'mid', 'low'] as const)[s % 3]] += n; } b.destroy(); return o; }
  async init(e: Engine, kit: Kit, d: LifeData, tex: GPUTexture) {
    const { gpu } = e; const S = GPUBufferUsage.STORAGE; const mv = d.movers.filter((_, i) => d.movers[i - (i % 8) + 4] < 99); this.n = mv.length / 8; if (!this.n) return; this.kit = kit;
    const pr: number[] = []; const used = new Set<number>(); for (let i = 0; i < mv.length; i += 8) used.add(mv[i]); for (const p of used) { const [f, n, ds] = d.paths[p]; const st = Math.max(1, Math.round(70 / ds)); for (let i = 0; i < n; i += st) { const a = (f + i) * 4; const x = d.nodes[a], z = d.nodes[a + 1]; pr.push(x, d.nodes[a + 2] > -9000 ? d.nodes[a + 2] : e.groundAt(x, z), z); } } this.probe = Float32Array.from(pr); this.reach = new Float32Array(d.kinds.length * 3);
    const per = new Uint32Array(d.kinds.length); for (let i = 0; i < this.n; i++) per[mv[i * 8 + 4]]++; const nk = d.kinds.length; this.slots = nk * 3 + 2; const bases = new Uint32Array(this.slots); let at = 0; const kinds = new Float32Array(nk * 4); const init = new Uint32Array(this.slots * 5);
    d.kinds.forEach((name, k) => { const m = kit.mesh(name); kinds.set([(m.hi[2] - m.lo[2]) / 2, (m.hi[0] - m.lo[0]) / 2, m.hi[1], k * 3], k * 4); for (let l = 0; l < 3; l++) { const s = k * 3 + l; bases[s] = at; at += per[k]; const [f, c, b] = m.lods[Math.min(l, m.lods.length - 1)]; init.set([c, 0, f, b, 0], s * 5); this.reach[s] = per[k] ? kinds[k * 4] / [34, 13, k > 13 ? 0.2 : 3.4][l] : 0; } });
    for (const s of [nk * 3, nk * 3 + 1]) { bases[s] = at; at += this.n; init.set([6, 0, 0, 0, 0], s * 5); }
    const pa = new Uint32Array(d.paths.length * 8), pf = new Float32Array(pa.buffer); d.paths.forEach((p, i) => { pa[i * 8] = p[0]; pa[i * 8 + 1] = p[1]; pf[i * 8 + 2] = p[2]; pa[i * 8 + 3] = p[3]; pa[i * 8 + 4] = p[4]; });
    const xf = buffer(gpu, 'traffic xf', this.n * 64, S), list = buffer(gpu, 'traffic list', at * 4, S), kb = buffer(gpu, 'traffic kinds', kinds, S); this.u = buffer(gpu, 'traffic u', TU.size, GPUBufferUsage.UNIFORM); this.args = buffer(gpu, 'traffic args', init, S | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC); this.argsInit = buffer(gpu, 'traffic args0', init, GPUBufferUsage.COPY_SRC);
    const LC = layout(gpu, 'traffic c', [{ uniform: 'c' }, { storage: 'c' }, { storage: 'c' }, { storage: 'c' }, { storage: 'c' }, { rwstorage: 'c' }, { rwstorage: 'c' }, { rwstorage: 'c' }, { storage: 'c' }]); this.gC = group(gpu, 'traffic c', LC, [this.u, buffer(gpu, 'traffic nodes', d.nodes, S), buffer(gpu, 'traffic paths', pa, S), buffer(gpu, 'traffic movers', mv, S), kb, xf, list, this.args, buffer(gpu, 'traffic bases', bases, S)]);
    const LV = layout(gpu, 'traffic v', [{ storage: 'v' }, { storage: 'v' }, { storage: 'v' }, { uniform: 'v' }]); this.gV = group(gpu, 'traffic v', LV, [xf, list, kb, this.u]); const LB = layout(gpu, 'traffic slot', [{ uniform: 'v' }, { tex: 'f', dim: '2d-array' }]); const tv = tex.createView({ dimension: '2d-array' }); for (let s = 0; s < this.slots; s++) this.gB.push(group(gpu, 'traffic slot', LB, [buffer(gpu, 'slot', new Uint32Array([bases[s], 0, 0, 0]), GPUBufferUsage.UNIFORM), tv]));
    const code = CS.replaceAll('U_IMP', `${nk * 3}u`).replaceAll('U_SHD', `${nk * 3 + 1}u`);
    [this.cp, this.pMain, this.pImp, this.pShd] = await Promise.all([computePipeline(gpu, 'traffic', [e.layouts.frame, LC], code), e.gbufferPipeline({ label: 'traffic', code: MAIN, layouts: [LV, LB], buffers: [RIGID_VB] }), e.gbufferPipeline({ label: 'traffic far', code: IMP, layouts: [LV, LB], cull: 'none' }), decalPipeline(e, 'traffic shadow', SHD, [LV, LB], 'multiply')]); this.ready = true;
  }
  compute(e: Engine, enc: GPUCommandEncoder, prevCam: V3, shadow: number, march: boolean) {
    if (!this.ready) return; this.pxm = e.renderH / (2 * Math.tan(e.camera.fovY / 2)); const P = new Float32Array(20); Rigid.planes(e, P); const c = e.camera.pos; TU.set('planes', P).set('cam', [c[0], c[1], c[2], 0]).set('prevCam', [prevCam[0], prevCam[1], prevCam[2], 0]).set('t', [this.time, e.cut ? this.time : this.lastT, this.n, march ? 1 : 0]).set('lod', [e.renderH / (2 * Math.tan(e.camera.fovY / 2)), 0.42 + 1.0 * Math.min(1, Math.max(0, (400 - (c[1] - e.groundAt(c[0], c[2]))) / 300)), shadow, 0]); this.lastT = this.time; e.gpu.queue.writeBuffer(this.u, 0, TU.data);
    if (this.tick++ % 8 === 0 || e.cut) { let m = 1e18; const q = this.probe; for (let i = 0; i < q.length; i += 3) { const x = q[i] - c[0], y = q[i + 1] - c[1], z = q[i + 2] - c[2], r = x * x + y * y + z * z; if (r < m) m = r; } this.dmin = Math.max(0, Math.sqrt(m) - 75); } // 75 m: probe spacing, lanes and what the camera covers in 8 frames
    enc.copyBufferToBuffer(this.argsInit, 0, this.args, 0, this.slots * 20); const p = enc.beginComputePass({ label: 'traffic', ...e.timer.pass('life traffic') }); p.setPipeline(this.cp); p.setBindGroup(0, e.groups.frame); p.setBindGroup(1, this.gC); p.dispatchWorkgroups(Math.ceil(this.n / 64)); p.end();
  }
  /** road shadows, after the ground */
  decals(p: GPURenderPassEncoder) { if (!this.ready) return; const s = this.slots - 1; p.setBindGroup(2, this.gV); p.setPipeline(this.pShd); p.setBindGroup(3, this.gB[s]); p.drawIndirect(this.args, s * 20); }
  gbuffer(p: GPURenderPassEncoder) {
    if (!this.ready) return; const nk = (this.slots - 2) / 3; p.setBindGroup(2, this.gV);
    p.setPipeline(this.pMain); p.setVertexBuffer(0, this.kit.vb); p.setIndexBuffer(this.kit.ib, 'uint16'); for (let s = 0; s < nk * 3; s++) { if (this.reach[s] * this.pxm < this.dmin) continue; p.setBindGroup(3, this.gB[s]); p.drawIndexedIndirect(this.args, s * 20); } p.setPipeline(this.pImp); p.setBindGroup(3, this.gB[nk * 3]); p.drawIndirect(this.args, nk * 3 * 20);
  }
}

/** A pipeline for the G-buffer pass that blends into what is already there. multiply: albedo *= src. water: foam and roughness of the sea (custom.xy) and its body colour. normal: replaces only the normal. */
export async function decalPipeline(e: Engine, label: string, code: string, layouts: GPUBindGroupLayout[], mode: 'multiply' | 'water' | 'normal'): Promise<GPURenderPipeline> {
  const { shader } = await import('../../engine/gpu.ts'); const { GBUFFER_WGSL } = await import('../../engine/wgsl.ts'); const d = e.gpu.device; const RGB = 7, none: GPUColorTargetState['writeMask'] = 0; const add = (s: GPUBlendFactor, t: GPUBlendFactor): GPUBlendComponent => ({ srcFactor: s, dstFactor: t, operation: 'add' }); const over = { color: add('src-alpha', 'one-minus-src-alpha'), alpha: add('zero', 'one') };
  const F: GPUTextureFormat[] = ['rgba8unorm-srgb', 'rgba16float', 'rgba8unorm', 'rg16float']; const T: GPUColorTargetState[] = F.map((format) => ({ format, writeMask: none }));
  if (mode === 'multiply') T[0] = { format: F[0], writeMask: RGB, blend: { color: add('zero', 'src'), alpha: add('zero', 'one') } };
  if (mode === 'water') { T[0] = { format: F[0], writeMask: RGB, blend: over }; T[2] = { format: F[2], writeMask: 2 | 4, blend: { color: add('src-alpha', 'one-minus-src-alpha'), alpha: add('zero', 'one') } }; }
  if (mode === 'normal') T[1] = { format: F[1], writeMask: 3 };
  const m = shader(e.gpu, label, FRAME_WGSL + GBUFFER_WGSL + code);
  return d.createRenderPipelineAsync({ label, layout: d.createPipelineLayout({ bindGroupLayouts: [e.layouts.frame, e.layouts.empty, ...layouts] }), vertex: { module: m, entryPoint: 'vs' }, fragment: { module: m, entryPoint: 'fs', targets: T }, primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater-equal' } });
}

// Wind-driven cloth without simulation: prayer-flag strings, wind socks, and thin ropes (flag lines, cableways) that never fall below a pixel.
import type { Engine } from '../../engine/engine.ts';
import { buffer, group, layout } from '../../engine/gpu.ts';
import type { V3 } from '../../engine/math.ts';

const HEAD = /* wgsl */ `
struct Seg { a: vec4f, b: vec4f, k: vec4f }; // end points (world, relative to the anchor); a.w sag, b.w radius; k: flags on the string, seed, flag size, kind
struct U0 { anchor: vec4f, prev: vec4f, wind: vec4f, t: vec4f }; // anchor - camera, anchor - previous camera; wind direction xz, speed, gust; time, previous time, pixel size at 1 m
@group(2) @binding(0) var<storage, read> segs: array<Seg>;
@group(2) @binding(1) var<uniform> U: U0;
fn along(S: Seg, u: f32, t: f32) -> vec3f { var p = mix(S.a.xyz, S.b.xyz, u); let w = 4.0 * u * (1.0 - u); p.y -= S.a.w * w; let q = sin(t * 1.7 + S.k.y * 9.0) * 0.6 + sin(t * 2.9 + S.k.y * 5.0) * 0.4; p += vec3f(U.wind.x, 0.0, U.wind.y) * w * S.a.w * 0.10 * U.wind.z * (0.6 + 0.4 * q); return p; }
struct O { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) n: vec3f, @location(2) cur: vec4f, @location(3) prv: vec4f, @location(4) c: vec3f, @location(5) uv: vec2f };
fn out(p: vec3f, q: vec3f, n: vec3f, c: vec3f, uv: vec2f) -> O { let rel = p + U.anchor.xyz; var o: O; o.pos = relToClip(rel); o.rel = curve(rel); o.n = n; o.cur = relToClipNJ(rel); o.prv = prevRelToClip(q + U.prev.xyz); o.c = c; o.uv = uv; return o; }
`;
const ROPE = HEAD + /* wgsl */ `
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> O {
  let S = segs[ii]; let c = array<vec2f, 6>(vec2f(-1.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(-1.0, 0.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0))[vi % 6u]; let u = (f32(vi / 6u) + c.y) / 20.0; let p = along(S, u, U.t.x); let q = along(S, u, U.t.y); let d = along(S, min(u + 0.01, 1.0), U.t.x) - along(S, max(u - 0.01, 0.0), U.t.x); let v = p + U.anchor.xyz; let px = length(v) * U.t.z; let w = max(S.b.w, px * 0.55); let s = normalize(cross(d, v)); var o = out(p + s * c.x * w, q + s * c.x * w, -normalize(v), vec3f(0.10), vec2f(c.x, clamp(S.b.w / (px * 0.55), 0.0, 1.0))); return o; }
@fragment fn fs(i: O) -> GBufOut { if (i.uv.y < ign(i.pos.xy)) { discard; } var s = surfaceDefault(); s.albedo = i.c; s.normal = normalize(i.n + vec3f(0.0, 0.6, 0.0)); s.roughness = 0.6; s.velocity = velocityUV(i.cur, i.prv); return packGBuffer(s); }`;
const FLAG = HEAD + /* wgsl */ `
fn cloth(S: Seg, k: f32, g: vec2f, t: f32) -> vec3f { // g: 0..1 across, 0..1 down
  let n = S.k.x; let w = 0.86 / n; let u = (k + 0.07 + g.x * 0.86) / n; let top = along(S, u, t); let e = normalize(along(S, u + 0.004, t) - along(S, u - 0.004, t)); let W = vec3f(U.wind.x, 0.0, U.wind.y); let gust = 0.55 + 0.45 * sin(t * 1.3 + k * 0.35 + S.k.y * 7.0) * sin(t * 0.7 + S.k.y * 3.0); let blow = clamp(U.wind.z * 0.17 * (0.5 + gust), 0.06, 1.35); let dn = normalize(vec3f(0.0, -1.0, 0.0) + W * tan(min(blow, 1.3))); let nn = normalize(cross(e, dn)); let ph = t * (5.0 + U.wind.z * 1.3) - g.y * 5.0 + k * 1.7 + S.k.y * 20.0; return top + dn * g.y * S.k.z * 1.12 + nn * (sin(ph) * 0.16 + sin(ph * 1.7 + g.x * 4.0) * 0.09) * g.y * S.k.z * clamp(0.35 + blow, 0.0, 1.0) + w * 0.0; }
const PC = array<vec3f, 5>(vec3f(0.03, 0.11, 0.42), vec3f(0.72, 0.72, 0.70), vec3f(0.52, 0.03, 0.025), vec3f(0.03, 0.24, 0.07), vec3f(0.74, 0.50, 0.03));
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> O {
  let per = 96u; let S = segs[ii]; let k = vi / per; let q = (vi % per) / 6u; let c = array<vec2u, 6>(vec2u(0u, 0u), vec2u(0u, 1u), vec2u(1u, 0u), vec2u(1u, 0u), vec2u(0u, 1u), vec2u(1u, 1u))[vi % 6u]; let g = vec2f(vec2u(q % 4u, q / 4u) + c) / 4.0; if (f32(k) >= S.k.x) { var z: O; z.pos = vec4f(0.0, 0.0, -1.0, 1.0); return z; }
  let p = cloth(S, f32(k), g, U.t.x); let a = cloth(S, f32(k), g + vec2f(0.05, 0.0), U.t.x) - p; let b = cloth(S, f32(k), g + vec2f(0.0, 0.05), U.t.x) - p; let fade = 0.72 + 0.28 * fract(S.k.y * 13.7 + f32(k) * 0.37); return out(p, cloth(S, f32(k), g, U.t.y), normalize(cross(b, a)), mix(vec3f(0.55), PC[k % 5u], fade), g); }
@fragment fn fs(i: O, @builtin(front_facing) f: bool) -> GBufOut { var s = surfaceDefault(); let ft = max(fwidth(i.uv.x), fwidth(i.uv.y)); let ink = step(0.12, i.uv.x) * step(i.uv.x, 0.88) * step(0.12, i.uv.y) * step(i.uv.y, 0.9) * step(0.45, fract(i.uv.y * 13.0)) * step(0.3, vnoise(vec2f(i.uv.x * 34.0, floor(i.uv.y * 13.0) * 7.0)) + 0.5) * clamp(1.3 - ft * 16.0, 0.0, 1.0); s.albedo = mix(i.c, i.c * 0.35, ink * 0.75); s.normal = normalize(select(-i.n, i.n, f)); s.model = SM_CLOTH; s.custom = vec3f(0.2, 0.62, 0.0); s.roughness = 0.85; s.velocity = velocityUV(i.cur, i.prv); return packGBuffer(s); }`;
const SOCK = HEAD + /* wgsl */ `
/** a: mouth centre, b.w mouth radius, k.z length */
fn sock(S: Seg, u: f32, a: f32, t: f32) -> vec3f { let W = vec3f(U.wind.x, 0.0, U.wind.y); let L = S.k.z; let full = clamp(U.wind.z / 7.7, 0.04, 1.0); let N = 10.0; var p = S.a.xyz; var d = W; let steps = i32(ceil(u * N)); for (var i = 0; i < steps; i++) { let f = min(1.0, u * N - f32(i)); let v = (f32(i) + 0.5) / N; let droop = 1.52 * (1.0 - pow(full, 0.8)) * smoothstep(0.0, 0.38, v + full * 0.15); let sway = 0.20 * sin(t * 1.1 + v * 2.0 + S.k.y) * (0.35 + full) + 0.05 * sin(t * 6.0 - v * 7.0) * full; let e = clamp(droop - 0.06 * sin(t * 0.8 + 1.0), -0.2, 1.54); let h = vec3f(W.x * cos(sway) - W.z * sin(sway), 0.0, W.x * sin(sway) + W.z * cos(sway)); d = h * cos(e) - vec3f(0.0, sin(e), 0.0); p += d * (L / N) * f; }
  let s = normalize(cross(d, vec3f(-W.z, 0.02, W.x))); let r2 = cross(s, d); let lim = mix(0.45, 1.0, clamp(full * 1.6 + 1.0 - u * 1.4, 0.0, 1.0)); let r = S.b.w * mix(1.0, 0.52, u) * (1.0 + 0.10 * sin(a * 3.0 + u * 9.0 + t * 3.0) * u); return p + (s * cos(a) * lim + r2 * sin(a)) * r; }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> O { let S = segs[ii]; let q = vi / 6u; let c = array<vec2u, 6>(vec2u(0u, 0u), vec2u(1u, 0u), vec2u(0u, 1u), vec2u(1u, 0u), vec2u(1u, 1u), vec2u(0u, 1u))[vi % 6u]; let g = vec2f(vec2u(q % 14u, q / 14u) + c) / vec2f(14.0, 15.0); let a = g.x * TAU; let p = sock(S, g.y, a, U.t.x); let e = sock(S, g.y, a + 0.05, U.t.x) - p; let l = sock(S, min(g.y + 0.02, 1.0), a, U.t.x) - sock(S, max(g.y - 0.02, 0.0), a, U.t.x); return out(p, sock(S, g.y, a, U.t.y), normalize(cross(l, e)), vec3f(0.0), g); }
@fragment fn fs(i: O, @builtin(front_facing) f: bool) -> GBufOut { var s = surfaceDefault(); let b = i32(floor(i.uv.y * 5.0)); s.albedo = select(vec3f(0.78, 0.78, 0.75), vec3f(0.80, 0.17, 0.012), (b & 1) == 0); s.normal = normalize(select(-i.n, i.n, dot(i.n, i.rel) < 0.0)); s.model = SM_CLOTH; s.custom = vec3f(0.2, 0.5, 0.0); s.roughness = 0.8; s.velocity = velocityUV(i.cur, i.prv); return packGBuffer(s); }`;

export class Cloth {
  private rope: number[] = []; private flag: number[] = []; private sock: number[] = []; private maxFlags = 0; private anchor: V3 = [0, 0, 0]; private u!: GPUBuffer; private g: Record<string, GPUBindGroup> = {}; private p: Record<string, GPURenderPipeline> = {}; private n = { rope: 0, flag: 0, sock: 0 }; private last = 0; time = 0;
  setAnchor(a: V3) { this.anchor = a; }
  private rel(p: V3) { return [p[0] - this.anchor[0], p[1] - this.anchor[1], p[2] - this.anchor[2]]; }
  addRope(a: V3, b: V3, sag: number, r: number) { this.rope.push(...this.rel(a), sag, ...this.rel(b), r, 0, 0, 0, 0); }
  /** a string of prayer flags */
  addFlags(a: V3, b: V3, sag: number, size = 0.3) { const L = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); const n = Math.max(2, Math.round(L / (size * 1.12))); this.maxFlags = Math.max(this.maxFlags, n); const s = Math.random(); this.flag.push(...this.rel(a), sag, ...this.rel(b), 0.004, n, s, size, 0); this.rope.push(...this.rel(a), sag, ...this.rel(b), 0.004, n, s, size, 0); }
  addSock(mouth: V3, r: number, len: number) { this.sock.push(...this.rel(mouth), 0, ...this.rel(mouth), r, 0, 1, len, 0); }
  async init(e: Engine) {
    const L = layout(e.gpu, 'life cloth', [{ storage: 'v' }, { uniform: 'v' }]); this.u = buffer(e.gpu, 'life cloth u', 64, GPUBufferUsage.UNIFORM); for (const [k, d] of [['rope', this.rope], ['flag', this.flag], ['sock', this.sock]] as const) { this.n[k] = d.length / 12; if (d.length) this.g[k] = group(e.gpu, 'life ' + k, L, [buffer(e.gpu, 'life ' + k, new Float32Array(d), GPUBufferUsage.STORAGE), this.u]); }
    await Promise.all(([['rope', ROPE], ['flag', FLAG], ['sock', SOCK]] as const).map(async ([k, code]) => { if (this.n[k]) this.p[k] = await e.gbufferPipeline({ label: 'life ' + k, code, layouts: [L], cull: 'none' }); }));
  }
  update(e: Engine, dt: number, prevCam: V3, wind: { x: number; z: number; speed: number }) { const c = e.camera.pos, a = this.anchor; this.time += dt; e.gpu.queue.writeBuffer(this.u, 0, new Float32Array([a[0] - c[0], a[1] - c[1], a[2] - c[2], 0, a[0] - prevCam[0], a[1] - prevCam[1], a[2] - prevCam[2], 0, wind.x, wind.z, wind.speed, 0, this.time, e.cut ? this.time : this.last, (2 * Math.tan(e.camera.fovY / 2)) / e.renderH, 0])); this.last = this.time; }
  gbuffer(p: GPURenderPassEncoder) { const D = (k: 'rope' | 'flag' | 'sock', n: number) => { if (!this.p[k]) return; p.setPipeline(this.p[k]); p.setBindGroup(2, this.g[k]); p.draw(n, this.n[k]); }; D('rope', 120); D('flag', 96 * this.maxFlags); D('sock', 14 * 15 * 6); }
}

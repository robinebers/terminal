// Engine smoke test: material spheres on a plane under the real sky. Doubles as the reference example of a minimal module.
import type { Engine, EngineModule, ShadowView } from '../engine/engine.ts';
import { buffer, group, layout } from '../engine/gpu.ts';
import { v3, type V3 } from '../engine/math.ts';
import { devPage } from './harness.ts';

const CODE = /* wgsl */ `
struct Inst { pos: vec4f, albedo: vec4f, p: vec4f, custom: vec4f }; // pos: camera-relative centre + radius; p: roughness, metallic, model, kind (0 sphere, 1 plane)
@group(2) @binding(0) var<storage, read> inst: array<Inst>;
struct V { @builtin(position) pos: vec4f, @location(0) n: vec3f, @location(1) rel: vec3f, @location(2) cur: vec4f, @location(3) prev: vec4f, @location(4) @interpolate(flat) id: u32 };
fn local(vi: u32, kind: f32) -> vec3f {
  let q = vi / 6u; let c = array<vec2u, 6>(vec2u(0u, 0u), vec2u(1u, 1u), vec2u(1u, 0u), vec2u(0u, 0u), vec2u(0u, 1u), vec2u(1u, 1u))[vi % 6u]; let g = (vec2f(vec2u(q % 48u, q / 48u) + c)) / 48.0;
  if (kind > 0.5) { return vec3f((g.x * 2.0 - 1.0), 0.0, (g.y * 2.0 - 1.0)); } let th = g.y * PI; let ph = -g.x * TAU; return vec3f(sin(th) * cos(ph), cos(th), sin(th) * sin(ph));
}
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> V {
  let I = inst[ii]; let l = local(vi, I.p.w); let rel = I.pos.xyz + l * I.pos.w; var o: V; o.pos = relToClip(rel); o.cur = relToClipNJ(rel); o.prev = prevRelToClip(rel + F.camDelta); o.rel = curve(rel); o.n = select(l, vec3f(0.0, 1.0, 0.0), I.p.w > 0.5); o.id = ii; return o;
}
@fragment fn fs(i: V) -> GBufOut {
  let I = inst[i.id]; var s = surfaceDefault(); s.albedo = I.albedo.rgb; s.normal = normalize(i.n); s.roughness = I.p.x; s.metallic = I.p.y; s.model = u32(I.p.z); s.custom = I.custom.xyz; s.velocity = velocityUV(i.cur, i.prev);
  if (I.p.w > 0.5) { let w = (F.camPos + uncurve(i.rel)).xz; let c = step(0.5, fract((floor(w.x * 0.5) + floor(w.y * 0.5)) * 0.5)); s.albedo = mix(vec3f(0.16), vec3f(0.42), c); }
  return packGBuffer(s);
}`;
const SHADOW = CODE.slice(0, CODE.indexOf('struct V {')) + CODE.slice(CODE.indexOf('fn local'), CODE.indexOf('@vertex')) + /* wgsl */ `
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f { let I = inst[ii]; return relToShadow(I.pos.xyz + local(vi, I.p.w) * I.pos.w); }`;

class Spheres implements EngineModule {
  name = 'spheres'; private pipe!: GPURenderPipeline; private sh!: GPURenderPipeline; private buf!: GPUBuffer; private g!: GPUBindGroup; private items: { c: V3; r: number; d: number[] }[] = [];
  constructor(private ground: number) {}
  async init(e: Engine) {
    const L = layout(e.gpu, 'spheres', [{ storage: 'vf' }]); const y = this.ground + 1.0; const m: [V3, number, number, number, number[]][] = [
      [[0.8, 0.8, 0.8], 0.9, 0, 1, [0.5, 0, 0]], [[0.8, 0.1, 0.05], 0.35, 0, 1, [0.5, 1, 0]], [[0.95, 0.93, 0.88], 0.08, 1, 1, [0.5, 0, 0]], [[1, 0.77, 0.34], 0.3, 1, 1, [0.5, 0, 0]], [[0.1, 0.25, 0.7], 0.6, 0, 3, [0.6, 0.6, 0]], [[0.9, 0.92, 0.95], 0.6, 0, 5, [1, 0, 0]], [[0.12, 0.22, 0.05], 0.6, 0, 2, [0.3, 0.5, 0.05]], [[0.02, 0.02, 0.02], 0.05, 0, 1, [0.5, 0, 0]]];
    m.forEach(([a, r, me, mo, c], i) => this.items.push({ c: [(i % 4) * 2.6 - 3.9, y, -Math.floor(i / 4) * 2.8], r: 1, d: [...a, 1, r, me, mo, 0, ...c, 0] })); this.items.push({ c: [0, this.ground, 0], r: 4000, d: [0.3, 0.3, 0.3, 1, 0.85, 0, 1, 1, 0.5, 0, 0, 0] });
    this.buf = buffer(e.gpu, 'inst', this.items.length * 64, GPUBufferUsage.STORAGE); this.g = group(e.gpu, 'spheres', L, [this.buf]);
    this.pipe = await e.gbufferPipeline({ label: 'spheres', code: CODE, layouts: [L] }); this.sh = await e.shadowPipeline({ label: 'spheres shadow', code: SHADOW, layouts: [L] });
  }
  update(e: Engine) { const d = new Float32Array(this.items.length * 16); this.items.forEach((o, i) => d.set([...v3.sub(o.c, e.camera.pos), o.r, ...o.d], i * 16)); e.gpu.queue.writeBuffer(this.buf, 0, d); }
  gbuffer(_: Engine, p: GPURenderPassEncoder) { p.setPipeline(this.pipe); p.setBindGroup(2, this.g); p.draw(48 * 48 * 6, this.items.length); }
  shadow(_: Engine, p: GPURenderPassEncoder, _v: ShadowView) { p.setPipeline(this.sh); p.setBindGroup(2, this.g); p.draw(48 * 48 * 6, this.items.length - 1); }
}
devPage((e, q) => { e.shadowFocus = [0, e.site.lzAlt + 1, 0]; e.dynRadius = [9, 40]; if (!q.get('empty')) e.add(new Spheres(e.site.lzAlt)); });

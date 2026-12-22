// A high airliner drawing a contrail: a ribbon blended after the clouds, thin and crisp behind the aircraft, wide and broken further back.
import type { Engine } from '../../engine/engine.ts';
import { buffer, group, layout } from '../../engine/gpu.ts';
import { DEG } from '../../engine/math.ts';

const CODE = /* wgsl */ `
struct C { head: vec4f, dir: vec4f }; // camera-relative head, length | direction xz, speed, seed
@group(2) @binding(0) var<uniform> K: C;
struct O { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) vi: u32) -> O { let c = array<vec2f, 6>(vec2f(-1.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(-1.0, 0.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0))[vi % 6u]; let u = (f32(vi / 6u) + c.y) / 60.0; let s = u * u * K.head.w; let w = 34.0 + 330.0 * pow(u, 1.3); let d = vec3f(K.dir.x, 0.0, K.dir.y); let r = vec3f(-d.z, 0.0, d.x); let rel = K.head.xyz - d * s + r * (c.x * w + 160.0 * sin(s * 0.00023 + K.dir.w) * u); var o: O; o.pos = relToClip(rel); o.rel = curve(rel); o.uv = vec2f(c.x * w, s); return o; }
@fragment fn fs(i: O) -> @location(0) vec4f { let s = i.uv.y; let u = sqrt(s / K.head.w); let w = 34.0 + 330.0 * pow(u, 1.3); let x = i.uv.x / w; let sep = exp(-s / 5000.0); let core = mix(exp(-x * x * 5.0), exp(-sq((abs(x) - 0.42) / 0.2)), sep); let n = fbm2(vec2f(s * 0.0011 + K.dir.w, i.uv.x * 0.006), 4); let a = clamp(core * (0.75 + 1.1 * n * smoothstep(0.1, 0.8, u)) * smoothstep(0.0, 240.0, s - 60.0) * smoothstep(1.0, 0.55, u) * mix(0.85, 0.35, u), 0.0, 0.9);
  let dist = length(i.rel); let V = i.rel / dist; let c = dot(V, F.sunDir); let ph = 0.55 + 1.6 * pow(max(c, 0.0), 8.0); let L = F.sunColor * sunTransmittance(10500.0, F.sunDir.y) * ph * 0.11 + shIrradiance(vec3f(0.0, 1.0, 0.0)) * 0.55; let ap = aerial(i.pos.xy * F.invRenderSize, dist); return vec4f((L * ap.trans + ap.scatter) * a, a); }`;
const SPEC: Record<string, { x: number; z: number; h: number; alt: number; len: number }[]> = { palm: [{ x: 21000, z: -26000, h: 318, alt: 10700, len: 30000 }], alps: [{ x: -9000, z: -16000, h: 118, alt: 11200, len: 34000 }, { x: 16000, z: 12000, h: 205, alt: 10300, len: 22000 }], canyon: [{ x: -14000, z: -22000, h: 72, alt: 11000, len: 38000 }], everest: [], giza: [{ x: -17000, z: -9000, h: 128, alt: 10900, len: 26000 }] };
export class Contrails {
  private p: GPURenderPipeline | null = null; private g: GPUBindGroup[] = []; private b: GPUBuffer[] = []; private s: { x: number; z: number; h: number; alt: number; len: number }[] = [];
  async init(e: Engine) { this.s = SPEC[e.site.id] ?? []; if (!this.s.length) return; const L = layout(e.gpu, 'contrail', [{ uniform: 'vf' }]); for (const _ of this.s) { const b = buffer(e.gpu, 'contrail', 32, GPUBufferUsage.UNIFORM); this.b.push(b); this.g.push(group(e.gpu, 'contrail', L, [b])); } this.p = await e.forwardPipeline({ label: 'contrail', code: CODE, layouts: [L], cull: 'none' }); }
  update(e: Engine, t: number) { const c = e.camera.pos; this.s.forEach((s, i) => { const d = 235 * (t % 420), sx = Math.sin(s.h * DEG), sz = -Math.cos(s.h * DEG); e.gpu.queue.writeBuffer(this.b[i], 0, new Float32Array([s.x + sx * d - c[0], s.alt - c[1], s.z + sz * d - c[2], s.len, sx, sz, 235, i * 3.7 + 1])); }); }
  forward(p: GPURenderPassEncoder) { if (!this.p) return; p.setPipeline(this.p); for (const g of this.g) { p.setBindGroup(2, g); p.draw(360); } }
}

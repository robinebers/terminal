// Binary mesh kits baked by tools/blender/life_lib.py: many small models with LODs in one vertex and one index buffer.
import { buffer, type GPU } from '../../engine/gpu.ts';
import type { V3 } from '../../engine/math.ts';
import { loadGz } from '../../engine/textures.ts';

export interface KitMesh { name: string; lods: [first: number, count: number, base: number][]; lo: V3; hi: V3; /** world origin of baked-in-place geometry */ o?: V3; radius: number; center: V3; joints?: number; /** projected radius in pixels where LOD 0 and LOD 1 end; default by kind of mesh */ cut?: [number, number] }
interface KitHeader { stride: number; vertices: number; indices: number; ibBytes: number; meshes: Record<string, KitMesh>; [k: string]: unknown }

export class Kit {
  readonly meshes = new Map<string, KitMesh>(); /** CPU copy for the set baker; dropped after loading */ raw: { v: DataView; i: Uint16Array } | null = null;
  private constructor(readonly vb: GPUBuffer, readonly ib: GPUBuffer, readonly head: KitHeader) {}
  static async load(gpu: GPU, url: string, keep = false): Promise<Kit> {
    const b = await loadGz(url); const n = new DataView(b).getUint32(0, true); const h = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))) as KitHeader; const ibO = 4 + n, vbO = ibO + h.ibBytes;
    const k = new Kit(buffer(gpu, url + ' vb', new Uint8Array(b, vbO, h.vertices * h.stride), GPUBufferUsage.VERTEX), buffer(gpu, url + ' ib', new Uint8Array(b, ibO, h.ibBytes), GPUBufferUsage.INDEX), h);
    for (const [name, m] of Object.entries(h.meshes)) { m.name = name; m.center = [(m.lo[0] + m.hi[0]) / 2, (m.lo[1] + m.hi[1]) / 2, (m.lo[2] + m.hi[2]) / 2]; m.radius = Math.hypot(m.hi[0] - m.lo[0], m.hi[1] - m.lo[1], m.hi[2] - m.lo[2]) / 2; k.meshes.set(name, m); } if (keep) k.raw = { v: new DataView(b, vbO), i: new Uint16Array(b.slice(ibO, ibO + h.ibBytes)) }; return k;
  }
  /** a kit from arrays built at run time */
  static make(gpu: GPU, label: string, vb: Uint8Array, ib: Uint16Array, meshes: Record<string, KitMesh>): Kit { const k = new Kit(buffer(gpu, label + ' vb', vb, GPUBufferUsage.VERTEX), buffer(gpu, label + ' ib', ib, GPUBufferUsage.INDEX), { stride: 28, vertices: vb.length / 28, indices: ib.length, ibBytes: ib.byteLength, meshes }); for (const [name, m] of Object.entries(meshes)) { m.name = name; m.center = [(m.lo[0] + m.hi[0]) / 2, (m.lo[1] + m.hi[1]) / 2, (m.lo[2] + m.hi[2]) / 2]; m.radius = Math.hypot(m.hi[0] - m.lo[0], m.hi[1] - m.lo[1], m.hi[2] - m.lo[2]) / 2; k.meshes.set(name, m); } return k; }
  mesh(name: string): KitMesh { const m = this.meshes.get(name); if (!m) throw new Error('life kit: no mesh ' + name); return m; }
  destroy() { this.vb.destroy(); this.ib.destroy(); }
}
const A = (shaderLocation: number, offset: number, format: GPUVertexFormat): GPUVertexAttribute => ({ shaderLocation, offset, format });
export const RIGID_VB: GPUVertexBufferLayout = { arrayStride: 28, attributes: [A(0, 0, 'float32x3'), A(1, 12, 'snorm8x4'), A(2, 16, 'unorm16x2'), A(3, 20, 'unorm8x4'), A(4, 24, 'unorm8x4')] };
export const SKIN_VB: GPUVertexBufferLayout = { arrayStride: 36, attributes: [...(RIGID_VB.attributes as GPUVertexAttribute[]), A(5, 28, 'uint8x4'), A(6, 32, 'unorm8x4')] };

/** Vertex attributes and the shared material: vertex colour × tint mask × texture layer, resolved by a material class. */
export const KV_WGSL = /* wgsl */ `struct KV { @location(0) p: vec3f, @location(1) n: vec4f, @location(2) uv: vec2f, @location(3) c: vec4f, @location(4) m: vec4f };
`;
export const KIT_WGSL = KV_WGSL + /* wgsl */ `
struct KO { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) n: vec3f, @location(2) uv: vec2f, @location(3) c: vec4f, @location(4) m: vec4f, @location(5) cur: vec4f, @location(6) prv: vec4f, @location(7) @interpolate(flat) k: vec4f, @location(8) @interpolate(flat) tint: vec4f }; // k: class, layer, fade
fn kitOut(rel: vec3f, prevRel: vec3f, n: vec3f, v: KV, tint: vec4f) -> KO { var o: KO; o.pos = relToClip(rel); o.rel = curve(rel); o.n = n; o.uv = v.uv; o.c = vec4f(srgbToLinear(v.c.rgb), v.c.a); o.m = v.m; o.cur = relToClipNJ(rel); o.prv = prevRelToClip(prevRel); o.k = vec4f(round(v.n.w * 127.0), round(v.m.w * 255.0), tint.w, 0.0); o.tint = tint; return o; }
fn kitSurface(i: KO, front: bool, texel: vec4f) -> Surface {
  var s = surfaceDefault(); var n = normalize(i.n); let c = i32(i.k.x); s.albedo = clamp(i.c.rgb * texel.rgb * mix(vec3f(1.0), i.tint.rgb, select(i.m.z, 0.0, c == 7)), vec3f(0.012), vec3f(0.88)); s.normal = n; s.roughness = specularAA(n, clamp(i.m.x, 0.05, 1.0)); s.metallic = i.m.y; s.ao = i.c.a; s.velocity = velocityUV(i.cur, i.prv);
  switch (c) { case 1: { s.model = SM_CLOTH; s.custom = vec3f(0.14, 0.38, 0.0); } case 2: { s.model = SM_EMISSIVE; s.custom = vec3f(0.0, 0.0, 0.014); } case 3: { s.model = SM_SKIN; s.custom = vec3f(0.6, 0.0, 0.0); } case 4: { s.model = SM_CLOTH; s.custom = vec3f(0.10, 0.03, 0.0); } case 5: { s.custom = vec3f(0.5, 0.75, 0.0); } case 6: { s.custom = vec3f(0.65, 0.6, 0.0); } case 7: { // walked-on slabs, asphalt and planks: joints, stains and grain in world space, faded before they alias
    s.custom = vec3f(0.4, 0.0, 0.0); if (n.y > 0.7) { let w = F.camPos.xz + uncurve(i.rel).xz; let dx = dpdx(i.rel.xz); let dy = dpdy(i.rel.xz); let ft = sqrt(max(dot(dx, dx), dot(dy, dy))); let k = clamp(1.4 - ft * 3.0, 0.0, 1.0); let f = clamp(1.4 - ft * 22.0, 0.0, 1.0); let st = fbm2(w * 0.23, 4); let g = vnoise(w * 5.3) * 0.5 + vnoise(w * 19.0) * 0.5; var a = 1.0 + 0.20 * st + 0.10 * g * f; let kind = i.m.z * 255.0;
      if (kind < 1.5) { let q = abs(fract(vec2f(dot(w, vec2f(0.76, 0.65)), dot(w, vec2f(-0.65, 0.76))) / 4.2) - 0.5) * 4.2; a *= 1.0 - 0.45 * smoothstep(2.07, 2.095, max(q.x, q.y)) * k; } else if (kind < 2.5) { a = 1.0 + 0.32 * st + 0.22 * g * f; } else { let u = i.uv * 65.535; let pl = floor(u.x / 0.145); let e = abs(fract(u.x / 0.145) - 0.5); a *= (0.88 + 0.24 * hash11(pl)) * (1.0 - 0.6 * smoothstep(0.44, 0.49, e) * f) * (1.0 + 0.10 * vnoise(vec2f(u.x * 30.0, u.y * 2.0)) * f); a = mix(1.0, a, k); }
      s.albedo = clamp(s.albedo * a, vec3f(0.02), vec3f(0.8)); s.roughness = clamp(s.roughness - 0.18 * max(st, 0.0), 0.4, 1.0); } } default: { s.custom = vec3f(0.45, 0.0, 0.0); } }
  return s; }
`;

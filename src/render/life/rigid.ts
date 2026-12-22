// Instanced rigid props, boats, decks: CPU frustum + LOD selection over a flat item list, one storage buffer, one draw per mesh and LOD.
import type { Engine, ShadowView } from '../../engine/engine.ts';
import { buffer, group, layout } from '../../engine/gpu.ts';
import type { Quat, V3 } from '../../engine/math.ts';
import { KIT_WGSL, KV_WGSL, RIGID_VB, type Kit, type KitMesh } from './kit.ts';

export interface Item {
  kit: Kit; mesh: KitMesh; pos: V3; quat: Quat; scale: number; /** linear rgb of tintable parts */ tint: V3; visible: boolean; /** never moves: drawn into the static shadow cascades */ fixed: boolean; /** metres */ far: number;
  /** metres of idle heave for boats at their berth */ bob: number; prevPos: V3 | null; prevQuat: Quat; /** internal */ rot: Float32Array; slot: number;
}
const FL = 28; // floats per instance
const CODE = /* wgsl */ `
struct RI { a: vec4f, b: vec4f, c: vec4f, pa: vec4f, pb: vec4f, pc: vec4f, tint: vec4f }; // rows of the 3x4 matrices, camera-relative; tint.w fade
@group(2) @binding(0) var<storage, read> inst: array<RI>;
@group(2) @binding(1) var kitTex: texture_2d_array<f32>;
`;
const MAIN = KIT_WGSL + CODE + /* wgsl */ `
@vertex fn vs(v: KV, @builtin(instance_index) ii: u32) -> KO { let I = inst[ii]; let p = vec4f(v.p, 1.0); let n = v.n.xyz; return kitOut(vec3f(dot(I.a, p), dot(I.b, p), dot(I.c, p)), vec3f(dot(I.pa, p), dot(I.pb, p), dot(I.pc, p)), vec3f(dot(I.a.xyz, n), dot(I.b.xyz, n), dot(I.c.xyz, n)), v, I.tint); }
@fragment fn fs(i: KO, @builtin(front_facing) f: bool) -> GBufOut { let t = textureSample(kitTex, sRepeat, i.uv, i32(i.k.y)); if (i.k.z < ign(i.pos.xy)) { discard; } return packGBuffer(kitSurface(i, f, t)); }`;
const SHADOW = KV_WGSL + CODE + /* wgsl */ `
@vertex fn vs(v: KV, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f { let I = inst[ii]; let p = vec4f(v.p, 1.0); return relToShadow(vec3f(dot(I.a, p), dot(I.b, p), dot(I.c, p))); }`;

interface Draw { kit: Kit; m: KitMesh; lod: number; first: number; count: number }

export class Rigid {
  readonly items: Item[] = []; stats = { draws: 0, tris: 0, inst: 0 }; private pipe!: GPURenderPipeline; private sh!: GPURenderPipeline; private L!: GPUBindGroupLayout; private buf!: GPUBuffer; private g!: GPUBindGroup; private data = new Float32Array(FL * 2048); private draws: Draw[] = []; private shBuf: GPUBuffer[] = []; private shG: GPUBindGroup[] = []; private tex!: GPUTextureView;
  private P = new Float32Array(20); private slots: { kit: Kit; m: KitMesh; lod: number; n: number; at: number }[] = []; private slotOf = new Map<KitMesh, number>(); private pick = new Int32Array(4096);

  async init(e: Engine, tex: GPUTexture) {
    this.L = layout(e.gpu, 'life rigid', [{ storage: 'v' }, { tex: 'f', dim: '2d-array' }]); this.tex = tex.createView({ dimension: '2d-array' }); this.grow(e, 2048);
    [this.pipe, this.sh] = await Promise.all([e.gbufferPipeline({ label: 'life rigid', code: MAIN, layouts: [this.L], buffers: [RIGID_VB], cull: 'back' }), e.shadowPipeline({ label: 'life rigid shadow', code: SHADOW, layouts: [this.L], buffers: [RIGID_VB], cull: 'none' })]);
  }
  private grow(e: Engine, n: number) { this.buf?.destroy(); this.data = new Float32Array(FL * n); this.buf = buffer(e.gpu, 'life inst', this.data.byteLength, GPUBufferUsage.STORAGE); this.g = group(e.gpu, 'life rigid', this.L, [this.buf, this.tex]); }

  add(kit: Kit, name: string, pos: V3, quat: Quat = [0, 0, 0, 1], o: Partial<Pick<Item, 'scale' | 'tint' | 'fixed' | 'far' | 'visible' | 'bob'>> = {}): Item {
    const mesh = kit.mesh(name); if (!this.slotOf.has(mesh)) { this.slotOf.set(mesh, this.slots.length); for (let l = 0; l < 4; l++) this.slots.push({ kit, m: mesh, lod: Math.min(l, mesh.lods.length - 1), n: 0, at: 0 }); }
    const i: Item = { kit, mesh, pos, quat, scale: o.scale ?? 1, tint: o.tint ?? [0.8, 0.8, 0.8], visible: o.visible ?? true, fixed: o.fixed ?? true, far: o.far ?? 6000, bob: o.bob ?? 0, prevPos: null, prevQuat: quat, rot: new Float32Array(9), slot: this.slotOf.get(mesh)! }; Rigid.mat(quat, i.scale, i.rot, 0); this.items.push(i); return i;
  }
  private static mat(q: Quat, s: number, o: Float32Array, k: number) { const [x, y, z, w] = q; o[k] = (1 - 2 * (y * y + z * z)) * s; o[k + 1] = 2 * (x * y - z * w) * s; o[k + 2] = 2 * (x * z + y * w) * s; o[k + 3] = 2 * (x * y + z * w) * s; o[k + 4] = (1 - 2 * (x * x + z * z)) * s; o[k + 5] = 2 * (y * z - x * w) * s; o[k + 6] = 2 * (x * z - y * w) * s; o[k + 7] = 2 * (y * z + x * w) * s; o[k + 8] = (1 - 2 * (x * x + y * y)) * s; }
  static planes(e: Engine, P: Float32Array) { // camera-relative side planes, inward
    const [x, y, z, w] = e.camera.quat; const ty = Math.tan(e.camera.fovY / 2) * 1.03, tx = ty * (e.outW / e.outH); const V = [[1, 0, -tx], [-1, 0, -tx], [0, 1, -ty], [0, -1, -ty], [0, 0, -1]];
    for (let i = 0; i < 5; i++) { const v = V[i], l = 1 / Math.hypot(v[0], v[1], v[2]); const a = v[0] * l, b = v[1] * l, c = v[2] * l; const p = 2 * (y * c - z * b), q = 2 * (z * a - x * c), r = 2 * (x * b - y * a); P[i * 4] = a + w * p + y * r - z * q; P[i * 4 + 1] = b + w * q + z * p - x * r; P[i * 4 + 2] = c + w * r + x * q - y * p; }
  }
  /** choose what is visible and at which LOD, upload the matrices */
  update(e: Engine, prevCam: V3, time = 0, dt = 0) {
    const P = this.P; Rigid.planes(e, P); const [cx, cy, cz] = e.camera.pos; const px = e.renderH / (2 * Math.tan(e.camera.fovY / 2)); const n = this.items.length; if (this.pick.length < n) this.pick = new Int32Array(n * 2); if (n * FL > this.data.length) this.grow(e, n * 2); for (const s of this.slots) s.n = 0; let vis = 0;
    for (let k = 0; k < n; k++) { this.pick[k] = -1; const i = this.items[k]; if (!i.visible) continue; const m = i.mesh, R = i.rot, c = m.center; if (!i.fixed) Rigid.mat(i.quat, i.scale, R, 0);
      const x = i.pos[0] - cx + R[0] * c[0] + R[1] * c[1] + R[2] * c[2], y = i.pos[1] - cy + R[3] * c[0] + R[4] * c[1] + R[5] * c[2], z = i.pos[2] - cz + R[6] * c[0] + R[7] * c[1] + R[8] * c[2]; const r = m.radius * i.scale, d2 = x * x + y * y + z * z; const d = Math.sqrt(d2); if (d - r > i.far) continue; const yc = y - (x * x + z * z) / 12742000; const s = (r * px) / Math.max(d - r, 0.1); if (s < (i.bob ? 0.75 : 0.45)) continue; let ok = true;
      for (let q = 0; q < 20; q += 4) if (P[q] * x + P[q + 1] * yc + P[q + 2] * z < -r) { ok = false; break; } if (!ok) continue; const l = m.cut ? (s > m.cut[0] ? 0 : s > m.cut[1] ? 1 : 2) : i.mesh.o ? (s > 1700 ? 0 : 1) : s > 130 ? 0 : s > (m.lods.length > 3 ? 23 : 7) ? 1 : s > 9 ? 2 : 3; this.pick[k] = i.slot + l; this.slots[i.slot + l].n++; vis++; }
    let at = 0; for (const s of this.slots) { s.at = at; at += s.n; } const D = this.data; this.stats.inst = vis;
    for (let k = 0; k < n; k++) { const i = this.items[k]; const sl = this.pick[k]; if (sl >= 0) { const o = this.slots[sl].at++ * FL, R = i.rot; const x = i.pos[0] - cx, y = i.pos[1] - cy, z = i.pos[2] - cz; D[o] = R[0]; D[o + 1] = R[1]; D[o + 2] = R[2]; D[o + 3] = x; D[o + 4] = R[3]; D[o + 5] = R[4]; D[o + 6] = R[5]; D[o + 7] = y + (i.bob ? i.bob * Math.sin(time * 0.9 + k * 1.7) : 0); D[o + 8] = R[6]; D[o + 9] = R[7]; D[o + 10] = R[8]; D[o + 11] = z;
        if (i.fixed || !i.prevPos) { for (let q = 0; q < 12; q++) D[o + 12 + q] = D[o + q]; D[o + 15] = i.pos[0] - prevCam[0]; D[o + 19] = i.pos[1] - prevCam[1] + (i.bob ? i.bob * Math.sin((time - dt) * 0.9 + k * 1.7) : 0); D[o + 23] = i.pos[2] - prevCam[2]; }
        else { const T = TMP; Rigid.mat(i.prevQuat, i.scale, T, 0); D[o + 12] = T[0]; D[o + 13] = T[1]; D[o + 14] = T[2]; D[o + 15] = i.prevPos[0] - prevCam[0]; D[o + 16] = T[3]; D[o + 17] = T[4]; D[o + 18] = T[5]; D[o + 19] = i.prevPos[1] - prevCam[1]; D[o + 20] = T[6]; D[o + 21] = T[7]; D[o + 22] = T[8]; D[o + 23] = i.prevPos[2] - prevCam[2]; }
        const f = i.far < 1e8 ? Math.min(1, Math.max(0, (i.far - Math.hypot(x, y, z)) / (i.far * 0.12))) : 1; D[o + 24] = i.tint[0]; D[o + 25] = i.tint[1]; D[o + 26] = i.tint[2]; D[o + 27] = f >= 1 ? 2 : f; }
      if (!i.fixed) { if (!i.prevPos) i.prevPos = [0, 0, 0]; i.prevPos[0] = i.pos[0]; i.prevPos[1] = i.pos[1]; i.prevPos[2] = i.pos[2]; i.prevQuat = i.quat; } }
    this.draws.length = 0; for (const s of this.slots) if (s.n) this.draws.push({ kit: s.kit, m: s.m, lod: s.lod, first: s.at - s.n, count: s.n }); if (vis) e.gpu.queue.writeBuffer(this.buf, 0, D as BufferSource, 0, vis * FL);
  }
  gbuffer(p: GPURenderPassEncoder) {
    this.stats.draws = this.stats.tris = 0; if (!this.draws.length) return; p.setPipeline(this.pipe); p.setBindGroup(2, this.g); let kit: Kit | null = null;
    for (const d of this.draws) { if (d.kit !== kit) { kit = d.kit; p.setVertexBuffer(0, kit.vb); p.setIndexBuffer(kit.ib, 'uint16'); } const [f, c, b] = d.m.lods[d.lod]; p.drawIndexed(c, d.count, f, b, d.first); this.stats.draws++; this.stats.tris += (c / 3) * d.count; }
  }
  /** fixed items go into static cascades, moving ones into the dynamic cascades around the player */
  shadow(e: Engine, p: GPURenderPassEncoder, v: ShadowView) {
    const st = v.kind === 'static', slot = st ? v.index : 3 + v.index; const list: Item[] = []; const z = e.sunDir;
    for (const i of this.items) { if (!i.visible || i.fixed !== st || i.mesh.radius * i.scale < v.texel * 1.5) continue; const x = i.pos[0] - v.center[0], y = i.pos[1] - v.center[1], w = i.pos[2] - v.center[2]; const a = x * z[0] + y * z[1] + w * z[2]; if (x * x + y * y + w * w - a * a > (v.radius * 1.42 + i.mesh.radius * i.scale) ** 2) continue; list.push(i); }
    if (!list.length) return; list.sort((a, b) => a.slot - b.slot); const D = new Float32Array(list.length * FL); const c = e.camera.pos; list.forEach((i, k) => { const o = k * FL, R = i.rot; for (let r = 0; r < 3; r++) { D[o + r * 4] = R[r * 3]; D[o + r * 4 + 1] = R[r * 3 + 1]; D[o + r * 4 + 2] = R[r * 3 + 2]; D[o + r * 4 + 3] = i.pos[r] - c[r]; } });
    if (!this.shBuf[slot] || this.shBuf[slot].size < D.byteLength) { this.shBuf[slot]?.destroy(); this.shBuf[slot] = buffer(e.gpu, 'life shadow inst', D.byteLength * 2, GPUBufferUsage.STORAGE); this.shG[slot] = group(e.gpu, 'life shadow', this.L, [this.shBuf[slot], this.tex]); } e.gpu.queue.writeBuffer(this.shBuf[slot], 0, D);
    p.setPipeline(this.sh); p.setBindGroup(2, this.shG[slot]); let kit: Kit | null = null; for (let k = 0; k < list.length;) { let j = k; while (j < list.length && list[j].slot === list[k].slot) j++; const i = list[k]; if (i.kit !== kit) { kit = i.kit; p.setVertexBuffer(0, kit.vb); p.setIndexBuffer(kit.ib, 'uint16'); } const L = i.mesh.lods, l = Math.min(L.length - 1, v.texel < 0.06 ? 0 : v.texel < 0.3 ? 1 : 2); const [f, n, b] = L[l]; p.drawIndexed(n, j - k, f, b, k); k = j; }
  }
}
const TMP = new Float32Array(9);

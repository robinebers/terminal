// The city: extruded footprints pulled from storage buffers plus landmark meshes, culled per 512 m chunk, drawn with merged ranges.
import type { Engine, EngineModule, FrameInfo, ShadowView } from '../../engine/engine.ts';
import { buffer, group, layout } from '../../engine/gpu.ts';
import { EARTH_R, quat, v3, type V3 } from '../../engine/math.ts';
import { loadCity, RoofIndex, type CityData } from './format.ts';
import { Pyramids } from './pyramids.ts';
import { MAIN, SHADOW } from './shaders.ts';

const QUADS = 32768;                        // one shared index buffer covers this many walls per draw
const T = 0, TD = 1, L = 2, LS = 3, LD = 4; // classes, see CLASSES in format.ts
const NEAR_TO = 5300;                       // metres from the target within which every house has a simple body (tools/geo/city_giza.py)
const O_LOW = (agl: number) => agl < 260;   // only near the ground can terrain hide much
type Range = [start: number, count: number];
interface Lists { wall: Range[]; roof: Range[] }

export interface CityOptions {
  /** default data/<site>/city.bin.gz */ url?: string;
  /** draw distances in metres: full low-rise geometry, low-rise detail (parapets, plant, garden walls), tower detail, end of low-rise */ low: number; lowDetail: number; tallDetail: number; far: number; /** 0 = off, see CityData.meta.draw */ coarse?: number;
}

export class CityModule implements EngineModule {
  name = 'city'; data: CityData | null = null; private roofs: RoofIndex | null = null; pyramids: Pyramids | null = null;
  opt: CityOptions; /** last g-buffer pass */ stats = { chunks: 0, draws: 0, tris: 0, shadowTris: 0 };
  private p: Record<string, GPURenderPipeline> = {}; private g!: GPUBindGroup; private ubo!: GPUBuffer; private quadI!: GPUBuffer; private roofI!: GPUBuffer; private meshV!: GPUBuffer; private meshI!: GPUBuffer; private meshes: { start: number; count: number; lo: V3; hi: V3; near: number; far: number }[] = [];
  private lists: Lists = { wall: [], roof: [] }; private vis: Uint8Array = new Uint8Array(0); private order: Int32Array[] = [];
  constructor(private given: Partial<CityOptions> = {}) { const opt = given; this.opt = { low: 1500, lowDetail: 900, tallDetail: 2400, far: 9500, ...opt }; }

  async init(e: Engine) {
    const { gpu } = e; if (e.site.id === 'giza') this.pyramids = await Pyramids.load(e, `data/${e.site.id}/city_pyramids.bin.gz`);
    try { this.data = await loadCity(this.opt.url ?? `data/${e.site.id}/city.bin.gz`); } catch (x) { console.warn('no city for this site:', String(x)); return; }
    const d = this.data, S = GPUBufferUsage.STORAGE; const lay = layout(gpu, 'city', [{ uniform: 'vf' }, { storage: 'vf' }, { storage: 'v' }, { storage: 'v' }, { storage: 'f' }, { tex: 'f' }, { tex: 'f' }]); this.ubo = buffer(gpu, 'city u', 48, GPUBufferUsage.UNIFORM);
    this.g = group(gpu, 'city', lay, [this.ubo, buffer(gpu, 'city bld', d.bld, S), buffer(gpu, 'city walls', d.wall, S), buffer(gpu, 'city roofs', d.roofV, S), buffer(gpu, 'city styles', d.styles, S), ...(await this.sand(e, d.meta.styles.includes('sand_bank') && d.meta.site === 'giza'))]);
    const q = new Uint32Array(QUADS * 6); for (let i = 0; i < QUADS; i++) q.set([i * 4, i * 4 + 1, i * 4 + 2, i * 4, i * 4 + 2, i * 4 + 3], i * 6);
    this.quadI = buffer(gpu, 'city quads', q, GPUBufferUsage.INDEX); this.roofI = buffer(gpu, 'city roof idx', d.roofI, GPUBufferUsage.INDEX); this.meshV = buffer(gpu, 'city mesh v', d.meshV.byteLength ? d.meshV : new ArrayBuffer(24), GPUBufferUsage.VERTEX); this.meshI = buffer(gpu, 'city mesh i', d.meshI.length ? d.meshI : new Uint32Array(3), GPUBufferUsage.INDEX);
    const mv: GPUVertexBufferLayout = { arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'snorm16x2' }, { shaderLocation: 2, offset: 16, format: 'unorm16x2' }, { shaderLocation: 3, offset: 20, format: 'uint32' }] };
    const mk = (n: string, vs: string, fs: string, x = {}) => e.gbufferPipeline({ label: 'city ' + n, code: MAIN, layouts: [lay], vs, fs, ...x }).then((v) => { this.p[n] = v; }), sh = (n: string, vs: string, x = {}) => e.shadowPipeline({ label: 'city shadow ' + n, code: SHADOW, layouts: [lay], vs, cull: 'none', ...x }).then((v) => { this.p['s' + n] = v; });
    await Promise.all([mk('wall', 'vsWall', 'fsWall'), mk('roof', 'vsRoof', 'fsRoof'), mk('mesh', 'vsMesh', 'fsMesh', { buffers: [mv], cull: 'none' }), sh('wall', 'vsWall'), sh('roof', 'vsRoof'), sh('mesh', 'vsMesh', { buffers: [mv] })]);
    if (d.meta.draw) this.opt = { ...this.opt, ...d.meta.draw, ...this.given };
    let towers = 0; for (let i = 0; i < d.chunks.length; i += 20) towers += d.chunks[i + 1]; if (!towers) this.opt = { ...this.opt, low: 850, lowDetail: 520, far: 7000, ...this.given }; // villages: small houses need full geometry only close by
    this.splitMeshes(d); this.vis = new Uint8Array(d.meta.counts.chunks); this.roofs = new RoofIndex(d); d.wall = new ArrayBuffer(0); d.roofV = new ArrayBuffer(0); d.meshV = new ArrayBuffer(0); d.meshI = new Uint32Array(0); d.roofI = new Uint32Array(0); e.invalidateStaticShadows();
  }
  /** the terrain's own scanned sand (albedo + height, normal + roughness + occlusion) for drifts that must not differ from the ground beside them */
  private async sand(e: Engine, real: boolean): Promise<GPUTexture[]> {
    if (real) return Promise.all([e.tex.load('assets/ground/2_a.webp', { srgb: true }), e.tex.load('assets/ground/2_n.webp', { srgb: false })]);
    return [0, 1].map(() => e.gpu.device.createTexture({ label: 'no sand', size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING }));
  }
  /** contiguous index ranges per landmark with bounds */
  private splitMeshes(d: CityData) {
    const F = new Float32Array(d.meshV), U = new Uint32Array(d.meshV), B = new Float32Array(d.bld); let at = 0;
    for (const lm of d.meta.landmarks) {
      const lo: V3 = [1e9, 1e9, 1e9], hi: V3 = [-1e9, -1e9, -1e9]; const n = lm.tris * 3;
      for (let k = at; k < at + n; k++) { const o = d.meshI[k] * 6, b = (U[o + 5] & 0xfffff) * 8; const p = [B[b] + F[o], B[b + 2] + F[o + 1], B[b + 1] + F[o + 2]]; for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], p[a]); hi[a] = Math.max(hi[a], p[a]); } }
      if (n) this.meshes.push({ start: at, count: n, lo, hi, near: lm.near ?? 1e9, far: lm.far ?? 0 }); at += n;
    }
  }

  /** Highest building altitude (metres MSL) at a world point; -Infinity where there is none. */
  roofAt(x: number, z: number): number { return Math.max(this.roofs ? this.roofs.at(x, z) : -Infinity, this.pyramids ? this.pyramids.at(x, z) : -Infinity); }

  update(e: Engine, _f: FrameInfo) {
    this.pyramids?.update(e); if (!this.data) return; const c = e.camera.pos;
    // houses have come into or gone out of range since the wide cascade was drawn
    if (this.shadowAt && v3.dist(c, this.shadowAt) > 900) { this.shadowAt = null; e.invalidateStaticShadows(); }
    const ax = Math.round(c[0] / 64) * 64, az = Math.round(c[2] / 64) * 64;
    e.gpu.queue.writeBuffer(this.ubo, 0, new Float32Array([ax, az, 0, 0, c[0] - ax, c[2] - az, 0, c[1], this.opt.far * 0.85, this.opt.far, 0, 0])); this.lists = this.cull(e);
  }
  /** side planes of the view frustum, pointing inwards */
  private planes(e: Engine): V3[] {
    const { quat: q, fovY } = e.camera; const ty = Math.tan(fovY / 2) * 1.02, tx = ty * (e.outW / e.outH); const r = (v: V3) => quat.rotate(q, v3.norm(v)); return [r([1, 0, -tx]), r([-1, 0, -tx]), r([0, 1, -ty]), r([0, -1, -ty]), r([0, 0, -1])];
  }
  private static inside(P: V3[], c: V3, lo: ArrayLike<number>, hi: ArrayLike<number>, o = 0): boolean {
    const dx = Math.max(lo[o] - c[0], 0, c[0] - hi[o]), dz = Math.max(lo[o + 2] - c[2], 0, c[2] - hi[o + 2]); const drop = (dx * dx + dz * dz) / (2 * EARTH_R);
    for (const p of P) { const x = (p[0] > 0 ? hi[o] : lo[o]) - c[0], y = (p[1] > 0 ? hi[o + 1] : lo[o + 1]) - c[1] - (p[1] > 0 ? drop : drop * 1.3 + 2), z = (p[2] > 0 ? hi[o + 2] : lo[o + 2]) - c[2]; if (p[0] * x + p[1] * y + p[2] * z < 0) return false; } return true;
  }
  private static push(l: Range[], s: number, n: number) { if (!n) return; const k = l[l.length - 1]; if (k && k[0] + k[1] === s) k[1] += n; else l.push([s, n]); }
  /** bit per compass sector that can face the camera from somewhere in the chunk */
  private facing(i: number, c: V3): number {
    const B = this.data!.box, o = i * 6; const x = Math.max(B[o] - c[0], 0, c[0] - B[o + 3]), z = Math.max(B[o + 2] - c[2], 0, c[2] - B[o + 5]); if (Math.hypot(x, z) < 60) return 255; let m = 0;
    for (const X of [B[o], B[o + 3]]) for (const Z of [B[o + 2], B[o + 5]]) { const a = Math.atan2(c[2] - Z, c[0] - X) / (Math.PI / 4); for (let s = 0; s < 8; s++) { const d = Math.abs(((s - a + 12) % 8) - 4); if (d < 2.55) m |= 1 << s; } } return m;
  }
  private gather(pick: (i: number, cls: number) => boolean, cam?: V3): Lists {
    const C = this.data!.chunks, n = this.data!.meta.counts.chunks; const out: Lists = { wall: [], roof: [] };
    for (let k = 0; k < 5; k++) for (let i = 0; i < n; i++) { const o = (i * 5 + k) * 4; if ((C[o + 1] || C[o + 3]) && pick(i, k)) { const S = this.data!.sect; if (S && cam && k > TD) { const m = this.facing(i, cam); let a = C[o]; for (let s = 0; s < 8; s++) { const q = S[(i * 5 + k) * 8 + s]; if (m & (1 << s)) CityModule.push(out.wall, a, q); a += q; } } else CityModule.push(out.wall, C[o], C[o + 1]); CityModule.push(out.roof, C[o + 2], C[o + 3]); } } return out;
  }
  /** false where some houses of a chunk exist as far bodies only (NEAR_TO from the target outwards): such chunks show their far bodies at any distance */
  private hasNear(i: number) { const B = this.data!.box, o = i * 6; return Math.hypot(Math.max(-B[o], B[o + 3]), Math.max(-B[o + 2], B[o + 5])) < NEAR_TO; }
  /** which low-rise class stands for a chunk at distance q; the shadows must use the same answer as the picture */
  private shows(i: number, k: number, q: number): boolean {
    const O = this.opt; if (q >= O.far) return false;
    if (O.coarse) { const near = this.hasNear(i) && q < O.coarse; return k === LD ? !near : near && (k === LS || q < O.low); }
    return k === L ? q < O.low : k === LS ? q >= O.low || !this.hasFull(i) : q < O.lowDetail;
  }
  private hasFull(i: number) { return this.data!.chunks[(i * 5 + L) * 4 + 1] > 0; }
  private cull(e: Engine): Lists {
    const d = this.data!, B = d.box, c = e.camera.pos, P = this.planes(e), n = d.meta.counts.chunks; const dist = new Float32Array(n); this.stats.chunks = 0; const hi = B.subarray(3);
    for (let i = 0; i < n; i++) { const o = i * 6; this.vis[i] = CityModule.inside(P, c, B, hi, o) ? 1 : 0; this.stats.chunks += this.vis[i]; dist[i] = Math.hypot(Math.max(B[o] - c[0], 0, c[0] - B[o + 3]), Math.max(B[o + 1] - c[1], 0, c[1] - B[o + 4]), Math.max(B[o + 2] - c[2], 0, c[2] - B[o + 5])); }
    if (O_LOW(c[1] - e.groundAt(c[0], c[2]))) this.horizon(e);
    return this.gather((i, k) => this.vis[i] === 1 && (k === T || (k === TD ? dist[i] < this.opt.tallDetail : this.shows(i, k, dist[i]))), c);
  }

  private shadowAt: V3 | null = null; private hz = new Float32Array(0); private hzAt: V3 = [1e9, 0, 0];
  /** close to the ground, hills hide whole quarters: highest terrain elevation per bearing and distance against the top of each chunk */
  private horizon(e: Engine) {
    if (!e.pack) return; const c = e.camera.pos, NA = 180, D = [40, 80, 140, 220, 320, 450, 620, 850, 1150, 1500, 1950, 2500, 3200, 4100, 5300, 7000]; const nd = D.length;
    if (Math.hypot(c[0] - this.hzAt[0], c[1] - this.hzAt[1], c[2] - this.hzAt[2]) > 2) { this.hzAt = [...c] as V3; if (!this.hz.length) this.hz = new Float32Array(NA * nd); for (let a = 0; a < NA; a++) { const sx = Math.cos((a / NA) * 2 * Math.PI), sz = Math.sin((a / NA) * 2 * Math.PI); let m = -9; for (let k = 0; k < nd; k++) { m = Math.max(m, (e.groundAt(c[0] + sx * D[k], c[2] + sz * D[k]) - 1.5 - c[1]) / D[k]); this.hz[a * nd + k] = m; } } }
    const B = this.data!.box, n = this.data!.meta.counts.chunks; for (let i = 0; i < n; i++) {
      if (!this.vis[i]) continue; const o = i * 6, mx = (B[o] + B[o + 3]) / 2 - c[0], mz = (B[o + 2] + B[o + 5]) / 2 - c[2], d = Math.hypot(mx, mz), R = Math.hypot(B[o + 3] - B[o], B[o + 5] - B[o + 2]) / 2, near = d - R; if (near < 200) continue; let k = 0; while (k < nd - 1 && D[k + 1] < near) k++;
      const top = (B[o + 4] - c[1]) / (B[o + 4] > c[1] ? near : d + R), w = Math.asin(Math.min(1, R / d)), a0 = Math.atan2(mz, mx); let hidden = true; for (let a = Math.floor(((a0 - w) / (2 * Math.PI)) * NA) ; a <= Math.ceil(((a0 + w) / (2 * Math.PI)) * NA); a++) if (this.hz[(((a % NA) + NA) % NA) * nd + k] < top + 0.002) { hidden = false; break; } if (hidden) { this.vis[i] = 0; this.stats.chunks--; }
    }
  }
  private draw(p: GPURenderPassEncoder, l: Lists, pre: string): number {
    let tris = 0; p.setBindGroup(2, this.g); p.setPipeline(this.p[pre + 'wall']); p.setIndexBuffer(this.quadI, 'uint32');
    for (const [s, n] of l.wall) for (let a = 0; a < n; a += QUADS) { const m = Math.min(QUADS, n - a); p.drawIndexed(m * 6, 1, 0, (s + a) * 4); tris += m * 2; this.stats.draws++; }
    p.setPipeline(this.p[pre + 'roof']); p.setIndexBuffer(this.roofI, 'uint32'); for (const [s, n] of l.roof) { p.drawIndexed(n * 3, 1, s * 3); tris += n; this.stats.draws++; } return tris;
  }
  private drawMeshes(p: GPURenderPassEncoder, pre: string, pick: (lo: V3, hi: V3) => boolean, c: V3): number {
    let tris = 0; if (!this.meshes.length) return 0; p.setPipeline(this.p[pre + 'mesh']); p.setVertexBuffer(0, this.meshV); p.setIndexBuffer(this.meshI, 'uint32'); for (const m of this.meshes) { const q = Math.hypot(Math.max(m.lo[0] - c[0], 0, c[0] - m.hi[0]), Math.max(m.lo[1] - c[1], 0, c[1] - m.hi[1]), Math.max(m.lo[2] - c[2], 0, c[2] - m.hi[2])); if (q < m.far || q >= m.near) continue; if (pick(m.lo, m.hi)) { p.drawIndexed(m.count, 1, m.start); tris += m.count / 3; this.stats.draws++; } } return tris;
  }
  gbuffer(e: Engine, p: GPURenderPassEncoder) { this.pyramids?.gbuffer(p); if (!this.data) return; this.stats.draws = 0; const P = this.planes(e), c = e.camera.pos; this.stats.tris = this.draw(p, this.lists, '') + this.drawMeshes(p, '', (lo, hi) => CityModule.inside(P, c, lo, hi), c); }

  shadow(e: Engine, p: GPURenderPassEncoder, v: ShadowView) {
    if (v.kind !== 'static') return; this.pyramids?.shadow(e, p, v); if (!this.data) return; const z = e.sunDir, x = v3.norm(v3.cross([0, 1, 0], z)), y = v3.cross(z, x); const B = this.data.box;
    // light-space box test: everything whose shadow column crosses the cascade square
    const hit = (lo: ArrayLike<number>, hi: ArrayLike<number>, o = 0) => { for (const a of [x, y]) { let m = 0, r = 0; for (let k = 0; k < 3; k++) { m += a[k] * ((lo[o + k] + hi[o + k]) / 2 - v.center[k]); r += Math.abs(a[k]) * (hi[o + k] - lo[o + k]) / 2; } if (Math.abs(m) > v.radius + r) return false; } return true; };
    const fine = v.texel < 0.7, detail = v.texel < 0.2; const hi = B.subarray(3); const n = this.data.meta.counts.chunks; const ok = new Uint8Array(n); for (let i = 0; i < n; i++) ok[i] = hit(B, hi, i * 6) ? 1 : 0;
    // a chunk casts a shadow only where it is drawn: same limit, same distance, measured from the camera (the vertex shader shrinks both over the last 15 %)
    const c = e.camera.pos, O = this.opt; if (v.index === 2) this.shadowAt = [...c] as V3; const q = (i: number) => { const o = i * 6; return Math.hypot(Math.max(B[o] - c[0], 0, c[0] - B[o + 3]), Math.max(B[o + 1] - c[1], 0, c[1] - B[o + 4]), Math.max(B[o + 2] - c[2], 0, c[2] - B[o + 5])); };
    const l = this.gather((i, k) => { if (ok[i] !== 1) return false; if (k === T) return true; if (k === TD) return fine; const d = q(i); if (O.coarse) return this.shows(i, k, d); if (d >= O.far) return false; return k === L ? fine : k === LS ? !fine || !this.hasFull(i) : detail; }); this.stats.shadowTris = this.draw(p, l, 's') + this.drawMeshes(p, 's', (a, b) => hit(a, b), e.camera.pos);
  }
  destroy() { this.data = null; this.roofs = null; this.pyramids = null; }
}

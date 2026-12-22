// Terrain + inland/sea water: continuous-LOD height mesh over the geodata clipmap, shaded into the G-buffer.
import type { Engine, EngineModule, FrameInfo, ShadowView } from '../../engine/engine.ts';
import { buffer, fullscreenPipeline, group, layout, mipCount, Struct, texture } from '../../engine/gpu.ts';
import { FRAME_WGSL } from '../../engine/wgsl.ts';
import { clamp, rng, type V3 } from '../../engine/math.ts';
import { COVER_FS, TERRAIN_FS, TERRAIN_VS } from './shader.ts';

const N = 64; // cells per patch side
const MIN_SIZE = 16; // smallest patch, m (0.25 m vertex spacing)
const LODS = 16;
const MAX = 1400;
const COVER = 2048, COVER_LEVELS = 4; // plant shade map, texels and clipmap levels

export const TerrainUniforms = new Struct('TerrainU', {
  sea: 'f32', range: 'f32', detail: 'f32', snowy: 'f32', // sea level (or -1e5), LOD range factor, detail strength, -
  deep: 'vec3f', turbidity: 'f32', // open-water body colour
  rockTint: 'vec3f', strata: 'f32', // cliff colour multiplier, strata strength
  shadowTint: 'vec3f', shadowLift: 'f32', // how to undo shadows baked into the imagery
  wall: 'vec3f', wallMix: 'f32', macroK: 'f32', cover: 'f32', town: 'f32', townFrom: 'f32', sand: 'vec3f', sandMix: 'f32', inset: 'array<vec4f,4>', /* centre x, z, half size, used */ // bare rock of faces too steep for the top-down imagery to show
  waveAmp: 'f32', waveDir: 'f32', pavedLayer: 'f32', cliffLayer: 'f32',
});
export interface TerrainLook { sea?: number; deep: V3; turbidity: number; rockTint: V3; strata: number; shadowTint: V3; shadowLift: number; waves: number; detail: number; cliffLayer: number; wall: V3; wallMix: number; /** strength of the distance-scaled rock relief on slopes */ macro: number; /** detail layer for built surfaces: 8 asphalt, 4 packed dirt and stones */ pavedLayer: number; /** height (m) of the low plants the photograph shows as dark dots; they get a sunlit side and a shadow far beyond the reach of the 3D plants. 0 = off */ cover: number; /** contrast of those dots relative to the canyon's */ coverGain: number; /** wall light of built-up ground beyond the drawn houses, 0-1, and the distance (m) where it is fully there */ town: number; townFrom: number; /** mean colour (linear) of bare desert ground and how far patchy colours in the photograph are pulled toward it */ sand: V3; sandMix: number }
const LOOK: Record<string, Partial<TerrainLook>> = {
  palm: { sea: 0, deep: [0.006, 0.034, 0.046], turbidity: 0.25, waves: 0.95, shadowLift: 2.6, town: 0.7, townFrom: 11000 },
  alps: { deep: [0.03, 0.12, 0.13], turbidity: 0.6, rockTint: [1.02, 1.0, 0.97], cliffLayer: 6, wall: [0.36, 0.335, 0.285], wallMix: 0.92, macro: 0.55 },
  canyon: { deep: [0.16, 0.1, 0.055], turbidity: 1, rockTint: [1, 1, 1], strata: 1, cliffLayer: 5, pavedLayer: 4, macro: 0.7, cover: 0.9 },
  everest: { deep: [0.04, 0.13, 0.14], turbidity: 0.7, rockTint: [1, 1, 1], cliffLayer: 6, pavedLayer: 4, wall: [0.2, 0.175, 0.145], wallMix: 0.6, macro: 1 },
  giza: { deep: [0.045, 0.06, 0.04], turbidity: 1, waves: 0.5, rockTint: [1.02, 1, 0.96], cliffLayer: 6, shadowTint: [1.08, 1, 0.9], shadowLift: 2, town: 0.9, townFrom: 9000 },
};

interface Bounds { min: Float32Array[]; max: Float32Array[] }

export class TerrainModule implements EngineModule {
  name = 'terrain'; gbufferOrder = 10;
  look: TerrainLook = { deep: [0.01, 0.05, 0.06], turbidity: 0.4, rockTint: [1, 1, 1], strata: 0, shadowTint: [1.12, 1, 0.86], shadowLift: 2.2, waves: 1, detail: 1, cliffLayer: 6, pavedLayer: 8, wall: [0.3, 0.28, 0.25], wallMix: 0, macro: 0, cover: 0, coverGain: 1, town: 0, townFrom: 9000, sand: [0.41, 0.293, 0.157], sandMix: 0 };
  patches = 0;
  private pipe!: GPURenderPipeline; private shadowPipe!: GPURenderPipeline; private ib!: GPUBuffer; private inst!: GPUBuffer; private shInst!: GPUBuffer; private u!: GPUBuffer; private gMain!: GPUBindGroup; private gSh!: GPUBindGroup; private gTex!: GPUBindGroup; private cover!: GPUTexture; private coverDue = false;
  private data = new Float32Array(MAX * 4); private shData = new Float32Array(3 * 256 * 4); private shCount = [0, 0, 0]; private bounds: Bounds[] = []; private planes = new Float64Array(20); private readonly K = 2.6;

  async init(e: Engine) {
    if (!e.pack) return;
    const { gpu } = e; Object.assign(this.look, LOOK[e.site.id] ?? {}); this.buildBounds(e);
    const L = layout(gpu, 'terrain patches', [{ storage: 'v' }, { uniform: 'vf' }]); const T = layout(gpu, 'terrain detail', [{ tex: 'f', dim: '2d-array' }, { tex: 'f', dim: '2d-array' }, { tex: 'f' }, { tex: 'f' }, { tex: 'f', dim: '2d-array' }]);
    const idx = new Uint16Array(N * N * 6); let k = 0; const at = (x: number, y: number) => y * (N + 1) + x;
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const f = (x + y) & 1; const a = at(x, y), b = at(x, y + 1), c = at(x + 1, y), d = at(x + 1, y + 1); idx.set(f ? [a, b, c, c, b, d] : [a, b, d, a, d, c], k); k += 6; }
    this.ib = buffer(gpu, 'terrain idx', idx, GPUBufferUsage.INDEX); this.inst = buffer(gpu, 'terrain patches', this.data.byteLength, GPUBufferUsage.STORAGE); this.shInst = buffer(gpu, 'terrain shadow patches', this.shData.byteLength, GPUBufferUsage.STORAGE); this.u = buffer(gpu, 'terrain u', TerrainUniforms.size, GPUBufferUsage.UNIFORM);
    this.gMain = group(gpu, 'terrain', L, [this.inst, this.u]); this.gSh = group(gpu, 'terrain sh', L, [this.shInst, this.u]);
    this.coverDue = this.look.cover > 0; this.cover = this.coverDue ? texture(gpu, 'plant shade', COVER, COVER, 'rg8unorm', { layers: COVER_LEVELS, mips: mipCount(COVER) }) : texture(gpu, 'no plant shade', 1, 1, 'rg8unorm', { layers: 2 });
    const K = this.look; const used = new Set([0, 2, 4, K.pavedLayer, K.cliffLayer, ...(K.macro ? [6] : []), ...(e.site.snow ? [7] : [])]); // what fs() samples; the other layers of the set are not downloaded
    const layers = (k: string) => Array.from({ length: 10 }, (_, i) => (used.has(i) ? `assets/ground/${i}_${k}.webp` : '')); const [alb, nrm, wat] = await Promise.all([e.tex.loadArray(layers('a'), { srgb: true }), e.tex.loadArray(layers('n')), this.waterTexture(e)]);
    this.gTex = group(gpu, 'terrain tex', T, [alb.createView({ dimension: '2d-array' }), nrm.createView({ dimension: '2d-array' }), wat, this.noiseTexture(e), this.cover.createView({ dimension: '2d-array' })]);
    const U = TerrainUniforms.wgsl;
    [this.pipe, this.shadowPipe] = await Promise.all([
      e.gbufferPipeline({ label: 'terrain', code: U + TERRAIN_VS + TERRAIN_FS, layouts: [L, T] }),
      e.shadowPipeline({ label: 'terrain shadow', code: U + TERRAIN_VS.replace(/\/\/MAIN[\s\S]*$/, '') + '@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f { return relToShadow(patchVertex(vi, ii, false).rel); }', layouts: [L], cull: 'none', depthBias: -2, depthBiasSlope: -2 }),
    ]);
  }

  /** Tileable sea-surface slopes from a wind-sea spectrum (rg = slope, b = height, a = foam mask), synthesised once on the CPU. */
  private async waterTexture(e: Engine): Promise<GPUTexture> {
    const S = 256; const re = new Float32Array(S * S), sx = new Float32Array(S * S), sz = new Float32Array(S * S); let seed = 7; const r = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    const waves: number[][] = []; for (let i = 0; i < 90; i++) { const k = 2 + Math.floor(Math.pow(r(), 1.7) * 46); const a = (r() - 0.5) * 2.5 * (0.6 + r()); const kx = Math.round(k * Math.cos(a)), kz = Math.round(k * Math.sin(a)); const kk = Math.hypot(kx, kz) || 1; waves.push([kx, kz, r() * 6.283, Math.pow(kk, -1.55) * (0.5 + r()) * Math.pow(Math.max(Math.cos(a), 0.05), 1.2)]); }
    const T = (2 * Math.PI) / S; const cs = (n: number) => { const c = new Float32Array(S * 2); for (let i = 0; i < S; i++) { c[i * 2] = Math.cos(n * i * T); c[i * 2 + 1] = Math.sin(n * i * T); } return c; };
    for (const [kx, kz, ph, amp] of waves) { const X = cs(kx), Z = cs(kz), cp = Math.cos(ph), sp = Math.sin(ph); for (let y = 0; y < S; y++) { const zc = Z[y * 2] * cp - Z[y * 2 + 1] * sp, zs = Z[y * 2 + 1] * cp + Z[y * 2] * sp; for (let x = 0; x < S; x++) { const c = X[x * 2] * zc - X[x * 2 + 1] * zs, s = X[x * 2 + 1] * zc + X[x * 2] * zs; const i = y * S + x; re[i] += amp * c; sx[i] -= amp * kx * s; sz[i] -= amp * kz * s; } } }
    let v = 0; for (let i = 0; i < S * S; i++) v += sx[i] * sx[i] + sz[i] * sz[i]; const g = 1 / Math.sqrt(v / (2 * S * S)); const px = new Uint8Array(S * S * 4); const q = (x: number) => clamp(Math.round(127.5 + x * 36), 0, 255); let hm = 0; for (const h of re) hm = Math.max(hm, Math.abs(h));
    for (let i = 0; i < S * S; i++) px.set([q(sx[i] * g), q(sz[i] * g), clamp(Math.round(127.5 + (re[i] / hm) * 127), 0, 255), 255], i * 4); // slopes normalised to unit rms per axis, stored / 3.54
    const t = e.tex.tempRGBA(S, S, true); e.gpu.queue.writeTexture({ texture: t }, px, { bytesPerRow: S * 4 }, [S, S]); e.tex.genMips(t); return t;
  }

  /** 512² tiling fractal noise: r, g = independent 6-octave fields with 8 cells per tile, b = 4 octaves from 32 cells. */
  private noiseTexture(e: Engine): GPUTexture {
    const S = 512; const out = [0, 1, 2].map(() => new Float32Array(S * S)); const r = rng(4711);
    const add = (f: Float32Array, cells: number, amp: number) => {
      const g = Float32Array.from({ length: cells * cells }, () => r() * 2 - 1); const c = S / cells; const w = Float32Array.from({ length: c }, (_, i) => { const t = i / c; return t * t * t * (t * (t * 6 - 15) + 10); });
      for (let y = 0; y < S; y++) { const j = (y / c) | 0, v = w[y % c], j1 = (j + 1) % cells; for (let x = 0; x < S; x++) { const i = (x / c) | 0, u = w[x % c], i1 = (i + 1) % cells; const a = g[j * cells + i], b = g[j * cells + i1], p = g[j1 * cells + i], q = g[j1 * cells + i1]; f[y * S + x] += amp * (a + (b - a) * u + (p - a + (a - b - p + q) * u) * v); } }
    };
    for (let k = 0, a = 1; k < 6; k++, a *= 0.5) { add(out[0], 8 << k, a); add(out[1], 8 << k, a); } for (let k = 0, a = 1; k < 4; k++, a *= 0.5) add(out[2], 32 << k, a);
    const px = new Uint8Array(S * S * 4); out.forEach((f, c) => { let v = 0; for (const x of f) v += x * x; const g = 0.17 / Math.sqrt(v / f.length); for (let i = 0; i < f.length; i++) px[i * 4 + c] = clamp(Math.round((0.5 + f[i] * g) * 255), 0, 255); }); for (let i = 3; i < px.length; i += 4) px[i] = 255;
    const t = e.tex.tempRGBA(S, S, true); e.gpu.queue.writeTexture({ texture: t }, px, { bytesPerRow: S * 4 }, [S, S]); e.tex.genMips(t); return t;
  }

  private buildBounds(e: Engine) {
    const p = e.pack!; const half0 = p.half0;
    for (let l = 0; l < p.n; l++) {
      const G = 64, half = half0 * 2 ** l, min = [new Float32Array(G * G).fill(1e9)], max = [new Float32Array(G * G).fill(-1e9)]; const S = 8; // 8x8 probes per cell of a 2048 grid cell of 32 texels, plus slack
      for (let j = 0; j < G * S; j++) for (let i = 0; i < G * S; i++) { const h = p.heightAtLevel(l, -half + ((i + 0.5) / (G * S)) * 2 * half, -half + ((j + 0.5) / (G * S)) * 2 * half); const o = ((j / S) | 0) * G + ((i / S) | 0); if (h < min[0][o]) min[0][o] = h; if (h > max[0][o]) max[0][o] = h; }
      for (let g = G / 2; g >= 1; g /= 2) { const a = new Float32Array(g * g), b = new Float32Array(g * g), pm = min[min.length - 1], px = max[max.length - 1]; for (let j = 0; j < g; j++) for (let i = 0; i < g; i++) { const o = [0, 1, g * 2, g * 2 + 1].map((d) => (j * 2) * g * 2 + i * 2 + d); a[j * g + i] = Math.min(...o.map((k) => pm[k])); b[j * g + i] = Math.max(...o.map((k) => px[k])); } min.push(a); max.push(b); }
      this.bounds.push({ min, max });
    }
  }
  private range(e: Engine, x: number, z: number, s: number): [number, number] {
    const p = e.pack!; const m = Math.max(Math.abs(x), Math.abs(z), Math.abs(x + s), Math.abs(z + s)); const l = clamp(Math.ceil(Math.log2(m / (p.half0 * 0.999))), 0, p.n - 1); const half = p.half0 * 2 ** l; const b = this.bounds[l];
    let g = 64, k = 0; while (g > 1 && (s / (2 * half)) * g > 2) { g /= 2; k++; } const c = (v: number) => clamp(Math.floor(((v + half) / (2 * half)) * g), 0, g - 1); let lo = 1e9, hi = -1e9;
    for (let j = c(z); j <= c(z + s - 1e-3); j++) for (let i = c(x); i <= c(x + s - 1e-3); i++) { lo = Math.min(lo, b.min[k][j * g + i]); hi = Math.max(hi, b.max[k][j * g + i]); } const pad = 1 + s * 0.03; const sea = this.look.sea; if (sea !== undefined) { lo = Math.max(lo, sea); hi = Math.max(hi, sea); } return [lo - pad, hi + pad];
  }

  update(e: Engine, _f: FrameInfo) {
    if (!e.pack) return; const c = e.camera, cam = c.pos; const L = this.look;
    TerrainUniforms.set('sea', L.sea ?? -1e5).set('range', this.K).set('detail', L.detail).set('deep', L.deep).set('turbidity', L.turbidity).set('rockTint', L.rockTint).set('strata', L.strata).set('shadowTint', L.shadowTint).set('shadowLift', L.shadowLift).set('waveAmp', L.waves).set('waveDir', Math.atan2(e.site.wind[0] ? -Math.cos(((e.site.wind[0].from + 180) * Math.PI) / 180) : 0, e.site.wind[0] ? Math.sin(((e.site.wind[0].from + 180) * Math.PI) / 180) : 1)).set('pavedLayer', L.pavedLayer).set('wall', L.wall).set('wallMix', L.wallMix).set('macroK', L.macro).set('cover', this.coverDue ? 0 : L.cover).set('town', L.town).set('townFrom', L.townFrom).set('sand', L.sand.map((v) => v / (0.2126 * L.sand[0] + 0.7152 * L.sand[1] + 0.0722 * L.sand[2])) as V3).set('sandMix', L.sandMix).set('inset', [0, 1, 2, 3].flatMap((k) => { const q = e.pack!.json.insets?.[k]; return q ? [q.cx, q.cz, q.half, 1] : [0, 0, 1, 0]; })).set('cliffLayer', L.cliffLayer);
    e.gpu.queue.writeBuffer(this.u, 0, TerrainUniforms.data);
    // frustum side planes in camera-relative space (normals point inside)
    const q = c.quat; const ax = (v: V3): V3 => { const [x, y, z, w] = q; const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]); return [v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx]; };
    const ty = Math.tan(c.fovY / 2) * 1.04, tx = ty * (e.outW / e.outH); const norm = (v: V3): V3 => { const l = Math.hypot(...v); return [v[0] / l, v[1] / l, v[2] / l]; };
    [norm([1, 0, -tx]), norm([-1, 0, -tx]), norm([0, 1, -ty]), norm([0, -1, -ty]), [0, 0, -1] as V3].forEach((v, i) => this.planes.set(ax(v), i * 4));
    this.patches = 0; const root = MIN_SIZE * 2 ** (LODS - 1); this.visit(e, -root / 2, -root / 2, root, LODS - 1, cam); e.gpu.queue.writeBuffer(this.inst, 0, this.data as BufferSource, 0, Math.max(4, this.patches * 4));
  }
  private visit(e: Engine, x: number, z: number, s: number, lod: number, cam: V3) {
    const half = MIN_SIZE * 2 ** (LODS - 2); if (x >= half || z >= half || x + s <= -half || z + s <= -half) return;
    const [lo, hi] = this.range(e, x, z, s); const x0 = x - cam[0], z0 = z - cam[2], x1 = x0 + s, z1 = z0 + s; const dx = Math.max(x0, -x1, 0), dz = Math.max(z0, -z1, 0); const far = Math.hypot(Math.max(Math.abs(x0), Math.abs(x1)), Math.max(Math.abs(z0), Math.abs(z1))); const drop = (d: number) => (d * d) / 12742000;
    const y0 = lo - cam[1] - drop(far), y1 = hi - cam[1] - drop(Math.hypot(dx, dz)); const P = this.planes;
    for (let i = 0; i < 5; i++) { const a = P[i * 4], b = P[i * 4 + 1], d = P[i * 4 + 2]; if (a * (a > 0 ? x1 : x0) + b * (b > 0 ? y1 : y0) + d * (d > 0 ? z1 : z0) < 0) return; }
    const dy = Math.max(lo - cam[1], cam[1] - hi, 0); const dist = Math.hypot(dx, dy, dz);
    if (lod === 0 || dist > this.K * (s / 2)) { if (this.patches < MAX) { this.data.set([x0, z0, s, lod], this.patches * 4); this.patches++; } return; }
    const h = s / 2; this.visit(e, x, z, h, lod - 1, cam); this.visit(e, x + h, z, h, lod - 1, cam); this.visit(e, x, z + h, h, lod - 1, cam); this.visit(e, x + h, z + h, h, lod - 1, cam);
  }

  /** Once, at the first frame: shade of the low plants in the imagery for the sun of this jump. */
  compute(e: Engine) { if (this.coverDue) { this.coverDue = false; void this.bakeCover(e); } }
  private async bakeCover(e: Engine) {
    const { gpu } = e; const L = this.look, keep = L.cover; L.cover = 0; const lay = layout(gpu, 'plant shade', [{ uniform: 'f' }]); const pipe = await fullscreenPipeline(gpu, 'plant shade', [e.layouts.frame, lay], FRAME_WGSL + COVER_FS, 'rg8unorm');
    const lo = [0.10, 0.07, 0.045, 0.03], hi = [0.27, 0.19, 0.13, 0.09];
    for (let l = 0; l < COVER_LEVELS; l++) {
      const u = buffer(gpu, 'plant shade u', new Float32Array([l, keep, lo[l] * L.coverGain, hi[l] * L.coverGain]), GPUBufferUsage.UNIFORM); const enc = gpu.device.createCommandEncoder();
      const p = enc.beginRenderPass({ colorAttachments: [{ view: this.cover.createView({ dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 }), loadOp: 'clear', storeOp: 'store' }] }); p.setPipeline(pipe); p.setBindGroup(0, e.groups.frame); p.setBindGroup(1, group(gpu, 'plant shade', lay, [u])); p.draw(3); p.end(); gpu.queue.submit([enc.finish()]);
    }
    e.tex.genMips(this.cover, false, COVER_LEVELS); L.cover = keep;
  }

  gbuffer(_: Engine, p: GPURenderPassEncoder) {
    if (!this.patches) return; p.setPipeline(this.pipe); p.setBindGroup(2, this.gMain); p.setBindGroup(3, this.gTex); p.setIndexBuffer(this.ib, 'uint16'); p.drawIndexed(N * N * 6, this.patches);
  }
  shadow(e: Engine, p: GPURenderPassEncoder, v: ShadowView) {
    if (v.kind !== 'static' || !e.pack) return; const s = MIN_SIZE * 2 ** Math.max(0, Math.round(Math.log2(v.radius / 2.6 / MIN_SIZE))); const o = v.index * 256; let n = 0; const cx = Math.floor(v.center[0] / s), cz = Math.floor(v.center[2] / s); const lod = Math.log2(s / MIN_SIZE); const R = Math.ceil((v.radius * 1.5) / s);
    for (let j = -R; j <= R && n < 256; j++) for (let i = -R; i <= R && n < 256; i++) { this.shData.set([(cx + i) * s - e.camera.pos[0], (cz + j) * s - e.camera.pos[2], s, lod], (o + n) * 4); n++; }
    this.shCount[v.index] = n; e.gpu.queue.writeBuffer(this.shInst, o * 16, this.shData as BufferSource, o * 4, n * 4); p.setPipeline(this.shadowPipe); p.setBindGroup(2, this.gSh); p.setIndexBuffer(this.ib, 'uint16'); p.drawIndexed(N * N * 6, n, 0, 0, o);
  }
}

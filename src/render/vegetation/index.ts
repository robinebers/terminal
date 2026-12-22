// All plant life: trees and shrubs (hero mesh, mid mesh, baked hemi-octahedral impostors; patches of 64 plants are culled and listed on the CPU, which costs
// less than a culling pass plus the browser's validation of indirect draws), shadow proxies, and near grass.
import type { Engine, EngineModule, FrameInfo, ShadowView } from '../../engine/engine.ts';
import { buffer, computePipeline, FULLSCREEN_VS, group, layout, mipCount, shader, texture } from '../../engine/gpu.ts';
import { clamp, quat, v3, type V3 } from '../../engine/math.ts';
import { FRAME_WGSL } from '../../engine/wgsl.ts';
import { loadMeshes, loadPlacement, type PlantMeshes } from './assets.ts';
import { Grass } from './grass.ts';
import { Pebbles } from './pebbles.ts';
import { Rocks } from './rocks.ts';
import { BAKE, CHUNK, COMMON, CULL_SHADOW, FRAMES, IMPOSTOR, IMPOSTOR_FAR, MESH, REDUCE, SHADOW_CARD, SHADOW_MESH, SHADOW_SOLID, SNOW } from './shaders.ts';

const ATLAS = 1024, LIST_CAP = 262144, SHADOW_CAPS = [20480, 40960, 122880] /* cards per cascade */, SH_HERO = 512, SH_MID = 1536;
/** how much snow and wind each plant group takes */
const TRAITS: Record<string, [snow: number, wind: number]> = { spruce: [1, 0.6], fir: [1, 0.6], larch: [0.7, 0.8], date: [0, 1.5], wash: [0, 1.4], hedge: [0, 0.5], juniper: [0.7, 0.5], agave: [0, 0.05], pricklypear: [0, 0], bunchgrass: [0, 2], blackbrush: [0, 1] };
/** small plants and how far they reach compared with a 1 m bush; they thin out by distance, not by size on screen */
const SHRUB: Record<string, Record<string, number>> = { canyon: { blackbrush: 1, sage: 1, bunchgrass: 0.5, agave: 0.6, pricklypear: 0.5 }, everest: { juniper: 1, dwarfshrub: 0.8 }, giza: { drytuft: 0.5, saltbush: 0.8 }, alps: { dock: 0.32, thistle: 0.32 } };
/** plants with crowns of many small cards: impostors at twice the resolution, dithered coverage */
const HI = new Set(['broadleaf', 'bush', 'cottonwood', 'ficus', 'casuarina', 'round', 'birch']);
/** distance at which the mid mesh hands over to the impostor; the finer impostors take over sooner */
const midReach = (group: string, s: number) => (s < 1.3 ? 36 + 9 * s : HI.has(group) ? 16 + 3.4 * s : 14 + 6.2 * s);
/** impostors nearer than this write the depth of the crown surface, m */ const DEPTH_REACH = 260;
const VERTEX: GPUVertexBufferLayout[] = [{ arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: 'float16x4' }, { shaderLocation: 1, offset: 8, format: 'snorm8x4' }, { shaderLocation: 2, offset: 12, format: 'float16x2' }, { shaderLocation: 3, offset: 16, format: 'unorm8x4' }, { shaderLocation: 4, offset: 20, format: 'uint32' }] }];
const hash = (x: number, z: number, k: number) => { let h = Math.imul(Math.round(x * 20) | 0, 374761393) ^ Math.imul(Math.round(z * 20) | 0, 668265263) ^ Math.imul(k, 1274126177); h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; };

export class VegetationModule implements EngineModule {
  name = 'vegetation'; /** dev: skip all work */ hidden = false; /** dev: scales range and thinning */ tune = { end: 1, thin: 1 }; /** dev: 1 meshes, 2 impostors, 4 grass */ parts = 7; grass = new Grass(); rocks = new Rocks(); pebbles = new Pebbles(); /** plants loaded */ count = 0; /** 64-plant patches sent to the GPU this frame */ visibleChunks = 0;
  /** dev: ignore the placement file and stand every variant in a row north of (x, z) */ lineup: { x: number; z: number } | null = null;
  private M!: PlantMeshes; private ready = false; private trees!: GPUBuffer; private vars!: GPUBuffer; private vb!: GPUBuffer; private ib!: GPUBuffer; private vis!: GPUBuffer; private vu!: GPUBuffer; private shVis!: GPUBuffer; private list!: Uint32Array; private lodD!: Float32Array; private meshIds!: number[][]; private draws: { b: number; first: number; n: number }[] = []; private impFirst = 0; private impN = 0; private impNear = 0; private pImpFar!: GPURenderPipeline; private chunkIds!: Uint32Array; private chunks!: Float32Array; private chunkSize!: Float32Array; private near!: Float32Array; /** per patch: largest shrub range factor, 1 if it also holds trees */ private chunkShrub!: Float32Array; private chunkTree!: Uint8Array; private chunkMask!: Uint32Array; private chunkMid!: Float32Array; private nChunks = 0; private td!: Float32Array; private tv!: Uint32Array;
  private pMesh!: GPURenderPipeline[]; private pImp!: GPURenderPipeline; private pSh!: GPURenderPipeline; private pCard!: GPURenderPipeline; private g2!: GPUBindGroup; private gVis!: GPUBindGroup; private planes = new Float64Array(20); private tex: GPUTexture[] = []; private shIds!: Uint32Array; private shChunks!: GPUBuffer; private shArgs!: GPUBuffer; private shInit!: Uint32Array; private shU: GPUBuffer[] = []; private gShCull: GPUBindGroup[] = []; private gShDraw: GPUBindGroup[] = []; private pShCull!: GPUComputePipeline; private shN = [0, 0, 0]; private shMask = 0;

  async init(e: Engine) {
    if (!e.pack) return; const { gpu } = e; const id = e.site.id; const grass = Promise.all([this.grass.init(e), this.rocks.init(e), this.pebbles.init(e)]); let M: PlantMeshes, P;
    try { [M, P] = await Promise.all([loadMeshes(id), loadPlacement(id)]); } catch (x) { console.warn('vegetation: no plants for', id, String(x)); await grass; return; }
    this.M = M; const nV = M.variants.length; const LU = this.lineup; if (LU) { let x = 0; const xs = M.variants.map((v) => { const a = x + v.r; x = a + v.r + 0.4; return a; }); P = { count: nV, tall: nV, groups: [], x: new Float32Array(xs.map((a) => LU.x + a - x / 2)), z: new Float32Array(nV).fill(LU.z), h: new Uint16Array(M.variants.map((v) => v.h * 100)), r: new Uint16Array(M.variants.map((v) => v.r90 * 100)), g: new Uint8Array(nV) }; } const ST = GPUBufferUsage.STORAGE, q = M.layers; const arr = { dimension: '2d-array' as const };
    const [lA, lN] = await Promise.all([e.tex.loadArray(q.map((n) => `assets/vegetation/${n}_a.webp`), { srgb: true }), e.tex.loadArray(q.map((n) => `assets/vegetation/${n}_n.webp`))]); this.tex.push(lA, lN);
    // ---- instances
    const n = (this.count = P.count); const T = new Float32Array(n * 8), TU = new Uint32Array(T.buffer); this.td = T; this.tv = TU; const byG = P.groups.map((g: string) => M.variants.map((v, i) => (v.group === g ? i : -1)).filter((i) => i >= 0)); this.nChunks = Math.ceil(n / CHUNK); this.chunks = new Float32Array(this.nChunks * 4); this.chunkSize = new Float32Array(this.nChunks); this.chunkMask = new Uint32Array(this.nChunks); this.chunkShrub = new Float32Array(this.nChunks); this.chunkTree = new Uint8Array(this.nChunks); const sf = M.variants.map((v) => SHRUB[id]?.[v.group] ?? 0); this.chunkMid = new Float32Array(this.nChunks);
    for (let i = 0; i < n; i++) {
      const x = P.x[i], z = P.z[i], h = P.h[i] / 100, r = P.r[i] / 100; const set = byG[P.g[i]]; const v = LU ? i : set[Math.floor(hash(x, z, 1) * set.length)]; const D = M.variants[v]; const sy = h / D.h; const o = i * 8;
      T[o] = x; T[o + 1] = e.pack.heightAt(x, z) - 0.03 - 0.012 * h; T[o + 2] = z; T[o + 3] = hash(x, z, 2) * 6.2832; T[o + 4] = sy; T[o + 5] = clamp(r / D.r90, sy * 0.6, sy * 1.55); TU[o + 6] = v; T[o + 7] = hash(x, z, 3);
    }
    // thinning rank: inside each patch the plants are sorted by their random number, so a thinned patch is simply its first k plants
    { const tmp = new Float32Array(CHUNK * 8); for (let c = 0; c < this.nChunks; c++) { const a = c * CHUNK, m = Math.min(n, a + CHUNK) - a; const o = Array.from({ length: m }, (_, i) => i).sort((x, y) => T[(a + x) * 8 + 7] - T[(a + y) * 8 + 7]); o.forEach((k, i) => { tmp.set(T.subarray((a + k) * 8, (a + k) * 8 + 8), i * 8); tmp[i * 8 + 7] = (i + T[(a + k) * 8 + 7]) / m; }); T.set(tmp.subarray(0, m * 8), a * 8); } }
    for (let c = 0; c < this.nChunks; c++) {
      const a = c * CHUNK, b = Math.min(n, a + CHUNK); const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; let hm = 0; for (let i = a; i < b; i++) { const o = i * 8, D = M.variants[TU[o + 6]], h = D.h * T[o + 4], r = D.r * T[o + 5]; hm = Math.max(hm, h, r * 2); this.chunkMask[c] |= 1 << TU[o + 6]; { const s = sf[TU[o + 6]]; if (s > 0) this.chunkShrub[c] = Math.max(this.chunkShrub[c], s); else this.chunkTree[c] = 1; } { const s = Math.max(D.h, D.r * 1.6); this.chunkMid[c] = Math.max(this.chunkMid[c], midReach(D.group, s) * T[o + 4]); } for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], T[o + k] - (k === 1 ? 0 : r)); hi[k] = Math.max(hi[k], T[o + k] + (k === 1 ? h : r)); } }
      this.chunks.set([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2], c * 4); this.chunkSize[c] = hm;
    }
    this.trees = buffer(gpu, 'veg trees', T, ST); const V = new Float32Array(nV * 28), solid = id !== 'palm' && id !== 'giza'; M.variants.forEach((v, i) => { const [sn, wi] = TRAITS[v.group] ?? [0.3, 1]; const s = Math.max(v.h, v.r * 1.6); V.set([...v.tint, sn, ...v.trans, wi, v.h, v.r, id === 'alps' ? (v.group === 'larch' ? 2 : v.group === 'broadleaf' || v.group === 'bush' ? 1 : 0) : 0, HI.has(v.group) ? M.variants.slice(0, i).filter((o) => HI.has(o.group)).length + 1 : 0, s < 1.3 ? 17 + 4 * s : 8 + 1.7 * s, midReach(v.group, s), 70 + 250 * s, SHRUB[id]?.[v.group] ?? 0, ...this.outline(v)], i * 28); }); this.vars = buffer(gpu, 'veg vars', V, ST);
    this.vb = buffer(gpu, 'veg vb', M.vertices, GPUBufferUsage.VERTEX); this.ib = buffer(gpu, 'veg ib', M.indices, GPUBufferUsage.INDEX);
    this.vis = buffer(gpu, 'veg visible', LIST_CAP * 4, ST); this.list = new Uint32Array(LIST_CAP); this.lodD = new Float32Array(M.variants.flatMap((_, i) => [V[i * 28 + 12], V[i * 28 + 13], M.variants[i].h])); this.meshIds = M.variants.flatMap(() => [[], []]); this.chunkIds = new Uint32Array(this.nChunks); this.near = new Float32Array(this.nChunks); this.vu = buffer(gpu, 'veg view u', 32, GPUBufferUsage.UNIFORM); this.shIds = new Uint32Array(this.nChunks); this.shChunks = buffer(gpu, 'veg shadow chunks', this.nChunks * 12, ST); const sb: number[] = []; let so = 0; for (const c of [...SHADOW_CAPS, ...M.variants.flatMap(() => [SH_HERO, SH_MID])]) { sb.push(so, c); so += c; } this.shVis = buffer(gpu, 'veg shadow visible', so * 4, ST); this.shInit = new Uint32Array((sb.length / 2) * 5); for (let b = 0; b < 3; b++) this.shInit.set([solid ? [24, 12, 8][b] : 4, 0, 0, 0, 0], b * 5); M.variants.forEach((v, i) => v.lods.forEach((l, k) => this.shInit.set([l.count, 0, l.firstIndex, l.baseVertex, 0], (3 + i * 2 + k) * 5))); this.shArgs = buffer(gpu, 'veg shadow args', this.shInit.byteLength, ST | GPUBufferUsage.INDIRECT); const sbk = buffer(gpu, 'veg shadow buckets', new Uint32Array(sb), ST);
    const CL = layout(gpu, 'veg cull', [{ uniform: 'c' }, { storage: 'c' }, { storage: 'c' }, { storage: 'c' }, { storage: 'c' }, { rwstorage: 'c' }, { rwstorage: 'c' }]);
    for (let i = 0; i < 3; i++) { const u = buffer(gpu, 'veg shadow u', 48, GPUBufferUsage.UNIFORM); this.shU.push(u); this.gShCull.push(group(gpu, 'veg shadow cull', CL, [u, this.trees, this.vars, this.shChunks, sbk, this.shVis, this.shArgs])); }
    const isHi = M.variants.map((v) => HI.has(v.group)); const [iA, iN] = await this.bake(e, lA, lN, ATLAS, isHi.map((h, i) => (h ? -1 : i))); let hn = 0; const [hA, hN] = await this.bake(e, lA, lN, ATLAS * 2, isHi.map((h) => (h ? hn++ : -1))); this.tex.push(iA, iN, hA, hN);
    const L2 = layout(gpu, 'veg', [{ storage: 'vf' }, { storage: 'vf' }, { tex: 'f', dim: '2d-array' }, { tex: 'f', dim: '2d-array' }, { tex: 'f', dim: '2d-array' }, { tex: 'f', dim: '2d-array' }, { uniform: 'vf' }, { tex: 'f', dim: '2d-array' }, { tex: 'f', dim: '2d-array' }]), L3 = layout(gpu, 'veg vis', [{ storage: 'v' }]); this.g2 = group(gpu, 'veg', L2, [this.trees, this.vars, lA.createView(arr), lN.createView(arr), iA.createView(arr), iN.createView(arr), this.vu, hA.createView(arr), hN.createView(arr)]);
    this.gVis = group(gpu, 'veg vis', L3, [this.vis]); for (let b = 0; b < sb.length / 2; b++) this.gShDraw.push(group(gpu, 'veg sh vis', L3, [{ buffer: this.shVis, offset: sb[b * 2] * 4, size: sb[b * 2 + 1] * 4 }]));
    const base = { layouts: [L2, L3], cull: 'none' as const }; const mesh = (l: number) => e.gbufferPipeline({ ...base, label: 'veg mesh', code: COMMON + SNOW + MESH, buffers: VERTEX, constants: { LOD: l } });
    const [c2, m0, m1, im, imFar, s0, s1] = await Promise.all([computePipeline(gpu, 'veg shadow cull', [e.layouts.frame, CL], FRAME_WGSL + COMMON + CULL_SHADOW), mesh(0), mesh(1), e.gbufferPipeline({ ...base, label: 'veg impostor', topology: 'triangle-strip', code: COMMON + SNOW + IMPOSTOR }), e.gbufferPipeline({ ...base, label: 'veg impostor far', topology: 'triangle-strip', code: COMMON + SNOW + IMPOSTOR_FAR }), e.shadowPipeline({ ...base, label: 'veg shadow mesh', code: COMMON + SHADOW_MESH, buffers: VERTEX, fs: 'fs' }), e.shadowPipeline({ ...base, label: 'veg shadow card', topology: 'triangle-strip', ...(solid ? { code: COMMON + SHADOW_SOLID } : { code: COMMON + SHADOW_CARD, fs: 'fs' }) }), grass]);
    this.pShCull = c2; this.pMesh = [m0, m1]; this.pImp = im; this.pImpFar = imFar; this.pSh = s0; this.pCard = s1; this.ready = true;
  }

  /** crown radius at 12 heights, from the leaves of the hero mesh */
  private outline(v: PlantMeshes['variants'][number]): number[] {
    const N = 12, l = v.lods[0], M = this.M; const dv = new DataView(M.vertices.buffer, M.vertices.byteOffset, M.vertices.byteLength), ix = new DataView(M.indices.buffer, M.indices.byteOffset, M.indices.byteLength); const bins: number[][] = Array.from({ length: N }, () => []); const f16 = (o: number) => { const h = dv.getUint16(o, true), s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023; return e ? s * 2 ** (e - 15) * (1 + m / 1024) : s * 2 ** -14 * (m / 1024); };
    for (let k = 0; k < l.count; k += 3) { let x = 0, y = 0, z = 0; for (let j = 0; j < 3; j++) { const o = (l.baseVertex + ix.getUint16((l.firstIndex + k + j) * 2, true)) * 24; x += f16(o) / 3; y += f16(o + 2) / 3; z += f16(o + 4) / 3; } bins[clamp(Math.round((y / v.h) * (N - 1)), 0, N - 1)].push(Math.hypot(x, z)); }
    const r = bins.map((a) => (a.length ? a.sort((p, q) => p - q)[Math.floor(a.length * 0.8)] : 0.012 * v.h)); r[N - 1] *= 0.5; return r;
  }
  /** Renders every variant from 8 x 8 hemi-octahedral directions into BC7 atlases: albedo + coverage, normal + occlusion + depth. */
  private async bake(e: Engine, lA: GPUTexture, lN: GPUTexture, size: number, layerOf: number[]): Promise<[GPUTexture, GPUTexture]> {
    const { gpu, M } = this.withGpu(e); const d = gpu.device; const nV = M.variants.length, used = layerOf.reduce((a, b) => Math.max(a, b + 1), 0), hi = size > ATLAS, A0 = used ? size : 16, S = size * 2, C = S / FRAMES; const bc = gpu.has.bc; const mips = used ? (hi ? 6 : 5) : 1; const arr = { dimension: '2d-array' as const };
    const mk = (srgb: boolean) => texture(gpu, 'veg impostors', A0, A0, bc ? (srgb ? 'bc7-rgba-unorm-srgb' : 'bc7-rgba-unorm') : srgb ? 'rgba8unorm-srgb' : 'rgba8unorm', { mips, layers: Math.max(used, 2), usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST }); const A = mk(true), N = mk(false); if (!used) return [A, N];
    const F = new Float32Array(nV * FRAMES * FRAMES * 16); const norm = (v: V3): V3 => v3.norm(v);
    M.variants.forEach((v, vi) => { for (let j = 0; j < FRAMES; j++) for (let i = 0; i < FRAMES; i++) {
      const ex = (i / (FRAMES - 1)) * 2 - 1, ey = (j / (FRAMES - 1)) * 2 - 1, tx = (ex + ey) / 2, tz = (ex - ey) / 2; const D = norm([tx, 1 - Math.abs(tx) - Math.abs(tz), tz]); const R = norm([D[2] + 1e-5, 0, -D[0]]); const Up = v3.cross(D, R); const s = clamp(D[1], 0, 1); const hy = (0.5 * v.h * Math.sqrt(1 - s * s) + v.r * s) * 1.03;
      F.set([...R, v.r * 1.03, ...Up, hy, ...D, 0.5 * v.h + v.r, ...v.tint, v.h / 2], (vi * FRAMES * FRAMES + j * FRAMES + i) * 16); } });
    const fb = buffer(gpu, 'veg frames', F, GPUBufferUsage.STORAGE); const L = layout(gpu, 'veg bake', [{ storage: 'vf' }, { tex: 'f', dim: '2d-array' }, { tex: 'f', dim: '2d-array' }, { sampler: 'f' }]); const g = group(gpu, 'veg bake', L, [fb, lA.createView(arr), lN.createView(arr), e.samplers.repeat]); const m = shader(gpu, 'veg bake', BAKE);
    const RL = layout(gpu, 'veg reduce', [{ tex: 'f' }, { tex: 'f' }]); const rm = shader(gpu, 'veg reduce', FULLSCREEN_VS + REDUCE); const fm: GPUTextureFormat[] = ['rgba8unorm-srgb', 'rgba8unorm'];
    const [pipe, red] = await Promise.all([
      d.createRenderPipelineAsync({ label: 'veg bake', layout: d.createPipelineLayout({ bindGroupLayouts: [L] }), vertex: { module: m, entryPoint: 'vs', buffers: VERTEX }, fragment: { module: m, entryPoint: 'fs', constants: { HI: hi ? 1 : 0 }, targets: fm.map((format) => ({ format })) }, primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' } }),
      d.createRenderPipelineAsync({ label: 'veg reduce', layout: d.createPipelineLayout({ bindGroupLayouts: [RL] }), vertex: { module: rm, entryPoint: 'vsFull' }, fragment: { module: rm, entryPoint: 'fs', targets: fm.map((format) => ({ format })) }, primitive: { topology: 'triangle-list' } }),
    ]);
    const big = [texture(gpu, 'veg bake a', S, S, 'rgba8unorm-srgb'), texture(gpu, 'veg bake n', S, S, 'rgba8unorm')], dep = texture(gpu, 'veg bake z', S, S, 'depth32float', { usage: GPUTextureUsage.RENDER_ATTACHMENT }); const rg = group(gpu, 'veg reduce', RL, [big[0], big[1]]);
    for (let v = 0; v < nV; v++) {
      if (layerOf[v] < 0) continue; const done = await e.tex.room(size * 2, size); const enc = d.createCommandEncoder(); const p = enc.beginRenderPass({ colorAttachments: big.map((t) => ({ view: t.createView(), loadOp: 'clear' as const, storeOp: 'store' as const, clearValue: [0, 0, 0, 0] })), depthStencilAttachment: { view: dep.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' } }); p.setPipeline(pipe); p.setBindGroup(0, g); p.setVertexBuffer(0, this.vb); p.setIndexBuffer(this.ib, 'uint16'); const l = M.variants[v].lods[0];
      for (let f = 0; f < FRAMES * FRAMES; f++) { p.setViewport((f % FRAMES) * C, Math.floor(f / FRAMES) * C, C, C, 0, 1); p.setScissorRect((f % FRAMES) * C, Math.floor(f / FRAMES) * C, C, C); p.drawIndexed(l.count, 1, l.firstIndex, l.baseVertex, v * FRAMES * FRAMES + f); } p.end();
      const tmp = [0, 1].map(() => e.tex.tempRGBA(size, size, true)); const r = enc.beginRenderPass({ colorAttachments: tmp.map((t, i) => ({ view: t.createView({ format: fm[i], baseMipLevel: 0, mipLevelCount: 1 }), loadOp: 'clear' as const, storeOp: 'store' as const })) }); r.setPipeline(red); r.setBindGroup(0, rg); r.draw(3); r.end(); d.queue.submit([enc.finish()]);
      tmp.forEach((t, i) => { e.tex.genMips(t, i === 0); const dst = i ? N : A; if (bc) e.tex.compress(t, dst, layerOf[v], false); else { const c = d.createCommandEncoder(); for (let k = 0; k < mips; k++) c.copyTextureToTexture({ texture: t, mipLevel: k }, { texture: dst, mipLevel: k, origin: [0, 0, layerOf[v]] }, [size >> k, size >> k]); d.queue.submit([c.finish()]); } t.destroy(); }); done();
    }
    for (const t of [...big, dep]) t.destroy(); fb.destroy(); void mipCount; return [A, N];
  }
  private withGpu(e: Engine) { return { gpu: e.gpu, M: this.M }; }

  /** see Grass.disturb */
  disturb(x: number, z: number, r: number, strength = 1, secs = 6) { this.grass.disturb(x, z, r, strength, secs); }

  update(e: Engine, f: FrameInfo) {
    const c = e.camera; const agl = c.pos[1] - e.groundAt(c.pos[0], c.pos[2]); const ty = Math.tan(c.fovY / 2) * 1.03, tx = ty * (e.outW / e.outH); ([[1, 0, -tx], [-1, 0, -tx], [0, 1, -ty], [0, -1, -ty], [0, 0, -1]] as V3[]).forEach((v, i) => this.planes.set(quat.rotate(c.quat, v3.norm(v)), i * 4)); this.grass.update(e, this.planes, f.dt); this.rocks.update(e, f, this.planes); this.pebbles.update(e, this.planes); this.planShadows(e, f); this.visibleChunks = 0; if (this.hidden) this.grass.tiles = this.pebbles.tiles = 0; if (!this.ready || this.hidden) return;
    const q = e.quality.vegetation, lod = [0.5, 0.75, 1, 1.4][q], end = [900, 1500, 2300, 3600][q] * (1 - 0.42 * clamp((agl - 900) / 1100)) * this.tune.end, thinK = (14.5 + 30.5 * clamp((agl - 900) / 800)) * this.tune.thin; // high up the imagery and the shadows carry the forest
    const pxPerM = (e.renderH * 0.5) / Math.tan(c.fovY / 2); const zoom = clamp(Math.tan(Math.PI / 6) / Math.tan(c.fovY / 2), 0.6, 4); const P = this.planes, K = this.chunks, shA = 260 * [0.45, 0.75, 1, 1.25][q] * Math.max(zoom, 1), shB = shA * (420 / 260); let n = 0;
    for (let i = 0; i < this.nChunks; i++) { const o = i * 4, x = K[o] - c.pos[0], y = K[o + 1] - c.pos[1], z = K[o + 2] - c.pos[2], r = K[o + 3]; const reach = Math.max(this.chunkTree[i] ? Math.min(end, 70 + 260 * this.chunkSize[i]) : 0, this.chunkShrub[i] * shB) + r; if (x * x + y * y + z * z > reach * reach) continue; let ok = true; for (let k = 0; k < 20 && ok; k += 4) ok = P[k] * x + P[k + 1] * y + P[k + 2] * z > -r; if (ok) { this.chunkIds[n] = i; this.near[n++] = x * x + y * y + z * z; } }
    if (n > 1) { const D = this.near, bins = 96, cnt = new Uint32Array(bins + 1), key = (k: number) => Math.min(bins - 1, (Math.sqrt(D[k]) / end * bins * 0.9) | 0), src = this.chunkIds.slice(0, n); for (let k = 0; k < n; k++) cnt[key(k) + 1]++; for (let k = 0; k < bins; k++) cnt[k + 1] += cnt[k]; for (let k = 0; k < n; k++) { const o = cnt[key(k)]++; this.chunkIds[o] = src[k]; } } // front to back, so hidden fragments fail the depth test early
    this.visibleChunks = n; const T = this.td, tv = this.tv, L = this.list, D3 = this.lodD, C = c.pos, ls = lod * zoom; for (const a of this.meshIds) a.length = 0; let m = 0; this.impNear = -1;
    for (let k = 0; k < n; k++) { // near patches plant by plant, far ones as their first few plants
      const i = this.chunkIds[k], o = i * 4, d = Math.hypot(K[o] - C[0], K[o + 1] - C[1], K[o + 2] - C[2]) - K[o + 3], a = i * CHUNK, all = Math.min(CHUNK, this.count - a); if (this.impNear < 0 && d > DEPTH_REACH * zoom) this.impNear = m; // patches come front to back
      if (d < this.chunkMid[i] * ls) { for (let t = a; t < a + all; t++) { const q = t * 8, v = tv[q + 6], sy = T[q + 4], h = D3[v * 3 + 2] * sy, x = T[q] - C[0], y = T[q + 1] + h * 0.5 - C[1], z = T[q + 2] - C[2], dist = Math.sqrt(x * x + y * y + z * z), he = D3[v * 3] * ls * sy, mi = D3[v * 3 + 1] * ls * sy; let ok = true; const R = h * 0.5 + this.M.variants[v].r * T[q + 5]; for (let p = 0; p < 20 && ok; p += 4) ok = P[p] * x + P[p + 1] * y + P[p + 2] * z > -R; if (!ok) continue; if (dist < he) this.meshIds[v * 2].push(t); if (dist > he * 0.85 && dist < mi) this.meshIds[v * 2 + 1].push(t); if (dist > mi * 0.85 && m < LIST_CAP) L[m++] = t; } }
      else { const px = (this.chunkSize[i] * pxPerM) / Math.max(d, 1); const u = clamp((d / Math.max(this.chunkShrub[i], 0.01) - shA) / (shB - shA)), keep = Math.max(this.chunkTree[i] ? clamp((px - 2) / thinK, 0.06, 1) : 0, this.chunkShrub[i] > 0 ? 1 - u * u * (3 - 2 * u) : 0); const kn = Math.min(all, Math.ceil(all * keep)); for (let t = a; t < a + kn && m < LIST_CAP; t++) L[m++] = t; }
    }
    this.impFirst = 0; this.impN = m; if (this.impNear < 0) this.impNear = m; this.draws.length = 0; this.meshIds.forEach((ids, b) => { if (!ids.length || m + ids.length > LIST_CAP) return; L.set(ids, m); this.draws.push({ b, first: m, n: ids.length }); m += ids.length; });
    const w = e.gpu.queue; w.writeBuffer(this.vu, 0, new Float32Array([ls, end, thinK, pxPerM, shA, shB, 0, 0])); if (m) w.writeBuffer(this.vis, 0, L as BufferSource, 0, m);
  }
  /** coarse CPU pass over the 64-plant patches for every cascade that will be redrawn; compute() then tests single plants */
  private planShadows(e: Engine, f: FrameInfo) {
    this.shN = [0, 0, 0]; if (!this.ready || this.hidden || !f.staticDue.length) return; const w = e.gpu.queue, K = this.chunks; const z = e.sunDir, x = v3.norm(v3.cross([0, 1, 0], z)), y = v3.cross(z, x); this.shMask = 0;
    for (const v of f.staticDue) {
      const cx = v3.dot(v.center, x), cy = v3.dot(v.center, y); let n = 0;
      for (let i = 0; i < this.nChunks; i++) { if (this.chunkSize[i] < v.texel * 2) continue; const o = i * 4, a = K[o], b = K[o + 1], c = K[o + 2], r = K[o + 3] + v.radius; if (Math.abs(a * x[0] + b * x[1] + c * x[2] - cx) > r || Math.abs(a * y[0] + b * y[1] + c * y[2] - cy) > r) continue; if (v.index === 0) this.shMask |= this.chunkMask[i]; this.shIds[n++] = i; }
      this.shN[v.index] = n; if (!n) continue; const base = v.index * this.nChunks; w.writeBuffer(this.shChunks, base * 4, this.shIds as BufferSource, 0, n);
      const F = new Float32Array(12), U = new Uint32Array(F.buffer); F.set(e.camera.pos); U[3] = v.index; F[4] = v.texel; F[5] = v.radius; U[6] = this.count; U[7] = n; U[8] = base; F[9] = 9; w.writeBuffer(this.shU[v.index], 0, F);
    }
    w.writeBuffer(this.shArgs, 0, this.shInit as BufferSource);
  }
  compute(e: Engine, enc: GPUCommandEncoder) {
    if (this.shN.some((n) => n > 0)) { const p = enc.beginComputePass({ label: 'veg shadow cull', ...e.timer.pass('veg shadow cull') }); p.setPipeline(this.pShCull); p.setBindGroup(0, e.groups.frame); this.shN.forEach((n, i) => { if (n) { p.setBindGroup(1, this.gShCull[i]); p.dispatchWorkgroups(Math.min(256, n), Math.ceil(n / 256)); } }); p.end(); }
    if (!this.grass.tiles && !this.pebbles.tiles) return; const p = enc.beginComputePass({ label: 'grass', ...e.timer.pass('grass') }); this.grass.compute(e, p); this.pebbles.compute(e, p); p.end();
  }
  gbuffer(_: Engine, p: GPURenderPassEncoder) {
    if (this.ready && (this.impN || this.draws.length) && !this.hidden) {
      p.setBindGroup(2, this.g2); p.setBindGroup(3, this.gVis); if (this.parts & 1 && this.draws.length) { p.setVertexBuffer(0, this.vb); p.setIndexBuffer(this.ib, 'uint16'); for (let l = 0; l < 2; l++) { p.setPipeline(this.pMesh[l]); for (const d of this.draws) { if ((d.b & 1) !== l) continue; const m = this.M.variants[d.b >> 1].lods[l]; p.drawIndexed(m.count, d.n, m.firstIndex, m.baseVertex, d.first); } } }
      if (this.parts & 2 && this.impN) { if (this.impNear) { p.setPipeline(this.pImp); p.draw(4, this.impNear, 0, 0); } if (this.impN > this.impNear) { p.setPipeline(this.pImpFar); p.draw(4, this.impN - this.impNear, 0, this.impNear); } }
    }
    this.rocks.gbuffer(p); this.pebbles.gbuffer(p); if (this.parts & 4) this.grass.gbuffer(p);
  }
  shadow(_: Engine, p: GPURenderPassEncoder, v: ShadowView) {
    if (v.kind === 'static') this.rocks.shadow(p, v); if (!this.ready || this.hidden || v.kind !== 'static' || !this.shN[v.index]) return; p.setBindGroup(2, this.g2);
    if (v.index === 0) { // near plants as meshes, one indirect draw per species that is present
      p.setPipeline(this.pSh); p.setVertexBuffer(0, this.vb); p.setIndexBuffer(this.ib, 'uint16'); for (let b = 0; b < this.M.variants.length * 2; b++) { if (!((this.shMask >>> (b >> 1)) & 1)) continue; p.setBindGroup(3, this.gShDraw[3 + b]); p.drawIndexedIndirect(this.shArgs, (3 + b) * 20); }
    }
    p.setPipeline(this.pCard); p.setBindGroup(3, this.gShDraw[v.index]); p.drawIndirect(this.shArgs, v.index * 20);
  }
  destroy() { this.grass.destroy(); this.rocks.destroy(); this.pebbles.destroy(); for (const b of [this.trees, this.vars, this.vb, this.ib, this.vis, this.vu, this.shVis, this.shChunks, this.shArgs, ...this.shU]) b?.destroy(); for (const t of this.tex) t.destroy(); }
}

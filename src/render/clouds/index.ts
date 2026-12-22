// Volumetric clouds. See docs in shaders.ts / bake.ts. Usage: const clouds = new CloudModule(); e.add(clouds);
import type { Engine, EngineModule, FrameInfo } from '../../engine/engine.ts';
import { buffer, computePipeline, fullscreenPipeline, group, layout, shader, STORAGE_TEX, texture } from '../../engine/gpu.ts';
import { clamp, DEG, headingDir, type V3 } from '../../engine/math.ts';
import { loadGzJSON } from '../../engine/textures.ts';
import { FRAME_WGSL, LIGHT_WGSL } from '../../engine/wgsl.ts';
import type { CloudLayerDef } from '../../sites/types.ts';
import { COARSE, FIELD_MIP_WGSL, FIELD_WGSL, growCumulus, MIP3_WGSL, NOISE, NOISE_WGSL, quantile, SHEET, SHEET_WGSL, VOL, WEATHER, weatherMap, type CloudInfo } from './bake.ts';
import { CloudField, type LayerState } from './cpu.ts';
import { CLOUD_FIELD, CLOUD_MARCH, CloudUniforms as U, combineWGSL, compositeWGSL, ENV_BLIT_WGSL, ENV_WGSL, KIND_ANY, kindOf, LAYERS, layerWGSL, LIGHTVOL_WGSL, LV, MASK_WGSL, rainWGSL, RESOLVE_WGSL, SHADOW_MAP_WGSL, STATS_WGSL, TILE, TILE_VS, TILE_WGSL, VOLVEL_WGSL } from './shaders.ts';

/** [march scale of render size, max iterations, near step m, step growth, sun samples, shadow map size, shadow slices per refresh] */
export const TIERS: Record<1 | 2 | 3, [number, number, number, number, number, number, number]> = { 1: [0.2, 24, 6, 0.045, 1, 512, 96], 2: [0.26, 26, 3.6, 0.03, 2, 1024, 128], 3: [0.5, 110, 2.6, 0.014, 3, 1024, 32] };
const H16: GPUTextureFormat = 'rgba16float';
/** In white-out there is no fine detail: march this much coarser */ const WHITEOUT = 0.7;
/** Everything sized by the march resolution */
interface MarchSet { w: number; h: number; tiles: number; tileT: GPUTexture[]; mask: GPUTexture; lay: { c: GPUTexture; d: GPUTexture }[]; rain: { c: GPUTexture; d: GPUTexture }; c: GPUTexture; d: GPUTexture; stat: GPUTexture[]; g: Record<string, GPUBindGroup> }

export interface PassPath { t: number; pos: V3 }
export interface PassInfo { /** seconds after exit */ from: number; to: number; /** time with insideness > 0.5 */ inside: number; /** other time in cloud along the path */ elsewhere: number; /** clear seconds before and after */ before: number; after: number; /** offset of the crossing from the cloud's centre toward the sun, m */ sunward: number; ms: number }
export interface CloudOptions {
  /** One planned flight through the shoulder of a cumulus. path = hands-off freefall, t in seconds after exit; seconds = time in cloud (default 3); lead = cloud clock at exit (default 30 s); clear = lines of sight that no cumulus may cross at time t */ pass?: { path: readonly PassPath[]; seconds?: number; lead?: number; clear?: readonly { t: number; a: V3; b: V3 }[] };
  /** put a good cumulus here (world x, z) at mission time `at` s after start-up, so the fall goes through it */ through?: { x: number; z: number; at?: number };
}

export class CloudModule implements EngineModule {
  name = 'clouds'; /** dev pages tweak these */ static readonly TIERS = TIERS;
  /** cumulus of one tile in layer space; use nearest() for world positions */ readonly list: CloudInfo[] = [];
  private e!: Engine; private layers: LayerState[] = []; private defs: CloudLayerDef[] = []; private field = new CloudField(); private cirrus?: CloudLayerDef; private alto?: CloudLayerDef; private listLayer = 0;
  private noise!: GPUTexture; private sheet!: GPUTexture; private weather!: GPUTexture; private vol!: GPUTexture; private lv!: GPUTexture; private dummy3!: GPUTexture; private dummy2!: GPUTexture; private samp!: { vol: GPUSampler; tile: GPUSampler };
  private ubo!: GPUBuffer; private shUbo!: GPUBuffer; private L!: Record<string, GPUBindGroupLayout>; private p!: { march: GPURenderPipeline[]; combine: GPURenderPipeline; resolve: GPURenderPipeline; comp: GPURenderPipeline; vel: GPURenderPipeline; shadow: GPURenderPipeline; env: GPURenderPipeline; blit: GPURenderPipeline; rain: GPURenderPipeline | null; tile: GPURenderPipeline; mask: GPURenderPipeline; stats: GPURenderPipeline; lv: GPUComputePipeline };
  private g: Record<string, GPUBindGroup> = {}; private lvU!: GPUBuffer; private envG: GPUBindGroup[] = []; private envV: GPUTextureView[] = [];
  private sets: MarchSet[] = []; private active = 0; private inside = 0; private envTmp!: GPUTexture; private get curC() { return this.sets[this.active]?.c; } private hist: { c: GPUTexture; d: GPUTexture }[] = []; private flip = 0; private valid = false; private mw = 1; private mh = 1; private tier: 0 | 1 | 2 | 3 = 2;
  private maps: GPUTexture[] = []; private live = 0; private slice = 0; private bake = { x: 0, z: 0, t: 0 }; private front = { x: 0, z: 0, t: 0 }; private refAlt = 0; private lvSlice = 0; private smooth = 0; private smoothP: V3 | null = null; private drift: V3 = [0, 0, 0]; private shift: [number, number] = [0, 0];
  readonly shadowSize = 40960; /** dev only: passes to leave out when measuring */ skip = ''; /** depth jitter between neighbouring rays, new opacity that triggers relighting, dev switches */ tune: [number, number, number, number] = [0.8, 0.3, 0, 0];
  constructor(readonly opts: CloudOptions = {}) {}

  async init(e: Engine) {
    this.e = e; const { gpu } = e; const d = gpu.device; const defs = e.site.clouds; if (!defs.length) return;
    this.cirrus = defs.find((c) => c.kind === 'cirrus'); this.alto = defs.find((c) => c.kind === 'altocumulus'); this.defs = defs.filter((c) => c.kind !== 'cirrus' && c.kind !== 'altocumulus').slice(0, LAYERS);
    this.samp = { vol: d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' }), tile: d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat' }) };
    this.ubo = buffer(gpu, 'clouds', U.size, GPUBufferUsage.UNIFORM); this.shUbo = buffer(gpu, 'clouds shadow', U.size, GPUBufferUsage.UNIFORM); this.lvU = buffer(gpu, 'lv', 16, GPUBufferUsage.UNIFORM);
    const fc = 'fc' as const;
    this.L = {
      cloud: layout(gpu, 'clouds', [{ uniform: 'vfc' }, { tex: fc, dim: '3d' }, { tex: fc, dim: '3d' }, { tex: fc }, { tex: fc, dim: '3d' }, { tex: fc }, { sampler: fc }, { sampler: fc }]),
      depth: layout(gpu, 'clouds depth', [{ tex: 'f', type: 'depth' }]), march: layout(gpu, 'clouds march', [{ tex: 'f', type: 'depth' }, { tex: 'v' }, { tex: 'f' }, { tex: 'f' }]), combine: layout(gpu, 'clouds combine', [{ tex: 'f', type: 'depth' }, ...Array.from({ length: 8 }, () => ({ tex: 'f' as const }))]), one: layout(gpu, 'clouds one', [{ tex: 'f' }]), mask: layout(gpu, 'clouds mask', [{ tex: 'v' }]), lv: layout(gpu, 'clouds lv', [{ stex: 'c', format: H16, dim: '3d' }, { uniform: 'c' }]), env: layout(gpu, 'clouds env', [{ uniform: 'f' }]),
      resolve: layout(gpu, 'clouds resolve', [{ uniform: 'vf' }, { tex: 'f' }, { tex: 'f' }, { tex: 'f' }, { tex: 'f' }, { tex: 'f', type: 'depth' }, { tex: 'f' }, { tex: 'f' }, { tex: 'f' }]), stats: layout(gpu, 'clouds stats', [{ uniform: 'vf' }, { tex: 'f' }, { tex: 'f' }]), comp: layout(gpu, 'clouds composite', [{ tex: 'v' }, { tex: 'f' }, { tex: 'f' }, { tex: 'f', type: 'depth' }]), vel: layout(gpu, 'clouds vel', [{ uniform: 'vf' }, { tex: 'f' }, { tex: 'f' }]),
    };
    const { frame, light } = e.layouts, { cloud, depth, march: marchL, combine: comL, one, mask, lv, env, resolve, comp: compL, vel, stats: statL } = this.L; const base = FRAME_WGSL + LIGHT_WGSL + CLOUD_FIELD, head = base + KIND_ANY; this.setupLayers(); const nl = this.layers.length, ridge = !!e.pack && (e.site.id === 'alps' || e.site.id === 'everest'), rain = e.site.id === 'canyon' && this.layers.some((l) => l.kind === 0);
    const over: GPUColorTargetState = { format: H16, blend: { color: { srcFactor: 'one', dstFactor: 'src-alpha', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' } } };
    const pipe = (label: string, layouts: GPUBindGroupLayout[], code: string, vs: string, targets: GPUColorTargetState[]) => { const m = shader(gpu, label, code); return d.createRenderPipelineAsync({ label, layout: d.createPipelineLayout({ bindGroupLayouts: layouts }), vertex: { module: m, entryPoint: vs }, fragment: { module: m, entryPoint: 'fs', targets } }); };
    const [march, combine, res, ve, sh, en, blit, tile, ma, lp, ra, st, co] = await Promise.all([
      Promise.all(this.layers.map((l, i) => pipe('cloud march ' + i, [frame, light, cloud, marchL], base + kindOf(l.kind === 2, l.kind === 0 && ridge) + CLOUD_MARCH + layerWGSL(i, this.drawOrder().indexOf(i)), 'vsTile', [{ format: H16 }, { format: H16 }]))),
      pipe('cloud combine', [frame, light, cloud, comL], head + CLOUD_MARCH + combineWGSL(Math.max(1, nl), rain, e.site.id === 'everest', !!(this.cirrus || this.alto)), 'vsMarch', [{ format: H16 }, { format: H16 }]),
      pipe('cloud resolve', [frame, light, resolve, mask], FRAME_WGSL + TILE_VS + RESOLVE_WGSL, 'vsTile', [{ format: H16 }, { format: H16 }]),
      pipe('cloud velocity', [frame, light, vel, mask], FRAME_WGSL + TILE_VS + VOLVEL_WGSL, 'vsTile', [{ format: H16 }]), fullscreenPipeline(gpu, 'cloud shadow map', [frame, light, cloud], head + SHADOW_MAP_WGSL, 'rg16float'),
      fullscreenPipeline(gpu, 'cloud env', [frame, light, cloud, env], head + CLOUD_MARCH + ENV_WGSL, H16), fullscreenPipeline(gpu, 'cloud env blit', [frame, one], FRAME_WGSL + ENV_BLIT_WGSL, [over]),
      fullscreenPipeline(gpu, 'cloud tiles', [frame, light, cloud, depth], head + TILE_WGSL, [{ format: H16 }, { format: H16 }, { format: H16 }]), fullscreenPipeline(gpu, 'cloud mask', [frame, one], FRAME_WGSL + MASK_WGSL, 'r8unorm'), computePipeline(gpu, 'cloud light volume', [frame, light, cloud, lv], head + LIGHTVOL_WGSL),
      rain ? fullscreenPipeline(gpu, 'cloud rain', [frame, light, cloud, depth], head + CLOUD_MARCH + rainWGSL, [{ format: H16 }, { format: H16 }]) : null,
      pipe('cloud stats', [frame, light, statL, mask], FRAME_WGSL + TILE_VS + STATS_WGSL, 'vsTile', [{ format: H16 }, { format: H16 }, { format: H16 }]),
      pipe('cloud composite', [frame, light, cloud, compL], base + kindOf(false, false) + TILE_VS + compositeWGSL(this.layers.findIndex((l) => l.kind === 0)), 'vsTile', [over]),
    ]);
    this.p = { march, combine, resolve: res, vel: ve, shadow: sh, env: en, blit, tile, mask: ma, lv: lp, rain: ra, stats: st, comp: co }; this.envTmp = texture(gpu, 'cloud env tmp', 64, 64, H16); this.dummy2 = texture(gpu, 'cloud dummy2', 1, 1, H16); this.g.blit = group(gpu, 'cloud env blit', one, [this.envTmp]);
    await this.bakeAll(); this.groups();
    for (let f = 0; f < 6; f++) { this.envG.push(group(gpu, 'cloud env', env, [buffer(gpu, 'env face', new Uint32Array([f, 0, 0, 0]), GPUBufferUsage.UNIFORM)])); this.envV.push(e.atmosphere.envSrc.createView({ dimension: '2d', baseArrayLayer: f, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 })); }
    await this.findPeaks(); this.applyTier(); this.warm();
  }

  private terrain() { const e = this.e; const ridge = !!e.pack && (e.site.id === 'alps' || e.site.id === 'everest'); this.field.ridge = ridge ? (x, z) => e.pack!.heightAt(x, z, 5) : undefined; this.field.floor = (x, z) => (e.pack ? e.pack.heightAt(x, z, 3) : e.site.lzAlt); }
  private windAt(alt: number): V3 {
    const w = this.e.site.wind, a = alt - this.e.site.lzAlt; if (!w.length) return [0, 0, 0]; let i = 0; while (i < w.length - 1 && w[i + 1].alt < a) i++; const p = w[i], q = w[Math.min(i + 1, w.length - 1)]; const t = q.alt > p.alt ? clamp((a - p.alt) / (q.alt - p.alt)) : 0;
    const x = headingDir(p.from + 180), y = headingDir(q.from + 180); return [x[0] * p.speed * (1 - t) + y[0] * q.speed * t, 0, x[2] * p.speed * (1 - t) + y[2] * q.speed * t];
  }
  private setupLayers() {
    this.layers = this.defs.map((c, i): LayerState => {
      const H = c.top - c.base, cu = c.kind === 'cumulus', fog = c.kind === 'valleyfog'; const tile = c.scale * (cu ? 12.5 : 15); const w = this.windAt((c.base + c.top) / 2);
      const amp1 = cu ? clamp(c.scale * 0.11, 40, 260) : fog ? H * 0.4 : clamp(H * 0.19, 26, 130); const amp2 = amp1 * (fog ? 0.35 : 0.26); const m = amp1 * 0.6 + amp2 + 24;
      return { base: c.base, top: c.top, tile, sigma: c.density, offX: 0, offZ: 0, y0: c.base - m, hv: H * (cu ? 1.16 : 1.3) + 2 * m, kind: cu ? 0 : fog ? 2 : 1, amp1, t1: amp1 * (cu ? 5.2 : 8.5), amp2, t2: amp2 * (cu ? 8.6 : 6.2), edge: cu ? clamp(amp2 * 0.11, 2, 6) : fog ? H * 0.12 : 11, windX: w[0], windZ: w[2], boil: 0,
        cull: cu ? 0.34 : fog ? 1 : 0, cullDist: cu ? Math.max(H * 0.9, c.scale * 0.6) : fog ? H * 0.75 : 0, far: 130000, seed: (c.seed * 0.137) % 1 };
    });
    const ref = this.layers.find((l) => l.kind === 0) ?? this.layers[0]; if (ref) { this.refAlt = (ref.base + ref.top) / 2; this.drift = [ref.windX, 0, ref.windZ]; }
  }

  /** Cumulus first: seen from the air it covers the most, and lower layers stop behind it. */
  private drawOrder() { return this.layers.map((_, i) => i).sort((a, b) => this.layers[b].base - this.layers[a].base); }

  private async bakeAll() {
    const { gpu } = this.e; const d = gpu.device; const enc = d.createCommandEncoder(); const S = GPUBufferUsage.STORAGE, UN = GPUBufferUsage.UNIFORM; const n = Math.max(1, this.layers.length);
    const run = (pipe: GPUComputePipeline, g: GPUBindGroup, x: number, y: number, z = 1) => { const c = enc.beginComputePass(); c.setPipeline(pipe); c.setBindGroup(0, g); c.dispatchWorkgroups(x, y, z); c.end(); };
    const nl = layout(gpu, 'cloud noise', [{ stex: 'c', format: 'rgba8unorm', dim: '3d' }]), ml = layout(gpu, 'cloud mip', [{ tex: 'c', dim: '3d' }, { stex: 'c', format: 'rgba8unorm', dim: '3d' }]), sl = layout(gpu, 'cloud sheet', [{ stex: 'c', format: 'rgba8unorm' }, { uniform: 'c' }]), fl = layout(gpu, 'cloud field', [{ uniform: 'c' }, { storage: 'c' }, { storage: 'c' }, { rwstorage: 'c' }]);
    const cl = layout(gpu, 'cloud coarse', [{ storage: 'c' }, { rwstorage: 'c' }]); const [np, mp, sp, fp, cp] = await Promise.all([computePipeline(gpu, 'cloud noise', [nl], NOISE_WGSL), computePipeline(gpu, 'cloud mip', [ml], MIP3_WGSL), computePipeline(gpu, 'cloud sheet', [sl], SHEET_WGSL), computePipeline(gpu, 'cloud field', [fl], FIELD_WGSL), computePipeline(gpu, 'cloud coarse', [cl], FIELD_MIP_WGSL)]);
    const mips = 6; this.noise = texture(gpu, 'cloud noise', NOISE, NOISE, 'rgba8unorm', { usage: STORAGE_TEX, dim: '3d', layers: NOISE, mips }); const mv = (m: number) => this.noise.createView({ baseMipLevel: m, mipLevelCount: 1 });
    run(np, group(gpu, 'n', nl, [mv(0)]), NOISE / 8, NOISE / 8, NOISE / 4); for (let m = 1; m < mips; m++) { const s = Math.ceil((NOISE >> m) / 4); run(mp, group(gpu, 'm', ml, [mv(m - 1), mv(m)]), s, s, s); }
    // high sheets: fibres along the wind, altocumulus shaded toward this site's sun
    this.sheet = texture(gpu, 'cloud sheets', SHEET, SHEET, 'rgba8unorm', { usage: STORAGE_TEX | GPUTextureUsage.RENDER_ATTACHMENT, mips: 9 }); const sun = this.e.sunDir; const at = this.altoTile(); const sh = Math.hypot(sun[0], sun[2]) || 1; const thick = this.alto ? this.alto.top - this.alto.base : 300; const k = Math.min(thick / Math.max(sun[1], 0.12), 2600) / 36 / at;
    const cover = this.cirrus?.coverage ?? 0.2; run(sp, group(gpu, 's', sl, [this.sheet.createView({ baseMipLevel: 0, mipLevelCount: 1 }), buffer(gpu, 's', new Float32Array([(sun[0] / sh) * k, (sun[2] / sh) * k, cover, (this.cirrus?.seed ?? this.alto?.seed ?? 1) % 97, quantile(this.alto?.coverage ?? 0.2), quantile(cover), 0, 0]), UN)]), SHEET / 8, SHEET / 8);
    // distance volumes
    this.vol = texture(gpu, 'cloud field', VOL.xy, VOL.xy, 'rg16float', { dim: '3d', layers: VOL.z * n, mips: 3, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST }); const bytes = VOL.xy * VOL.xy * VOL.z * 4; const tmp: GPUBuffer[] = [], reads: GPUBuffer[] = [];
    this.layers.forEach((L, i) => {
      const c = this.defs[i]; const prim = L.kind === 0 ? growCumulus(c, L.tile, 0.9 - L.cull, [L.windX, 0, L.windZ]) : { clouds: new Float32Array(12), spheres: new Float32Array(4), list: [] as CloudInfo[] }; if (prim.list.length && !this.list.length) { this.list.push(...prim.list); this.listLayer = i; }
      const u = new ArrayBuffer(48); new Uint32Array(u).set([L.kind, prim.list.length, 0, c.seed % 1000]); new Float32Array(u).set([L.tile, L.y0, L.hv, c.scale, c.base, c.top, quantile(c.coverage), Math.min(6000, c.scale * 2.4)], 4);
      const out = d.createBuffer({ size: bytes, usage: S | GPUBufferUsage.COPY_SRC }); const read = d.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); tmp.push(out); reads.push(read);
      run(fp, group(gpu, 'f', fl, [buffer(gpu, 'u', u, UN), buffer(gpu, 'c', prim.clouds, S), buffer(gpu, 's', prim.spheres, S), out]), VOL.xy / 8, VOL.xy / 8, VOL.z / 4);
      enc.copyBufferToTexture({ buffer: out, bytesPerRow: VOL.xy * 4, rowsPerImage: VOL.xy }, { texture: this.vol, origin: [0, 0, i * VOL.z] }, [VOL.xy, VOL.xy, VOL.z]); enc.copyBufferToBuffer(out, 0, read, 0, bytes);
      const cx = VOL.xy / COARSE, cz = VOL.z / COARSE, row = Math.ceil((cx * 4) / 256) * 256; const co = d.createBuffer({ size: row * cx * cz, usage: S | GPUBufferUsage.COPY_SRC }); tmp.push(co); run(cp, group(gpu, 'fc', cl, [out, co]), cx / 8, cx / 8, Math.ceil(cz / 4));
      enc.copyBufferToTexture({ buffer: co, bytesPerRow: row, rowsPerImage: cx }, { texture: this.vol, mipLevel: 2, origin: [0, 0, i * cz] }, [cx, cx, cz]);
    });
    const nb = d.createBuffer({ size: NOISE ** 3 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); enc.copyTextureToBuffer({ texture: this.noise }, { buffer: nb, bytesPerRow: NOISE * 4, rowsPerImage: NOISE }, [NOISE, NOISE, NOISE]);
    gpu.queue.submit([enc.finish()]); this.e.tex.genMips(this.sheet);
    const w = weatherMap(this.e.site.clouds[0].seed); this.field.weather = w; this.weather = texture(gpu, 'cloud weather', WEATHER, WEATHER, 'r8unorm'); gpu.queue.writeTexture({ texture: this.weather }, w, { bytesPerRow: WEATHER }, [WEATHER, WEATHER]);
    this.lv = texture(gpu, 'cloud light', LV.xy, LV.xy, H16, { dim: '3d', layers: LV.z * n, usage: STORAGE_TEX }); this.dummy3 = texture(gpu, 'cloud dummy', 1, 1, H16, { dim: '3d', layers: 1, usage: GPUTextureUsage.TEXTURE_BINDING });
    await Promise.all([...reads.map(async (b, i) => { await b.mapAsync(GPUMapMode.READ); this.field.field[i] = new Float16Array(b.getMappedRange().slice(0)); b.destroy(); }), nb.mapAsync(GPUMapMode.READ).then(() => { this.field.noise = new Uint8Array(nb.getMappedRange().slice(0)); nb.destroy(); })]); tmp.forEach((b) => b.destroy());
    const L0 = this.layers[this.listLayer]; if (L0) this.shift = [L0.tile * 0.31, L0.tile * 0.17]; // keep the target off the tile lattice, where repeats would line up
    this.terrain(); const t = this.opts.through, ps = this.opts.pass; if (ps) this.plan(ps.path, ps.seconds ?? 3, ps.lead ?? 30); else if (t) this.through(t.x, t.z, t.at ?? 0);
  }
  private altoTile() { return (this.alto?.scale ?? 1500) * 14; }

  /** Everest's banner: peaks from the site's points file, or their surveyed coordinates. */
  private async findPeaks() {
    if (this.e.site.id !== 'everest') return; let everest: V3 = [20890, 8849, -19620], lhotse: V3 = [21700, 8516, -16700];
    try { const pts = await loadGzJSON<{ kind: string; name: string; p: number[] }[]>('data/everest/points.json.gz'); for (const q of pts) { if (/everest|sagarmatha|chomolungma/i.test(q.name) && q.p[1] > 8600) everest = q.p as V3; if (/^lhotse$/i.test(q.name)) lhotse = q.p as V3; } } catch { /* surveyed positions */ }
    const p = this.e.pack; const crest = (c: V3): V3 => { if (!p) return c; let b: V3 = [c[0], -1e9, c[2]]; for (let i = -10; i <= 10; i++) for (let j = -10; j <= 10; j++) { const h = p.heightAt(c[0] + i * 40, c[2] + j * 40); if (h > b[1]) b = [c[0] + i * 40, h, c[2] + j * 40]; } return b; };
    const w = this.windAt(8800), l = Math.hypot(w[0], w[2]) || 1; const a = crest(everest), b = crest(lhotse); U.set('plume', [a[0], a[1] - 130, a[2], 5200, w[0] / l, w[2] / l, 0.02, 0, b[0], b[1] - 110, b[2], 2600, w[0] / l, w[2] / l, 0.012, 0] /* rooted below the crest: distant terrain is drawn a little lower than surveyed */);
  }

  private groups() {
    const { gpu } = this.e; const v = (u: GPUBuffer, lv: GPUTexture) => group(gpu, 'clouds', this.L.cloud, [u, this.vol, this.noise, this.weather, lv, this.sheet, this.samp.vol, this.samp.tile]);
    this.g.cloud = v(this.ubo, this.lv); this.g.bake = v(this.ubo, this.dummy3); this.g.shadow = v(this.shUbo, this.lv); this.g.lv = group(gpu, 'cloud lv', this.L.lv, [this.lv, this.lvU]);
  }
  private applyTier() {
    const q = this.e.quality.clouds; if (q === this.tier && this.maps.length) return; /* a refresh in progress was cut into a different number of slices */ this.tier = q; this.slice = 0; if (!q) { this.e.cloudShadow.enabled = false; return; }
    const res = TIERS[q][5]; if (this.maps[0]?.width !== res) { const old = this.maps; this.maps = [0, 1].map((i) => texture(this.e.gpu, 'cloud shadow ' + i, res, res, 'rg16float')); this.warm(); old.forEach((m) => m.destroy()); } if (this.e.targets) this.resize(this.e);
  }
  private ready = false; private t0 = 0; /** cloud clock, s */ private now() { return this.e.time - this.t0; }
  /** what the planned pass came out as */ passInfo: PassInfo | null = null;
  /** Tie the clouds to the mission clock (seconds after exit). Call every frame: small differences are absorbed, a restart, skip or replay moves the clouds back onto the planned path. */
  sync(missionT: number, lead = this.opts.pass?.lead ?? 30) { if (!this.e || !this.ready) return; const t0 = this.e.time - (missionT + lead), jump = Math.abs(t0 - this.t0) > 2; this.t0 = t0; if (jump) { this.warm(); this.valid = false; } }
  /** Start the cloud clock again, e.g. when a jump is repeated: the planned cloud is back on the path. */
  rewind() { if (!this.e || !this.ready) return; this.t0 = this.e.time; this.warm(); this.valid = false; }
  /** Fill the light volume and shadow map in one go (start-up, tier change, relocation). */
  private warm() {
    if (!this.layers.length || !this.maps.length || !this.g.cloud) return; const { gpu } = this.e; this.publish(); this.advance(this.now()); this.front = { ...this.wantCentre(), t: this.now() }; this.upload(0);
    for (let i = 0; i < this.layers.length; i++) { const enc = gpu.device.createCommandEncoder(); this.lightSlices(enc, i, 0, LV.z); gpu.queue.submit([enc.finish()]); }
    this.slice = 0; const enc = gpu.device.createCommandEncoder(); this.bake = { ...this.front }; this.shadowSlice(enc, 0, 1); gpu.queue.submit([enc.finish()]); this.live = 1 - this.live; this.publish(true); this.ready = true;
  }

  private freeSets() { for (const m of this.sets) for (const t of [...m.tileT, ...m.stat, m.mask, m.c, m.d, m.rain.c, m.rain.d, ...m.lay.flatMap((l) => [l.c, l.d])]) if (t !== this.dummy2) t.destroy(); for (const h of this.hist) { h.c.destroy(); h.d.destroy(); } this.sets = []; this.hist = []; }
  resize(e: Engine) {
    if (!this.p || !e.targets || !e.quality.clouds) return; const { gpu } = e; const s = TIERS[e.quality.clouds][0]; this.freeSets(); const L = this.L; const T = (n: string, w: number, h: number, f = H16) => texture(gpu, n, w, h, f); const od = this.drawOrder(); const none = { c: this.dummy2, d: this.dummy2 };
    this.hist = [0, 1].map((i) => ({ c: T('cloud hist' + i, e.outW, e.outH), d: T('cloud hist d' + i, e.outW, e.outH) })); const depth = e.targets.depth;
    for (let i = 0; i < 2; i++) { this.g['vel' + i] = group(gpu, 'cloud vel', L.vel, [this.ubo, this.hist[i].c, this.hist[i].d]); } this.g.depth = group(gpu, 'cloud depth', L.depth, [depth]);
    this.sets = [1, WHITEOUT].map((k): MarchSet => {
      const w = Math.max(16, Math.round(e.renderW * s * k)), h = Math.max(16, Math.round(e.renderH * s * k)), tw = Math.ceil(w / TILE), th = Math.ceil(h / TILE); const pair = (n: string, a: number, b: number) => ({ c: T(n + ' c', a, b), d: T(n + ' d', a, b) });
      const m: MarchSet = { w, h, tiles: tw * th, tileT: [0, 1, 2].map((i) => T('cloud tiles' + i, tw, th)), mask: T('cloud mask', tw, th, 'r8unorm'), lay: Array.from({ length: Math.max(1, this.layers.length) }, (_, i) => pair('cloud layer' + i, w, h)), rain: this.p.rain ? pair('cloud rain', Math.ceil(w / 2), Math.ceil(h / 2)) : none, ...pair('cloud', w, h), stat: [0, 1, 2].map((i) => T('cloud stat' + i, w, h)), g: {} };
      od.forEach((l, i) => { const prior = i ? m.lay[od[i - 1]] : none; m.g['march' + l] = group(gpu, 'cloud march', L.march, [depth, m.tileT[l], prior.c, prior.d]); });
      m.g.combine = group(gpu, 'cloud combine', L.combine, [depth, ...[0, 1, 2].flatMap((i) => { const q = m.lay[i] ?? none; return [q.c, q.d]; }), m.rain.c, m.rain.d]); m.g.cur = group(gpu, 'cloud cur', L.one, [m.c]); m.g.mask = group(gpu, 'cloud mask', L.mask, [m.mask]);
      for (let i = 0; i < 2; i++) { m.g['comp' + i] = group(gpu, 'cloud composite', L.comp, [m.mask, this.hist[i].c, this.hist[i].d, depth]); m.g['res' + i] = group(gpu, 'cloud resolve', L.resolve, [this.ubo, m.c, m.d, this.hist[1 - i].c, this.hist[1 - i].d, depth, ...m.stat]); } m.g.stats = group(gpu, 'cloud stats', L.stats, [this.ubo, m.c, m.d]); return m;
    });
    this.active = 0; this.mw = this.sets[0].w; this.mh = this.sets[0].h; this.valid = false;
  }

  /** Move the cumulus field so that a well-developed cloud stands at x, z in `at` seconds. Call before the shot starts (it jumps). */
  through(x: number, z: number, at = 0) {
    const L = this.layers[this.listLayer]; if (!L || !this.list.length) return; const top = this.list.slice().sort((a, b) => b.r - a.r).slice(0, Math.max(3, Math.ceil(this.list.length * 0.12))); const t = this.now() + at; let best: [number, number] | null = null, bs = 1e9;
    this.shift = [0, 0]; this.advance(this.now()); for (const c of top) for (let i = 0; i < 25; i++) { const px = c.x + (i % 5) * L.tile, pz = c.z + Math.floor(i / 5) * L.tile; const s = this.field.cull({ ...L, kind: 1 }, px + L.offX, pz + L.offZ, c.soft + 0.12) * 10 - c.r / L.tile; if (s < bs) { bs = s; best = [px, pz]; } }
    this.shift = [x - best![0] - L.windX * t, z - best![1] - L.windZ * t]; if (this.ready) { this.warm(); this.valid = false; }
  }
  /**
   * Choose the cumulus and the sideways offset for one short pass: through the sunlit shoulder, `seconds` long, clear air around it.
   * Works on the CPU density, so what it promises is what the picture shows. Returns the outcome (also in passInfo).
   */
  plan(path: readonly PassPath[], seconds = 3, lead = 30): PassInfo | null {
    const started = performance.now(), li = this.listLayer, L = this.layers[li]; if (!L || L.kind !== 0 || path.length < 2) return null; const sun = this.e.sunDir, sl = Math.hypot(sun[0], sun[2]) || 1, sx = sun[0] / sl, sz = sun[2] / sl; const top = L.y0 + L.hv;
    const at = (t: number): V3 => { let i = 0; while (i < path.length - 2 && path[i + 1].t < t) i++; const a = path[i], b = path[i + 1], f = clamp((t - a.t) / Math.max(b.t - a.t, 1e-6)); return [a.pos[0] + (b.pos[0] - a.pos[0]) * f, a.pos[1] + (b.pos[1] - a.pos[1]) * f, a.pos[2] + (b.pos[2] - a.pos[2]) * f]; };
    const tEnd = path[path.length - 1].t, tIn = path.find((p) => p.pos[1] < top)?.t ?? 0, tOut = path.find((p) => p.pos[1] < L.base - 40)?.t ?? tEnd; const line = (step: number) => { const o: PassPath[] = []; for (let t = Math.max(path[0].t, tIn - 0.5); t <= Math.min(tEnd, tOut + 0.5); t += step) o.push({ t, pos: at(t) }); return o; }; const rough = line(0.25), exact = line(0.1);
    const probe = this.layers.map((l, i) => (i === li ? { ...l } : { ...l, base: 1e9, top: 1e9, y0: 1e9 })), P = probe[li]; const place = (x: number, z: number, t: number) => { P.offX = x + L.windX * (t + lead); P.offZ = z + L.windZ * (t + lead); P.boil = (t + lead) * 0.9; }; // same volume index, other layers out of the way
    const O = [[5, 0, 0], [-5, 0, 0], [0, 5, 0], [0, -5, 0], [0, 0, 5], [0, 0, -5]];
    /** time in cloud: the longest stretch (gaps under 0.4 s are part of it) and everything else */
    const fly = (pts: PassPath[], step: number, x: number, z: number, fine: boolean) => {
      const inn: number[] = []; for (const p of pts) { place(x, z, p.t); let d = this.field.density(probe, p.pos); if (fine) { let s = d * 2; for (const o of O) s += this.field.density(probe, [p.pos[0] + o[0], p.pos[1] + o[1], p.pos[2] + o[2]]); d = s / 8; } if (d / 0.7 > 0.5) inn.push(p.t); }
      const runs: { a: number; b: number; n: number }[] = []; for (const t of inn) { const r = runs[runs.length - 1]; if (r && t - r.b < 0.4 + step) { r.b = t; r.n++; } else runs.push({ a: t, b: t, n: 1 }); } if (!runs.length) return null; const m = runs.reduce((p, q) => (q.n > p.n ? q : p)); const k = runs.indexOf(m);
      return { from: m.a, to: m.b + step, inside: m.n * step, elsewhere: (inn.length - m.n) * step, before: k ? m.a - runs[k - 1].b : 99, after: k < runs.length - 1 ? runs[k + 1].a - m.b : 99 };
    };
    type R = NonNullable<ReturnType<typeof fly>>; const cost = (r: R | null) => (r ? Math.abs(r.inside - seconds) + 0.6 * Math.max(0, r.to - r.from - r.inside) + 1.5 * r.elsewhere + 0.5 * (Math.max(0, 5 - r.before) + Math.max(0, 5 - r.after)) : 20);
    // people steer: a good pass still works about 90 m off the line, in any direction
    const sturdy = (X: number, Z: number) => { let s = 0; for (const [dx, dz] of [[90, 0], [-90, 0], [0, 90], [0, -90]]) { const r = fly(rough, 0.25, X + dx, Z + dz, false); s += r ? Math.min(Math.abs(r.inside - seconds), 4) * 0.22 + 0.4 * Math.min(r.elsewhere, 2) : 1.6; } return s; };
    const sight = (this.opts.pass?.clear ?? []).map(({ t, a, b }) => { const f = (y: number) => clamp((a[1] - y) / Math.max(a[1] - b[1], 1)), f0 = f(top), f1 = f(L.base); return { t, p: Array.from({ length: 16 }, (_, i): V3 => { const k = f0 + ((f1 - f0) * (i + 0.5)) / 16; return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k]; }) }; });
    const blocked = (X: number, Z: number) => { let s = 0; for (const l of sight) { place(X, Z, l.t); let n = 0; for (const q of l.p) if (this.field.density(probe, q) > 0.15) n++; s += Math.min(n, 3) * 0.45; } return s; };
    // candidates: well-developed clouds (crisp walls), in every tile where the weather leaves them alone
    const big = this.list.slice().sort((a, b) => b.r - a.r).slice(0, Math.max(6, Math.ceil(this.list.length * 0.3))); const cand: { c: CloudInfo; x: number; z: number }[] = []; for (let i = 0; i < 16; i++) for (const c of big) { if (c.soft > 0.5) continue; const x = c.x + (i % 4) * L.tile, z = c.z + (i >> 2) * L.tile; if (this.field.cull({ ...L, kind: 1, offX: 0, offZ: 0 }, x, z, c.soft + 0.1) < 0.01) cand.push({ c, x, z }); }
    let best = { s: 1e9, x: 0, z: 0, off: 0 };
    const tMidOf = (c: CloudInfo) => { const y = c.base + (c.top - c.base) * 0.55; return exact.find((p) => p.pos[1] < y) ?? exact[exact.length >> 1]; };
    for (const { c, x, z } of cand) {
      if (performance.now() - started > 420) break; const m = tMidOf(c), px = m.pos[0] - x - L.windX * (m.t + lead), pz = m.pos[2] - z - L.windZ * (m.t + lead);
      for (const side of [0, 0.45, -0.45]) for (let k = 0; k < 9; k++) { const u = 1.25 - k * 0.13, off = c.r * u, X = px - sx * off + sz * c.r * side, Z = pz - sz * off - sx * c.r * side; let s = cost(fly(rough, 0.25, X, Z, false)) + Math.abs(side) * 0.2 - Math.min(c.r / 2000, 0.4); if (s < Math.min(best.s, 2.5)) s += sturdy(X, Z); if (s < best.s && sight.length) s += blocked(X, Z); if (s < best.s) best = { s, x: X, z: Z, off }; if (k > 3 && s > 9) break; }
    }
    if (best.s > 1e8) return null; let fin = { s: 1e9, x: best.x, z: best.z, r: null as R | null, off: best.off };
    for (let d = -6; d <= 6; d++) { const g = d * L.amp1 * 0.18, X = best.x - sx * g, Z = best.z - sz * g; const r = fly(exact, 0.1, X, Z, true), s = cost(r); if (s < fin.s) fin = { s, x: X, z: Z, r, off: best.off + g }; }
    this.shift = [fin.x, fin.z]; if (this.ready) { this.warm(); this.valid = false; } const r = fin.r; this.passInfo = r && { ...r, sunward: Math.round(fin.off), ms: Math.round(performance.now() - started) }; return this.passInfo;
  }
  /** Largest cumulus near a point, in world space, now: for camera placement and jump planning. */
  nearest(x: number, z: number, minR = 0): CloudInfo | null {
    const L = this.layers[this.listLayer]; if (!L) return null; let best: CloudInfo | null = null, bd = 1e12;
    for (const c of this.list) { if (c.r < minR) continue; const dx = c.x + L.offX - x, dz = c.z + L.offZ - z; const px = dx - Math.round(dx / L.tile) * L.tile, pz = dz - Math.round(dz / L.tile) * L.tile;
      for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) { const qx = px + i * L.tile, qz = pz + j * L.tile, d = Math.hypot(qx, qz); if (d >= bd || this.field.cull(L, x + qx, z + qz, c.soft) > 0.3) continue; bd = d; best = { ...c, x: x + qx, z: z + qz }; } }
    return best;
  }
  /** Cloud density 0-1 at a world point; same model as the GPU without the last metre-scale octaves. */
  density(p: V3): number { return this.e && this.e.quality.clouds ? this.field.density(this.layers, p) : 0; }
  /** Density averaged over about ten metres: how much "in cloud" a camera or person is. */
  insideness(p: V3): number { let s = this.density(p) * 2; for (const o of [[5, 0, 0], [-5, 0, 0], [0, 5, 0], [0, -5, 0], [0, 0, 5], [0, 0, -5]]) s += this.density([p[0] + o[0], p[1] + o[1], p[2] + o[2]]); return clamp(s / 8 / 0.7); }

  private advance(t: number) { this.place(this.layers, t); }
  /** Where wind and boil have carried the layers at cloud clock t */
  private place(layers: LayerState[], t: number) { layers.forEach((L, i) => { const s = i === this.listLayer ? this.shift : [0, 0]; L.offX = s[0] + L.windX * t; L.offZ = s[1] + L.windZ * t; L.boil = t * (L.kind === 0 ? 0.9 : L.kind === 1 ? 0.35 : 0.2); }); }
  private then: { t: number; x: number; z: number; layers: LayerState[] } | null = null;
  /** density() at mission time `missionT` (seconds after exit, the clock of sync()). Leaves the running clouds alone; the state of the last time asked for is cached. */
  densityAt(p: V3, missionT: number): number {
    if (!this.e || !this.e.quality.clouds) return 0; const [x, z] = this.shift; let c = this.then;
    if (!c || c.t !== missionT || c.x !== x || c.z !== z) { c = this.then = { t: missionT, x, z, layers: this.layers.map((l) => ({ ...l })) }; this.place(c.layers, missionT + (this.opts.pass?.lead ?? 30)); }
    return this.field.density(c.layers, p);
  }
  private upload(dt: number) {
    const e = this.e; const q = TIERS[(this.tier || 2) as 1 | 2 | 3]; const n = this.layers.length; const a = new Float32Array(LAYERS * 24);
    const ridge = !!this.field.ridge;
    this.layers.forEach((L, i) => a.set([L.base, L.top, 1 / L.tile, L.sigma, L.offX, L.offZ, L.y0, 1 / L.hv, L.kind === 0 && ridge ? 0.5 : L.kind, L.amp1, 1 / L.t1, L.amp2, 1 / L.t2, L.edge, L.windX, L.windZ, L.boil, i / n, (i + 1) / n, L.t1 / NOISE, L.cull, L.cullDist, L.far, L.seed], i * 24));
    const hal = (b: number) => { let f = 1, r = 0, k = (e.frame % 144) + 1; while (k > 0) { f /= b; r += f * (k % b); k = Math.floor(k / b); } return r - 0.5; }; // Halton, not R2: the engine's blue noise is animated with the R2 constants, and a sub-pixel position locked to a noise channel prints a pattern into the history
    const w = this.windAt(this.cirrus?.base ?? 9000), wl = Math.hypot(w[0], w[2]) || 1, wa = this.windAt(this.alto?.base ?? 5000); const ci = this.cirrus, ac = this.alto; const cu = this.layers.findIndex((l) => l.kind === 0); const rain = e.site.id === 'canyon' && cu >= 0;
    U.set('layer', a).set('info', [n, hal(2), hal(3), this.now()]).set('march', [this.mw, this.mh, 1 / this.mw, 1 / this.mh]).set('q', [q[1], q[2], q[3], q[4]]).set('sheet', [ci?.base ?? 0, ci ? ci.density * (ci.top - ci.base) * 1.6 : 0, ac?.base ?? 0, ac ? ac.density * (ac.top - ac.base) : 0])
      .set('sheetUV', [w[0] / wl, w[2] / wl, 1 / ((ci?.scale ?? 16000) * 2.6), 1 / this.altoTile()]).set('sheetOff', [w[0] * this.now(), w[2] * this.now(), wa[0] * this.now(), wa[2] * this.now()]).set('rain', rain ? [0.0011, 1900, 900, cu] : [0, 1, 1, 0])
      .set('hist', [this.valid && !e.cut ? 1 : 0, 14, this.shadowSize / q[5], this.mw ? e.renderW / this.mw : 1 / q[0]]).set('velocity', [...this.drift, e.site.id === 'canyon' ? 1.45 : 1.0])  .set('order', [...this.drawOrder().reverse(), 0, 0, 0].slice(0, 4)).set('tune', this.tune).set('shadow', [this.front.x, this.front.z, this.shadowSize, this.refAlt]);
    e.gpu.queue.writeBuffer(this.ubo, 0, U.data);
  }

  update(e: Engine, f: FrameInfo) {
    if (!this.p) return; this.applyTier(); if (!this.tier) return; this.advance(this.now());
    if (f.cut && this.ready) { const c = this.wantCentre(); if (Math.hypot(c.x - this.bake.x, c.z - this.bake.z) > 3000) this.warm(); }
    this.inside += (this.insideness(e.camera.pos) - this.inside) * (f.cut ? 1 : 1 - Math.exp(-f.dt * 9)); this.active = this.sets.length > 1 && this.inside > (this.active ? 0.3 : 0.55) ? 1 : 0; const m = this.sets[this.active]; if (m) { this.mw = m.w; this.mh = m.h; }
    this.upload(f.dt); }

  private wantCentre() {
    const e = this.e, c = e.camera.pos, s = e.sunDir; const k = (this.refAlt - e.groundAt(c[0], c[2])) / Math.max(s[1], 0.05); const t = this.shadowSize / 64; const g = (v: number) => Math.round(v / t) * t; return { x: g(c[0] + s[0] * k), z: g(c[2] + s[2] * k) };
  }
  private lightSlices(enc: GPUCommandEncoder, layer: number, z0: number, count: number) {
    const u = new ArrayBuffer(16); new Int32Array(u).set([layer, z0, count, 0]); this.e.gpu.queue.writeBuffer(this.lvU, 0, u); const c = enc.beginComputePass({ label: 'cloud light', ...this.e.timer.pass('cloud light') }); c.setPipeline(this.p.lv); c.setBindGroup(0, this.e.groups.frame); c.setBindGroup(1, this.e.groups.light); c.setBindGroup(2, this.g.bake); c.setBindGroup(3, this.g.lv); c.dispatchWorkgroups(LV.xy / 8, LV.xy / 8, count); c.end();
  }
  private shadowSlice(enc: GPUCommandEncoder, i: number, n: number) {
    if (i === 0) this.e.gpu.queue.writeBuffer(this.shUbo, 0, U.data); // the whole map uses the clouds of one instant
    const res = this.maps[0].width, y0 = Math.floor((i * res) / n), y1 = Math.floor(((i + 1) * res) / n); const p = enc.beginRenderPass({ label: 'cloud shadow', colorAttachments: [{ view: this.maps[1 - this.live].createView(), loadOp: i ? 'load' : 'clear', storeOp: 'store', clearValue: [1, 0, 0, 1] }], ...this.e.timer.pass('cloud shadow') });
    p.setPipeline(this.p.shadow); p.setBindGroup(0, this.e.groups.frame); p.setBindGroup(1, this.e.lightGroupExcept('cloudShadow')); p.setBindGroup(2, this.g.shadow); p.setScissorRect(0, y0, res, y1 - y0); p.draw(3); p.end();
  }
  private publish(now = false) { const dt = this.now() - this.bake.t; this.e.setCloudShadow(this.maps[this.live], { center: [this.bake.x + this.drift[0] * dt, this.bake.z + this.drift[2] * dt], size: this.shadowSize, refAlt: this.refAlt }, now); }

  compute(e: Engine, enc: GPUCommandEncoder, f: FrameInfo) {
    if (!this.tier || !this.layers.length || this.skip.includes('c')) return; const n = TIERS[this.tier][6];
    if (this.slice === 0) { this.front = { ...this.wantCentre(), t: this.now() }; U.set('shadow', [this.front.x, this.front.z, this.shadowSize, this.refAlt]); }
    this.shadowSlice(enc, this.slice, n); if (++this.slice >= n) { this.slice = 0; this.live = 1 - this.live; this.bake = { ...this.front }; }
    this.publish();
    if (e.frame % (this.tier === 1 ? 16 : 8) === 0) { const s = this.lvSlice++ % (LV.z * this.layers.length); this.lightSlices(enc, Math.floor(s / LV.z), s % LV.z, 1); }
  }

  env(e: Engine, enc: GPUCommandEncoder, face: number, count: number) {
    if (!this.tier || !this.p || this.skip.includes('e')) return;
    for (let i = 0; i < count; i++) {
      const f = (face + i) % 6; let p = enc.beginRenderPass({ label: 'cloud env', colorAttachments: [{ view: this.envTmp.createView(), loadOp: 'clear', storeOp: 'store' }], ...e.timer.pass('cloud env') }); p.setPipeline(this.p.env); p.setBindGroup(0, e.groups.frame); p.setBindGroup(1, e.lightGroupExcept('env')); p.setBindGroup(2, this.g.cloud); p.setBindGroup(3, this.envG[f]); p.draw(3); p.end();
      p = enc.beginRenderPass({ label: 'cloud env blit', colorAttachments: [{ view: this.envV[f], loadOp: 'load', storeOp: 'store' }] }); p.setPipeline(this.p.blit); p.setBindGroup(0, e.groups.frame); p.setBindGroup(1, this.g.blit); p.draw(3); p.end();
    }
  }

  volumetric(e: Engine, enc: GPUCommandEncoder) {
    const m = this.sets[this.active]; if (!this.tier || !m || this.skip.includes('v')) return; const i = this.flip; this.flip ^= 1; const T = e.targets, fg = e.groups.frame, lg = e.groups.light, cg = this.g.cloud;
    const pass = (label: string, to: GPURenderPassColorAttachment[], pipe: GPURenderPipeline, groups: GPUBindGroup[], verts = 3, n = 1) => { const p = enc.beginRenderPass({ label, colorAttachments: to, ...e.timer.pass(label) }); p.setPipeline(pipe); groups.forEach((g, k) => p.setBindGroup(k, g)); if (!this.skip.includes(label[6] + label[7])) p.draw(verts, n); p.end(); };
    const at = (t: GPUTexture, clearValue?: GPUColor): GPURenderPassColorAttachment => ({ view: t.createView(), loadOp: clearValue ? 'clear' : 'load', storeOp: 'store', clearValue }); const Z = [0, 0, 0, 0], none = [0, 0, 0, 1], FAR = 65500, far = [FAR, FAR, FAR, 0];
    if (this.layers.length) pass('cloud tiles', m.tileT.map((t) => at(t, Z)), this.p.tile, [fg, lg, cg, this.g.depth]);
    for (const l of this.drawOrder()) pass('cloud march', [at(m.lay[l].c, none), at(m.lay[l].d, far)], this.p.march[l], [fg, lg, cg, m.g['march' + l]], 6, m.tiles);
    if (!this.layers.length) enc.beginRenderPass({ label: 'cloud march none', colorAttachments: [at(m.lay[0].c, none), at(m.lay[0].d, far)] }).end();
    if (this.p.rain) pass('cloud rain', [at(m.rain.c, none), at(m.rain.d, far)], this.p.rain, [fg, lg, cg, this.g.depth]);
    pass('cloud combine', [at(m.c, none), at(m.d, Z)], this.p.combine, [fg, lg, cg, m.g.combine]);
    pass('cloud sieve', [at(m.mask, Z)], this.p.mask, [fg, m.g.cur]);
    pass('cloud stats', [at(m.stat[0], none), at(m.stat[1], Z), at(m.stat[2], [17, FAR, 0, 0])], this.p.stats, [fg, lg, m.g.stats, m.g.mask], 6, m.tiles);
    pass('cloud resolve', [at(this.hist[i].c, none), at(this.hist[i].d, [FAR, FAR, FAR, 14])], this.p.resolve, [fg, lg, m.g['res' + i], m.g.mask], 6, m.tiles);
    pass('cloud kompose', [at(T.hdr)], this.p.comp, [fg, lg, cg, m.g['comp' + i]], 6, m.tiles);
    pass('cloud velocity', [at(T.volVel, Z)], this.p.vel, [fg, lg, this.g['vel' + i], m.g.mask], 6, m.tiles); this.valid = true;
  }

  destroy() { this.freeSets(); for (const t of [this.noise, this.sheet, this.weather, this.vol, this.lv, this.dummy3, this.envTmp, this.dummy2, ...this.maps]) t?.destroy(); }
}

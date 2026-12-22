// The renderer: frame graph, shared resources, module interface, shadow cascades.
import { Atmosphere } from './atmosphere.ts';
import { buffer, GpuTimer, group, layout, shader, texture, type GPU } from './gpu.ts';
import { Lighting, SHADE_WGSL } from './lighting.ts';
import { clamp, DEG, EARTH_R, m4, quat, sunPosition, v3, type M4, type Quat, type V3 } from './math.ts';
import { Post } from './post.ts';
import { TextureTools } from './textures.ts';
import type { SitePack } from './sitepack.ts';
import type { SiteDef } from '../sites/types.ts';
import { FRAME_WGSL, FrameUniforms as U, GBUFFER_WGSL, LIGHT_WGSL } from './wgsl.ts';

export interface Camera {
  pos: V3; quat: Quat;
  /** vertical field of view, radians */ fovY: number; near: number;
  /** exposure bias, EV */ ev: number;
  /** 0 = off, 0.5 = 180° shutter */ shutter: number;
  /** f-number; 0 = no depth of field. focus in metres */ aperture: number; focus: number;
}
export interface Look {
  ev: number; /** > 0 locks the exposure */ fixedExposure: number; bloom: number; vignette: number; grain: number; ca: number; saturation: number; contrast: number; temp: number; tint: number;
  /** 0 … 1 fade to black */ fade: number; /** fraction of the height covered by each black bar */ letterbox: number; sharpen: number; flare: number; lift: V3; /** 0 … 1 local tone mapping */ local: number;
}
export interface Quality { renderScale: number; ao: boolean; motionBlur: boolean; dof: boolean; clouds: 0 | 1 | 2 | 3; vegetation: 0 | 1 | 2 | 3 }

export interface FrameInfo { time: number; dt: number; frame: number; camera: Camera; /** world distance the camera moved */ cut: boolean;
  /** static shadow cascades that will be redrawn this frame, known before compute(): cull for them on the GPU. Matrix: F.staticShadow[index] */ staticDue: { index: number; radius: number; center: V3; texel: number }[] }
export interface ShadowView {
  /** group 1 for shadow pipelines */ group: GPUBindGroup; offset: number;
  kind: 'static' | 'dynamic'; index: number; /** half extent, m */ radius: number; /** world centre */ center: V3; /** size of one shadow texel, m */ texel: number;
}

/** Everything drawable implements this. All hooks are optional except name. */
export interface EngineModule {
  name: string;
  init?(e: Engine): Promise<void> | void;
  /** render targets changed size */ resize?(e: Engine): void;
  /** CPU work, uploads. Runs after the camera is final. */ update?(e: Engine, f: FrameInfo): void;
  /** compute passes before any drawing */ compute?(e: Engine, enc: GPUCommandEncoder, f: FrameInfo): void;
  /** depth-only. Static views are re-rendered only when a cascade moves; dynamic views every frame. */ shadow?(e: Engine, pass: GPURenderPassEncoder, view: ShadowView): void;
  /** g-buffer draw order, low first (default 0). Expensive surfaces go last so that everything in front of them hides them for free */ gbufferOrder?: number;
  /** opaque + alpha-tested geometry */ gbuffer?(e: Engine, pass: GPURenderPassEncoder, f: FrameInfo): void;
  /** full control between lighting and transparents (clouds). hdr/depth/volVel are in e.targets */ volumetric?(e: Engine, enc: GPUCommandEncoder, f: FrameInfo): void;
  /** blended geometry into HDR, depth-tested, read-only depth */ forward?(e: Engine, pass: GPURenderPassEncoder, f: FrameInfo): void;
  /** add to the reflection cube (faces `face … face+count-1`, already filled with sky and ground) */ env?(e: Engine, enc: GPUCommandEncoder, face: number, count: number, cube: GPUTexture): void;
  destroy?(): void;
}

export const SHADOW_WGSL = /* wgsl */ `
struct ShadowV { m: mat4x4f, info: vec4f }; // info: texel size, radius, is dynamic
@group(1) @binding(0) var<uniform> S: ShadowV;
/** flat camera-relative position -> shadow clip */
fn relToShadow(rel: vec3f) -> vec4f { return S.m * vec4f(rel, 1.0); }
`;
export const HDR: GPUTextureFormat = 'rgba16float';
export const DEPTH: GPUTextureFormat = 'depth32float';
const GB: GPUTextureFormat[] = ['rgba8unorm-srgb', 'rgba16float', 'rgba8unorm', 'rg16float'];
const DYN_RES = 2048;

export interface GeoPipe {
  label: string; code: string;
  /** layouts of groups 2 and 3 */ layouts?: GPUBindGroupLayout[]; buffers?: GPUVertexBufferLayout[]; cull?: GPUCullMode; topology?: GPUPrimitiveTopology;
  vs?: string; fs?: string; constants?: Record<string, number>; /** default true */ depthWrite?: boolean; depthCompare?: GPUCompareFunction; blend?: GPUBlendState; depthBias?: number; depthBiasSlope?: number;
  /** forward only: `fs` also returns @location(1) vec4f(velocity.xy, 0, coverage), so thin or fast blended things survive temporal filtering */ velocity?: boolean;
}

export class Engine {
  camera: Camera = { pos: [0, 100, 0], quat: [0, 0, 0, 1], fovY: 60 * DEG, near: 0.08, ev: 0, shutter: 0.5, aperture: 0, focus: 10 };
  look: Look = { ev: 0, fixedExposure: 0, bloom: 0.055, vignette: 0.35, grain: 0.5, ca: 0.0011, saturation: 1.16, contrast: 1.5, temp: 0, tint: 0, fade: 0, letterbox: 0, sharpen: 0.8, flare: 1, lift: [0, 0, 0], local: 1 };
  quality: Quality = { renderScale: 0.75, ao: true, motionBlur: true, dof: true, clouds: 2, vegetation: 2 };
  sunDir: V3 = [0.4, 0.5, -0.3]; sunColor: V3 = [20, 20, 20]; sunInfo = { azimuth: 0, elevation: 0 };
  /** what the dynamic shadow cascades follow, and their radii in metres */
  shadowFocus: V3 = [0, 0, 0]; dynRadius: [number, number] = [4.5, 36]; staticRadius: [number, number, number] = [170, 1000, 6500];
  interior: { color: V3; amount: number } = { color: [1, 1, 1], amount: 0 };
  /** oriented box of the aircraft cabin in world space: whoever is inside gets the cabin's light instead of the sky's */ cabin: { center: V3; quat: Quat; half: V3 } | null = null;
  outW = 0; outH = 0; renderW = 0; renderH = 0; time = 0; frame = 0; cut = true; warm = true;
  /** offline capture: motion blur covers half of the frame interval, like a film camera */ film = false;
  readonly modules: EngineModule[] = [];
  readonly tex: TextureTools; readonly timer: GpuTimer; atmosphere!: Atmosphere; readonly lighting: Lighting; readonly post: Post;
  layouts!: { frame: GPUBindGroupLayout; light: GPUBindGroupLayout; empty: GPUBindGroupLayout; shadow: GPUBindGroupLayout };
  groups!: { frame: GPUBindGroup; light: GPUBindGroup; empty: GPUBindGroup };
  samplers!: { linear: GPUSampler; repeat: GPUSampler; nearest: GPUSampler; shadow: GPUSampler };
  targets!: { albedo: GPUTexture; normal: GPUTexture; misc: GPUTexture; velocity: GPUTexture; depth: GPUTexture; hdr: GPUTexture; volVel: GPUTexture };
  /** r = sun transmittance through clouds, g = mean blocker altitude. A cloud module replaces it via setCloudShadow(). */
  cloudShadow = { center: [0, 0] as [number, number], size: 40000, refAlt: 0, enabled: false }; private cloudTex!: GPUTexture;
  private frameBuf: GPUBuffer; private stShadow!: GPUTexture; private dyShadow!: GPUTexture; private shadowBuf!: GPUBuffer; private shadowGroup!: GPUBindGroup; private stViews: GPUTextureView[] = []; private dyViews: GPUTextureView[] = [];
  private cascades = [0, 1, 2].map(() => ({ center: [0, 0, 0] as V3, valid: false, dirty: true, range: 1, w: 1, leaving: false }));
  private lightRes!: GPUTexture[]; private lightCache = new Map<string, GPUBindGroup>(); private prevVP: M4 = m4.identity(); private prevPos: V3 = [0, 0, 0]; private dummy!: Record<string, GPUTexture>; private noiseTex!: GPUTexture;
  private vpNJ: M4 = m4.identity(); sampleCount = 0;

  /** texels across one static shadow cascade; a quarter of the memory on phones */ readonly staticRes: number;
  constructor(readonly gpu: GPU, public site: SiteDef, public pack: SitePack | null, opts: { perf?: boolean } = {}) {
    this.staticRes = gpu.has.bc ? 4096 : 2048; this.tex = new TextureTools(gpu); this.timer = new GpuTimer(gpu, !!opts.perf); this.lighting = new Lighting(this); this.post = new Post(this);
    this.frameBuf = buffer(gpu, 'frame', U.size, GPUBufferUsage.UNIFORM);
    const s = sunPosition(new Date(site.timeUTC), site.lat, site.lon); this.sunDir = s.dir; this.sunInfo = s;
    this.look.ev = site.ev + 0.15; this.look.temp = site.grade.temp; this.look.tint = site.grade.tint; this.look.saturation = site.grade.saturation * 1.12; this.look.contrast = site.grade.contrast * 1.5;
  }
  add(m: EngineModule) { this.modules.push(m); return this; }

  async init(progress: (f: number, label: string) => void = () => {}) {
    const { gpu, pack } = this; const d = gpu.device; await this.tex.init();
    this.samplers = {
      linear: d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' }), nearest: d.createSampler({}),
      repeat: d.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat', maxAnisotropy: 4 }),
      shadow: d.createSampler({ compare: 'greater-equal', magFilter: 'linear', minFilter: 'linear' }),
    };
    const hType: GPUTextureSampleType = 'float';
    this.layouts = {
      frame: layout(gpu, 'frame', [{ uniform: 'vfc' }, { sampler: 'vfc' }, { sampler: 'vfc' }, { sampler: 'vfc' }, { tex: 'vfc' }, { tex: 'vfc', type: hType, dim: '2d-array' }, { tex: 'vfc', dim: '2d-array' }, { tex: 'vfc', dim: '2d-array' }]),
      light: layout(gpu, 'light', [{ tex: 'vfc' }, { tex: 'vfc' }, { tex: 'vfc' }, { tex: 'vfc', dim: '3d' }, { tex: 'vfc', dim: '3d' }, { tex: 'vfc', dim: 'cube' }, { storage: 'vfc' }, { sampler: 'vfc', type: 'comparison' }, { tex: 'vfc', type: 'depth', dim: '2d-array' }, { tex: 'vfc', type: 'depth', dim: '2d-array' }, { tex: 'vfc', dim: '2d-array' }, { tex: 'vfc' }]),
      empty: d.createBindGroupLayout({ label: 'empty', entries: [] }), shadow: layout(gpu, 'shadow view', [{ uniform: 'v', dynamic: true }]),
    };
    this.noiseTex = await this.blueNoise();
    const flat = (label: string, f: GPUTextureFormat, bytes: ArrayBufferView, row: number) => { const t = texture(gpu, label, 4, 4, f, { layers: 2, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST }); for (let l = 0; l < 2; l++) gpu.queue.writeTexture({ texture: t, origin: [0, 0, l] }, bytes as BufferSource, { bytesPerRow: row, rowsPerImage: 4 }, [4, 4]); return t; };
    this.dummy = {
      height: flat('flat height', gpu.has.f32filter ? 'r32float' : 'r16float', gpu.has.f32filter ? new Float32Array(16).fill(this.site.lzAlt) : new Float16Array(16).fill(this.site.lzAlt), gpu.has.f32filter ? 16 : 8),
      aux: flat('flat aux', 'rgba8unorm', new Uint8Array(64).map((_, i) => [0, 0, 0, 255][i & 3]), 16), color: flat('flat colour', 'rgba8unorm-srgb', new Uint8Array(64).map((_, i) => [128, 120, 105, 255][i & 3]), 16),
      lut: texture(gpu, 'dummy lut', 4, 4, 'rgba16float'), lut3: texture(gpu, 'dummy 3d', 4, 4, 'rgba16float', { dim: '3d', layers: 4, usage: 7 }), cube: texture(gpu, 'dummy cube', 4, 4, 'rgba16float', { layers: 6 }), arr: texture(gpu, 'dummy arr', 4, 4, 'rgba16float', { layers: 2 }),
    };
    this.cloudTex = this.dummy.lut;
    this.groups = { frame: null!, light: null!, empty: d.createBindGroup({ layout: this.layouts.empty, entries: [] }) };
    this.rebuildFrameGroup();
    const du = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT;
    this.stShadow = texture(gpu, 'static shadow', this.staticRes, this.staticRes, DEPTH, { layers: 3, usage: du }); this.dyShadow = texture(gpu, 'dynamic shadow', DYN_RES, DYN_RES, DEPTH, { layers: 2, usage: du });
    for (let i = 0; i < 3; i++) this.stViews.push(this.stShadow.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 })); for (let i = 0; i < 2; i++) this.dyViews.push(this.dyShadow.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 }));
    this.shadowBuf = buffer(gpu, 'shadow views', 256 * 5, GPUBufferUsage.UNIFORM); this.shadowGroup = d.createBindGroup({ layout: this.layouts.shadow, entries: [{ binding: 0, resource: { buffer: this.shadowBuf, size: 80 } }] });
    this.atmosphere = new Atmosphere(this, pack ? pack.n : 2); this.rebuildLight();
    progress(0.1, 'Sky'); await Promise.all([this.atmosphere.init(), this.lighting.init(), this.post.init()]);
    this.writeFrame(1 / 60); const enc = d.createCommandEncoder(); this.atmosphere.bakeStatic(enc); gpu.queue.submit([enc.finish()]);
    if (pack) await this.atmosphere.bakeTerrainShade(pack.n);
    let k = 0; await Promise.all(this.modules.map(async (m) => { await m.init?.(this); progress(0.2 + (0.8 * ++k) / this.modules.length, m.name); }));
    this.resize(true);
  }

  private async blueNoise(): Promise<GPUTexture> {
    const t = texture(this.gpu, 'blue noise', 128, 128, 'rgba8unorm'); const px = new Uint8Array(128 * 128 * 4);
    try { const r = await fetch('assets/engine/bluenoise128.bin'); if (r.ok) { const b = new Uint8Array(await r.arrayBuffer()); if (b.length === px.length) px.set(b); } } catch { /* fall through */ }
    if (!px[1] && !px[5] && !px[9]) for (let i = 0; i < px.length; i++) px[i] = Math.random() * 256;
    this.gpu.queue.writeTexture({ texture: t }, px, { bytesPerRow: 512 }, [128, 128]); return t;
  }
  private rebuildFrameGroup() {
    const { gpu, pack: p, samplers: s, dummy: y } = this; const a = (t: GPUTexture) => t.createView({ dimension: '2d-array' });
    this.groups.frame = group(gpu, 'frame', this.layouts.frame, [this.frameBuf, s.linear, s.repeat, s.nearest, this.noiseTex, a(p ? p.heightTex : y.height), a(p ? p.auxTex : y.aux), a(p ? p.colorTex : y.color)]);
  }
  private lightViews(except = ''): (GPUTextureView | GPUBuffer | GPUSampler)[] {
    const a = this.atmosphere, y = this.dummy; const x = (n: string) => n === except;
    return [(x('transmittance') ? y.lut : a.transmittance).createView(), (x('multiScat') ? y.lut : a.multiScat).createView(), (x('skyView') ? y.lut : a.skyView).createView(),
      (x('ap') ? y.lut3 : a.apS).createView(), (x('ap') ? y.lut3 : a.apT).createView(), (x('env') ? y.cube : a.env).createView({ dimension: 'cube' }), a.shBuf, this.samplers.shadow,
      this.stShadow.createView({ dimension: '2d-array' }), this.dyShadow.createView({ dimension: '2d-array' }), (x('terrainShade') ? y.arr : a.terrainShade).createView({ dimension: '2d-array' }), (x('cloudShadow') ? y.lut : this.cloudTex).createView()];
  }
  private rebuildLight() { this.lightCache.clear(); this.groups.light = group(this.gpu, 'light', this.layouts.light, this.lightViews()); }
  /** Light group with one resource stubbed, for passes that write that resource. */
  lightGroupExcept(name: 'transmittance' | 'multiScat' | 'skyView' | 'ap' | 'env' | 'terrainShade' | 'cloudShadow'): GPUBindGroup {
    let g = this.lightCache.get(name); if (!g) this.lightCache.set(name, (g = group(this.gpu, 'light -' + name, this.layouts.light, this.lightViews(name)))); return g;
  }
  private cloudNext: { tex: GPUTexture; p: { center: [number, number]; size: number; refAlt: number } } | null = null;
  /** Ground shadow of the clouds. Map and position change hands together at the start of the next frame: a map one frame ahead of its position throws every shadow off by a grid step for that frame. `now` = in this frame, allowed before its first pass is recorded. */
  setCloudShadow(tex: GPUTexture, p: { center: [number, number]; size: number; refAlt: number }, now = false) { this.cloudNext = { tex, p }; if (now) { this.takeCloudShadow(); const o = U.offset('cloudShadow'); this.gpu.queue.writeBuffer(this.frameBuf, o * 4, U.data, o * 4, 16); } }
  private takeCloudShadow() { const n = this.cloudNext, k = this.cloudShadow; if (n) { this.cloudNext = null; if (this.cloudTex !== n.tex) { this.cloudTex = n.tex; this.rebuildLight(); } Object.assign(k, n.p, { enabled: true }); } U.set('cloudShadow', [k.center[0], k.center[1], 1 / k.size, k.refAlt]); }

  // ---------------------------------------------------------------- pipeline helpers. Module bind groups always sit at @group(2) and @group(3).
  private geo(o: GeoPipe, g1: GPUBindGroupLayout, code: string, frag: { targets: GPUColorTargetState[] } | null, depth: Partial<GPUDepthStencilState>) {
    const m = shader(this.gpu, o.label, code);
    return this.gpu.device.createRenderPipelineAsync({
      label: o.label, layout: this.gpu.device.createPipelineLayout({ bindGroupLayouts: [this.layouts.frame, g1, ...(o.layouts ?? [])] }),
      vertex: { module: m, entryPoint: o.vs ?? 'vs', buffers: o.buffers ?? [], constants: o.constants }, fragment: frag ? { module: m, entryPoint: o.fs ?? 'fs', targets: frag.targets, constants: o.constants } : undefined,
      primitive: { topology: o.topology ?? 'triangle-list', cullMode: o.cull ?? 'back', frontFace: 'ccw' },
      depthStencil: { format: DEPTH, depthWriteEnabled: o.depthWrite ?? true, depthCompare: o.depthCompare ?? 'greater', ...depth },
    });
  }
  /** Vertex `vs`, fragment `fs` returning GBufOut (use packGBuffer). */
  gbufferPipeline(o: GeoPipe) { return this.geo(o, this.layouts.empty, FRAME_WGSL + GBUFFER_WGSL + o.code, { targets: GB.map((format) => ({ format })) }, { depthBias: o.depthBias ?? 0, depthBiasSlopeScale: o.depthBiasSlope ?? 0 }); }
  /** Depth only. `vs` must output relToShadow(rel); add a fragment entry (fs) only for alpha test (no outputs). */
  shadowPipeline(o: GeoPipe) { return this.geo(o, this.layouts.shadow, FRAME_WGSL + SHADOW_WGSL + o.code, o.fs ? { targets: [] } : null, { depthBias: o.depthBias ?? -2, depthBiasSlopeScale: o.depthBiasSlope ?? -1.5 }); }
  /** Blended into HDR after lighting. `fs` returns vec4f premultiplied radiance; light with shadeSurface() and apply aerial(). */
  forwardPipeline(o: GeoPipe) {
    return this.geo({ depthWrite: false, depthCompare: 'greater-equal', ...o }, this.layouts.light, FRAME_WGSL + LIGHT_WGSL + GBUFFER_WGSL + SHADE_WGSL + o.code, {
      targets: [{ format: HDR, blend: o.blend ?? { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } } },
        { format: GB[3], writeMask: o.velocity ? GPUColorWrite.ALL : 0, blend: o.velocity ? { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } } : undefined }],
    }, {});
  }

  // ---------------------------------------------------------------- frame
  /** Output size in physical pixels. */
  setSize(w: number, h: number) { w = Math.max(16, w | 0) & ~1; h = Math.max(16, h | 0) & ~1; if (w === this.outW && h === this.outH) return; this.outW = w; this.outH = h; this.gpu.canvas.width = w; this.gpu.canvas.height = h; if (this.targets) this.resize(true); }
  resize(force = false) {
    if (!this.outW) { this.outW = this.gpu.canvas.width & ~1; this.outH = this.gpu.canvas.height & ~1; }
    const w = Math.round((this.outW * this.quality.renderScale) / 2) * 2, h = Math.round((this.outH * this.quality.renderScale) / 2) * 2; if (!force && w === this.renderW && h === this.renderH) return;
    this.renderW = w; this.renderH = h; const { gpu } = this; if (this.targets) for (const t of Object.values(this.targets)) t.destroy();
    const T = (n: string, f: GPUTextureFormat, s = 1) => texture(gpu, n, Math.ceil(w / s), Math.ceil(h / s), f, { usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST });
    this.targets = { albedo: T('gb albedo', GB[0]), normal: T('gb normal', GB[1]), misc: T('gb misc', GB[2]), velocity: T('gb velocity', GB[3]), depth: T('depth', DEPTH), hdr: T('hdr', HDR), volVel: T('vol velocity', HDR, 2) };
    this.post.resize(); this.lighting.resize(); for (const m of this.modules) m.resize?.(this); if (force) this.cut = true;
  }
  /** Mark static shadow cascades for redraw (geometry streamed in, sun moved). */
  invalidateStaticShadows() { for (const c of this.cascades) c.dirty = true; }

  private lightBasis() { const z = this.sunDir; const x = v3.norm(v3.cross(Math.abs(z[1]) > 0.99 ? [0, 0, -1] : [0, 1, 0], z)); return { x, y: v3.cross(z, x), z }; }
  /** flat camera-relative -> shadow clip for a cascade centred at `c` */
  private shadowMatrix(c: V3, r: number, range: number): M4 {
    const { x, y, z } = this.lightBasis(); const o = v3.sub(this.camera.pos, c); const zr = 0.5 / range;
    return new Float32Array([x[0] / r, y[0] / r, z[0] * zr, 0, x[1] / r, y[1] / r, z[1] * zr, 0, x[2] / r, y[2] / r, z[2] * zr, 0, v3.dot(o, x) / r, v3.dot(o, y) / r, 0.5 + v3.dot(o, z) * zr, 1]);
  }
  /** snap to texels in light space so edges do not crawl */
  private snap(c: V3, texel: number): V3 { const { x, y, z } = this.lightBasis(); const a = Math.round(v3.dot(c, x) / texel) * texel, b = Math.round(v3.dot(c, y) / texel) * texel; return v3.add(v3.add(v3.scale(x, a), v3.scale(y, b)), v3.scale(z, v3.dot(c, z))); }

  groundAt(x: number, z: number) { return this.pack ? this.pack.heightAt(x, z) : this.site.lzAlt; }

  private planStatic(dt: number): number[] {
    const c = this.camera.pos; const g = this.groundAt(c[0], c[2]); const agl = Math.max(0, c[1] - g); const fwd = quat.rotate(this.camera.quat, [0, 0, -1]); const todo: number[] = [];
    for (let i = 0; i < 3; i++) {
      const k = this.cascades[i], r = this.staticRadius[i]; const need = agl < r * 5; if (!need && i < 2) { continue; }
      const ahead = Math.min(r * 0.45, agl * 0.6 + r * 0.3); const hl = Math.hypot(fwd[0], fwd[2]); const px = i === 2 ? 0 : c[0] + (fwd[0] / Math.max(hl, 0.2)) * ahead * Math.min(1, hl * 1.5), pz = i === 2 ? 0 : c[2] + (fwd[2] / Math.max(hl, 0.2)) * ahead * Math.min(1, hl * 1.5);
      const want: V3 = [px, this.groundAt(px, pz), pz]; if (i === 2 && Math.hypot(c[0], c[2]) > r * 0.55) { want[0] = c[0]; want[2] = c[2]; want[1] = g; }
      if (k.dirty || !k.valid || Math.hypot(want[0] - k.center[0], want[2] - k.center[2]) > r * (i === 2 ? 0.6 : 0.4)) {
        const now = this.warm || this.cut || !k.valid || i === 2; if (!now) { k.leaving = true; if (k.w > 0 || todo.length) continue; } else if (todo.length && !this.warm && !this.cut) continue;
        k.center = this.snap(want, (2 * r) / this.staticRes); k.range = r + 2600; k.leaving = false; if (now) k.w = 1; todo.push(i);
      }
    }
    // at most one cascade is on its way out at a time
    let busy = false; for (const k of this.cascades) { const out = k.leaving && !busy; if (out) busy = true; k.w = clamp(k.w + (out ? -dt : dt) / 0.28); }
    return todo;
  }

  private writeFrame(dt: number) {
    this.takeCloudShadow();
    const c = this.camera, s = this.site, a = s.atmosphere; const asp = (this.outW || 16) / (this.outH || 9); const view = m4.viewRot(c.quat);
    const n = Math.min(32, Math.max(8, Math.ceil(8 / this.quality.renderScale ** 2))); const i = (this.frame % n) + 1; const hal = (b: number) => { let f = 1, r = 0, k = i; while (k > 0) { f /= b; r += f * (k % b); k = Math.floor(k / b); } return r; };
    const jx = this.renderW ? ((hal(2) - 0.5) * 2) / this.renderW : 0, jy = this.renderH ? ((hal(3) - 0.5) * 2) / this.renderH : 0;
    const pNJ = m4.perspective(c.fovY, asp, c.near); const p = pNJ.slice(); p[8] -= jx; p[9] -= jy; const vp = m4.mul(p, view); const vpNJ = m4.mul(pNJ, view); this.vpNJ = vpNJ; if (this.cut) { this.prevVP = vpNJ; this.prevPos = v3.copy(c.pos); }
    const px = U.f32[U.offset('jitter')], py = U.f32[U.offset('jitter') + 1]; const beta = 1e-6; const mie = a.mie * 3.996; const tint = a.mieTint; const ck = this.cloudShadow; const cl = s.clouds;
    U.set('viewProj', vp).set('viewProjNJ', vpNJ).set('prevViewProj', this.prevVP).set('invViewProj', m4.invert(vp)).set('view', view).set('proj', p).set('camPos', c.pos).set('time', this.time).set('camDelta', v3.sub(c.pos, this.prevPos)).set('dt', dt)
      .set('sunDir', this.sunDir).set('halfInvR', 0.5 / EARTH_R).set('sunColor', this.sunColor).set('cosSunRadius', Math.cos(0.2666 * DEG)).set('camRight', quat.rotate(c.quat, [1, 0, 0])).set('tanHalfFovY', Math.tan(c.fovY / 2)).set('camUp', quat.rotate(c.quat, [0, 1, 0])).set('aspect', asp)
      .set('camFwd', quat.rotate(c.quat, [0, 0, -1])).set('near', c.near).set('renderSize', [this.renderW, this.renderH]).set('invRenderSize', [1 / (this.renderW || 1), 1 / (this.renderH || 1)]).set('outputSize', [this.outW, this.outH]).set('invOutputSize', [1 / (this.outW || 1), 1 / (this.outH || 1)])
      .set('prevJitter', [px, py]).set('jitter', [jx, jy]).set('frame', this.frame).set('flags', 0).set('lzAlt', s.lzAlt).set('apMaxDist', 180000).set('wind', this.windAtGround()).set('gust', 0)
      .set('rayleigh', [5.802 * beta, 13.558 * beta, 33.1 * beta]).set('rayleighH', 8000).set('mieS', [mie * tint[0] * beta, mie * tint[1] * beta, mie * tint[2] * beta]).set('mieH', a.mieHeight).set('mieA', [mie * 0.11 * beta, mie * 0.115 * beta, mie * 0.13 * beta]).set('mieG', a.mieG)
      .set('ozone', [0.65 * a.ozone * beta, 1.881 * a.ozone * beta, 0.085 * a.ozone * beta]).set('groundLevel', s.lzAlt).set('groundAlbedo', a.groundAlbedo).set('mistDensity', a.mist?.density ?? 0).set('mist', a.mist ? [a.mist.base, a.mist.top, a.mist.density, 1 / 420] : [0, 0, 0, 0])
      .set('snow', s.snow ? [s.snow.line, s.snow.fade, s.snow.amount, 0] : [1e6, 1, 0, 0]).set('cloudSlab', cl.length ? [Math.min(...cl.map((x) => x.base)), Math.max(...cl.map((x) => x.top)), ck.enabled ? 1 : 0, 0] : [0, 0, 0, 0])
      .set('terrainInfo', this.pack ? [this.pack.n, this.pack.half0, this.pack.heightRes, this.pack.colorRes] : [1, 1e7, 4, 4]).set('interior', [...this.interior.color, this.interior.amount]);
    const cb = this.cabin, us = new Float32Array(16); if (cb) { us.set([...v3.sub(cb.center, c.pos), 1]); ([[1, 0, 0], [0, 1, 0], [0, 0, 1]] as V3[]).forEach((x, k) => us.set(v3.scale(quat.rotate(cb.quat, x), 1 / cb.half[k]), 4 + k * 4)); } U.set('user', us);
    const st = new Float32Array(48), si = new Float32Array(12), dy = new Float32Array(32), di = new Float32Array(8);
    this.cascades.forEach((k, j) => { const r = this.staticRadius[j]; st.set(this.shadowMatrix(k.center, r, k.range || 1), j * 16); si.set([(2 * r) / this.staticRes, k.valid ? k.w : 0, r, 2 * k.range], j * 4); });
    for (let j = 0; j < 2; j++) { const r = this.dynRadius[j], tx = (2 * r) / DYN_RES; const m = this.shadowMatrix(this.snap(this.shadowFocus, tx), r, 1600); dy.set(m, j * 16); di.set([tx, 1, r, 3200], j * 4); }
    U.set('staticShadow', st).set('staticShadowInfo', si).set('dynShadow', dy).set('dynShadowInfo', di); this.gpu.queue.writeBuffer(this.frameBuf, 0, U.data);
  }
  private windAtGround(): V3 { const w = this.site.wind[0]; if (!w) return [0, 0, 0]; const a = (w.from + 180) * DEG; return [Math.sin(a) * w.speed, 0, -Math.cos(a) * w.speed]; }

  /** Sun position in screen uv and whether it is in front of the camera. */
  sunScreen(): { uv: [number, number]; visible: number } {
    const m = this.vpNJ, d = this.sunDir; const x = m[0] * d[0] + m[4] * d[1] + m[8] * d[2], y = m[1] * d[0] + m[5] * d[1] + m[9] * d[2], w = m[3] * d[0] + m[7] * d[1] + m[11] * d[2]; if (w <= 0.01) return { uv: [9, 9], visible: 0 };
    const u = 0.5 + (0.5 * x) / w, v = 0.5 - (0.5 * y) / w; const e = Math.max(Math.abs(u - 0.5), Math.abs(v - 0.5)); return { uv: [u, v], visible: clamp((0.62 - e) / 0.1) };
  }
  /** Project a world point: uv in 0…1 (y down) and view depth, or null when behind the camera. Curvature included. */
  project(p: V3): { x: number; y: number; depth: number } | null {
    const r = v3.sub(p, this.camera.pos); r[1] -= (r[0] * r[0] + r[2] * r[2]) / (2 * EARTH_R); const m = this.vpNJ; const w = m[3] * r[0] + m[7] * r[1] + m[11] * r[2]; if (w <= 0.05) return null;
    return { x: 0.5 + (0.5 * (m[0] * r[0] + m[4] * r[1] + m[8] * r[2])) / w, y: 0.5 - (0.5 * (m[1] * r[0] + m[5] * r[1] + m[9] * r[2])) / w, depth: w };
  }

  /** Call on every hard camera cut: drops temporal history and re-adapts exposure instantly. */
  cutTo() { this.cut = true; }

  render(dt: number, output?: GPUTextureView) {
    const { gpu, timer: t } = this; const d = gpu.device; this.time += dt; const todo = this.planStatic(Math.max(dt, 1e-3)); for (const i of todo) this.cascades[i].valid = true;
    const f: FrameInfo = { time: this.time, dt, frame: this.frame, camera: this.camera, cut: this.cut, staticDue: todo.map((index) => ({ index, radius: this.staticRadius[index], center: this.cascades[index].center, texel: (2 * this.staticRadius[index]) / this.staticRes })) };
    this.writeFrame(dt); for (const m of this.modules) m.update?.(this, f);
    t.begin(); const enc = d.createCommandEncoder({ label: 'frame' }); const T = this.targets;
    for (const m of this.modules) m.compute?.(this, enc, f);
    this.atmosphere.update(enc, this.warm || this.cut, (face, count) => { for (const m of this.modules) m.env?.(this, enc, face, count, this.atmosphere.envSrc); });
    // shadows
    const sv = (slot: number, m: Float32Array, info: number[]) => { const b = new Float32Array(20); b.set(m); b.set(info, 16); gpu.queue.writeBuffer(this.shadowBuf, slot * 256, b); };
    const draw = (view: GPUTextureView, v: ShadowView) => { const p = enc.beginRenderPass({ label: 'shadow', colorAttachments: [], depthStencilAttachment: { view, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' }, ...t.pass(v.kind + ' shadow') }); p.setBindGroup(0, this.groups.frame); p.setBindGroup(1, v.group, [v.offset]); for (const m of this.modules) m.shadow?.(this, p, v); p.end(); };
    const so = U.offset('staticShadow'), dO = U.offset('dynShadow');
    for (const i of todo) { const k = this.cascades[i], r = this.staticRadius[i]; k.dirty = false; sv(i, U.f32.subarray(so + i * 16, so + i * 16 + 16), [(2 * r) / this.staticRes, r, 0, 0]); draw(this.stViews[i], { group: this.shadowGroup, offset: i * 256, kind: 'static', index: i, radius: r, center: k.center, texel: (2 * r) / this.staticRes }); }
    for (let i = 0; i < 2; i++) { const r = this.dynRadius[i]; sv(3 + i, U.f32.subarray(dO + i * 16, dO + i * 16 + 16), [(2 * r) / DYN_RES, r, 1, 0]); draw(this.dyViews[i], { group: this.shadowGroup, offset: (3 + i) * 256, kind: 'dynamic', index: i, radius: r, center: this.shadowFocus, texel: (2 * r) / DYN_RES }); }
    // geometry
    const g = enc.beginRenderPass({ label: 'gbuffer', colorAttachments: [T.albedo, T.normal, T.misc, T.velocity].map((x) => ({ view: x.createView(), loadOp: 'clear' as const, storeOp: 'store' as const, clearValue: [0, 0, 0, 0] })), depthStencilAttachment: { view: T.depth.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' }, ...t.pass('gbuffer') });
    g.setBindGroup(0, this.groups.frame); g.setBindGroup(1, this.groups.empty); for (const m of [...this.modules].sort((a, b) => (a.gbufferOrder ?? 0) - (b.gbufferOrder ?? 0))) m.gbuffer?.(this, g, f); g.end();
    this.lighting.run(enc);
    const vv = enc.beginRenderPass({ label: 'clear vol', colorAttachments: [{ view: T.volVel.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] }); vv.end();
    for (const m of this.modules) m.volumetric?.(this, enc, f);
    if (this.modules.some((m) => m.forward)) {
      const p = enc.beginRenderPass({ label: 'forward', colorAttachments: [{ view: T.hdr.createView(), loadOp: 'load', storeOp: 'store' }, { view: T.velocity.createView(), loadOp: 'load', storeOp: 'store' }], depthStencilAttachment: { view: T.depth.createView(), depthReadOnly: true }, ...t.pass('forward') });
      p.setBindGroup(0, this.groups.frame); p.setBindGroup(1, this.groups.light); for (const m of this.modules) m.forward?.(this, p, f); p.end();
    }
    this.post.run(enc, output ?? gpu.context.getCurrentTexture().createView(), dt);
    const done = t.end(enc); gpu.queue.submit([enc.finish()]); done?.(); this.post.readBack();
    this.prevVP = this.vpNJ; this.prevPos = v3.copy(this.camera.pos); this.cut = false; if (this.frame > 1) this.warm = false; this.frame++;
  }
}

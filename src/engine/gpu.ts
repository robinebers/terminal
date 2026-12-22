// WebGPU device, resource helpers and a tiny uniform-struct layouter.

export interface GPU {
  device: GPUDevice;
  queue: GPUQueue;
  adapter: GPUAdapter;
  canvas: HTMLCanvasElement;
  context: GPUCanvasContext;
  format: GPUTextureFormat;
  has: { timestamp: boolean; bc: boolean; f16: boolean; f32filter: boolean; indirectFirst: boolean };
  /** set when the device is lost or a validation error is raised; the harness reads it */
  errors: string[];
  /** Gives all graphics memory back now and closes the device. Destroying the device alone is not enough in Safari: it frees the memory only when its garbage collector comes round, while the next jump is already loading. */
  close(): void;
}

export class WebGPUUnsupported extends Error {}

export async function initGPU(canvas: HTMLCanvasElement): Promise<GPU> {
  if (!navigator.gpu) throw new WebGPUUnsupported('This browser has no WebGPU.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new WebGPUUnsupported('No WebGPU adapter was found.');
  const want: GPUFeatureName[] = ['timestamp-query', 'texture-compression-bc', 'shader-f16', 'float32-filterable', 'indirect-first-instance', 'rg11b10ufloat-renderable'];
  const lean = new URLSearchParams(location.search).has('lean'); // ?lean=1 : behave like a phone, whose graphics chip has no BC texture formats
  const requiredFeatures = want.filter((f) => adapter.features.has(f) && !(lean && f === 'texture-compression-bc'));
  const L = adapter.limits; if (L.maxSampledTexturesPerShaderStage < 22 || L.maxTextureArrayLayers < 16) throw new WebGPUUnsupported(`This graphics driver offers ${L.maxSampledTexturesPerShaderStage} texture slots per shader; the renderer needs 22.`);
  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits: {
      maxTextureDimension2D: Math.min(L.maxTextureDimension2D, 16384),
      maxBufferSize: Math.min(L.maxBufferSize, 1 << 30),
      maxStorageBufferBindingSize: Math.min(L.maxStorageBufferBindingSize, 1 << 30),
      maxSampledTexturesPerShaderStage: Math.min(L.maxSampledTexturesPerShaderStage, 32),
      maxStorageBuffersPerShaderStage: Math.min(L.maxStorageBuffersPerShaderStage, 10),
      maxStorageTexturesPerShaderStage: Math.min(L.maxStorageTexturesPerShaderStage, 8),
      maxColorAttachmentBytesPerSample: Math.min(L.maxColorAttachmentBytesPerSample, 64),
      maxComputeWorkgroupStorageSize: Math.min(L.maxComputeWorkgroupStorageSize, 32768),
      maxComputeInvocationsPerWorkgroup: Math.min(L.maxComputeInvocationsPerWorkgroup, 256),
    },
  });
  const context = canvas.getContext('webgpu') as GPUCanvasContext;
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const held = new Set<GPUTexture | GPUBuffer>(); const hold = <T extends GPUTexture | GPUBuffer>(r: T): T => { held.add(r); const end = r.destroy; r.destroy = () => { held.delete(r); return end.call(r); }; return r; };
  const makeTexture = device.createTexture.bind(device), makeBuffer = device.createBuffer.bind(device); device.createTexture = (d) => hold(makeTexture(d)); device.createBuffer = (d) => (d.size > 1 << 18 ? hold(makeBuffer(d)) : makeBuffer(d));
  const gpu: GPU = {
    device, queue: device.queue, adapter, canvas, context, format, errors: [], close() { for (const r of [...held]) r.destroy(); device.destroy(); },
    has: {
      timestamp: device.features.has('timestamp-query'),
      bc: device.features.has('texture-compression-bc'),
      f16: device.features.has('shader-f16'),
      f32filter: device.features.has('float32-filterable'),
      indirectFirst: device.features.has('indirect-first-instance'),
    },
  };
  device.addEventListener('uncapturederror', (e) => {
    const msg = (e as GPUUncapturedErrorEvent).error.message;
    if (gpu.errors.length < 30) { gpu.errors.push(msg); console.error('[webgpu]', msg); }
  });
  device.lost.then((i) => { if (i.reason !== 'destroyed') { gpu.errors.push('device lost: ' + i.message); console.error('[webgpu] device lost', i.message); } });
  return gpu;
}

/** Compile WGSL; on error prints the failing lines with context. */
export function shader(gpu: GPU, label: string, source: string): GPUShaderModule {
  const code = 'diagnostic(off, derivative_uniformity);\n' + source; // derivatives inside material branches are intended
  const m = gpu.device.createShaderModule({ label, code });
  m.getCompilationInfo().then((info) => {
    const lines = code.split('\n');
    for (const msg of info.messages) {
      if (msg.type !== 'error') continue;
      const ctx = lines.slice(Math.max(0, msg.lineNum - 3), msg.lineNum + 1).map((l, i) => `${Math.max(0, msg.lineNum - 3) + i + 1}: ${l}`).join('\n');
      const t = `[wgsl:${label}] ${msg.lineNum}:${msg.linePos} ${msg.message}\n${ctx}`;
      gpu.errors.push(t); console.error(t);
    }
  });
  return m;
}

export function buffer(gpu: GPU, label: string, data: ArrayBufferView | ArrayBuffer | number, usage: number): GPUBuffer {
  const size = typeof data === 'number' ? data : data.byteLength;
  const b = gpu.device.createBuffer({ label, size: Math.max(16, (size + 3) & ~3), usage: usage | GPUBufferUsage.COPY_DST, mappedAtCreation: typeof data !== 'number' });
  if (typeof data !== 'number') {
    const src = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    try { new Uint8Array(b.getMappedRange()).set(src); b.unmap(); } catch { // Safari sometimes hands out an empty range while it is short of shared memory
      b.destroy(); const c = gpu.device.createBuffer({ label, size: b.size, usage: b.usage }); const whole = src.byteLength & ~3; gpu.queue.writeBuffer(c, 0, src as Uint8Array<ArrayBuffer>, 0, whole);
      if (whole < src.byteLength) { const tail = new Uint8Array(4); tail.set(src.subarray(whole)); gpu.queue.writeBuffer(c, whole, tail); } return c;
    }
  }
  return b;
}

export interface TexOpts { mips?: number; layers?: number; dim?: GPUTextureDimension; usage?: number; samples?: number; viewFormats?: GPUTextureFormat[] }
export function texture(gpu: GPU, label: string, w: number, h: number, format: GPUTextureFormat, o: TexOpts = {}): GPUTexture {
  return gpu.device.createTexture({
    label, format, size: [Math.max(1, w | 0), Math.max(1, h | 0), o.layers ?? 1], mipLevelCount: o.mips ?? 1, dimension: o.dim ?? '2d', sampleCount: o.samples ?? 1,
    usage: o.usage ?? (GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC),
    viewFormats: o.viewFormats,
  });
}
export const STORAGE_TEX = 4 /*TEXTURE_BINDING*/ | 8 /*STORAGE_BINDING*/ | 1 /*COPY_SRC*/ | 2 /*COPY_DST*/;
export const mipCount = (w: number, h = w) => 1 + Math.floor(Math.log2(Math.max(w, h)));

// ------------------------------------------------------------------ bind group layouts, compactly

type Vis = 'v' | 'f' | 'c' | 'vf' | 'vfc' | 'fc';
const VIS: Record<Vis, number> = { v: 1, f: 2, c: 4, vf: 3, vfc: 7, fc: 6 };
export type Bind =
  | { uniform: Vis; dynamic?: boolean } | { storage: Vis } | { rwstorage: Vis } | { sampler: Vis; type?: GPUSamplerBindingType }
  | { tex: Vis; type?: GPUTextureSampleType; dim?: GPUTextureViewDimension; ms?: boolean }
  | { stex: Vis; format: GPUTextureFormat; dim?: GPUTextureViewDimension; access?: GPUStorageTextureAccess };

export function layout(gpu: GPU, label: string, binds: Bind[]): GPUBindGroupLayout {
  return gpu.device.createBindGroupLayout({
    label,
    entries: binds.map((b, binding): GPUBindGroupLayoutEntry => {
      if ('uniform' in b) return { binding, visibility: VIS[b.uniform], buffer: { type: 'uniform', hasDynamicOffset: !!b.dynamic } };
      if ('storage' in b) return { binding, visibility: VIS[b.storage], buffer: { type: 'read-only-storage' } };
      if ('rwstorage' in b) return { binding, visibility: VIS[b.rwstorage] & 6, buffer: { type: 'storage' } };
      if ('sampler' in b) return { binding, visibility: VIS[b.sampler], sampler: { type: b.type ?? 'filtering' } };
      if ('stex' in b) return { binding, visibility: VIS[b.stex] & 6, storageTexture: { format: b.format, viewDimension: b.dim ?? '2d', access: b.access ?? 'write-only' } };
      return { binding, visibility: VIS[b.tex], texture: { sampleType: b.type ?? 'float', viewDimension: b.dim ?? '2d', multisampled: !!b.ms } };
    }),
  });
}
export type Res = GPUBuffer | GPUSampler | GPUTextureView | GPUTexture | GPUBufferBinding;
export function group(gpu: GPU, label: string, l: GPUBindGroupLayout, res: Res[]): GPUBindGroup {
  return gpu.device.createBindGroup({
    label, layout: l,
    entries: res.map((r, binding) => ({
      binding,
      resource: r instanceof GPUBuffer ? { buffer: r } : r instanceof GPUTexture ? r.createView() : r,
    })),
  });
}

export function computePipeline(gpu: GPU, label: string, layouts: GPUBindGroupLayout[], code: string, entryPoint = 'main', constants?: Record<string, number>): Promise<GPUComputePipeline> {
  return gpu.device.createComputePipelineAsync({
    label, layout: gpu.device.createPipelineLayout({ bindGroupLayouts: layouts }),
    compute: { module: shader(gpu, label, code), entryPoint, constants },
  });
}

export const FULLSCREEN_VS = /* wgsl */ `
struct FsOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vsFull(@builtin(vertex_index) i: u32) -> FsOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: FsOut; o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0); o.uv = vec2f(p.x, 1.0 - p.y); return o;
}`;

/** Fullscreen-triangle pipeline; `code` must define fragment entry `fs` taking FsOut. */
export function fullscreenPipeline(gpu: GPU, label: string, layouts: GPUBindGroupLayout[], code: string, targets: GPUColorTargetState[] | GPUTextureFormat, constants?: Record<string, number>): Promise<GPURenderPipeline> {
  const m = shader(gpu, label, FULLSCREEN_VS + code);
  return gpu.device.createRenderPipelineAsync({
    label, layout: gpu.device.createPipelineLayout({ bindGroupLayouts: layouts }),
    vertex: { module: m, entryPoint: 'vsFull' },
    fragment: { module: m, entryPoint: 'fs', constants, targets: typeof targets === 'string' ? [{ format: targets }] : targets },
    primitive: { topology: 'triangle-list' },
  });
}

// ------------------------------------------------------------------ uniform structs

type UType = 'f32' | 'u32' | 'i32' | 'vec2f' | 'vec3f' | 'vec4f' | 'vec4u' | 'mat4x4f' | `array<vec4f,${number}>` | `array<mat4x4f,${number}>`;
const INFO = (t: UType): { size: number; align: number } => {
  switch (t) {
    case 'f32': case 'u32': case 'i32': return { size: 4, align: 4 };
    case 'vec2f': return { size: 8, align: 8 };
    case 'vec3f': return { size: 12, align: 16 };
    case 'vec4f': case 'vec4u': return { size: 16, align: 16 };
    case 'mat4x4f': return { size: 64, align: 16 };
    default: {
      const n = parseInt(t.slice(t.indexOf(',') + 1), 10);
      return { size: n * (t.startsWith('array<mat') ? 64 : 16), align: 16 };
    }
  }
};

/** Declares a uniform struct once: yields the WGSL text and a typed writer. */
export class Struct<K extends string> {
  readonly size: number;
  readonly wgsl: string;
  readonly data: ArrayBuffer;
  readonly f32: Float32Array;
  readonly u32: Uint32Array;
  private readonly at = {} as Record<K, { o: number; t: UType }>;
  constructor(readonly name: string, fields: Record<K, UType>) {
    let o = 0;
    let s = `struct ${name} {\n`;
    for (const k in fields) {
      const { size, align } = INFO(fields[k]);
      o = Math.ceil(o / align) * align;
      this.at[k] = { o: o / 4, t: fields[k] };
      s += `  ${k}: ${fields[k].replace(',', ', ')},\n`;
      o += size;
    }
    this.size = Math.ceil(o / 16) * 16;
    this.wgsl = s + '};\n';
    this.data = new ArrayBuffer(this.size);
    this.f32 = new Float32Array(this.data);
    this.u32 = new Uint32Array(this.data);
  }
  set(k: K, v: number | ArrayLike<number>): this {
    const { o, t } = this.at[k];
    if (typeof v === 'number') { if (t === 'u32' || t === 'i32') this.u32[o] = v >>> 0; else this.f32[o] = v; }
    else if (t === 'vec4u') this.u32.set(v as ArrayLike<number>, o);
    else this.f32.set(v as ArrayLike<number>, o);
    return this;
  }
  offset(k: K) { return this.at[k].o; }
}

/** Per-pass GPU timings (ms), smoothed. Enable with ?perf or the harness. */
export class GpuTimer {
  readonly ms: Record<string, number> = {};
  private set?: GPUQuerySet; private resolve?: GPUBuffer; private read: GPUBuffer[] = []; private names: string[] = []; private n = 0;
  constructor(private gpu: GPU, public enabled: boolean, private max = 64) {
    if (!gpu.has.timestamp) this.enabled = false;
    if (this.enabled) {
      this.set = gpu.device.createQuerySet({ type: 'timestamp', count: max * 2 });
      this.resolve = gpu.device.createBuffer({ size: max * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    }
  }
  begin() { this.n = 0; this.names.length = 0; }
  /** Spread into a render/compute pass descriptor: `{ ...timer.pass('gbuffer') }` */
  pass(name: string): { timestampWrites?: GPURenderPassTimestampWrites } {
    if (!this.enabled || this.n >= this.max) return {};
    const i = this.n++; this.names.push(name);
    return { timestampWrites: { querySet: this.set!, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 } };
  }
  end(enc: GPUCommandEncoder) {
    if (!this.enabled || !this.n) return undefined;
    enc.resolveQuerySet(this.set!, 0, this.n * 2, this.resolve!, 0);
    const b = this.read.pop() ?? this.gpu.device.createBuffer({ size: this.max * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyBufferToBuffer(this.resolve!, 0, b, 0, this.n * 16);
    const names = this.names.slice();
    return () => {
      b.mapAsync(GPUMapMode.READ).then(() => {
        const t = new BigUint64Array(b.getMappedRange());
        // tile-based GPUs overlap passes, so count only the time after the previous pass finished
        const sum: Record<string, number> = {}; let done = 0n;
        names.forEach((k, i) => { const a = t[i * 2] > done ? t[i * 2] : done, b = t[i * 2 + 1]; if (b > done) done = b; const d = b > a ? Number(b - a) / 1e6 : 0; if (d < 500) sum[k] = (sum[k] ?? 0) + d; });
        for (const k in this.ms) sum[k] ??= 0; for (const k in sum) this.ms[k] = this.ms[k] === undefined ? sum[k] : this.ms[k] * 0.9 + sum[k] * 0.1;
        b.unmap(); this.read.push(b);
      }).catch(() => {});
    };
  }
}

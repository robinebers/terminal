// Image loading, mip generation and a GPU BC7 (mode 6) encoder, so imagery ships as small WebP but lives in VRAM at 1 byte/pixel.
import { buffer, computePipeline, fullscreenPipeline, group, layout, mipCount, texture, type GPU } from './gpu.ts';

const BLIT = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@fragment fn fs(i: FsOut) -> @location(0) vec4f { return textureSampleLevel(src, samp, i.uv, 0.0); }`;

const BC7 = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4u>;
struct P { bw: u32, bh: u32, stride: u32, offset: u32, opaque_: u32, flipG: u32, p0: u32, p1: u32 };
@group(0) @binding(2) var<uniform> U: P;
const W = array<f32, 16>(0.0, 4.0, 9.0, 13.0, 17.0, 21.0, 26.0, 30.0, 34.0, 38.0, 43.0, 47.0, 51.0, 55.0, 60.0, 64.0);
var<private> px: array<vec4f, 16>;
var<private> idx: array<u32, 16>;
var<private> bits: vec4u;
fn put(pos: u32, n: u32, v: u32) { let w = pos >> 5u; let s = pos & 31u; bits[w] |= v << s; if (s + n > 32u) { bits[w + 1u] |= v >> (32u - s); } }
struct Q { q: vec4u, p: u32, r: vec4f };
fn quant(e: vec4f) -> Q {
  var best: Q; var bestErr = 1e9;
  for (var p = 0u; p < 2u; p++) {
    if (U.opaque_ == 1u && p == 0u) { continue; }
    var q = vec4u(clamp(round((e - f32(p)) * 0.5), vec4f(0.0), vec4f(127.0))); if (U.opaque_ == 1u) { q.w = 127u; }
    let r = vec4f(q * 2u + p); let d = r - e; let err = dot(d, d); if (err < bestErr) { bestErr = err; best = Q(q, p, r); }
  }
  return best;
}
fn assign(a: vec4f, b: vec4f) -> f32 {
  let d = b - a; let l = max(dot(d, d), 1e-3); var err = 0.0;
  for (var i = 0; i < 16; i++) { let k = u32(clamp(round(dot(px[i] - a, d) / l * 15.0), 0.0, 15.0)); idx[i] = k; let e = px[i] - (a + d * (W[k] / 64.0)); err += dot(e, e); }
  return err;
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= U.bw || id.y >= U.bh) { return; }
  let dim = textureDimensions(src) - 1u; var mean = vec4f(0.0); var lo = vec4f(255.0); var hi = vec4f(0.0);
  for (var i = 0u; i < 16u; i++) {
    let c = textureLoad(src, min(id.xy * 4u + vec2u(i & 3u, i >> 2u), dim), 0) * 255.0; px[i] = c; mean += c; lo = min(lo, c); hi = max(hi, c);
  }
  mean /= 16.0; var c0 = vec4f(0.0); var c1 = vec4f(0.0); var c2 = vec4f(0.0); var c3 = vec4f(0.0);
  for (var i = 0; i < 16; i++) { let d = px[i] - mean; c0 += d.x * d; c1 += d.y * d; c2 += d.z * d; c3 += d.w * d; }
  var ax = hi - lo; if (dot(ax, ax) < 0.5) { ax = vec4f(1.0, 1.0, 1.0, 0.0); }
  for (var k = 0; k < 5; k++) { let n = vec4f(dot(c0, ax), dot(c1, ax), dot(c2, ax), dot(c3, ax)); let m = max(max(abs(n.x), abs(n.y)), max(abs(n.z), abs(n.w))); if (m > 1e-4) { ax = n / m; } }
  ax = normalize(ax); var t0 = 1e9; var t1 = -1e9;
  for (var i = 0; i < 16; i++) { let t = dot(px[i] - mean, ax); t0 = min(t0, t); t1 = max(t1, t); }
  var A = quant(clamp(mean + ax * t0, vec4f(0.0), vec4f(255.0))); var B = quant(clamp(mean + ax * t1, vec4f(0.0), vec4f(255.0))); var err = assign(A.r, B.r);
  for (var k = 0; k < 2; k++) { // least-squares endpoint refinement
    var a = 0.0; var b = 0.0; var c = 0.0; var x0 = vec4f(0.0); var x1 = vec4f(0.0);
    for (var i = 0; i < 16; i++) { let w = W[idx[i]] / 64.0; let v = 1.0 - w; a += v * v; b += v * w; c += w * w; x0 += v * px[i]; x1 += w * px[i]; }
    let det = a * c - b * b; if (abs(det) < 1e-3) { break; }
    let A2 = quant(clamp((c * x0 - b * x1) / det, vec4f(0.0), vec4f(255.0))); let B2 = quant(clamp((a * x1 - b * x0) / det, vec4f(0.0), vec4f(255.0)));
    let keep = idx; let e2 = assign(A2.r, B2.r); if (e2 < err) { err = e2; A = A2; B = B2; } else { idx = keep; break; }
  }
  if (idx[0] >= 8u) { let t = A; A = B; B = t; for (var i = 0; i < 16; i++) { idx[i] = 15u - idx[i]; } }
  bits = vec4u(0u); put(6u, 1u, 1u);
  put(7u, 7u, A.q.x); put(14u, 7u, B.q.x); put(21u, 7u, A.q.y); put(28u, 7u, B.q.y); put(35u, 7u, A.q.z); put(42u, 7u, B.q.z); put(49u, 7u, A.q.w); put(56u, 7u, B.q.w);
  put(63u, 1u, A.p); put(64u, 1u, B.p); put(65u, 3u, idx[0]); for (var i = 1u; i < 16u; i++) { put(64u + i * 4u, 4u, idx[i]); }
  dst[U.offset + id.y * U.stride + id.x] = bits;
}`;

export interface TexLoadOpts { srgb?: boolean; mips?: boolean; compress?: boolean; opaque?: boolean; flipY?: boolean }

export class TextureTools {
  private blit = new Map<string, GPURenderPipeline>();
  private bc7!: GPUComputePipeline;
  private bcL: GPUBindGroupLayout;
  private blitL: GPUBindGroupLayout;
  private samp: GPUSampler;
  private scratch?: GPUBuffer;
  constructor(private gpu: GPU) {
    this.bcL = layout(gpu, 'bc7', [{ tex: 'c' }, { rwstorage: 'c' }, { uniform: 'c' }]);
    this.blitL = layout(gpu, 'blit', [{ tex: 'f' }, { sampler: 'f' }]);
    this.samp = gpu.device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
  }
  async init() {
    if (this.gpu.has.bc) this.bc7 = await computePipeline(this.gpu, 'bc7', [this.bcL], BC7);
    for (const f of ['rg8unorm', 'rgba8unorm', 'rgba8unorm-srgb', 'rgba16float'] as GPUTextureFormat[]) this.blit.set(f, await fullscreenPipeline(this.gpu, 'mip ' + f, [this.blitL], BLIT, f));
  }

  /** Box-filter mips by render passes; sRGB views filter in linear light. */
  genMips(tex: GPUTexture, srgb = false, layers = 1, enc?: GPUCommandEncoder) {
    const own = !enc; const e = enc ?? this.gpu.device.createCommandEncoder();
    const format: GPUTextureFormat = tex.format === 'rgba8unorm' && srgb ? 'rgba8unorm-srgb' : tex.format;
    const pipe = this.blit.get(format)!;
    for (let l = 0; l < layers; l++) for (let m = 1; m < tex.mipLevelCount; m++) {
      const v = (lvl: number) => tex.createView({ format, dimension: '2d', baseMipLevel: lvl, mipLevelCount: 1, baseArrayLayer: l, arrayLayerCount: 1 });
      const p = e.beginRenderPass({ colorAttachments: [{ view: v(m), loadOp: 'clear', storeOp: 'store' }] });
      p.setPipeline(pipe); p.setBindGroup(0, group(this.gpu, 'mip', this.blitL, [v(m - 1), this.samp])); p.draw(3); p.end();
    }
    if (own) this.gpu.queue.submit([e.finish()]);
  }

  /** Encode an rgba8unorm texture (all mips ≥ 4 px) into one layer of a BC7 texture. */
  compress(src: GPUTexture, dst: GPUTexture, layer: number, opaque: boolean) {
    const { gpu } = this; const mips = Math.min(src.mipLevelCount, dst.mipLevelCount);
    const info: { w: number; h: number; stride: number; offset: number }[] = []; let total = 0;
    for (let m = 0; m < mips; m++) {
      const w = Math.max(1, Math.ceil(Math.max(1, src.width >> m) / 4)), h = Math.max(1, Math.ceil(Math.max(1, src.height >> m) / 4)), stride = Math.ceil(w / 16) * 16;
      info.push({ w, h, stride, offset: total }); total += stride * h;
    }
    if (!this.scratch || this.scratch.size < total * 16) { this.scratch?.destroy(); this.scratch = gpu.device.createBuffer({ label: 'bc7 scratch', size: total * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }); }
    const enc = gpu.device.createCommandEncoder(); const c = enc.beginComputePass(); c.setPipeline(this.bc7);
    info.forEach((n, m) => {
      const u = buffer(gpu, 'bc7 u', new Uint32Array([n.w, n.h, n.stride, n.offset, opaque ? 1 : 0, 0, 0, 0]), GPUBufferUsage.UNIFORM);
      c.setBindGroup(0, group(gpu, 'bc7', this.bcL, [src.createView({ format: 'rgba8unorm', baseMipLevel: m, mipLevelCount: 1 }), this.scratch!, u]));
      c.dispatchWorkgroups(Math.ceil(n.w / 8), Math.ceil(n.h / 8));
    });
    c.end();
    info.forEach((n, m) => enc.copyBufferToTexture({ buffer: this.scratch!, offset: n.offset * 16, bytesPerRow: n.stride * 16, rowsPerImage: n.h }, { texture: dst, mipLevel: m, origin: [0, 0, layer] }, [n.w * 4, n.h * 4, 1]));
    gpu.queue.submit([enc.finish()]);
  }

  private busy = 0; private queueing: (() => void)[] = [];
  /**
   * Temporary textures give their memory back only when the graphics card has finished with them. On a fast line a jump would pile up more than a gigabyte of them,
   * and Safari closes pages for that. Ask for room before making one; call the returned function once its commands are submitted.
   */
  async room(w: number, h: number): Promise<() => void> {
    const n = w * h * 5.4; while (this.busy > 0 && this.busy + n > 190e6) await new Promise<void>((r) => this.queueing.push(r));
    this.busy += n; return () => { void this.gpu.queue.onSubmittedWorkDone().catch(() => {}).then(() => { this.busy -= n; for (const r of this.queueing.splice(0)) r(); }); };
  }

  tempRGBA(w: number, h: number, mips: boolean): GPUTexture {
    return texture(this.gpu, 'temp rgba', w, h, 'rgba8unorm', { mips: mips ? mipCount(w, h) : 1, viewFormats: ['rgba8unorm-srgb'] });
  }

  upload(img: ImageBitmap | HTMLCanvasElement | OffscreenCanvas, tex: GPUTexture, layer = 0) {
    this.gpu.queue.copyExternalImageToTexture({ source: img }, { texture: tex, premultipliedAlpha: false, origin: [0, 0, layer] }, [img.width, img.height]);
  }

  /** Bitmap -> finished 2D texture (mipmapped, BC7 when possible and size is a multiple of 4). */
  fromBitmap(img: ImageBitmap, o: TexLoadOpts = {}): GPUTexture {
    const srgb = !!o.srgb, mips = o.mips !== false;
    const tmp = this.tempRGBA(img.width, img.height, mips);
    this.upload(img, tmp);
    if (mips) this.genMips(tmp, srgb);
    if (!this.gpu.has.bc || o.compress === false || img.width % 4 || img.height % 4) {
      if (!srgb) return tmp;
      const t = texture(this.gpu, 'tex srgb', img.width, img.height, 'rgba8unorm-srgb', { mips: tmp.mipLevelCount });
      const enc = this.gpu.device.createCommandEncoder();
      for (let m = 0; m < tmp.mipLevelCount; m++) enc.copyTextureToTexture({ texture: tmp, mipLevel: m }, { texture: t, mipLevel: m }, [Math.max(1, img.width >> m), Math.max(1, img.height >> m)]);
      this.gpu.queue.submit([enc.finish()]); tmp.destroy(); return t;
    }
    const n = mips ? Math.max(1, mipCount(Math.min(img.width, img.height)) - 2) : 1; // stop at 4x4 blocks
    const t = texture(this.gpu, 'tex bc7', img.width, img.height, srgb ? 'bc7-rgba-unorm-srgb' : 'bc7-rgba-unorm', { mips: n, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.compress(tmp, t, 0, !!o.opaque);
    tmp.destroy();
    return t;
  }

  async load(url: string, o: TexLoadOpts = {}): Promise<GPUTexture> {
    return withBitmap(url, async (img) => { const done = await this.room(img.width, img.height); const t = this.fromBitmap(img, o); done(); return t; });
  }

  /** Same-size images into one array texture. */
  /** An empty string leaves that layer blank. */
  async loadArray(urls: string[], o: TexLoadOpts = {}): Promise<GPUTexture> {
    const srgb = !!o.srgb, bc = this.gpu.has.bc; let t: GPUTexture | null = null, w = 0, h = 0, n = 1;
    await Promise.all(urls.map((u, l) => u && withBitmap(u, async (img) => {
      if (!t) { w = img.width; h = img.height; n = Math.max(1, mipCount(Math.min(w, h)) - 2); t = texture(this.gpu, 'tex array', w, h, bc ? (srgb ? 'bc7-rgba-unorm-srgb' : 'bc7-rgba-unorm') : srgb ? 'rgba8unorm-srgb' : 'rgba8unorm', { mips: n, layers: urls.length, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST }); }
      if (img.width !== w || img.height !== h) throw new Error(`loadArray: ${urls[l]} is ${img.width}x${img.height}, expected ${w}x${h}`);
      const done = await this.room(w, h); const tmp = this.tempRGBA(w, h, true); this.upload(img, tmp); this.genMips(tmp, srgb);
      if (bc) this.compress(tmp, t, l, !!o.opaque);
      else {
        const enc = this.gpu.device.createCommandEncoder();
        for (let m = 0; m < n; m++) enc.copyTextureToTexture({ texture: tmp, mipLevel: m }, { texture: t, mipLevel: m, origin: [0, 0, l] }, [Math.max(1, w >> m), Math.max(1, h >> m)]);
        this.gpu.queue.submit([enc.finish()]);
      }
      tmp.destroy(); done();
    })));
    return t!;
  }
}

let slots = 3; const line: (() => void)[] = [];
/** Three pictures at most are unpacked at any time: a single one of 4096 x 4096 takes 64 MB. */
async function slot(): Promise<() => void> { if (slots > 0) slots--; else await new Promise<void>((r) => line.push(r)); return () => { const n = line.shift(); if (n) n(); else slots++; }; }
/** Unpacks a picture (address or data), hands it to `use` and closes it afterwards. A broken download is fetched again. */
export async function withBitmap<T>(src: string | Blob, use: (img: ImageBitmap) => T | Promise<T>): Promise<T> {
  for (let k = 0; ; k++) {
    let img: ImageBitmap, free = () => {};
    try {
      let blob: Blob; if (typeof src === 'string') { const r = await fetch(src, k ? { cache: 'reload' } : undefined); if (!r.ok) throw new Error(`HTTP ${r.status}`); blob = await r.blob(); } else blob = src;
      free = await slot(); img = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    } catch (x) { free(); if (k >= 3 || typeof src !== 'string') throw new Error(`${typeof src === 'string' ? src : 'picture'}: ${(x as Error).message}`); await new Promise((s) => setTimeout(s, 500 * (k + 1))); continue; }
    try { return await use(img); } finally { img.close(); free(); }
  }
}
export async function loadJSON<T = unknown>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json() as Promise<T>;
}
/** Fetch + gunzip. Tolerates servers that already decompressed the file. */
export async function loadGz(url: string): Promise<ArrayBuffer> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const b = await r.arrayBuffer(); const h = new Uint8Array(b, 0, 2);
  if (h[0] !== 0x1f || h[1] !== 0x8b) return b;
  return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}
export const loadGzJSON = async <T = unknown>(url: string): Promise<T> => JSON.parse(new TextDecoder().decode(await loadGz(url))) as T;

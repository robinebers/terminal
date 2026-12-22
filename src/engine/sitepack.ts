// Loads a geodata pack (docs/CONTRACTS.md §3) into GPU texture arrays plus CPU height/mask copies for physics and placement.
import { texture, type GPU } from './gpu.ts';
import { clamp } from './math.ts';
import { withBitmap, loadGz, loadJSON, type TextureTools } from './textures.ts';

export interface PackLevel {
  half: number; color: { src: string; res: number };
  /** codec 2: gradient-predicted, zigzag, low and high bytes in separate planes (written by tools/publish.py); otherwise row deltas */ height: { src: string; res: number; min: number; max: number; codec?: number };
  aux: { src: string; res: number };
}
export interface PackJSON { version: number; site: string; origin: { lat: number; lon: number; alt: number }; levels: PackLevel[]; /** extra colour pictures over places that matter outside the finest rings (up to 4): centre and half size in world metres. They sit behind the level layers of the colour texture */ insets?: { src: string; cx: number; cz: number; half: number }[]; imagerySun?: { az: number; el: number }; attribution: string[] }

async function fitTo(img: ImageBitmap, n: number): Promise<ImageBitmap> {
  if (img.width === n) return img; const b = await createImageBitmap(img, { resizeWidth: n, resizeHeight: n, resizeQuality: 'high', colorSpaceConversion: 'none', premultiplyAlpha: 'none' }); img.close(); return b;
}

export class SitePack {
  heightTex!: GPUTexture; auxTex!: GPUTexture; colorTex!: GPUTexture;
  readonly half0: number; readonly n: number; readonly heightRes: number; readonly colorRes: number;
  private hu: Uint16Array[] = []; private masks: (Uint8ClampedArray | undefined)[] = []; private cols: (Uint8Array | undefined)[] = []; private maskRes: number; private metres: Float32Array<ArrayBuffer> | null = null;
  private constructor(private gpu: GPU, private tex: TextureTools, readonly base: string, readonly json: PackJSON) {
    this.half0 = json.levels[0].half; this.n = json.levels.length; this.heightRes = json.levels[0].height.res; const lean = gpu.has.bc ? 4096 : 2048; /* phones have no BC formats: raw texels at full size would take a gigabyte */ this.colorRes = Math.min(lean, json.levels[0].color.res); this.maskRes = Math.min(lean / 2, json.levels[0].aux.res);
  }
  get attribution() { return this.json.attribution; }

  static async load(gpu: GPU, tex: TextureTools, base: string, onProgress: (f: number, label: string) => void = () => {}): Promise<SitePack> {
    const json = await loadJSON<PackJSON>(`${base}/pack.json`);
    const p = new SitePack(gpu, tex, base, json); const n = p.n; const bc = gpu.has.bc;
    const ro = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
    p.heightTex = texture(gpu, 'heights', p.heightRes, p.heightRes, gpu.has.f32filter ? 'r32float' : 'r16float', { layers: n, usage: ro });
    p.auxTex = texture(gpu, 'aux', p.maskRes, p.maskRes, bc ? 'bc7-rgba-unorm' : 'rgba8unorm', { layers: n, mips: Math.log2(p.maskRes) - 1, usage: ro });
    p.colorTex = texture(gpu, 'imagery', p.colorRes, p.colorRes, bc ? 'bc7-rgba-unorm-srgb' : 'rgba8unorm-srgb', { layers: n + (json.insets?.length ?? 0), mips: Math.log2(p.colorRes) - 1, usage: ro });
    const weight = { h: 1, a: 1, c: 4 }; const total = n * (weight.h + weight.a + weight.c) + (json.insets?.length ?? 0) * weight.c; let done = 0;
    const tick = (w: number, s: string) => { done += w; onProgress(done / total, s); };
    const jobs: (() => Promise<void>)[] = [];
    for (let l = 0; l < n; l++) {
      jobs.push(async () => { await p.loadHeight(l); tick(weight.h, 'Terrain'); });
      jobs.push(async () => { await p.loadAux(l); tick(weight.a, 'Terrain'); });
      jobs.push(async () => { await p.loadColor(l); tick(weight.c, 'Satellite imagery'); });
    }
    json.insets?.forEach((q, k) => jobs.push(async () => { await p.loadColor(n + k, q.src); tick(weight.c, 'Satellite imagery'); }));
    let i = 0; const run = async () => { while (i < jobs.length) await jobs[i++](); };
    await Promise.all([run(), run(), run()]); p.metres = null;
    return p;
  }

  private async loadHeight(l: number) {
    const e = this.json.levels[l].height; const n = e.res; const raw = await loadGz(`${this.base}/${e.src}`); let d: Uint16Array;
    if (e.codec === 2) {
      const lo = new Uint8Array(raw, 0, n * n), hi = new Uint8Array(raw, n * n, n * n); d = new Uint16Array(n * n); const r = (o: number) => { const z = lo[o] | (hi[o] << 8); return (z >>> 1) ^ -(z & 1); };
      for (let x = 0, v = 0; x < n; x++) d[x] = v = (v + r(x)) & 65535;
      for (let y = 1; y < n; y++) { let o = y * n; d[o] = d[o - n] + r(o); for (o++; o < (y + 1) * n; o++) { const z = lo[o] | (hi[o] << 8); d[o] = d[o - 1] + d[o - n] - d[o - n - 1] + ((z >>> 1) ^ -(z & 1)); } }
    } else d = new Uint16Array(raw);
    if (e.codec !== 2) for (let y = 0, row0 = 0; y < n; y++) { let o = y * n; row0 = (row0 + d[o]) & 65535; let v = row0; d[o] = v; for (let x = 1; x < n; x++) { v = (v + d[++o]) & 65535; d[o] = v; } }
    this.hu[l] = d; const s = (e.max - e.min) / 65535; const f = (this.metres ??= new Float32Array(n * n)); // one buffer for all levels: writeTexture copies at once
    for (let i = 0; i < f.length; i++) f[i] = e.min + d[i] * s;
    if (this.heightTex.format === 'r32float') this.gpu.queue.writeTexture({ texture: this.heightTex, origin: [0, 0, l] }, f, { bytesPerRow: n * 4, rowsPerImage: n }, [n, n]);
    else this.gpu.queue.writeTexture({ texture: this.heightTex, origin: [0, 0, l] }, new Float16Array(f), { bytesPerRow: n * 2, rowsPerImage: n }, [n, n]);
  }

  private async loadAux(l: number) {
    await withBitmap(`${this.base}/${this.json.levels[l].aux.src}`, async (raw) => {
    const img = await fitTo(raw, this.maskRes);
    if (l < 6) { const c = new OffscreenCanvas(512, 512); const g = c.getContext('2d', { willReadFrequently: true })!; g.drawImage(img, 0, 0, 512, 512); this.masks[l] = g.getImageData(0, 0, 512, 512).data; }
    await this.put(img, this.auxTex, l, false); });
  }

  /** Picture into layer `l`. Closes the picture. */
  private async put(img: ImageBitmap, dst: GPUTexture, l: number, srgb: boolean) {
    const done = await this.tex.room(img.width, img.height); const tmp = this.tex.tempRGBA(img.width, img.height, true); this.tex.upload(img, tmp); img.close();
    this.tex.genMips(tmp, srgb);
    if (srgb && l < 5) this.readColor(tmp, l);
    if (this.gpu.has.bc) this.tex.compress(tmp, dst, l, srgb);
    else { const enc = this.gpu.device.createCommandEncoder(); for (let m = 0; m < dst.mipLevelCount; m++) enc.copyTextureToTexture({ texture: tmp, mipLevel: m }, { texture: dst, mipLevel: m, origin: [0, 0, l] }, [Math.max(1, tmp.width >> m), Math.max(1, tmp.height >> m)]); this.gpu.queue.submit([enc.finish()]); }
    tmp.destroy(); done();
  }

  /** Keep a 512² CPU copy of the inner imagery levels for surface queries. */
  private readColor(tex: GPUTexture, l: number) {
    const m = Math.log2(tex.width / 512); if (m < 0 || m % 1 || m >= tex.mipLevelCount) return; const b = this.gpu.device.createBuffer({ size: 512 * 2048, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.gpu.device.createCommandEncoder(); enc.copyTextureToBuffer({ texture: tex, mipLevel: m }, { buffer: b, bytesPerRow: 2048 }, [512, 512]); this.gpu.queue.submit([enc.finish()]);
    b.mapAsync(GPUMapMode.READ).then(() => { this.cols[l] = new Uint8Array(b.getMappedRange()).slice(); b.unmap(); b.destroy(); }).catch(() => {});
  }
  /** Imagery colour near the target, linear 0-1. Black until loaded. */
  colorAt(x: number, z: number): [number, number, number] {
    let l = this.levelFor(x, z); while (l > 0 && !this.cols[l]) l--; const m = this.cols[l]; if (!m) return [0, 0, 0]; const half = this.half0 * 2 ** l; const i = clamp(Math.floor(((x + half) / (2 * half)) * 512), 0, 511), j = clamp(Math.floor(((z + half) / (2 * half)) * 512), 0, 511); const o = (j * 512 + i) * 4; const f = (v: number) => (v / 255) ** 2.2; return [f(m[o]), f(m[o + 1]), f(m[o + 2])];
  }

  private async loadColor(l: number, src = this.json.levels[l].color.src) {
    await withBitmap(`${this.base}/${src}`, async (raw) => this.put(await fitTo(raw, this.colorRes), this.colorTex, l, true));
  }

  levelFor(x: number, z: number) { const d = Math.max(Math.abs(x), Math.abs(z)) / (this.half0 * 0.97); return clamp(Math.ceil(Math.log2(Math.max(d, 1e-6))), 0, this.n - 1); }
  /** Terrain altitude MSL (bilinear). */
  heightAt(x: number, z: number, minLevel = 0): number { return this.heightAtLevel(Math.max(this.levelFor(x, z), minLevel), x, z); }
  heightAtLevel(l: number, x: number, z: number): number {
    const e = this.json.levels[l].height; const n = e.res; const half = this.half0 * 2 ** l; const d = this.hu[l];
    const u = clamp(((x + half) / (2 * half)) * n - 0.5, 0, n - 1.001), v = clamp(((z + half) / (2 * half)) * n - 0.5, 0, n - 1.001); const i = u | 0, j = v | 0, fx = u - i, fy = v - j, o = j * n + i;
    const h = (d[o] * (1 - fx) + d[o + 1] * fx) * (1 - fy) + (d[o + n] * (1 - fx) + d[o + n + 1] * fx) * fy;
    return e.min + (h / 65535) * (e.max - e.min);
  }
  normalAt(x: number, z: number, d = 0.5): [number, number, number] {
    const hx = this.heightAt(x + d, z) - this.heightAt(x - d, z), hz = this.heightAt(x, z + d) - this.heightAt(x, z - d); const l = Math.hypot(hx, 2 * d, hz); return [-hx / l, (2 * d) / l, -hz / l];
  }
  /** Aux masks at a point (0-255 each): [water sdf (128 = shore), paved, canopy, clean]. Good to a few metres near the target. */
  maskAt(x: number, z: number): [number, number, number, number] {
    let l = this.levelFor(x, z); while (l > 0 && !this.masks[l]) l--; const m = this.masks[l]; if (!m) return [0, 0, 0, 255];
    const half = this.half0 * 2 ** l; const i = clamp(Math.floor(((x + half) / (2 * half)) * 512), 0, 511), j = clamp(Math.floor(((z + half) / (2 * half)) * 512), 0, 511); const o = (j * 512 + i) * 4;
    return [m[o], m[o + 1], m[o + 2], m[o + 3]];
  }
  destroy() { this.heightTex.destroy(); this.auxTex.destroy(); this.colorTex.destroy(); this.hu = []; this.masks = []; this.cols = []; }
}

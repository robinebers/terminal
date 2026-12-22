// Loader for public/data/<site>/city.bin.gz, written by tools/geo/city_lib.py (City.write). Record layouts are documented there.
import { loadGz } from '../../engine/textures.ts';

export const CLASSES = ['tall', 'tallDetail', 'low', 'lowSimple', 'lowDetail'] as const;
export interface Landmark { name: string; x: number; z: number; h: number; tris: number; /** drawn only nearer than this */ near?: number; /** drawn only beyond this */ far?: number }
export interface CityData {
  meta: { site: string; chunk: number; counts: { bld: number; wall: number; roofTri: number; meshTri: number; chunks: number }; styles: string[]; landmarks: Landmark[]; attribution: string[]; /** draw distances this site prefers */ draw?: { low?: number; lowDetail?: number; tallDetail?: number; far?: number; /** beyond this distance the 'lowDetail' class holds merged bodies that replace the simple houses */ coarse?: number } };
  /** 48 floats per style */ styles: Float32Array;
  /** per chunk and class: wall start, wall count, roof triangle start, roof triangle count */ chunks: Int32Array;
  /** per chunk: min xyz, max xyz (world) */ box: Float32Array;
  bld: ArrayBuffer; /** per building: first outer wall, count */ ring: Uint32Array; /** walls per chunk, class and compass sector of the outward normal (0 = +x, 45 degrees each, clockwise seen from above), in drawing order */ sect?: Uint32Array; wall: ArrayBuffer; roofV: ArrayBuffer; roofI: Uint32Array; meshV: ArrayBuffer; meshI: Uint32Array;
}

/** files baked before the village surfaces carry 40 floats per style */
function padStyles(a: Float32Array<ArrayBuffer>, n: number) { const w = a.length / n; if (w === 48) return a; const o = new Float32Array(n * 48); for (let i = 0; i < n; i++) o.set(a.subarray(i * w, i * w + w), i * 48); return o; }

/** columns -> interleaved records */
function unshuffle(src: Uint8Array, stride: number): Uint8Array<ArrayBuffer> {
  const n = src.length / stride, out = new Uint8Array(src.length);
  for (let b = 0; b < stride; b++) { const c = src.subarray(b * n, b * n + n); for (let i = 0, o = b; i < n; i++, o += stride) out[o] = c[i]; }
  return out;
}
/** zigzag deltas -> absolute indices */
function undelta(a: Uint32Array) { let v = 0; for (let i = 0; i < a.length; i++) { const d = a[i]; v += (d >>> 1) ^ -(d & 1); a[i] = v; } return a; }

export async function loadCity(url: string): Promise<CityData> {
  const buf = await loadGz(url); const dv = new DataView(buf); if (dv.getUint32(0, true) !== 0x59544943) throw new Error(url + ' is not a city file');
  const jl = dv.getUint32(4, true); const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, jl))); const S: Record<string, Uint8Array<ArrayBuffer>> = {}; let o = 8 + jl;
  for (const s of meta.sections as { name: string; bytes: number; stride: number }[]) { const raw = new Uint8Array(buf, o, s.bytes); S[s.name] = s.stride ? unshuffle(raw, s.stride) : raw.slice(); o += s.bytes; await new Promise((r) => setTimeout(r)); }
  const u32 = (a: Uint8Array<ArrayBuffer>) => new Uint32Array(a.buffer);
  return { meta, styles: padStyles(new Float32Array(S.styles.buffer), meta.styles.length), chunks: new Int32Array(S.chunks.buffer), box: new Float32Array(S.chunkBox.buffer), bld: S.bld.buffer, ring: u32(S.ring), sect: S.sect ? u32(S.sect) : undefined, wall: S.wall.buffer, roofV: S.roofV.buffer, roofI: undelta(u32(S.roofI)), meshV: S.meshV.buffer, meshI: undelta(u32(S.meshI)) };
}

/** CPU height queries: point in polygon over the outer walls of each building, hashed on a 64 m grid; landmark meshes as a 2 m height raster. */
export class RoofIndex {
  private cells = new Map<number, number[]>(); private f: Float32Array; private u8: Uint8Array; private w16: Int16Array; private wu: Uint16Array; private ras = new Map<number, Float32Array>();
  constructor(private d: CityData) {
    this.f = new Float32Array(d.bld); this.u8 = new Uint8Array(d.bld); this.w16 = new Int16Array(d.wall); this.wu = new Uint16Array(d.wall); const n = d.meta.counts.bld;
    for (let i = 0; i < n; i++) {
      const s = d.ring[i * 2], c = d.ring[i * 2 + 1]; if (!c) continue; const ox = this.f[i * 8], oz = this.f[i * 8 + 1]; let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9;
      for (let k = s; k < s + c; k++) { const x = this.w16[k * 12] * 0.02, z = this.w16[k * 12 + 1] * 0.02; x0 = Math.min(x0, x); x1 = Math.max(x1, x); z0 = Math.min(z0, z); z1 = Math.max(z1, z); }
      for (let a = Math.floor((ox + x0) / 64); a <= Math.floor((ox + x1) / 64); a++) for (let b = Math.floor((oz + z0) / 64); b <= Math.floor((oz + z1) / 64); b++) { const k = this.key(a, b); const l = this.cells.get(k); if (l) l.push(i); else this.cells.set(k, [i]); }
    }
    const v = new Float32Array(d.meshV), id = new Uint32Array(d.meshV); this.raster(d.meshI, 0, d.meshI.length, (k) => { const o = k * 6, b = (id[o + 5] & 0xfffff) * 8; return [this.f[b] + v[o], this.f[b + 2] + v[o + 1], this.f[b + 1] + v[o + 2]]; });
    const r = new Int16Array(d.roofV), ru = new Uint16Array(d.roofV), rid = new Uint32Array(d.roofV); // pitched roofs of the full-detail low-rise class
    for (let c = 0; c < d.meta.counts.chunks; c++) { const full = d.chunks[(c * 5 + 2) * 4 + 3] > 0 && !d.meta.draw?.coarse, o = (c * 5 + (full ? 2 : 3)) * 4; if (!full && (!d.sect || Math.hypot(d.box[c * 6], d.box[c * 6 + 2]) > 5200)) continue; this.raster(d.roofI, d.chunks[o + 2] * 3, (d.chunks[o + 2] + d.chunks[o + 3]) * 3, (k) => { const q = rid[k * 3 + 2], b = (q & 0xfffff) * 8; return ((q >>> 20) & 4 && this.u8[b * 4 + 17] & 1) || this.u8[b * 4 + 17] & 4 ? [this.f[b] + r[k * 6] * 0.02, this.f[b + 2] + ru[k * 6 + 2] * 0.02, this.f[b + 1] + r[k * 6 + 1] * 0.02] : null; }); }
  }
  private key(a: number, b: number) { return (a + 4096) * 8192 + b + 4096; }
  /** triangles -> highest altitude per 2 m cell, in 64 m tiles */
  private raster(I: Uint32Array, from: number, to: number, P: (k: number) => number[] | null) {
    for (let t = from; t < to; t += 3) {
      const a = P(I[t]), b = P(I[t + 1]), c = P(I[t + 2]); if (!a || !b || !c) continue; const x0 = Math.floor(Math.min(a[0], b[0], c[0]) / 2), x1 = Math.floor(Math.max(a[0], b[0], c[0]) / 2), z0 = Math.floor(Math.min(a[2], b[2], c[2]) / 2), z1 = Math.floor(Math.max(a[2], b[2], c[2]) / 2); const top = Math.max(a[1], b[1], c[1]); const D = (b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2]);
      for (let i = x0; i <= x1; i++) for (let j = z0; j <= z1; j++) {
        let y = top; const px = i * 2 + 1, pz = j * 2 + 1;
        if (Math.abs(D) > 1e-3 && (x1 > x0 + 1 || z1 > z0 + 1)) { const s = ((px - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (pz - a[2])) / D, r = ((b[0] - a[0]) * (pz - a[2]) - (px - a[0]) * (b[2] - a[2])) / D; if (s < -0.1 || r < -0.1 || s + r > 1.1) continue; y = Math.min(top, a[1] + s * (b[1] - a[1]) + r * (c[1] - a[1])); }
        const k = this.key(i >> 5, j >> 5); let g = this.ras.get(k); if (!g) this.ras.set(k, (g = new Float32Array(1024).fill(-1e9))); const o = (i & 31) * 32 + (j & 31); if (y > g[o]) g[o] = y;
      }
    }
  }
  /** Highest building altitude (MSL) at a point, or -Infinity where nothing stands. */
  at(x: number, z: number): number {
    let top = -Infinity; const g = this.ras.get(this.key(Math.floor(x / 64), Math.floor(z / 64))); if (g) { const y = g[(Math.floor(x / 2) & 31) * 32 + (Math.floor(z / 2) & 31)]; if (y > -1e8) top = y; }
    const l = this.cells.get(this.key(Math.floor(x / 64), Math.floor(z / 64))); if (!l) return top;
    for (const i of l) {
      const h = this.f[i * 8 + 2] + this.f[i * 8 + 3] + this.u8[i * 32 + 30] * 0.1; if (h <= top) continue; const px = (x - this.f[i * 8]) / 0.02, pz = (z - this.f[i * 8 + 1]) / 0.02; const s = this.d.ring[i * 2], c = this.d.ring[i * 2 + 1]; let inside = false;
      for (let k = s; k < s + c; k++) { const o = k * 12; const x0 = this.w16[o], z0 = this.w16[o + 1], x1 = this.w16[o + 2], z1 = this.w16[o + 3]; if (z0 > pz !== z1 > pz && px < ((x1 - x0) * (pz - z0)) / (z1 - z0) + x0) inside = !inside; }
      if (inside) top = h;
    }
    return top;
  }
}

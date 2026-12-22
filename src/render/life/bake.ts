// Lays a set on the real ground at load time. Fixed props are copied vertex by vertex into a few chunk meshes: whatever is near the ground follows the
// terrain under it (posts, feet, guy lines), whatever is higher stays rigid, and cloth is draped over the relief. Fewer draws, nothing floats, nothing is cut.
import type { GPU } from '../../engine/gpu.ts';
import type { V3 } from '../../engine/math.ts';
import { Kit, type KitMesh } from './kit.ts';

type Ground = (x: number, z: number) => number;
interface Out { v: number[]; vf: DataView; bytes: Uint8Array; n: number; idx: number[] }
const CHUNK = 28, STRIDE = 28; const sr = (x: number) => (x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055), ls = (x: number) => (x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4)); const u8 = (x: number) => Math.max(0, Math.min(255, Math.round(x * 255)));
const hash = (x: number, y: number) => { const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453; return s - Math.floor(s); };
const noise = (x: number, y: number) => { const i = Math.floor(x), j = Math.floor(y), f = x - i, g = y - j, u = f * f * (3 - 2 * f), v = g * g * (3 - 2 * g); return (hash(i, j) * (1 - u) + hash(i + 1, j) * u) * (1 - v) + (hash(i, j + 1) * (1 - u) + hash(i + 1, j + 1) * u) * v; };

export class SetBaker {
  private chunks = new Map<string, { o: V3; lod: Out[] }>(); placed = 0;
  constructor(private ground: Ground) {}
  private chunk(x: number, z: number) { const i = Math.floor(x / CHUNK), j = Math.floor(z / CHUNK), k = `${i}_${j}`; let c = this.chunks.get(k); if (!c) { const mk = (): Out => { const b = new ArrayBuffer(STRIDE * 65535); return { v: [], vf: new DataView(b), bytes: new Uint8Array(b), n: 0, idx: [] }; }; const x0 = (i + 0.5) * CHUNK, z0 = (j + 0.5) * CHUNK; this.chunks.set(k, (c = { o: [x0, this.ground(x0, z0), z0], lod: [mk(), mk(), mk()] })); } return c; }
  private put(o: Out, x: number, y: number, z: number, nx: number, ny: number, nz: number, cls: number, c: V3, ao: number, rough: number, metal: number): number { const b = o.n * STRIDE, d = o.vf; if (o.n >= 65535) throw new Error('life: set chunk too dense'); d.setFloat32(b, x, true); d.setFloat32(b + 4, y, true); d.setFloat32(b + 8, z, true); const l = 127 / (Math.hypot(nx, ny, nz) || 1); d.setInt8(b + 12, nx * l); d.setInt8(b + 13, ny * l); d.setInt8(b + 14, nz * l); d.setInt8(b + 15, cls); d.setUint32(b + 16, 0, true); d.setUint8(b + 20, u8(c[0])); d.setUint8(b + 21, u8(c[1])); d.setUint8(b + 22, u8(c[2])); d.setUint8(b + 23, u8(ao)); d.setUint8(b + 24, u8(rough)); d.setUint8(b + 25, u8(metal)); d.setUint8(b + 26, 0); d.setUint8(b + 27, 0); return o.n++; }

  /** Place a kit mesh. `cloth`: lies on the ground and follows every bump. h in radians, clockwise from north. */
  add(kit: Kit, name: string, x: number, z: number, h: number, scale: number, tint: V3, up = 0, cloth = false, o2: { paint?: V3; flat?: number; stiff?: boolean } = {}) {
    const m = kit.mesh(name), raw = kit.raw; if (!raw) throw new Error('life: kit data already released'); const c = this.chunk(x, z), g0 = this.ground(x, z); const cs = Math.cos(h), sn = Math.sin(h); this.placed++; const small = m.radius * scale < 0.55;
    for (let L = 0; L < 3; L++) {
      if (L === 2 && small) continue; const [first, count, base] = m.lods[Math.min(L, m.lods.length - 1)]; const o = c.lod[L]; const map = new Map<number, number>(); const S = raw.v;
      for (let k = 0; k < count; k++) {
        const vi = base + raw.i[first + k]; let t = map.get(vi); if (t === undefined) {
          const b = vi * STRIDE; const px = S.getFloat32(b, true) * scale, py = S.getFloat32(b + 4, true) * scale * (o2.flat ?? 1), pz = S.getFloat32(b + 8, true) * scale; const wx = px * cs - pz * sn, wz = px * sn + pz * cs; const gx = x + wx, gz = z + wz; const nx = S.getInt8(b + 12), ny = S.getInt8(b + 13), nz = S.getInt8(b + 14); let y: number;
          if (cloth) y = this.over(gx, gz) + 0.02 + Math.max(0, py) + up; else if (o2.stiff) { y = g0 + py + up; if (py < 0.12) y = Math.min(y, this.ground(gx, gz) - 0.15); } else { const w = 1 - Math.min(1, Math.max(0, (py - 0.2) / 1.6)); y = g0 + py + up + (this.ground(gx, gz) - g0) * w * w * (3 - 2 * w); }
          const mask = S.getUint8(b + 26) / 255; const col = o2.paint ? (o2.paint.map((v) => sr(v * (0.86 + 0.2 * hash(px * 9, pz * 7)))) as V3) : [0, 1, 2].map((q) => { const a = ls(S.getUint8(b + 20 + q) / 255); return sr(Math.min(1, a * (1 - mask + mask * tint[q]))); }) as V3;
          t = this.put(o, gx - c.o[0], y - c.o[1], gz - c.o[2], nx * cs - nz * sn, ny, nx * sn + nz * cs, S.getInt8(b + 15), col, S.getUint8(b + 23) / 255, S.getUint8(b + 24) / 255, S.getUint8(b + 25) / 255); map.set(vi, t);
        } o.idx.push(t);
      }
    }
  }
  /** highest ground within a hand's width: cloth rests on the bumps, not in the hollows */
  private over(x: number, z: number) { const g = this.ground; return Math.max(g(x, z), g(x + 0.11, z), g(x - 0.11, z), g(x, z + 0.11), g(x, z - 0.11)); }

  /** A cloth of rectangular strips (half length, half width, turn, colour) sewn into one draped sheet: wrinkled, sagging at the rim. */
  cloth(x: number, z: number, h: number, strips: { l: number; w: number; a: number; c: [V3, V3] }[], lift = 0.034) {
    const c = this.chunk(x, z); const R = Math.max(...strips.map((s) => Math.hypot(s.l, s.w)));
    for (let L = 0; L < 3; L++) {
      const st = [0.085, 0.17, 0.34][L], n = Math.ceil(R / st), o = c.lod[L]; const at = new Map<number, number>(); const cs = Math.cos(h), sn = Math.sin(h);
      const inside = (u: number, v: number): [number, number] => { let e = -1, k = -1; strips.forEach((s, i) => { const a = Math.cos(s.a), b = Math.sin(s.a); const p = Math.abs(u * a + v * b), q = Math.abs(-u * b + v * a); const d = Math.min(s.l - p, s.w - q); if (d > e) { e = d; k = i; } }); return [e, k]; };
      const Y = (u: number, v: number) => { const gx = x + u * cs - v * sn, gz = z + u * sn + v * cs; const [e] = inside(u, v); const rim = Math.min(1, Math.max(0, e / 0.13)); const wr = noise(u * 2.3 + 9, v * 5.1) * 0.5 + noise(u * 7 + 3, v * 4 + 5) * 0.3 + noise(u * 15, v * 17) * 0.12; return this.over(gx, gz) + 0.012 + rim * (lift * 0.55 + wr * 0.038); };
      const V = (i: number, j: number, hue: V3, tag: number) => { const k = ((i + 500) * 1000 + j + 500) * 8 + tag; let t = at.get(k); if (t !== undefined) return t; let u = i * st, v = j * st; const [e0, k0] = inside(u, v); if (e0 < 0 && k0 >= 0) { const s = strips[k0], a = Math.cos(s.a), b = Math.sin(s.a); const p = Math.max(-s.l, Math.min(s.l, u * a + v * b)), q = Math.max(-s.w, Math.min(s.w, -u * b + v * a)); u = p * a - q * b; v = p * b + q * a; } // the rim follows the seam, not the grid
        const y = Y(u, v), dx = Y(u + 0.05, v) - Y(u - 0.05, v), dz = Y(u, v + 0.05) - Y(u, v - 0.05); const nx = -dx / 0.1, nz = -dz / 0.1; const [e] = inside(u, v); const col = hue; const f = 0.9 + 0.12 * noise(u * 1.7, v * 1.7 + 40); t = this.put(o, x + u * cs - v * sn - c.o[0], y - c.o[1], z + u * sn + v * cs - c.o[2], nx * cs - nz * sn, 1, nx * sn + nz * cs, 1, [col[0] * f, col[1] * f, col[2] * f], e < 0.05 ? 0.8 : 1, 0.86, 0); at.set(k, t); return t; };
      for (let j = -n; j < n; j++) for (let i = -n; i < n; i++) { if (inside((i + 0.5) * st, (j + 0.5) * st)[0] < -st * 0.25) continue; // one colour per cell: the first strip lies on top, so the seams are straight
        const cu = (i + 0.5) * st, cv = (j + 0.5) * st; let k = strips.findIndex((s) => Math.abs(cu * Math.cos(s.a) + cv * Math.sin(s.a)) < s.l + st && Math.abs(-cu * Math.sin(s.a) + cv * Math.cos(s.a)) < s.w); if (k < 0) k = Math.max(0, inside(cu, cv)[1]); const S = strips[k], q = cu * Math.cos(S.a) + cv * Math.sin(S.a) < 0 ? 0 : 1, hue = S.c[q], tag = k * 2 + q; const a = V(i, j, hue, tag), b = V(i + 1, j, hue, tag), d = V(i, j + 1, hue, tag), e = V(i + 1, j + 1, hue, tag); o.idx.push(a, d, b, b, d, e); }
    }
  }
  build(gpu: GPU): { kit: Kit; meshes: KitMesh[] } | null {
    if (!this.chunks.size) return null; let nv = 0, ni = 0; for (const c of this.chunks.values()) for (const l of c.lod) { nv += l.n; ni += l.idx.length; } const vb = new Uint8Array(nv * STRIDE), ib = new Uint16Array(ni + (ni & 1)); let v0 = 0, i0 = 0; const M: Record<string, KitMesh> = {};
    for (const [k, c] of this.chunks) { const lods: KitMesh['lods'] = []; const lo: V3 = [1e9, 1e9, 1e9], hi: V3 = [-1e9, -1e9, -1e9]; for (const l of c.lod) { vb.set(l.bytes.subarray(0, l.n * STRIDE), v0 * STRIDE); ib.set(l.idx, i0); lods.push([i0, l.idx.length, v0]); for (let i = 0; i < l.n; i++) for (let q = 0; q < 3; q++) { const p = l.vf.getFloat32(i * STRIDE + q * 4, true); if (p < lo[q]) lo[q] = p; if (p > hi[q]) hi[q] = p; } v0 += l.n; i0 += l.idx.length; } M['set' + k] = { name: '', lods, lo, hi, o: c.o, radius: 0, center: [0, 0, 0], cut: [300, 46] }; }
    this.chunks.clear(); const kit = Kit.make(gpu, 'life set', vb, ib, M); return { kit, meshes: [...kit.meshes.values()] };
  }
}

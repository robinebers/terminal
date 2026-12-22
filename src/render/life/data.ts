// Baked per-site motion data (tools/geo/life_routes.py): path nodes, movers, berths, ropes.
import { loadGz } from '../../engine/textures.ts';
export interface LifeData { kinds: string[]; boats: string[]; /** x, z, y, w per node */ nodes: Float32Array; /** path, s0, lateral, speed, kind, seed, extra, 0 */ movers: Float32Array; paths: [first: number, count: number, spacing: number, closed: number, flags: number][]; berths: [x: number, z: number, heading: number, kind: string, k: number][]; pontoons: [number, number, number, number][]; ropes: [number, number, number][][]; /** altitude of the water the boats float on */ level: number }
/** Mapped piers (tools/geo/life_piers.py): deck height and outline rings (x, z, x, z …; first ring outside, others holes), moored boats, parked cars, people */
export interface PierData { decks: [y: number, ...rings: number[][]][]; berths: [x: number, z: number, heading: number, kind: string, k: number][]; cars: [number, number, number][]; people: [number, number, number][] }
/** Deck altitude at a point, or -Infinity off the piers. */
export class PierIndex {
  private box: Float32Array;
  constructor(readonly d: PierData) { this.box = new Float32Array(d.decks.length * 4); d.decks.forEach(([, r], i) => { let a = 1e9, b = -1e9, c = 1e9, e = -1e9; for (let k = 0; k < (r as number[]).length; k += 2) { const x = (r as number[])[k], z = (r as number[])[k + 1]; a = Math.min(a, x); b = Math.max(b, x); c = Math.min(c, z); e = Math.max(e, z); } this.box.set([a, b, c, e], i * 4); }); }
  at(x: number, z: number): number {
    const B = this.box; for (let i = 0; i < this.d.decks.length; i++) { const o = i * 4; if (x < B[o] || x > B[o + 1] || z < B[o + 2] || z > B[o + 3]) continue; const [y, ...R] = this.d.decks[i]; let inside = false; for (const r of R) for (let k = 0, j = r.length - 2; k < r.length; j = k, k += 2) if (r[k + 1] > z !== r[j + 1] > z && x < ((r[j] - r[k]) * (z - r[k + 1])) / (r[j + 1] - r[k + 1]) + r[k]) inside = !inside; if (inside) return y; } return -Infinity;
  }
}
export async function loadLife(url: string): Promise<LifeData | null> {
  let b: ArrayBuffer; try { b = await loadGz(url); } catch { return null; } const n = new DataView(b).getUint32(0, true); const h = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))); const o = 4 + n;
  return { kinds: h.kinds, boats: h.boats, paths: h.paths, berths: h.berths ?? [], pontoons: h.pontoons ?? [], ropes: h.ropes ?? [], level: h.level ?? 0, nodes: new Float32Array(b, o, h.nodes * 4), movers: new Float32Array(b, o + h.nodes * 16, h.movers * 8) };
}
/** Point and unit tangent on a path (Catmull-Rom, identical to the WGSL version). out: x, z, tx, tz */
export function onPath(d: LifeData, p: number, s: number, lat: number, out: Float64Array) {
  const [f, n, ds, cl] = d.paths[p]; const N = d.nodes; const u = s / ds, i = Math.floor(u), t = u - i; const at = (k: number) => (f + (cl ? ((k % n) + n) % n : Math.max(0, Math.min(n - 1, k)))) * 4; const a = at(i - 1), b = at(i), c = at(i + 1), e = at(i + 2);
  for (let k = 0; k < 2; k++) { const A = N[a + k], B = N[b + k], C = N[c + k], D = N[e + k]; out[k] = 0.5 * (2 * B + (C - A) * t + (2 * A - 5 * B + 4 * C - D) * t * t + (3 * B - A - 3 * C + D) * t * t * t); out[2 + k] = 0.5 * (C - A + 2 * (2 * A - 5 * B + 4 * C - D) * t + 3 * (3 * B - A - 3 * C + D) * t * t); }
  const l = Math.hypot(out[2], out[3]) || 1; out[2] /= l; out[3] /= l; out[0] -= out[3] * lat; out[1] += out[2] * lat;
}

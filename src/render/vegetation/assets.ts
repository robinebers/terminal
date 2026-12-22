// Loads the plant meshes (tools/geo/veg_mesh.py) and the placement file (tools/geo/veg_lib.py).
import { loadGz } from '../../engine/textures.ts';

export interface MeshLod { baseVertex: number; firstIndex: number; count: number }
export interface VariantDef { group: string; tint: number[]; trans: number[]; h: number; r: number; r90: number; lods: [MeshLod, MeshLod] }
export interface PlantMeshes { layers: string[]; variants: VariantDef[]; vertices: Uint8Array; indices: Uint8Array }
export interface Placement { count: number; tall: number; groups: string[]; x: Float32Array; z: Float32Array; h: Uint16Array; r: Uint16Array; g: Uint8Array }

function head<T>(b: ArrayBuffer): { j: T; o: number } { const n = new Uint32Array(b, 0, 1)[0]; return { j: JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))) as T, o: 4 + n }; }
export async function loadMeshes(site: string): Promise<PlantMeshes> {
  const b = await loadGz(`assets/vegetation/${site}.veg.gz`); const { j, o } = head<{ layers: string[]; variants: VariantDef[]; vertices: number; indices: number }>(b);
  return { layers: j.layers, variants: j.variants, vertices: new Uint8Array(b, o, j.vertices * 24), indices: new Uint8Array(b, o + j.vertices * 24, j.indices * 2) };
}
export async function loadPlacement(site: string): Promise<Placement> {
  const b = await loadGz(`data/${site}/veg.bin.gz`); const { j, o } = head<{ count: number; tall: number; groups: string[] }>(b); const n = j.count;
  const P: Placement = { ...j, x: new Float32Array(b, o, n), z: new Float32Array(b, o + n * 4, n), h: new Uint16Array(b, o + n * 8, n), r: new Uint16Array(b, o + n * 10, n), g: new Uint8Array(b, o + n * 12, n) };
  const C = CLEAR[site]; if (!C) return P; const R = STRIP[site]; let k = 0, tall = 0; // compact in place: the order carries the spatial chunks
  const gone = (x: number, z: number) => { if (C.some((c) => Math.hypot(x - c[0], z - c[1]) < c[2])) return true; if (!R) return false; const u = x * R[0] + z * R[1], v = x * R[1] - z * R[0]; return u > -R[2] && u < R[3] && Math.abs(v) < R[4]; };
  for (let i = 0; i < n; i++) { const x = P.x[i], z = P.z[i]; if (Math.abs(x) < 240 && Math.abs(z) < 240 && gone(x, z)) continue; if (i < P.tall) tall++; P.x[k] = x; P.z[k] = z; P.h[k] = P.h[i]; P.r[k] = P.r[i]; P.g[k] = P.g[i]; k++; }
  return { ...P, count: k, tall };
}
/** where people keep the ground clear: the landing target first, then the camp around it (x, z, radius in metres). tools/geo/veg_rocks.py keeps the same list for stones. */
export const CLEAR: Record<string, [number, number, number][]> = {
  palm: [[0, 0, 4], [42, 7, 15], [40, 7, 18], [58, 34, 13], [24, -14, 3], [14.5, 9.5, 1.5], [-11, 7, 1.5], [-15, 12, 4], [-34, -44, 2]],
  alps: [[0, 0, 7], [-20, -13, 2.5], [-31, 22, 3], [-17, -5, 6], [-23, 5, 6], [-33, -19, 7], [-38, -44, 8], [-31.5, 23, 4]],
  canyon: [[0, 0, 8], [-15, 9, 2.5], [21, 12, 7], [18, 10, 9], [44, 25, 7]],
  everest: [[0, 0, 7], [-15.5, -48.4, 10], [-20.1, -44.4, 7], [-6.8, -33.8, 5.5], [2.1, -28.9, 5], [8.1, -22, 5], [15.6, -16.9, 5], [23.4, -12.3, 4.5], [-10.5, -39.5, 3]],
  giza: [[0, 0, 8], [-15, 9, 2.5], [21, 12, 7], [19, 11, 12], [35, 18, 6], [18, 28, 8], [35, -19, 11], [-152, 92, 13], [-8, 214, 12]],
};
/** the last stretch of the approach that has to stay free: unit vector x, z; metres before and beyond the target; half width */
const STRIP: Record<string, [number, number, number, number, number]> = { everest: [-0.743, -0.669, 112, 62, 17] };

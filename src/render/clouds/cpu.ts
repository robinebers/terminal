// CPU twin of the GPU density (docs: density() in shaders.ts), fed by the same baked volumes read back once at start-up.
import { clamp, lerp, smoothstep, type V3 } from '../../engine/math.ts';
import { NOISE, VOL, WEATHER } from './bake.ts';

export interface LayerState {
  base: number; top: number; tile: number; sigma: number; offX: number; offZ: number; y0: number; hv: number; kind: number; amp1: number; t1: number; amp2: number; t2: number; edge: number; windX: number; windZ: number; boil: number;
  cull: number; cullDist: number; far: number; seed: number;
}
const wrap = (i: number, n: number) => ((i % n) + n) % n;

export class CloudField {
  field: Float16Array[] = []; noise?: Uint8Array; weather!: Uint8Array;
  /** coarse terrain altitude when cumulus follow the crests */ ridge?: (x: number, z: number) => number;
  /** valley floor for the fog */ floor?: (x: number, z: number) => number;

  /** signed distance (m) and softness */
  private body(l: number, L: LayerState, p: V3): [number, number] {
    const f = this.field[l]; if (!f) return [1e4, 0]; const X = VOL.xy, Z = VOL.z;
    const u = ((p[0] - L.offX) / L.tile) * X - 0.5, v = ((p[2] - L.offZ) / L.tile) * X - 0.5, w = clamp((p[1] - L.y0) / L.hv, 0.5 / Z, 1 - 0.5 / Z) * Z - 0.5;
    const i = Math.floor(u), j = Math.floor(v), k = Math.min(Math.floor(w), Z - 2), a = u - i, b = v - j, c = w - k; const i0 = wrap(i, X), i1 = wrap(i + 1, X), j0 = wrap(j, X), j1 = wrap(j + 1, X);
    const at = (x: number, y: number, z: number, o: number) => f[((z * X + y) * X + x) * 2 + o]; const tri = (o: number) => lerp(lerp(lerp(at(i0, j0, k, o), at(i1, j0, k, o), a), lerp(at(i0, j1, k, o), at(i1, j1, k, o), a), b), lerp(lerp(at(i0, j0, k + 1, o), at(i1, j0, k + 1, o), a), lerp(at(i0, j1, k + 1, o), at(i1, j1, k + 1, o), a), b), c);
    const soft = tri(1), cull = this.cull(L, p[0], p[2], soft); return [tri(0) + cull * L.cullDist, Math.min(1, soft + cull)];
  }
  /** cullAt() of the shader: 0 = the cloud exists, 1 = suppressed by the weather map */
  cull(L: LayerState, x: number, z: number, soft: number): number {
    if (L.cull <= 0) return 0; if (L.kind === 2) { const gap = L.base - (this.floor?.(x, z) ?? 0), mid = smoothstep(40, 190, gap) * (1 - 0.75 * (1 - smoothstep(-1700, -900, z))); return Math.max((1 - smoothstep(650, 1250, Math.hypot(x, z))) * smoothstep(15, 95, gap), mid * 0.26); }
    const n = WEATHER; const s = ((x - L.offX) / L.tile * 0.2371 + L.seed) * n - 0.5, t = ((z - L.offZ) / L.tile * 0.2371 + L.seed) * n - 0.5; const i = Math.floor(s), j = Math.floor(t), at = (a: number, b: number) => this.weather[wrap(b, n) * n + wrap(a, n)] / 255;
    let room = (lerp(lerp(at(i, j), at(i + 1, j), s - i), lerp(at(i, j + 1), at(i + 1, j + 1), s - i), t - j) - L.cull) * 3; if (this.ridge && L.kind === 0) room -= 1.6 * smoothstep(700, 1500, L.base - this.ridge(x, z)) * smoothstep(900, 2600, Math.hypot(x, z)); return clamp((soft - room) * 9);
  }
  private n(x: number, y: number, z: number, ch: number): number {
    const N = NOISE, d = this.noise!; const u = x * N - 0.5, v = y * N - 0.5, w = z * N - 0.5; const i = Math.floor(u), j = Math.floor(v), k = Math.floor(w), a = u - i, b = v - j, c = w - k; const M = N - 1;
    const at = (p: number, q: number, r: number) => d[((((r & M) * N + (q & M)) * N + (p & M)) << 2) + ch];
    return lerp(lerp(lerp(at(i, j, k), at(i + 1, j, k), a), lerp(at(i, j + 1, k), at(i + 1, j + 1, k), a), b), lerp(lerp(at(i, j, k + 1), at(i + 1, j, k + 1), a), lerp(at(i, j + 1, k + 1), at(i + 1, j + 1, k + 1), a), b), c) / 255;
  }
  /** second and third octave are rotated against the first (ROT2, ROT3 of the shader) */
  private n2(x: number, y: number, z: number, t: number, c: number) { return this.n((0.7986 * x + 0.6018 * z) / t, (0.2181 * x + 0.9320 * y - 0.2894 * z) / t, (-0.5610 * x + 0.3624 * y + 0.7443 * z) / t, c); }
  density(layers: LayerState[], p: V3): number {
    if (!this.noise) return 0;
    for (let l = 0; l < layers.length; l++) {
      const L = layers[l]; const m = L.amp1 + L.amp2 + 12; if (p[1] < L.base - m || p[1] > L.y0 + L.hv) continue;
      const [b, s0] = this.body(l, L, p); if (b > L.amp1 * 0.25 + L.amp2 * 0.25) continue;
      const x0 = p[0] - L.offX, qy = p[1] - L.boil, z0 = p[2] - L.offZ, ux = x0 / L.t1, uz = z0 / L.t1; const qx = x0 + (Math.sin(uz * 0.37 + 1.3) + 0.6 * Math.sin(uz * 0.83 + ux * 0.29)) * 0.42 * L.t1, qz = z0 + (Math.sin(ux * 0.41 + 0.7) + 0.6 * Math.sin(ux * 0.71 - uz * 0.33)) * 0.42 * L.t1; const up = clamp((p[1] - L.base) / (L.amp1 * 1.1), 0.16, 1); const at = (t: number, y: number, c: number) => this.n(qx / t, y / t, qz / t, c);
      const air = at(L.t1, qy, 3), soft = clamp(s0 + (air - 0.5) * 1.1 + smoothstep(0.62, 0.8, air) * 0.45); const above = p[1] - L.base; let lift = L.kind ? 1 : smoothstep(10, 42, b + 0.7 * above); if (lift < 0.9 && Math.abs(b) < 24) lift = Math.max(lift, 0.9 * smoothstep(-24, -5, this.body(l, L, [p[0], p[1] + 42, p[2]])[0])); let d = b - L.amp1 * up * (lerp(0.6 + (air - 0.5) * 0.9, lerp(at(L.t1, qy, 0), at(L.t1, qy, 2), soft * 0.5), lift) - 0.6); if (d > L.amp2 * 0.36) continue;
      const ay = p[1] - L.boil * 0.5, s1 = Math.sin(x0 / 58 + 1.3 * Math.sin(z0 / 83 + ay / 71)), s2 = Math.sin(z0 / 67 + 1.2 * Math.sin(x0 / 101 - ay / 59) + 2.1), s3 = Math.sin((x0 + z0) / 37 + 1.1 * s2 + ay / 43); // patches() of the shader
      const crisp = smoothstep(-0.24, 0.55, (s1 + s2) * 0.36 + s3 * 0.22 + (air - 0.5) * 0.9 + (clamp(above / (L.top - L.base)) - 0.45) * 0.55 + Math.max(s0 - 0.25, 0) * 0.9), cr = lerp(0.16, 1, crisp) * lift, torn = smoothstep(0.5, 0.85, soft);
      const q2 = qy - L.boil * 0.6, two = (c: number) => this.n2(qx, q2, qz, L.t2, c), g2 = two(1), r2 = two(0), b2 = two(2), dome = lerp(g2, r2, smoothstep(-0.35, 0.4, s2 * 0.45 - s1 * 0.35 + 0.25 - crisp * 0.4));
      d -= L.amp2 * lerp(1, 1.8, soft) * lerp(0.45, 1, up) * lerp(lerp(0.5, 1.3, crisp) * lift, 0.9, torn * lerp(0.6, 1, lift)) * (lerp(dome, b2, soft) - 0.6); const deep = 1 - smoothstep(-0.75, -0.32, d / L.amp1);
      if (L.kind !== 2 && d > -0.8 * L.amp2 && cr * crisp > 0.1) { const t3 = L.t2 / 2.7, X = (0.4540 * qx - 0.8910 * qz) / t3 + r2 * 0.05, Y = (-0.4540 * qx + 0.8604 * qy - 0.2313 * qz) / t3 + g2 * 0.05, Z = (0.7667 * qx + 0.5095 * qy + 0.3906 * qz) / t3 + b2 * 0.05; d -= L.amp2 * 0.42 * cr * crisp * (lerp(this.n(X, Y, Z, 1), this.n(X, Y, Z, 2), 0.35 + 0.65 * soft) - 0.6); }
      const t = clamp(-d / (L.edge * lerp(1, 5, soft * soft))); return t * lerp(1, t, soft) * (0.5 + 0.5 * smoothstep(0, 0.5, (p[1] - L.base) / (L.top - L.base))) * lerp(1, 0.55, soft) * lerp(1, 0.035, smoothstep(0.47, 0.56, air + (at(L.t1, qy, 0) - 0.6) * 0.45 - (g2 - 0.6) * 0.55) * deep * lift);
    }
    return 0;
  }
}

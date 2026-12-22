// XPBD cloth for the player's wing while it is anything but a clean aerofoil: opening and collapsing.
//
// 962 particles (the skin cage), ~3400 tension-only links, small steps with one Gauss-Seidel sweep each (Macklin 2019). Air is applied
// as an implicit relaxation of velocity toward the airflow, which is unconditionally stable however light the fabric is. Positions are
// world-oriented and relative to the canopy origin, in Float32 — the same layout the cage upload uses.
import { clamp, noise1, smoothstep } from '../../engine/math.ts';
import { CAGE, LINE_ROWS, NC, NR, SKIN, flightCage } from './shape.ts';

const N = SKIN * 2;
export const SUBSTEP = 1 / 360;
const MAX_SUB = 7;

export interface ClothEnv {
  /** airflow against the wing, m/s, world axes */ wind: ArrayLike<number>;
  /** opening fraction */ f: number;
  /** inner pressure scale 0 … 1 */ pressure: number;
  gravity: number;
  /** 0 … 1: keep the skins in order, for the wing on the ground */ stack: number;
  /** 0 … 1: cells hold different amounts of air */ uneven: number;
  /** how fast fabric takes up the airflow across it, 1/s */ grip: number;
  /** pull toward the target shape, 1/s */ attract: number; target: Float32Array;
  /** line anchor (grommet or riser) per side/front-rear group: 4 × xyz, and slack length to add */ grommet: ArrayLike<number>; reach: Float32Array;
  /** where the bridle pulls, or null */ bridle: ArrayLike<number> | null;
  ground: ((x: number, z: number) => number) | null;
  /** origin movement since the last call (world-fixed cloth), zero to travel with the wing */ shift: ArrayLike<number>;
  t: number;
}

export class Cloth {
  readonly x = new Float32Array(N * 4);
  private p = new Float32Array(N * 3);
  readonly v = new Float32Array(N * 3);
  private n = new Float32Array(N * 3);
  private ia: Uint16Array; private ib: Uint16Array; private len: Float32Array; private soft: Float32Array;
  private acc = 0;
  private gust = new Float32Array(128); private col = new Float32Array(NC);
  /** flat fabric: rest lengths and flight line lengths come from the flying shape */
  readonly rest = new Float32Array(CAGE.size * 4);
  constructor() {
    flightCage(this.rest, { t: 0, seed: 0, brakeL: 0, brakeR: 0, riser: 0, pressure: 1, rough: 0, endL: 0, endR: 0, spread: 0, skew: 0 });
    const a: number[] = [], b: number[] = [], l: number[] = [], s: number[] = []; const R = this.rest;
    const link = (i: number, j: number, soft: number, slack = 1.004) => { a.push(i); b.push(j); l.push(Math.hypot(R[i * 4] - R[j * 4], R[i * 4 + 1] - R[j * 4 + 1], R[i * 4 + 2] - R[j * 4 + 2]) * slack); s.push(soft); };
    for (let k = 0; k < 2; k++) {
      const o = k * SKIN;
      for (let i = 0; i < NR; i++) for (let j = 0; j < NC; j++) {
        const q = o + i * NC + j;
        if (i + 1 < NR) link(q, q + NC, 0.9);
        if (j + 1 < NC) link(q, q + 1, 0.9);
        if (i + 1 < NR && j + 1 < NC) { if ((i + j) & 1) link(q, q + NC + 1, 0.35, 1.01); else link(q + 1, q + NC, 0.35, 1.01); }
      }
    }
    for (let j = 0; j < NC; j += 2) for (let i = 0; i < NR; i++) {
      const q = i * NC + j; link(q, SKIN + q, 0.9); if (i + 1 < NR) { link(q, SKIN + q + NC, 0.4); link(q + NC, SKIN + q, 0.4); }
    }
    for (let j = 1; j < NC; j += 2) link(SKIN - NC + j, 2 * SKIN - NC + j, 0.9); // the tail is sewn shut
    this.ia = Uint16Array.from(a); this.ib = Uint16Array.from(b); this.len = Float32Array.from(l); this.soft = Float32Array.from(s);
  }
  get links() { return this.len.length; }

  /** Take over a shape; velocities start at zero. */
  seed(cage: Float32Array) { this.x.set(cage.subarray(0, N * 4)); this.v.fill(0); this.acc = 0; }

  /** Vertex normals of both skins, outward, unnormalised area weighting is dropped on purpose (cheap central differences). */
  private normals() {
    const x = this.x, n = this.n;
    for (let k = 0; k < 2; k++) {
      const o = k * SKIN, sg = k ? 1 : -1;
      for (let i = 0; i < NR; i++) {
        const u = i ? -NC : 0, d = i < NR - 1 ? NC : 0;
        for (let j = 0; j < NC; j++) {
          const q = o + i * NC + j, a = (q + d) * 4, b = (q + u) * 4, r = (j < NC - 1 ? q + 1 : q) * 4, l = (j ? q - 1 : q) * 4;
          const cx = x[a] - x[b], cy = x[a + 1] - x[b + 1], cz = x[a + 2] - x[b + 2], sx = x[r] - x[l], sy = x[r + 1] - x[l + 1], sz = x[r + 2] - x[l + 2];
          // chord × span points down for the bottom skin
          const nx = cy * sz - cz * sy, ny = cz * sx - cx * sz, nz = cx * sy - cy * sx, m = sg / (Math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6);
          n[q * 3] = -nx * m; n[q * 3 + 1] = -ny * m; n[q * 3 + 2] = -nz * m;
        }
      }
    }
  }

  step(dt: number, e: ClothEnv) {
    const { x, p, v, n, ia, ib, len, soft } = this, sh = e.shift;
    if (sh[0] || sh[1] || sh[2]) for (let i = 0; i < N; i++) { x[i * 4] -= sh[0]; x[i * 4 + 1] -= sh[1]; x[i * 4 + 2] -= sh[2]; }
    this.acc = Math.min(this.acc + dt, MAX_SUB * SUBSTEP);
    const h = SUBSTEP; let first = true; const Q = this.gust, C = this.col;
    // vortices shed behind the bundle keep it restless
    for (let i = 0; i < 64; i++) { Q[i * 2] = 1 + 0.15 * Math.sin(e.t * 47 + i * 2.4); Q[i * 2 + 1] = 0.15 * Math.sin(e.t * 39 + i * 1.7); }
    // cells fill from the centre outward
    for (let j = 0; j < NC; j++) { const a = Math.abs(j - 18) / 18; C[j] = e.pressure * (0.15 + 0.85 * smoothstep(a * 0.45, a * 0.45 + 0.4, e.f)) * 620 * h * (1 + e.uneven * noise1((j >> 2) * 1.7 + e.t * 0.23, 77)); }
    while (this.acc >= h) {
      this.acc -= h; if (first) { this.normals(); first = false; }
      const W = e.wind, g = -e.gravity * h, L = v.length, keep = Math.exp(-1.2 * h), att = 1 - Math.exp(-e.attract * h);
      const kn = 1 - Math.exp(-e.grip * h), kt = 1 - Math.exp(-0.05 * e.grip * h), T = e.target;
      for (let i = 0, a = 0, q = 0; a < L; i++, a += 3, q += 4) {
        // the normal component of the airflow sticks, the tangential one slides
        const gx = Q[((i * 11) & 63) * 2], gz = Q[((i * 11) & 63) * 2 + 1];
        const wx = W[0] * gx + W[1] * gz, wy = W[1] * gx + W[2] * gz * 0.5, wz = W[2] * gx - W[1] * gz * 0.7;
        const nx = n[a], ny = n[a + 1], nz = n[a + 2], rx = wx - v[a], ry = wy - v[a + 1], rz = wz - v[a + 2], rn = rx * nx + ry * ny + rz * nz;
        const pr = C[(i % SKIN) % NC], k = rn * (kn - kt);
        v[a] = (v[a] + rx * kt + nx * (k + pr)) * keep; v[a + 1] = (v[a + 1] + ry * kt + ny * (k + pr) + g) * keep; v[a + 2] = (v[a + 2] + rz * kt + nz * (k + pr)) * keep;
        p[a] = x[q]; p[a + 1] = x[q + 1]; p[a + 2] = x[q + 2];
        x[q] += v[a] * h; x[q + 1] += v[a + 1] * h; x[q + 2] += v[a + 2] * h;
        if (att > 0) { x[q] += (T[q] - x[q]) * att; x[q + 1] += (T[q + 1] - x[q + 1]) * att; x[q + 2] += (T[q + 2] - x[q + 2]) * att; }
      }
      // fabric: resists stretch only
      for (let c = 0, m = len.length; c < m; c++) {
        const a = ia[c] * 4, b = ib[c] * 4, dx = x[b] - x[a], dy = x[b + 1] - x[a + 1], dz = x[b + 2] - x[a + 2], d2 = dx * dx + dy * dy + dz * dz, l = len[c];
        if (d2 <= l * l) continue;
        const d = Math.sqrt(d2), k = (0.5 * soft[c] * (d - l)) / d, ex = dx * k, ey = dy * k, ez = dz * k;
        x[a] += ex; x[a + 1] += ey; x[a + 2] += ez; x[b] -= ex; x[b + 1] -= ey; x[b + 2] -= ez;
      }
      // lines: attachments cannot get farther from their grommet than the line that has run through it
      const G = e.grommet;
      for (let r = 0; r < 10; r++) for (let k = 0; k < 4; k++) {
        const q = (SKIN + LINE_ROWS[k] * NC + r * 4) * 4, s = ((r > 4 ? 1 : 0) + (k > 1 ? 2 : 0)) * 3, l = e.reach[r * 4 + k];
        const dx = x[q] - G[s], dy = x[q + 1] - G[s + 1], dz = x[q + 2] - G[s + 2], d = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (d > l) { const m = l / d; x[q] = G[s] + dx * m; x[q + 1] = G[s + 1] + dy * m; x[q + 2] = G[s + 2] + dz * m; }
      }
      if (e.bridle) { const q = (5 * NC + 18) * 4, B = e.bridle, k = 0.05; x[q] += (B[0] - x[q]) * k; x[q + 1] += (B[1] - x[q + 1]) * k; x[q + 2] += (B[2] - x[q + 2]) * k; }
      // lying down, the top skin stays on top of the bottom one
      if (e.stack > 0) for (let i = 0, q = 0, r = SKIN * 4; i < SKIN; i++, q += 4, r += 4) { const d = x[r + 1] + 0.028 - x[q + 1]; if (d > 0) { x[q + 1] += d * 0.5 * e.stack; x[r + 1] -= d * 0.5 * e.stack; } }
      const gr = e.ground, vm = 40 * h;
      for (let i = 0, a = 0, q = 0; i < N; i++, a += 3, q += 4) {
        let mx = x[q] - p[a], my = x[q + 1] - p[a + 1], mz = x[q + 2] - p[a + 2]; const m = Math.sqrt(mx * mx + my * my + mz * mz);
        if (!(m < 10)) { x[q] = T[q]; x[q + 1] = T[q + 1]; x[q + 2] = T[q + 2]; v[a] = v[a + 1] = v[a + 2] = 0; continue; } // NaN or blow-up: back to the target
        if (m > vm) { const s = vm / m; mx *= s; my *= s; mz *= s; x[q] = p[a] + mx; x[q + 1] = p[a + 1] + my; x[q + 2] = p[a + 2] + mz; }
        if (gr) { const y = gr(x[q], x[q + 2]) + (i < SKIN ? 0.05 : 0.012); if (x[q + 1] < y) { x[q + 1] = y; my = Math.max(0, y - p[a + 1]) * 0.1; mx *= 0.55; mz *= 0.55; x[q] = p[a] + mx; x[q + 2] = p[a + 2] + mz; } }
        v[a] = mx / h; v[a + 1] = my / h; v[a + 2] = mz / h;
      }
    }
  }

  /** Largest link stretch, for tests. */
  strain() { let m = 0; const x = this.x; for (let c = 0; c < this.len.length; c++) { if (this.len[c] < 0.02) continue; const a = this.ia[c] * 4, b = this.ib[c] * 4; m = Math.max(m, Math.hypot(x[a] - x[b], x[a + 1] - x[b + 1], x[a + 2] - x[b + 2]) / this.len[c]); } return m; }
}

/** The slider comes down in jerks: monotonic staircase through the sim's smooth curve. */
export const jerk = (s: number, seed: number) => { const n = 5; return clamp(s - (0.82 * Math.sin(2 * Math.PI * n * s + 0)) / (2 * Math.PI * n) + 0.012 * noise1(s * 13, seed) * s * (1 - s) * 4); };

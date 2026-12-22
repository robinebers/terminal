// The control cage of a 9-cell ram-air wing, in the wing's own axes (+X right tip, +Y away from the pilot, -Z flight direction).
//
// A canopy is 18 panels between 19 ribs (every second rib carries lines). The cage has a column on every rib and one in the middle of
// every panel, and 13 stations along the chord, for the top and the bottom skin. The GPU refines it (parabola across a panel, spline
// along the chord), so everything that shapes the fabric — flight, brakes, breathing, deployment, collapse — happens on ~1000 points.
import { clamp, lerp, noise1, smoothstep } from '../../engine/math.ts';
import { CANOPY_GEOMETRY as G } from '../../sim/geometry.ts';

export const NC = 37, NR = 13, SKIN = NC * NR;
/** chord fraction of every row. Rows 3, 5, 7, 9 are the A, B, C, D line attachments. */
export const STATION = [0, 0.02, 0.055, 0.11, 0.21, 0.33, 0.45, 0.57, 0.68, 0.79, 0.88, 0.95, 1];
export const LINE_ROWS = [3, 5, 7, 9];
const Y_TOP = [0.072, 0.086, 0.102, 0.12, 0.134, 0.133, 0.122, 0.104, 0.083, 0.057, 0.033, 0.0145, 0];
const Y_BOT = [-0.004, -0.009, -0.0125, -0.014, -0.013, -0.01, -0.0065, -0.0035, -0.001, 0, 0, 0, 0];
/** how far panels billow along the chord */
const BILLOW = [0.72, 0.8, 0.9, 1, 1.05, 1.05, 1, 0.94, 0.85, 0.68, 0.46, 0.24, 0];
/** the bottom lip sits behind the top lip: slanted inlet */
const LIP = 0.032;

export const ARC_R = 4.55, HALF = G.span / 2, THETA = HALF / ARC_R, CHORD0 = 2.62;
export const chordAt = (s: number) => CHORD0 * (1 - 0.26 * Math.abs(s) ** 2.6);
const leadAt = (s: number) => -0.43 * CHORD0 + 0.27 * Math.abs(s) ** 2.4;
/** centre cell above CanopyState.pos */
export const CROWN = 0.16;

/** offsets into the cage, in points */
export const CAGE = (() => {
  let n = 0; const take = (k: number) => { const o = n; n += k; return o; };
  const o = { top: take(SKIN), bot: take(SKIN), stabL: take(3 * NR), stabR: take(3 * NR), slider: take(49), chute: take(12 * 7), bag: take(12 * 5), riser: take(4 * 8 * 7), toggle: take(2 * 8 * 7), link: take(4 * 8 * 4), size: 0 };
  o.size = n; return o;
})();

export interface FlightParams {
  /** seconds, for noise and flutter */ t: number; seed: number;
  brakeL: number; brakeR: number; riser: number;
  /** cell pressure relative to steady flight (≈ load) */ pressure: number;
  /** 0 = calm … 1 = rough air: flutter and breathing amplitude */ rough: number;
  /** closure of the end cells, 0 = open */ endL: number; endR: number;
  /** span accordion, ± few % */ spread: number;
  /** sideways lag of the tail in turns, m */ skew: number;
}

const cy = new Float64Array(NR), cz = new Float64Array(NR), ny = new Float64Array(NR), nz = new Float64Array(NR);

function put(out: Float32Array, i: number, x: number, y: number, z: number) { const o = i * 4; out[o] = x; out[o + 1] = y; out[o + 2] = z; }

/** Exact flying shape. */
export function flightCage(out: Float32Array, p: FlightParams) {
  const press = Math.sqrt(clamp(p.pressure, 0.15, 3)), T = p.t, amp = 0.35 + p.rough;
  const gulp = p.spread + 0.008 * amp * noise1(T * 0.9, p.seed + 1);
  for (let j = 0; j < NC; j++) {
    const s = (j / (NC - 1)) * 2 - 1, a = Math.abs(s), right = smoothstep(-0.22, 0.22, s);
    const brake = lerp(p.brakeL, p.brakeR, right) * lerp(0.5, 1, smoothstep(0.02, 0.45, a));
    const end = (s < 0 ? p.endL : p.endR) * smoothstep(0.74, 0.92, a);
    const chord = chordAt(s) * (1 - 0.05 * end);
    // arc of the lines; a closed end cell hangs inward and under
    const th = s * THETA * (1 + gulp) * (1 - 0.13 * end), sn = Math.sin(th), cs = Math.cos(th);
    const cell = Math.min(8, Math.floor(j / 4)), kind = j & 3; // 0 loaded rib, 2 non-loaded rib, 1/3 panel middle
    const breath = 1 + 0.055 * amp * noise1(T * 1.7 + cell * 3.1, p.seed + 11 + cell);
    const thick = chord * lerp(1, 0.86, a * a) * (1 - 0.72 * end);
    // camber line: tail bent by the brake lines, nose tucked by the front risers
    let y = 0, z = leadAt(s) + 0.05 * end, last = 0;
    for (let i = 0; i < NR; i++) {
      const c = STATION[i], m = (c + last) / 2;
      const bend = brake * 1.12 * smoothstep(0.56, 0.93, m) - 0.03 * smoothstep(0.7, 1, m) + p.riser * 0.16 * (1 - smoothstep(0.08, 0.45, m)) * -1;
      const d = (c - last) * chord, sb = Math.sin(bend), cb = Math.cos(bend);
      y -= d * sb; z += d * cb; cy[i] = y; cz[i] = z; ny[i] = cb; nz[i] = sb; last = c;
    }
    const puff = 0.05 * press * breath * (1 - 0.6 * end);
    const up = kind === 2 ? 0.034 * press * breath : kind === 0 ? 0 : 0.017 * press * breath + puff;
    const dn = kind === 2 ? -0.014 : kind === 0 ? 0 : -0.007 + puff * 0.8;
    const base = ARC_R * (cs - 1) + CROWN - 0.10 * end, bx = ARC_R * sn;
    const tail = T * 41 + j * 0.62;
    for (let i = 0; i < NR; i++) {
      const c = STATION[i], w = BILLOW[i], f = smoothstep(0.78, 1, c);
      // trailing-edge flutter: a wave running along the span, stronger with pulled brakes and rough air
      const fl = f * (0.0035 + 0.011 * p.rough + 0.008 * brake) * (Math.sin(tail) + 0.6 * Math.sin(tail * 1.73 + 1.3)) * (kind & 1 ? 1.5 : 1);
      const yt = Y_TOP[i] * thick + up * w + fl;
      const tab = kind === 0 && i >= 3 && i <= 9 ? (i & 1 ? -0.012 : 0.006) : 0; // lines pull the rib down where they attach
      const yb = i === NR - 1 ? yt : Math.min(Y_BOT[i] * thick - dn * w + tab + fl, yt - 0.001); // sewn shut at the tail
      const lip = LIP * chord * (1 - c), sk = p.skew * c * c;
      let h = cy[i] + ny[i] * yt, q = cz[i] + nz[i] * yt;
      put(out, CAGE.top + i * NC + j, bx + sn * h + sk, base + cs * h, q);
      h = cy[i] + ny[i] * yb; q = cz[i] + nz[i] * yb + lip;
      put(out, CAGE.bot + i * NC + j, bx + sn * h + sk, base + cs * h, q);
    }
  }
}

/** The part-open wing: cells gathered into pleats behind the slider, centre first. Used for companions and to seed the cloth solver. */
export function deployCage(out: Float32Array, f: number, seed: number, t: number) {
  flightCage(out, { t, seed, brakeL: 0.35 * f, brakeR: 0.35 * f, riser: 0, pressure: 0.5 + 0.5 * f, rough: 1.2, endL: 0, endR: 0, spread: 0, skew: 0 });
  if (f >= 0.999) return;
  const eg = smoothstep(0.12, 0.9, f), wob = 1 - eg, step = HALF / 18;
  // lateral position of every column from the opening of the panels inside it
  const X = new Float64Array(NC), E = new Float64Array(NC);
  for (const sg of [-1, 1]) {
    let x = 0; const lag = sg < 0 ? 0.05 * noise1(seed, 3) : 0.05 * noise1(seed, 4);
    for (let k = 0; k <= 18; k++) { const st = 0.1 + 0.5 * (k / 18) + lag, e = smoothstep(st, st + 0.36, f); const j = 18 + sg * k; E[j] = e; if (k) x += step * lerp(0.075, 1, e); X[j] = sg * x; }
  }
  for (let j = 0; j < NC; j++) {
    const e = E[j], th = X[j] / ARC_R, sn = Math.sin(th), cs = Math.cos(th), d = lerp(0.075, 1, e), odd = j & 1;
    const pleat = odd ? step * 2 * 0.42 * Math.sqrt(Math.max(0, 1 - d * d)) : 0;
    for (let i = 0; i < NR; i++) {
      const c = STATION[i], n = 0.13 * wob;
      const nx = n * noise1(t * 3.1 + j * 0.41, seed + i * 7), nyy = n * noise1(t * 2.7 + j * 0.37, seed + 50 + i * 7), nzz = n * 1.4 * noise1(t * 2.3 + j * 0.3, seed + 90 + i * 7);
      // chord gathered; the spare length stands up as a bunch streaming away from the pilot
      const zz = lerp((c - 0.5) * 0.55, 0, e), tall = (1 - e) * (0.35 + 0.9 * Math.sin(Math.PI * clamp(c * 0.9 + 0.08)));
      for (let k = 0; k < 2; k++) {
        const o = ((k ? CAGE.bot : CAGE.top) + i * NC + j) * 4, y0 = out[o + 1], z0 = out[o + 2];
        const yy = lerp(-0.05 + tall + (k ? 0 : 0.1 + pleat * 1.2), y0 - (ARC_R * (Math.cos((j / 18 - 1) * THETA) - 1)), e);
        const zc = lerp(zz + (k ? 1 : -1) * pleat * 0.3, z0, e);
        out[o] = lerp(X[j] * (1 + 0.6 * (1 - e) * Math.sin(Math.PI * c)), ARC_R * sn + sn * y0 * 0.2, e) + nx * (1 - e * 0.8);
        out[o + 1] = ARC_R * (cs - 1) * e + yy + nyy * (1 - e * 0.8);
        out[o + 2] = zc + nzz * (1 - e * 0.8);
      }
    }
  }
}

/** Deflated wing lying on the ground, world axes relative to the canopy origin. `h` gives the ground height relative to the origin. */
/** Opening of the fabric for an inflation fraction: the slider holds the spread back until it moves. */
export const unfurl = (f: number) => (f < 0.5 ? 0.5 * f : 0.25 + 0.75 * smoothstep(0.42, 1.0, f) ** 1.15);

export function groundCage(out: Float32Array, k: number, ax: number, az: number, seed: number, t: number, h: (x: number, z: number) => number) {
  // k = 0 flying cage (already world oriented) … 1 on the grass; one tip goes down first. (ax, az) = span axis; the chord follows so that the top skin ends up on top
  for (let j = 0; j < NC; j++) {
    const s = (j / (NC - 1)) * 2 - 1, q = smoothstep(0, 1, clamp(k * 1.5 - 0.25 * (1 + s))); if (q <= 0) continue;
    for (let i = 0; i < NR; i++) {
      const c = STATION[i], u = s * HALF * (0.86 + 0.05 * noise1(c * 3, seed)), v = (c - 0.45) * chordAt(s) * 0.92 + 0.22 * noise1(s * 3.5, seed + 1) + 0.09 * noise1(s * 8 + c, seed + 3);
      const x = ax * u - az * v, z = az * u + ax * v, g = h(x, z);
      const fold = 0.05 + 0.1 * Math.max(0, noise1(s * 7 + c * 2.2, seed + 5) + 0.3) + (j & 1 ? 0.045 : 0) * Math.sin(Math.PI * clamp(c + 0.15));
      const rustle = 0.012 * noise1(t * 3 + j * 0.5, seed + i) * k;
      for (let b = 0; b < 2; b++) {
        const o = ((b ? CAGE.bot : CAGE.top) + i * NC + j) * 4;
        out[o] = lerp(out[o], x, q); out[o + 2] = lerp(out[o + 2], z, q);
        out[o + 1] = Math.max(lerp(out[o + 1], g + (b ? 0.012 : 0.05 + fold + rustle), q), h(out[o], out[o + 2]) + (b ? 0.012 : 0.05));
      }
    }
  }
}

/** Tip stabilisers hang from the bottom of the end ribs. `air` = flutter time, `limp` 0 … 1 lets them fall. */
export function stabilisers(cage: Float32Array, t: number, rough: number, limp: number, down: ArrayLike<number>) {
  for (let side = 0; side < 2; side++) {
    const col = side ? NC - 1 : 0, inn = side ? NC - 3 : 2, base = side ? CAGE.stabR : CAGE.stabL;
    for (let i = 0; i < NR; i++) {
      const o = (CAGE.bot + i * NC + col) * 4, n = (CAGE.bot + i * NC + inn) * 4, T = (CAGE.top + i * NC + col) * 4;
      let dx = cage[o] - cage[n], dy = cage[o + 1] - cage[n + 1], dz = cage[o + 2] - cage[n + 2];
      const c = STATION[i]; let l = Math.hypot(dx, dy, dz) || 1; dx /= l; dy /= l; dz /= l;
      // continue along the skin, bent toward the rib plane
      let ux = cage[o] - cage[T], uy = cage[o + 1] - cage[T + 1], uz = cage[o + 2] - cage[T + 2]; l = Math.hypot(ux, uy, uz);
      if (l < 0.02) { ux = down[0]; uy = down[1]; uz = down[2]; } else { ux /= l; uy /= l; uz /= l; }
      dx = lerp(dx * 0.55 + ux * 0.6, down[0], limp); dy = lerp(dy * 0.55 + uy * 0.6, down[1], limp); dz = lerp(dz * 0.55 + uz * 0.6, down[2], limp);
      l = Math.hypot(dx, dy, dz) || 1; const len = 0.44 * Math.sin(Math.PI * clamp(0.13 + c * 0.8)) ** 0.8 / l;
      const w = (0.006 + 0.02 * rough) * (Math.sin(t * 33 - c * 9 + side) + 0.5 * Math.sin(t * 57 - c * 15)) * (0.2 + c);
      for (let k = 0; k < 3; k++) {
        const q = (base + k * NR + i) * 4, a = (k / 2) * len, f = w * k * k * 0.25;
        cage[q] = cage[o] + dx * a + (side ? 1 : -1) * f; cage[q + 1] = cage[o + 1] + dy * a; cage[q + 2] = cage[o + 2] + dz * a;
      }
    }
  }
}

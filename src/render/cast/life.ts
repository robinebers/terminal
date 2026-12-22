// Small human things: who does what during the last thirty seconds, where the eyes go, blinking and expression.
import { clamp, damp, lerp, noise1, smoothstep } from '../../engine/math.ts';
import type { V3 } from '../../engine/math.ts';

export type Act = 'handles' | 'pilotchute' | 'alti' | 'bump' | 'nod' | 'breath' | 'window' | 'visor' | 'glove' | 'thumb' | 'tap' | 'shake' | 'talk' | 'camera' | 'strap' | 'floor' | 'check' | 'count';
/** mission clock, seconds, action, partner */
type Cue = [t: number, dur: number, act: Act, mate?: number];
const SIDE: Cue[][] = [
  [[-29.2, 2.6, 'handles'], [-26.4, 1.3, 'pilotchute'], [-24.7, 1.2, 'window'], [-23.3, 2.0, 'bump', 2], [-20.7, 2.4, 'breath'], [-16.4, 1.7, 'window'], [-14.5, 0.8, 'nod', 1], [-13.6, 1.5, 'alti'], [-4.9, 1.7, 'breath'], [-3.1, 0.8, 'nod', 1]],
  [[-29.7, 1.6, 'camera'], [-27.0, 1.9, 'window'], [-24.5, 1.5, 'glove'], [-22.2, 1.8, 'talk', 0], [-19.8, 1.3, 'thumb', 0], [-16.6, 1.2, 'camera'], [-13.6, 1.3, 'thumb', 0], [-10.8, 0.9, 'nod', 0], [-7.8, 1.6, 'breath']],
  [[-28.6, 1.5, 'glove'], [-26.6, 1.7, 'alti'], [-23.3, 2.0, 'bump', 0], [-20.9, 1.5, 'shake'], [-18.2, 1.8, 'breath'], [-15.1, 2.2, 'handles'], [-11.7, 1.0, 'nod', 0], [-9.0, 1.4, 'window'], [-3.2, 0.9, 'nod', 0]],
  [[-28.9, 2.4, 'window'], [-25.8, 2.4, 'handles'], [-22.6, 1.6, 'talk', 2], [-19.7, 2.2, 'breath'], [-16.9, 1.6, 'alti'], [-13.0, 1.4, 'strap'], [-10.2, 1.2, 'pilotchute'], [-8.6, 1.1, 'tap', 0], [-2.0, 1.2, 'breath']],
];
const SKID: Cue[][] = [
  [[-29.2, 2.6, 'handles'], [-26.3, 1.7, 'window'], [-23.3, 2.0, 'bump', 3], [-20.7, 2.4, 'breath'], [-17.1, 1.5, 'visor'], [-14.6, 1.0, 'nod', 3], [-12.6, 1.6, 'alti'], [-6.9, 1.6, 'breath'], [-3.1, 0.8, 'nod', 1]],
  [[-29.6, 1.7, 'camera'], [-27.0, 2.2, 'window'], [-23.9, 1.5, 'glove'], [-21.3, 1.4, 'thumb', 0], [-18.4, 1.7, 'breath'], [-15.2, 1.6, 'camera'], [-12.9, 0.9, 'nod', 0], [-4.4, 1.0, 'nod', 0]],
  [[-28.5, 1.5, 'glove'], [-26.2, 1.7, 'alti'], [-23.7, 1.8, 'window'], [-20.9, 1.6, 'shake'], [-18.0, 1.8, 'handles'], [-14.9, 1.9, 'breath'], [-11.7, 1.0, 'nod', 0]],
  [[-28.8, 2.0, 'window'], [-26.0, 2.3, 'handles'], [-23.3, 2.0, 'bump', 0], [-20.4, 1.7, 'talk', 0], [-17.6, 1.6, 'alti'], [-15.0, 1.4, 'strap'], [-11.6, 1.9, 'breath'], [-7.9, 1.2, 'tap', 0], [-3.3, 1.5, 'breath']],
];
/** Red light, a partner check across the aisle, the light coming in, the line, and somebody counting. */
const RAMP: Cue[][] = [
  [[-29.2, 2.0, 'breath'], [-26.7, 2.5, 'handles'], [-23.8, 1.3, 'glove'], [-17.2, 1.8, 'bump', 2], [-14.7, 1.4, 'visor'], [-12.1, 2.3, 'breath'], [-9.4, 1.4, 'alti'], [-5.0, 0.8, 'nod', 3], [-3.35, 0.85, 'nod', 2], [-2.45, 0.95, 'breath']],
  [[-29.4, 1.7, 'camera'], [-26.4, 1.4, 'strap'], [-23.9, 1.0, 'glove'], [-19.8, 1.5, 'camera'], [-15.9, 1.3, 'thumb', 0], [-13.4, 1.8, 'breath'], [-4.95, 0.95, 'thumb', 0], [-3.9, 2.1, 'count', 0]],
  [[-28.7, 2.4, 'handles'], [-25.7, 1.7, 'floor'], [-23.6, 1.2, 'shake'], [-20.0, 1.9, 'strap'], [-17.2, 1.8, 'bump', 0], [-14.5, 1.4, 'strap'], [-11.6, 1.5, 'shake'], [-9.7, 1.4, 'glove'], [-3.15, 0.85, 'nod', 0], [-2.25, 0.8, 'breath']],
  [[-29.0, 1.6, 'alti'], [-26.3, 1.5, 'glove'], [-24.0, 1.7, 'floor'], [-19.4, 1.4, 'strap'], [-16.6, 1.7, 'talk', 0], [-13.3, 2.3, 'handles'], [-10.2, 1.9, 'breath'], [-4.85, 0.8, 'nod', 0], [-2.9, 1.1, 'breath']],
];
export interface Cueing { act: Act | null; w: number; /** 0 … 1 through the action */ u: number; mate: number; age: number }
export function cueAt(layout: 'side' | 'skid' | 'ramp', who: number, t: number): Cueing {
  for (const [t0, d, act, mate] of (layout === 'ramp' ? RAMP : layout === 'skid' ? SKID : SIDE)[Math.min(who, 3)]) if (t >= t0 && t < t0 + d) { const a = t - t0; return { act, w: smoothstep(0, 0.42, a) * (1 - smoothstep(d - 0.42, d, a)), u: a / d, mate: mate ?? 0, age: a }; } return { act: null, w: 0, u: 0, mate: 0, age: 0 };
}

const hash = (n: number, s: number) => { let t = Math.imul(n ^ (s * 374761393), 668265263); t = Math.imul(t ^ (t >>> 13), 1274126177); return ((t ^ (t >>> 16)) >>> 0) / 4294967295; };
/** Attention jumps between things every 1.6 … 4.6 s, never in step with the others. Returns a number in 0 … 1 that is constant in between. */
export class Attention {
  private until = -1; private n = 0; value = 0.5; private seed: number; constructor(seed: number) { this.seed = seed; }
  step(t: number): number { if (t > this.until || t < this.until - 8) { this.n++; this.value = hash(this.n, this.seed); this.until = t + 1.6 + 3 * hash(this.n, this.seed + 9); } return this.value; }
}

export interface Mood { /** 0 … 1 */ joy: number; open: number; effort: number; /** seconds of laughing rhythm */ laugh: number; brow: number }
/** Order of the morphs in the asset: blinkL blinkR smileL smileR open browL browR relax */
export class Face {
  readonly w = new Float32Array(8); /** eye yaw, pitch in the head frame */ eye: [number, number] = [0, 0]; private next = 1; private phase = 9; private dbl = false; private sac: [number, number] = [0, 0]; private sacAt = 0; private n = 0; private joy = 0; private op = 0; private br = 0; private seed: number;
  /** fixed weights, for the debug page */ force: number[] | null = null;
  constructor(seed: number) { this.seed = seed; this.next = 0.6 + 2 * hash(1, seed); }
  step(dt: number, t: number, mood: Mood, want: [number, number], wind: number) {
    const s = this.seed; this.next -= dt; this.phase += dt; if (this.next <= 0) { this.phase = 0; this.n++; this.dbl = hash(this.n, s + 3) > 0.84; this.next = (1.5 + 4.2 * hash(this.n, s)) * (1 - 0.45 * wind); }
    const lid = (x: number) => (x < 0 ? 0 : x < 0.075 ? smoothstep(0, 0.075, x) : 1 - smoothstep(0.1, 0.24, x)); const blink = Math.max(lid(this.phase), this.dbl ? lid(this.phase - 0.27) : 0);
    // eyes: jump, hold, tiny corrections; the head follows later
    this.sacAt -= dt; if (this.sacAt <= 0) { this.n++; this.sacAt = 0.35 + 1.3 * hash(this.n, s + 5); this.sac = [(hash(this.n, s + 6) - 0.5) * 0.07, (hash(this.n, s + 7) - 0.5) * 0.04]; }
    const e = this.eye; const r = 30; e[0] = damp(e[0], clamp(want[0] + this.sac[0], -0.52, 0.52), r, dt); e[1] = damp(e[1], clamp(want[1] + this.sac[1], -0.36, 0.3), r, dt);
    this.joy = damp(this.joy, mood.joy, 3.2, dt); this.op = damp(this.op, mood.open, 5, dt); this.br = damp(this.br, mood.brow, 4, dt); const j = this.joy, side = s % 2 ? 1 : -1; const n = (f: number, k: number) => noise1(t * f, s + k); const lg = mood.laugh > 0 ? 0.5 + 0.5 * Math.sin(t * 27) : 0;
    const lids = clamp(0.06 + 0.10 * j + 0.10 * mood.effort - 0.55 * e[1] + 0.03 * n(0.6, 30), 0, 0.4); const w = this.w; w[0] = clamp(blink + lids * (1 - blink)); w[1] = clamp(blink + (lids + 0.015 * side) * (1 - blink));
    w[2] = clamp(j * (1 + 0.10 * side) + 0.08 + 0.05 * n(0.23, 31), 0, 1.1); w[3] = clamp(j * (1 - 0.10 * side) + 0.05 + 0.05 * n(0.27, 32), 0, 1.1); w[4] = clamp(this.op * (0.8 + 0.2 * lg) + 0.02 + 0.02 * n(0.4, 33), 0, 0.8);
    w[5] = clamp(this.br + 0.12 * n(0.31, 34) + 0.10 * Math.max(0, side)); w[6] = clamp(this.br + 0.12 * n(0.29, 35) + 0.10 * Math.max(0, -side)); w[7] = lerp(0.75, 0.35, mood.effort); if (this.force) { w.set(this.force); e[0] = e[1] = 0; }
  }
}
export type { V3 };

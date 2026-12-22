// A body under an open parachute is never still. The legs are pendulums in a harness: they swing out when the wing opens, trail into turns and answer every gust.
// The hands release the brakes, try the controls and then keep making small corrections. In between somebody bends a knee, crosses the ankles or sits up in the leg
// straps. All of it follows from the flight plus a little seeded restlessness; nothing here changes how the parachute flies.
import { clamp, noise1, quat, smoothstep } from '../../engine/math.ts';
import type { Quat, V3 } from '../../engine/math.ts';

const hash = (n: number, s: number) => { const x = Math.sin(n * 127.1 + s * 311.7) * 43758.5453; return x - Math.floor(x); };
const bump = (t: number, a: number, b: number, c: number, d: number) => smoothstep(a, b, t) * (1 - smoothstep(c, d, t));
type Habit = 'kick' | 'bend' | 'cross' | 'stretch' | 'hitch';
const HABITS: [Habit, number][] = [['kick', 0.4], ['bend', 2.4], ['cross', 5.5], ['hitch', 1.8], ['kick', 0.4], ['stretch', 2.2], ['bend', 2.0]];

export interface HangInput { quat: Quat; /** acceleration in the body frame, m/s² */ acc: V3; open: boolean; agl: number; /** larger of the two brakes */ brake: number }

export class Hanging {
  /** seconds since the wing was fully open, and since the lines came tight; large when we joined in the middle */ openFor = 0; since = 0;
  /** swing of the feet per leg (right, left): sideways and fore-aft, as a fraction of the leg's length */ readonly leg: [[number, number], [number, number]] = [[0, 0], [0, 0]];
  /** hips against the shoulders, which hang from the risers: pitch, yaw, roll */ readonly hips: V3 = [0, 0, 0];
  /** what the legs are up to, 0 … 1 */ habit: Habit = 'kick'; habitW = 0; side = 0;
  private dLeg: [[number, number], [number, number]] = [[0, 0], [0, 0]]; private dHips: V3 = [0, 0, 0]; private q: Quat | null = null; private om: V3 = [0, 0, 0]; private al: V3 = [0, 0, 0];
  private n = 0; private from = 0; private len = 1; private next = 4; private t = 0; private fix = { from: -9, len: 1, side: 0, size: 0 }; private fixNext = 7; private m = 0;
  private readonly seed: number;
  constructor(seed: number) { this.seed = seed; }

  step(dt: number, first: boolean, i: HangInput) {
    const sd = this.seed; if (first) { this.q = null; this.om = [0, 0, 0]; this.al = [0, 0, 0]; for (const k of [0, 1]) { this.leg[k] = [0, 0]; this.dLeg[k] = [0, 0]; } this.hips.fill(0); this.dHips.fill(0); this.openFor = i.open ? 30 : 0; this.since = i.open ? 30 : 0; }
    if (dt <= 0) return; this.t += dt; const t = this.t; if (this.since === 0) { this.q = null; for (const k of [0, 1]) this.dLeg[k] = [(k ? -1 : 1) * (0.5 + 0.5 * hash(3 + k, sd)), -3.1 - 0.7 * hash(5 + k, sd)]; this.dHips[0] = 0.7; this.dHips[1] = 0.9 * (hash(9, sd) - 0.5); } // the lines come tight: the body stops, the legs swing on
    this.openFor = i.open ? this.openFor + dt : 0; this.since += dt;
    // how fast the body turns, and how that changes: loose limbs stay behind
    if (this.q) { const d = quat.mul(quat.conj(this.q), i.quat), s = (d[3] < 0 ? -2 : 2) / dt, k = 1 - Math.exp(-16 * dt); for (let a = 0; a < 3; a++) { const w = clamp(d[a] * s, -7, 7), was = this.om[a]; this.om[a] += (w - was) * k; this.al[a] += (clamp((this.om[a] - was) / dt, -16, 16) - this.al[a]) * k; } } this.q = [...i.quat] as Quat;
    const near = smoothstep(14, 45, i.agl), calm = near; // nobody dangles about just before the ground
    // now and then the legs do something of their own
    if (t > this.next) { this.n++; const [h, len] = HABITS[Math.floor(hash(this.n, sd) * HABITS.length) % HABITS.length]; this.habit = h; this.side = hash(this.n, sd + 5) < 0.5 ? 0 : 1; this.from = t; this.len = len * (0.85 + 0.4 * hash(this.n, sd + 2)); this.next = t + this.len + 0.9 + 2.6 * hash(this.n, sd + 3); if (h === 'kick' && calm > 0.5) for (const k of [0, 1]) this.dLeg[k][1] -= 1.8 + 0.9 * hash(this.n, sd + 7 + k); }
    this.habitW = this.habit === 'kick' ? 0 : bump(t - this.from, 0, Math.min(0.7, this.len * 0.35), this.len - 0.6, this.len + 0.2) * calm;
    const steps = Math.max(1, Math.ceil(dt / 0.01)), h = dt / steps;
    for (const k of [0, 1]) {
      const w = k ? 4.25 : 3.85, z = 0.17, a = this.leg[k], v = this.dLeg[k], gust = 2.9 * (0.35 + 0.65 * calm); // no two legs swing alike
      const fx = clamp(-i.acc[0] / 0.62, -13, 13) * 0.55 - this.al[2] * 0.9 + 0.95 * gust * noise1(t * 0.63, sd + 210 + k * 7), fz = clamp(-i.acc[2] / 0.62, -13, 13) * 0.55 + this.al[0] * 0.9 + gust * noise1(t * 0.71, sd + 220 + k * 7);
      for (let j = 0; j < steps; j++) { v[0] += (fx - w * w * a[0] * (1 + 2.2 * a[0] * a[0]) - 2 * z * w * v[0]) * h; v[1] += (fz - w * w * a[1] * (1 + 1.4 * a[1] * a[1]) - 2 * z * w * v[1]) * h; a[0] = clamp(a[0] + v[0] * h, -0.55, 0.55); a[1] = clamp(a[1] + v[1] * h, -0.9, 0.7); }
    }
    const W = [2.5, 1.55, 2.7], Z = [0.24, 0.17, 0.26], G = [0.36, 0.62, 0.42];
    for (let a = 0; a < 3; a++) { const f = -this.al[a] * 0.35 + G[a] * calm * 1.6 * noise1(t * [0.42, 0.27, 0.46][a], sd + 230 + a); for (let j = 0; j < steps; j++) { this.dHips[a] += (f - W[a] * W[a] * this.hips[a] - 2 * Z[a] * W[a] * this.dHips[a]) * h; this.hips[a] = clamp(this.hips[a] + this.dHips[a] * h, -0.3, 0.3); } }
    if (t > this.fixNext) { this.m++; this.fix = { from: t, len: 0.8 + 0.9 * hash(this.m, sd + 11), side: hash(this.m, sd + 12) < 0.5 ? 0 : 1, size: 0.17 + 0.23 * hash(this.m, sd + 13) }; this.fixNext = t + this.fix.len + 0.6 + 2.0 * hash(this.m, sd + 14); }
  }

  /** How far hand `k` (0 right, 1 left) is drawn down on top of what the flight controls ask for, as a fraction of the full stroke. */
  hand(k: number, i: { agl: number; brake: number }): number {
    const T = this.openFor, t = this.t, sd = this.seed; const lag = k ? 0.07 : 0, idle = (1 - smoothstep(0.05, 0.3, i.brake)) * smoothstep(9, 30, i.agl);
    const release = 0.6 * bump(T - lag, 0.45, 0.95, 1.1, 1.85); // both brakes come out of their stops
    const trial = 0.36 * (k ? bump(T, 3.0, 3.7, 4.1, 4.9) : bump(T, 4.8, 5.5, 5.9, 6.7)); // left, then right: does it steer?
    const x = t - this.fix.from, fix = this.fix.side === k && T > 7 ? this.fix.size * bump(x, 0, this.fix.len * 0.4, this.fix.len * 0.6, this.fix.len) : 0;
    if (T <= 0) return 0.05 + 0.07 * Math.max(0, noise1(t * 1.3, sd + 250 + k * 9)); // holding on while the wing fills
    const rest = smoothstep(1.6, 3, T) * (0.055 + 0.05 * noise1(t * 0.37, sd + 240 + k * 9) + 0.025 * noise1(t * 1.15, sd + 244 + k * 9));
    return Math.max(release, (trial + fix + rest) * idle);
  }
}

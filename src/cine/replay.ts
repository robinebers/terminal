// Records a jump and plays it back through a second SimState, so every module (people, canopy, aircraft, audio) replays it for free.
import { lerp, quat, type Quat, type V3 } from '../engine/math.ts';
import type { AircraftState, BodyPose, CanopyState, PlayerState, SimEvent, SimState } from '../sim/types.ts';

const RATE = 30;
interface Snap { t: number; phaseT: number; phase: SimState['phase']; ac: AircraftState; pl: PlayerState; ca: CanopyState; bu: PlayerState[]; bc: CanopyState[]; ev: SimEvent[] }

const cv = (a: V3): V3 => [a[0], a[1], a[2]]; const cq = (a: Quat): Quat => [a[0], a[1], a[2], a[3]];
const person = (p: PlayerState): PlayerState => ({ ...p, pos: cv(p.pos), vel: cv(p.vel), quat: cq(p.quat), angVel: cv(p.angVel), relWind: cv(p.relWind), pose: { ...p.pose } });
const wing = (c: CanopyState): CanopyState => ({ ...c, pos: cv(c.pos), quat: cq(c.quat) });
const plane = (a: AircraftState): AircraftState => ({ ...a, pos: cv(a.pos), vel: cv(a.vel), quat: cq(a.quat), angVel: cv(a.angVel) });

const V = (o: V3, a: V3, b: V3, f: number) => { for (let i = 0; i < 3; i++) o[i] = lerp(a[i], b[i], f); };
const Q = (o: Quat, a: Quat, b: Quat, f: number) => { const q = quat.slerp(a, b, f); for (let i = 0; i < 4; i++) o[i] = q[i]; };
/** numeric fields interpolate, everything else steps */
function N(o: object, a: object, b: object, f: number) { const x = o as Record<string, unknown>, p = a as Record<string, unknown>, q = b as Record<string, unknown>; for (const k in p) { const v = p[k]; if (typeof v === 'number') x[k] = lerp(v, q[k] as number, f); else if (typeof v === 'string') x[k] = v; } }
function P(o: PlayerState, a: PlayerState, b: PlayerState, f: number) { N(o, a, b, f); const d = ((b.heading - a.heading + 540) % 360) - 180; o.heading = (a.heading + d * f + 360) % 360; V(o.pos, a.pos, b.pos, f); V(o.vel, a.vel, b.vel, f); Q(o.quat, a.quat, b.quat, f); V(o.angVel, a.angVel, b.angVel, f); V(o.relWind, a.relWind, b.relWind, f); N(o.pose as BodyPose, a.pose, b.pose, f); }
function C(o: CanopyState, a: CanopyState, b: CanopyState, f: number) { N(o, a, b, a.stage === b.stage ? f : 0); if (a.stage === b.stage) { V(o.pos, a.pos, b.pos, f); Q(o.quat, a.quat, b.quat, f); } else { V(o.pos, a.pos, b.pos, f); Q(o.quat, a.quat, a.quat, 0); } }

export class Recorder {
  private s: Snap[] = []; private pending: SimEvent[] = [];
  get empty() { return this.s.length < 30; }
  get start() { return this.s[0]?.t ?? 0; } get end() { return this.s[this.s.length - 1]?.t ?? 0; }
  clear() { this.s.length = 0; this.pending.length = 0; }
  push(s: SimState) {
    this.pending.push(...s.events); const l = this.s[this.s.length - 1]; if (l && s.t - l.t < 1 / RATE - 1e-4 && l.phase === s.phase) return; if (l && s.t <= l.t) return;
    this.s.push({ t: s.t, phaseT: s.phaseT, phase: s.phase, ac: plane(s.aircraft), pl: person(s.player), ca: wing(s.canopy), bu: s.buddies.map(person), bc: s.buddyCanopies.map(wing), ev: this.pending.splice(0) });
  }
  /** Where the jumper touched down, for the camera on the ground. */
  touchdown(): { t: number; pos: V3 } | null { const k = this.s.find((x) => x.phase === 'landed'); return k ? { t: k.t, pos: k.pl.pos } : null; }
  phaseAt(phase: SimState['phase']): number | null { return this.s.find((x) => x.phase === phase)?.t ?? null; }
  posAt(t: number): V3 { return this.s[this.find(t)]?.pl.pos ?? [0, 0, 0]; }
  bodyAt(t: number): PlayerState { return this.s[this.find(t)].pl; }
  private find(t: number) { let a = 0, b = this.s.length - 1; while (b - a > 1) { const m = (a + b) >> 1; if (this.s[m].t <= t) a = m; else b = m; } return a; }

  player(template: SimState): Playback { return new Playback(this, this.s, template, (t) => this.find(t)); }
}

export class Playback {
  readonly state: SimState; t: number; private last = -1;
  constructor(readonly rec: Recorder, private s: Snap[], tpl: SimState, private find: (t: number) => number) {
    const a = s[0]; this.t = a.t; this.state = { ...tpl, input: { ...tpl.input }, stats: { ...tpl.stats }, events: [], aircraft: plane(a.ac), player: person(a.pl), canopy: wing(a.ca), buddies: a.bu.map(person), buddyCanopies: a.bc.map(wing), timeScale: 1 };
  }
  get done() { return this.t >= this.rec.end; }
  seek(t: number) { this.t = t; this.last = this.find(t); this.sample(); this.state.events = []; }
  step(dt: number): SimState { this.t = Math.min(this.t + dt * this.state.timeScale, this.rec.end); this.sample(); return this.state; }
  private sample() {
    const i = this.find(this.t), a = this.s[i], b = this.s[Math.min(i + 1, this.s.length - 1)], f = b.t > a.t ? Math.min(1, Math.max(0, (this.t - a.t) / (b.t - a.t))) : 0; const o = this.state; o.t = this.t; o.phase = a.phase; o.phaseT = a.phaseT + (this.t - a.t);
    N(o.aircraft, a.ac, b.ac, f); o.aircraft.propAngle = a.ac.propAngle + a.ac.propRate * (this.t - a.t); V(o.aircraft.pos, a.ac.pos, b.ac.pos, f); V(o.aircraft.vel, a.ac.vel, b.ac.vel, f); Q(o.aircraft.quat, a.ac.quat, b.ac.quat, f);
    P(o.player, a.pl, b.pl, f); C(o.canopy, a.ca, b.ca, f); a.bu.forEach((p, k) => P(o.buddies[k], p, b.bu[k], f)); a.bc.forEach((c, k) => C(o.buddyCanopies[k], c, b.bc[k], f));
    o.events = []; for (let k = this.last + 1; k <= i; k++) o.events.push(...this.s[k].ev.filter((e) => e.type !== 'call' && e.type !== 'beep')); this.last = i;
  }
}

// Touchdown: legs, run-out, slides, splashes, and the canopy coming down.
import { DEG, clamp, damp, lerp, quat, smootherstep, smoothstep } from '../engine/math.ts';
import type { Quat, V3 } from '../engine/math.ts';
import type { JumpStats } from './types.ts';
import type { Body } from './body.ts';
import type { Canopy } from './canopy.ts';
import { CANOPY_GEOMETRY, STAND_H } from './geometry.ts';
import { G0, copy4, rotVec, set3 } from './fast.ts';

export type LandingOutcome = 'standup' | 'runout' | 'slide' | 'tumble' | 'splash';
export type Surface = 'grass' | 'sand' | 'water' | 'paved' | 'rock' | 'snow' | 'roof';

/** ground deceleration while running and while sliding, m/s² */
const GRIP: Record<Surface, [number, number]> = {
  grass: [2.6, 4.2], sand: [3.6, 6.5], water: [6, 7], paved: [2.6, 5.5], rock: [2.8, 6], snow: [2.0, 2.4], roof: [3.0, 5.5],
};

export class Landing {
  outcome: LandingOutcome = 'standup';
  surface: Surface = 'grass';
  t = 0;
  /** 0 upright … 1 sitting / lying, for the animation system */
  down = 0;
  /** 0 … 1 running-leg effort */
  run = 0;
  private yv = 0;
  private h = STAND_H;
  private heading = 0;
  private turn: Turn | null = null;
  private fall: V3 = [0, 0, -1];
  private rv: V3 = [0, 0, 0];
  private q0: Quat = [0, 0, 0, 1];

  touch(b: Body, c: Canopy, surface: Surface, slope: number, heading: number, wind: V3) {
    const vh = Math.hypot(b.vel[0], b.vel[2]), sink = Math.max(0, -b.vel[1]);
    this.surface = surface;
    this.t = 0;
    this.down = this.run = 0;
    this.h = STAND_H;
    this.yv = -Math.min(sink, 9);
    this.heading = heading;
    this.turn = null;
    this.outcome = surface === 'water' ? 'splash'
      : sink > 6.2 || vh > 15 ? 'tumble'
      : sink > 3.4 || vh > (sink < 1.6 ? 9.4 : 8) || slope > 0.42 ? 'slide'
      : vh > 3.4 ? 'runout' : 'standup';
    // the wing falls the way the wind pushes it; in still air it overflies the jumper
    const w = Math.hypot(wind[0], wind[2]);
    if (w > 1.2) set3(this.fall, wind[0] / w, 0, wind[2] / w);
    else set3(this.fall, Math.sin(heading * DEG), 0, -Math.cos(heading * DEG));
    copy4(this.q0, c.q);
    c.stage = 'landed';
    c.stageT = 0;
  }

  step(dt: number, b: Body, c: Canopy, ground: number) {
    this.t += dt;
    const o = this.outcome, v = b.vel, t = this.t;
    const low = o === 'slide' || o === 'tumble';
    const vh = Math.hypot(v[0], v[2]);
    const grip = GRIP[this.surface][low || o === 'splash' ? 1 : 0] * smoothstep(0, 0.35, t);
    const k = vh > 1e-3 ? Math.max(0, vh - grip * dt) / vh : 0;
    v[0] *= k; v[2] *= k;
    this.run = damp(this.run, low || o === 'splash' ? 0 : clamp(vh / 5), 6, dt);
    const upAgain = o === 'tumble' ? 4.6 : 3.2;
    this.down = damp(this.down, low && t < upAgain ? 1 : 0, low && t < upAgain ? 7 : 2.4, dt);

    // legs: a critically damped spring that yields under the sink rate; water: plunge, then float at chest depth
    let want = lerp(STAND_H, o === 'tumble' ? 0.28 : 0.38, this.down), wn = 9, zeta = 0.95;
    if (o === 'splash') { want = -0.32 + 0.05 * Math.sin(t * 1.9); wn = 3.2; zeta = 0.75; }
    const a = wn * wn * (want - this.h) - 2 * zeta * wn * this.yv;
    this.yv += a * dt;
    this.h += this.yv * dt;
    const min = o === 'splash' ? -1.7 : 0.24;
    if (this.h < min) { this.h = min; this.yv = Math.max(0, this.yv); }
    const y = ground + this.h;
    v[1] = clamp((y - b.pos[1]) / dt, -12, 12); // follows slopes; a step in the terrain is climbed, not teleported
    b.pos[0] += v[0] * dt; b.pos[1] += v[1] * dt; b.pos[2] += v[2] * dt;
    set3(b.felt, 0, G0 + clamp(a, -G0, 34), 0);

    // on their feet again and still: turn round to the wing that is coming down
    if (!this.turn && t > (low ? upAgain + 0.7 : 1.5) && vh < 0.5) {
      const dx = c.pos[0] - b.pos[0], dz = c.pos[2] - b.pos[2];
      this.turn = new Turn(this.heading, Math.atan2(dx, -dz) / DEG, t, o === 'splash' ? 70 : 125);
    }
    if (this.turn) this.heading = this.turn.at(t);

    // attitude: lean back against the run, sit into the slide, stand up at the end
    const lean = o === 'splash' ? 14 : low ? lerp(52, 15, smoothstep(0.9, 1.8, t)) * this.down : 9 * this.run - 14 * smoothstep(STAND_H, 0.55, this.h);
    const want4 = quat.hpr(this.heading, lean, o === 'tumble' ? 34 * this.down * Math.sin(Math.min(t, 2) * 2.2) : 0);
    rotVec(this.rv, b.quat, want4);
    const rate = low ? 8 : 6;
    for (let i = 0; i < 3; i++) b.ang[i] = damp(b.ang[i], this.rv[i] * rate, 12, dt);
    const s = b.ang;
    const q = quat.integrate(b.quat, s, dt);
    copy4(b.quat, q);
    b.airspeed = Math.hypot(v[0], v[1], v[2]);
    b.pose.buffet = damp(b.pose.buffet, 0, 5, dt);

    this.collapse(dt, b, c, ground);
  }

  /** The wing loses its air and lays itself down over ~3.5 s. */
  private collapse(dt: number, b: Body, c: Canopy, ground: number) {
    c.stageT = clamp(c.stageT + dt / 4.2);
    const e = smootherstep(0.02, 0.8, c.stageT);
    const L = CANOPY_GEOMETRY.lineLength;
    const f = this.fall;
    // direction jumper → wing swings from wherever it was down to the ground
    rotY(U, this.q0);
    const lift = Math.max(0, 1 - e);
    let ux = U[0] * lift + f[0] * Math.sin((e * Math.PI) / 2), uy = Math.max(0, U[1] * Math.cos((e * Math.PI) / 2)), uz = U[2] * lift + f[2] * Math.sin((e * Math.PI) / 2);
    const l = Math.hypot(ux, uy, uz) || 1;
    ux /= l; uy /= l; uz /= l;
    const r = L * (1 - 0.12 * e);
    c.pos[0] = b.pos[0] + ux * r;
    c.pos[1] = Math.max(ground + 0.25 + 0.5 * (1 - e), b.pos[1] + uy * r);
    c.pos[2] = b.pos[2] + uz * r;
    // tip the wing with the lines: shortest rotation from the touchdown line direction to the present one
    const cx = U[1] * uz - U[2] * uy, cy = U[2] * ux - U[0] * uz, cz = U[0] * uy - U[1] * ux;
    const q = quat.norm([cx, cy, cz, 1 + U[0] * ux + U[1] * uy + U[2] * uz]);
    copy4(c.q, quat.mul(q, this.q0));
    c.settle(1 - 0.86 * smoothstep(0.05, 0.75, c.stageT), dt);
  }
}

/** Somebody standing turns to another heading, the short way round, eased at both ends. Degrees, seconds. */
export class Turn {
  readonly from: number;
  readonly delta: number;
  readonly start: number;
  readonly time: number;
  constructor(from: number, to: number, start: number, rate: number) {
    this.from = from;
    this.delta = ((to - from + 540) % 360 + 360) % 360 - 180;
    this.start = start;
    this.time = 0.45 + Math.abs(this.delta) / rate;
  }
  at(t: number) { return (this.from + this.delta * smootherstep(this.start, this.start + this.time, t) + 360) % 360; }
}

const U: V3 = [0, 1, 0];
const rotY = (o: V3, q: Quat) => {
  o[0] = 2 * (q[0] * q[1] - q[3] * q[2]);
  o[1] = 1 - 2 * (q[0] * q[0] + q[2] * q[2]);
  o[2] = 2 * (q[1] * q[2] + q[3] * q[0]);
};

export function rate(s: JumpStats, o: LandingOutcome, surface: Surface): string {
  if (surface === 'water') return s.distanceToTarget < 60 ? 'Refreshing. The target was the dry bit.' : 'Water landing. Bring a towel.';
  if (o === 'tumble') return 'Hard landing. Flare a second earlier.';
  if (surface === 'roof') return 'A rooftop. Security is on the way.';
  const d = s.distanceToTarget, soft = s.landingSink < 1.6, neat = o === 'standup' || o === 'runout';
  if (d < 5 && soft && neat) return 'Dead centre. Tiptoe perfect.';
  if (d < 15 && neat) return soft ? 'On target, soft as snow.' : 'On target, on your feet.';
  if (d < 50 && neat) return soft ? 'Beautiful landing.' : 'Solid stand-up landing.';
  if (d < 50) return 'On the field, on the seat of your pants.';
  if (d < 200) return neat ? 'Clean landing, short walk back.' : 'Down and smiling. Work on that flare.';
  if (d < 800) return neat ? 'Safe and sound. Enjoy the walk.' : 'Grass-stained, but in one piece.';
  return 'Off the map. Someone is bringing the truck.';
}

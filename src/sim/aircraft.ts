// Jump-ship flight: a straight, wind-corrected jump run through a known exit point, then the pilot leaves.
import { DEG, clamp, damp, headingDir, noise1, quat, smoothstep } from '../engine/math.ts';
import type { V3 } from '../engine/math.ts';
import type { SiteDef } from '../sites/types.ts';
import type { Air } from './air.ts';
import type { AircraftState } from './types.ts';
import { AIRCRAFT_GEOMETRY } from './geometry.ts';
import type { JumpTiming } from './geometry.ts';
import { angDiff, copy4, rotVec } from './fast.ts';


interface Craft {
  rotor: boolean;
  /** pitch on jump run, degrees (flaps down / slow forward flight) */
  pitch: number;
  /** rad/s at jump-run and at climb power */
  prop: number;
  propMax: number;
  bankMax: number;
  descend: number;
  /** when the turn away begins, seconds after the exit, and how long the roll-in takes */
  leaveAt: number;
  rollIn: number;
  /** pitch and extra speed in the climb-out, then in the descending turn */
  up: [number, number];
  down: [number, number];
  /** scale of the ride: a 50-tonne aircraft hardly notices the chop */
  chop: number;
}
const FIXED: Craft = { rotor: false, pitch: -2.2, prop: 176, propMax: 209, bankMax: 48, descend: 24, leaveAt: 5.2, rollIn: 4, up: [3.5, 2], down: [-13, 13], chop: 1 };
const HELI: Craft = { rotor: true, pitch: -2.6, prop: 41.3, propMax: 41.3, bankMax: 34, descend: 13, leaveAt: 4.6, rollIn: 4, up: [-5, 5], down: [-6, 14], chop: 1 };
// 1,020 rpm constant-speed propellers, flaps 50 %, deck slightly nose-up; flies on, then turns gently
const HERC: Craft = { rotor: false, pitch: 2.2, prop: 106.8, propMax: 106.8, bankMax: 24, descend: 5, leaveAt: 11, rollIn: 7, up: [2.8, 1], down: [0.5, 8], chop: 0.55 };

export class Aircraft {
  readonly s: AircraftState;
  private c: Craft;
  private tm: JumpTiming;
  private ramp: boolean;
  private air: Air;
  private site: SiteDef;
  /** aircraft position at t = 0 */
  readonly exitPos: V3 = [0, 0, 0];
  private trackDir: V3;
  private crab = 0;
  private bank = 0;
  private pitch = 0;
  private climb = 0;
  private speed = 0;
  private course = 0;
  private base: V3 = [0, 0, 0];
  private w: V3 = [0, 0, 0];
  private rv: V3 = [0, 0, 0];

  constructor(site: SiteDef, air: Air) {
    this.site = site;
    this.air = air;
    this.c = site.aircraft === 'c130' ? HERC : site.aircraft === 'twinotter' || site.aircraft === 'caravan' ? FIXED : HELI;
    this.tm = AIRCRAFT_GEOMETRY[site.aircraft].timing;
    this.ramp = AIRCRAFT_GEOMETRY[site.aircraft].doorSide === 0;
    this.trackDir = headingDir(site.jumpRun.heading);
    this.s = {
      kind: site.aircraft, pos: [0, 0, 0], vel: [0, 0, 0], quat: [0, 0, 0, 1], angVel: [0, 0, 0],
      heading: 0, airspeed: site.jumpRun.airspeed, door: 0, jumpLight: 'off', power: 0.8, propAngle: 0, propRate: this.c.prop,
    };
  }

  /** Ground velocity on jump run: airspeed vector crabbed so that the ground track is the published heading. */
  jumpRunVelocity(out: V3): V3 {
    const { heading, airspeed } = this.site.jumpRun;
    this.air.mean(this.w, this.site.exitAGL);
    const d = this.trackDir;
    const rx = -d[2], rz = d[0]; // right of track
    const cross = this.w[0] * rx + this.w[2] * rz;
    const along = this.w[0] * d[0] + this.w[2] * d[2];
    const s = clamp(-cross / airspeed, -0.95, 0.95);
    this.crab = heading + Math.asin(s) / DEG;
    const gs = airspeed * Math.sqrt(1 - s * s) + along;
    out[0] = d[0] * gs; out[1] = 0; out[2] = d[2] * gs;
    return out;
  }

  /** Horizontal offset while the opening shot runs (SiteDef.overture). */
  private prelude(t: number, axis: 0 | 2): number {
    const o = this.site.overture;
    return o && t < o.until ? o.over[axis / 2] - (this.exitPos[axis] + this.s.vel[axis] * o.at) : 0;
  }

  reset(exitPos: V3, t: number) {
    const s = this.s;
    this.exitPos[0] = exitPos[0]; this.exitPos[1] = exitPos[1]; this.exitPos[2] = exitPos[2];
    this.jumpRunVelocity(s.vel);
    for (let i = 0; i < 3; i++) this.base[i] = exitPos[i] + s.vel[i] * t;
    this.bank = 0;
    this.pitch = this.c.pitch;
    this.climb = 0;
    this.speed = this.site.jumpRun.airspeed;
    this.course = this.crab;
    s.door = this.doorAt(t);
    s.propAngle = 0;
    s.propRate = this.c.prop;
    s.power = t > this.tm.powerCut ? 0.35 : 0.72;
    s.jumpLight = this.lightAt(t);
    s.heading = this.crab;
    s.airspeed = this.speed;
    s.pos[0] = this.base[0] + this.prelude(t, 0); s.pos[1] = this.base[1] + this.heave(t) - this.heave(0); s.pos[2] = this.base[2] + this.prelude(t, 2);
    this.attitude(t, 0);
  }

  private doorAt(t: number): number {
    const { doorAt: a, doorTime: d } = this.tm;
    // upper cargo door first, then the ramp, each with its own soft start and stop
    if (this.ramp) return 0.5 * smoothstep(a, a + 0.48 * d, t) + 0.5 * smoothstep(a + 0.52 * d, a + d, t);
    return smoothstep(a, a + d, t);
  }

  lightAt(t: number): AircraftState['jumpLight'] {
    const m = this.tm;
    return t < m.doorAt || t >= 14 ? 'off' : t >= m.greenAt ? 'green' : m.amberAt !== undefined && t >= m.amberAt ? 'amber' : 'red';
  }

  private attitude(t: number, dt: number) {
    const s = this.s, r = this.c.rotor ? 1 : 0, k = this.c.chop;
    // light chop: fractions of a degree at 0.3-1.5 Hz, a heave of a few centimetres
    const pn = 0.35 * noise1(t * 0.42, 101) + (0.1 + 0.05 * r) * noise1(t * 1.7, 102);
    const rn = 0.6 * noise1(t * 0.36, 103) + 0.18 * noise1(t * 1.5, 104);
    const yn = 0.3 * noise1(t * 0.27, 105);
    const q = quat.hpr(this.course + yn * k, this.pitch + pn * k, this.bank + rn * k);
    if (dt > 0) {
      rotVec(this.rv, s.quat, q);
      s.angVel[0] = this.rv[0] / dt; s.angVel[1] = this.rv[1] / dt; s.angVel[2] = this.rv[2] / dt;
    } else s.angVel[0] = s.angVel[1] = s.angVel[2] = 0;
    copy4(s.quat, q);
    s.heading = (this.course + yn * k + 360) % 360;
  }

  private heave(t: number) {
    return this.c.chop * (0.16 * noise1(t * 0.45, 106) + 0.03 * noise1(t * 1.9, 107));
  }

  step(t: number, dt: number) {
    const s = this.s, c = this.c;
    // --- what the pilot does ---
    let bank = 0, climb = 0, pitch = c.pitch, speed = this.site.jumpRun.airspeed, power = 0.72;
    if (t > this.tm.powerCut) power = 0.35;
    if (t > 1.8) {
      // everybody is out: a touch of power and a shallow climb straight ahead …
      power = 0.85; climb = 2.4; pitch = c.up[0]; speed += c.up[1];
    }
    const tl = c.leaveAt;
    if (t > tl) {
      // … then rolls off to the left and dives away, wings flashing, into view of anyone looking up
      const e = smoothstep(tl, tl + c.rollIn, t);
      power = this.ramp ? 0.3 : 0.12; bank = -c.bankMax * e; climb = -c.descend * smoothstep(tl + 0.6, tl + 6, t);
      pitch = c.down[0] * e; speed += c.down[1] * e;
    }
    if (t > tl + 26) bank *= 0.45; // opens the spiral on the way home
    this.bank = damp(this.bank, bank, 1.3, dt);
    this.pitch = damp(this.pitch, pitch, 1.0, dt);
    this.climb = damp(this.climb, climb, 0.9, dt);
    this.speed = damp(this.speed, speed, 0.5, dt);
    this.course += ((9.81 * Math.tan(this.bank * DEG)) / Math.max(12, this.speed) / DEG) * dt;

    if (t <= 0) {
      this.jumpRunVelocity(s.vel);
      for (let i = 0; i < 3; i++) this.base[i] = this.exitPos[i] + s.vel[i] * t;
    } else {
      this.air.mean(this.w, this.base[1] - this.air.lzAlt);
      const vh = Math.sqrt(Math.max(1, this.speed * this.speed - this.climb * this.climb));
      s.vel[0] = Math.sin(this.course * DEG) * vh + this.w[0];
      s.vel[1] = this.climb;
      s.vel[2] = -Math.cos(this.course * DEG) * vh + this.w[2];
      const floor = this.air.lzAlt + 350;
      if (this.base[1] < floor) s.vel[1] = Math.max(0, s.vel[1]);
      for (let i = 0; i < 3; i++) this.base[i] += s.vel[i] * dt;
    }
    // heave is zero at the exit so the published exit point is exact
    const h0 = this.heave(0), h = this.heave(t) - h0, hp = this.heave(t + 0.01) - h0;
    s.pos[0] = this.base[0] + this.prelude(t, 0); s.pos[1] = this.base[1] + h; s.pos[2] = this.base[2] + this.prelude(t, 2);
    s.vel[1] += (hp - h) / 0.01;
    this.attitude(t, dt);

    s.airspeed = this.speed;
    s.power = damp(s.power, power, power > s.power ? 1.6 : 1.1, dt);
    const rate = c.prop + (c.propMax - c.prop) * smoothstep(0.35, 0.9, s.power);
    s.propRate = damp(s.propRate, rate, 1.5, dt);
    s.propAngle = (s.propAngle + s.propRate * dt) % (Math.PI * 200);
    s.door = this.doorAt(t);
    s.jumpLight = this.lightAt(t);
  }

  headingError(to: number) { return angDiff(to, this.s.heading); }
}

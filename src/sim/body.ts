// Freefall body flight: a 6-DOF rigid body in the relative wind.
//
// Aerodynamics are an anisotropic drag tensor in body axes, F = -q · A ⊙ d, with d the unit direction of motion through the air.
// Because presenting the chest is far draggier than presenting the head, any tilt between body and airflow yields lift: exits,
// dives, tracks and side-slides all come from this one expression plus the restoring moment that weathervanes the arched body
// belly-first into the airflow.
//   terminal speed  v = sqrt(2 m g / (rho · CdA))   belly 0.57 m² → 54 m/s at 1,500 m; head-down 0.24 m² → 83 m/s
import { DEG, clamp, damp, fbm1, lerp, noise1 } from '../engine/math.ts';
import type { Quat, V3 } from '../engine/math.ts';
import type { BodyPose } from './types.ts';
import { G0, angDiff, bodyHeading, copy3, copy4, rotate, set3, spin, unrotate } from './fast.ts';

/** Exit weight: jumper, rig, suit, helmet. 1.15 lb/ft² on a 170 ft² canopy. */
export const BODY_MASS = 88.7;

/** principal moments of inertia about pitch (X), spine (Y), and chest axis (Z), arms and legs out */
const IX = 11.5, IY = 3.6, IZ = 13;

/** q at which the control tuning applies: belly terminal, any altitude */
const Q_REF = 1530;

export interface BodyControl {
  /** -1 … 1 */
  x: number;
  y: number;
  slide: number;
  boost: boolean;
}

export const NEUTRAL: BodyControl = { x: 0, y: 0, slide: 0, boost: false };

export const neutralPose = (): BodyPose => ({ arch: 0.45, track: 0, dive: 0, turn: 0, drive: 0, pull: 0, buffet: 0, sit: 0, crouch: 0, run: 0 });

export class Body {
  pos: V3 = [0, 0, 0];
  vel: V3 = [0, 0, 0];
  quat: Quat = [0, 0, 0, 1];
  /** world axes, rad/s */
  ang: V3 = [0, 0, 0];
  pose: BodyPose = neutralPose();
  /** non-gravitational specific force, m/s² (what an accelerometer reads) */
  felt: V3 = [0, G0, 0];
  airspeed = 0;
  /** unit direction of motion through the air (world); the relative wind is its negative */
  airDir: V3 = [0, -1, 0];
  /** effective drag area along the airflow, m² */
  cda = 0.57;
  slide = 0;
  private hold = 0;
  /** heading held while the turn control is centred */
  private keep = NaN;
  private db: V3 = [0, 0, 0];
  private wb: V3 = [0, 0, 0];
  private tmp: V3 = [0, 0, 0];

  resetPose() {
    Object.assign(this.pose, neutralPose());
    this.slide = 0;
    this.hold = 0;
    this.keep = NaN;
  }

  copyFrom(o: Body) {
    copy3(this.pos, o.pos); copy3(this.vel, o.vel); copy4(this.quat, o.quat); copy3(this.ang, o.ang);
  }

  /** Limbs move toward the commanded shape; the forces follow the limbs. */
  private limbs(dt: number, c: BodyControl, auth: number) {
    const p = this.pose;
    p.turn = damp(p.turn, c.x * auth, 5.5, dt);
    p.drive = damp(p.drive, c.boost ? Math.max(0, c.y) * auth : c.y * auth, 4, dt);
    this.slide = damp(this.slide, c.slide * auth, 4.5, dt);
    const track = c.boost ? auth : 0;
    p.track = damp(p.track, track, track > p.track ? 2.2 : 2.8, dt);
    // full forward stick held for most of a second tips over into a head-down dive
    this.hold = c.y > 0.85 && !c.boost ? this.hold + dt : 0;
    const dive = this.hold > 0.8 ? auth : 0;
    p.dive = damp(p.dive, dive, dive > p.dive ? 1.15 : 1.7, dt);
    const calm = 1 - Math.min(1, Math.abs(p.turn) * 0.5 + p.track + p.dive);
    p.arch = damp(p.arch, 0.12 + 0.33 * calm + 0.4 * (1 - auth), 3, dt);
  }

  /**
   * @param w      wind velocity at the body
   * @param auth   0 … 1 control authority (limited just after the exit)
   * @param live   scale of organic sway and buffet (0 for the spot computation)
   * @param extra  additional acceleration, m/s² (formation magnet, pilot-chute drag)
   */
  step(dt: number, t: number, rho: number, w: V3, c: BodyControl, auth: number, live: number, extra: V3 | null) {
    const p = this.pose, v = this.vel, d = this.airDir, db = this.db, wb = this.wb;
    this.limbs(dt, c, auth);

    const ax = v[0] - w[0], ay = v[1] - w[1], az = v[2] - w[2];
    const V = Math.sqrt(ax * ax + ay * ay + az * az);
    this.airspeed = V;
    if (V > 0.5) set3(d, ax / V, ay / V, az / V);
    const q = 0.5 * rho * V * V;
    unrotate(db, this.quat, d[0], d[1], d[2]);

    // --- drag tensor for the present shape ---
    const flat = 0.605 - 0.07 * p.arch; // belly
    const aZ = lerp(lerp(flat, 0.75, p.track), 0.52, p.dive);
    const aY = lerp(lerp(0.27, 0.135, p.track), 0.235, p.dive);
    const aX = lerp(0.36, 0.3, Math.max(p.track, p.dive));
    this.cda = aX * db[0] * db[0] + aY * db[1] * db[1] + aZ * db[2] * db[2];
    // buffet: turbulent wake shakes the body at a few hertz, a few percent of the drag
    const shake = 1 + live * (0.012 + 0.03 * p.dive + 0.02 * p.track) * (noise1(t * 7.3, 201) + 0.7 * noise1(t * 13.1, 202));
    const k = (-q / BODY_MASS) * shake;
    rotate(this.felt, this.quat, k * aX * db[0], k * aY * db[1], k * aZ * db[2]);

    // --- attitude: where the limbs ask the airflow to come from ---
    const free = 1 - Math.max(p.dive, 0.6 * p.track);
    const swayP = live * 2.6 * fbm1(t * 0.31, 203, 2) * free, swayR = live * 3.2 * fbm1(t * 0.27, 205, 2) * free;
    const pitch = (lerp(lerp(27 * p.drive, 38 + 9 * p.drive, p.track), 85, p.dive) + swayP) * DEG;
    const roll = ((13 + 11 * p.track) * p.turn * (1 - p.dive) + 27 * this.slide * (1 - p.track) + swayR) * DEG;
    const cr = Math.cos(roll), tx = Math.sin(roll), ty = Math.sin(pitch) * cr, tz = -Math.cos(pitch) * cr;
    // rotation (body axes) carrying the target direction onto the actual airflow
    let ex = ty * db[2] - tz * db[1], ey = tz * db[0] - tx * db[2], ez = tx * db[1] - ty * db[0];
    const sn = Math.sqrt(ex * ex + ey * ey + ez * ez), cs = tx * db[0] + ty * db[1] + tz * db[2];
    let angle = Math.atan2(sn, cs);
    if (sn < 1e-4) { ex = cs < 0 ? 1 : 0; ey = ez = 0; } else { ex /= sn; ey /= sn; ez /= sn; }
    angle = Math.min(angle, 1.1); // a tumbling body is not a spring

    const press = Math.sqrt(q / Q_REF);
    const wn = Math.max(1.0, 2.35 * press); // novice assist: a floor on the stiffness while the air is still thin and slow
    const axial = Math.max(0.6, 2.4 * press); // response of the turn rate, 1/s
    // hands off: hold the heading, softly, the way anyone does by looking at the horizon
    let steady = 0;
    if (Math.abs(p.turn) > 0.04 || p.dive > 0.2 || t < 3) this.keep = NaN;
    else {
      const h = bodyHeading(this.quat);
      if (Number.isNaN(this.keep)) this.keep = h;
      steady = -0.55 * clamp(angDiff(this.keep, h) * DEG, -0.6, 0.6);
    }
    const rate = steady - p.turn * lerp(lerp(1.95, 1.05, p.track), 2.3, p.dive) * Math.min(1, press * 1.15) + live * 0.05 * noise1(t * 0.21, 207) * free;

    unrotate(wb, this.quat, this.ang[0], this.ang[1], this.ang[2]);
    // spin about the airflow axis (pointing upstream-to-back, i.e. "up" for a belly flyer) is a turn, the rest is wobble
    const wa = -(wb[0] * db[0] + wb[1] * db[1] + wb[2] * db[2]);
    const spring = wn * wn * angle, damping = 2 * 0.78 * wn;
    let cx = spring * ex - damping * (wb[0] + wa * db[0]) - (rate - wa) * axial * db[0];
    let cy = spring * ey - damping * (wb[1] + wa * db[1]) - (rate - wa) * axial * db[1];
    let cz = spring * ez - damping * (wb[2] + wa * db[2]) - (rate - wa) * axial * db[2];
    const jit = live * press * press * (0.5 + 1.2 * p.dive + 0.5 * p.track);
    cx += jit * noise1(t * 5.1, 208); cy += 1.4 * jit * noise1(t * 6.3, 209); cz += 0.6 * jit * noise1(t * 4.4, 210);
    // gyroscopic coupling, I⁻¹(ω × Iω)
    cx -= ((IZ - IY) / IX) * wb[1] * wb[2];
    cy -= ((IX - IZ) / IY) * wb[2] * wb[0];
    cz -= ((IY - IX) / IZ) * wb[0] * wb[1];

    rotate(this.tmp, this.quat, cx, cy, cz);
    const o = this.ang;
    o[0] += this.tmp[0] * dt; o[1] += this.tmp[1] * dt; o[2] += this.tmp[2] * dt;
    spin(this.quat, o[0], o[1], o[2], dt);

    if (extra) { this.felt[0] += extra[0]; this.felt[1] += extra[1]; this.felt[2] += extra[2]; }
    v[0] += this.felt[0] * dt; v[1] += (this.felt[1] - G0) * dt; v[2] += this.felt[2] * dt;
    this.pos[0] += v[0] * dt; this.pos[1] += v[1] * dt; this.pos[2] += v[2] * dt;

    const settled = clamp(q / 1500);
    const accel = Math.abs(1 - (q * this.cda) / (BODY_MASS * G0));
    const target = clamp(settled * (0.2 + 0.4 * p.dive + 0.22 * p.track + 0.1 * Math.abs(p.turn)) + 0.45 * accel * clamp(q / 500) + 0.08 * noise1(t * 0.6, 211) * settled);
    p.buffet = damp(p.buffet, target, 4, dt);
  }
}

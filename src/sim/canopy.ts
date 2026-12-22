// Deployment and canopy flight.
//
// Wing and jumper are the two ends of a rigid dumbbell (the lines): 6 DOF for the system plus the jumper's own attitude, hung from
// the risers. All wing force acts at the wing, all weight hangs 4.9 m below, so the surge after a stall, the swing into a turn, the
// body swinging forward in the flare and the pendulum after opening are solutions of the equations, not animations.
//
//   system frame: +Y = u (jumper → wing), -Z = heading of the wing, +X = right wing tip
//   the chord is rigged TRIM degrees nose-down against the lines
import { DEG, clamp, damp, lerp, noise1, quat, smootherstep, smoothstep } from '../engine/math.ts';
import type { Quat, V3 } from '../engine/math.ts';
import type { CanopyStage } from './types.ts';
import { BODY_MASS } from './body.ts';
import type { Body } from './body.ts';
import { CANOPY_GEOMETRY } from './geometry.ts';
import { G0, rotate, set3, spin } from './fast.ts';

const S = CANOPY_GEOMETRY.area, B = CANOPY_GEOMETRY.span, L = CANOPY_GEOMETRY.lineLength;
const WING_MASS = 3; // fabric and lines; the air inside and around it is added with inflation
const BODY_CDA = 0.5; // hanging jumper
const TRIM = 11.8 * DEG;
export const STOWED_BRAKES = 0.42;

export interface Rig {
  toggleL: number;
  toggleR: number;
  riser: number;
}

const DRAG: V3 = [0, 0, 0];

export class Canopy {
  stage: CanopyStage = 'packed';
  stageT = 0;
  /** seconds since the pull */
  tau = 0;
  /** since the lines came tight */
  open = 0;
  /** projected-area fraction */
  f = 0;
  slider = 0;
  q: Quat = [0, 0, 0, 1];
  om: V3 = [0, 0, 0];
  pos: V3 = [0, 0, 0];
  wing: Quat = [0, 0, 0, 1];
  brakeL = 0;
  brakeR = 0;
  riser = 0;
  load = 0;
  airspeed = 0;
  sink = 0;
  glide = 0;
  /** stall depth 0 … 1 */
  stall = 0;
  /** unwrapped twist of the jumper against the wing, radians */
  twist = 0;
  reserve = false;
  twistTurns = 0;
  private u: V3 = [0, 1, 0];
  private dist = 0;
  private released = 0;
  private lastTwist = 0;
  private sepLag = 0;
  private deep = 0;
  private x: V3 = [1, 0, 0];
  private z: V3 = [0, 0, 1];
  /** current rigging angle, chord against the lines */
  private mu = TRIM;
  private fc: V3 = [0, 0, 0];
  private vOld: V3 = [0, 0, 0];

  reset() {
    this.stage = 'packed';
    this.stageT = this.tau = this.open = this.f = this.slider = 0;
    this.brakeL = this.brakeR = this.riser = this.load = this.airspeed = this.sink = this.glide = this.stall = 0;
    this.twist = this.lastTwist = this.twistTurns = this.dist = this.released = 0;
    this.sepLag = this.deep = 0;
    this.mu = TRIM;
    this.reserve = false;
    set3(this.om, 0, 0, 0);
  }

  pull(reserve: boolean, twistTurns: number) {
    this.reset();
    this.stage = 'pilotchute';
    this.reserve = reserve;
    this.twistTurns = twistTurns;
  }

  /** Extraction timing: hand to the handle and throw, bridle out, bag off the back, lines paying out. */
  get stretchAt() { return this.reserve ? 0.55 : 1.15; }

  /** Before line stretch the wing is a bag on a bridle streaming downwind of the free-falling jumper. Returns true at line stretch. */
  stepBag(dt: number, b: Body): boolean {
    this.tau += dt;
    const t0 = this.reserve ? 0.05 : 0.38, end = this.stretchAt;
    const k = clamp((this.tau - t0) / (end - t0));
    const split = 0.42;
    if (this.stage === 'pilotchute' && k > split) { this.stage = 'linestretch'; }
    this.stageT = this.stage === 'pilotchute' ? clamp(this.tau / (t0 + split * (end - t0))) : clamp((k - split) / (1 - split));
    // the drogue-like pilot chute slows against the airflow; the gap opens quadratically
    this.dist = 0.35 + (L - 0.35) * (0.35 * k + 0.65 * k * k);
    const d = b.airDir;
    const r = this.tau < dt * 1.5 ? 1 : 1 - Math.exp(-9 * dt);
    for (let i = 0; i < 3; i++) this.u[i] += (-d[i] - this.u[i]) * r;
    const l = 1 / Math.hypot(this.u[0], this.u[1], this.u[2]);
    set3(this.u, this.u[0] * l, this.u[1] * l, this.u[2] * l);
    for (let i = 0; i < 3; i++) this.pos[i] = b.pos[i] + this.u[i] * this.dist;
    this.frameFrom(b);
    if (k >= 1) {
      this.stage = 'inflating';
      this.stageT = 0;
      this.open = 0;
      this.sepLag = 1;
      this.brakeL = this.brakeR = this.reserve ? 0.3 : STOWED_BRAKES;
      set3(this.om, 0, 0, 0);
      this.twist = this.lastTwist = this.measureTwist(b);
      this.twist += this.twistTurns * 2 * Math.PI;
      return true;
    }
    return false;
  }

  /** Wing frame from the line direction and the way the jumper faces. */
  private frameFrom(b: Body) {
    const u = this.u;
    rotate(this.x, b.quat, 0, 1, 0);
    rotate(this.z, b.quat, 0, 0, 1);
    const yu = this.x[0] * u[0] + this.x[1] * u[1] + this.x[2] * u[2];
    const h: V3 = [this.x[0] - this.z[0] * yu, this.x[1] - this.z[1] * yu, this.x[2] - this.z[2] * yu];
    const q = quat.look(projectOut(h, u), [u[0], u[1], u[2]]);
    this.q[0] = q[0]; this.q[1] = q[1]; this.q[2] = q[2]; this.q[3] = q[3];
    this.publishWing();
  }

  /** Drop straight into trimmed flight on a heading (debugStart, spot computation). */
  initFlying(b: Body, heading: number, wind: V3, rho: number) {
    this.reset();
    this.stage = 'open';
    this.stageT = 1;
    this.f = this.slider = 1;
    this.open = 20;
    this.released = 1;
    this.tau = 21;
    const h = heading * DEG, scale = Math.sqrt(1.15 / rho);
    set3(b.vel, Math.sin(h) * 12.4 * scale + wind[0], -4.9 * scale, -Math.cos(h) * 12.4 * scale + wind[2]);
    set3(b.ang, 0, 0, 0);
    const q = quat.hpr(heading, 0, 0);
    for (let i = 0; i < 4; i++) { this.q[i] = q[i]; b.quat[i] = q[i]; }
    set3(this.u, 0, 1, 0);
    for (let i = 0; i < 3; i++) this.pos[i] = b.pos[i] + this.u[i] * L;
    this.publishWing();
  }

  private measureTwist(b: Body): number {
    // heading of the jumper about u, against the wing's
    const u = this.u;
    rotate(this.x, b.quat, 0, 1, 0);
    rotate(this.z, b.quat, 0, 0, 1);
    const yu = this.x[0] * u[0] + this.x[1] * u[1] + this.x[2] * u[2];
    const hx = this.x[0] - this.z[0] * yu, hy = this.x[1] - this.z[1] * yu, hz = this.x[2] - this.z[2] * yu;
    rotate(this.x, this.q, 1, 0, 0);
    rotate(this.z, this.q, 0, 0, 1);
    const fwd = -(hx * this.z[0] + hy * this.z[1] + hz * this.z[2]);
    const left = -(hx * this.x[0] + hy * this.x[1] + hz * this.x[2]);
    return Math.atan2(left, fwd);
  }

  private publishWing() {
    // nose-down rigging angle about the span axis
    const s = Math.sin(-this.mu / 2), c = Math.cos(-this.mu / 2), q = this.q, w = this.wing;
    w[0] = q[3] * s + q[0] * c;
    w[1] = q[1] * c + q[2] * s;
    w[2] = q[2] * c - q[1] * s;
    w[3] = q[3] * c - q[0] * s;
  }

  /** On the ground: the caller moves the wing, this empties it. */
  settle(inflation: number, dt: number) {
    this.f = inflation;
    this.brakeL = damp(this.brakeL, 0, 1.5, dt);
    this.brakeR = damp(this.brakeR, 0, 1.5, dt);
    this.riser = this.sink = this.glide = this.stall = 0;
    this.load = damp(this.load, 0, 4, dt);
    this.airspeed = damp(this.airspeed, 0, 3, dt);
    this.publishWing();
  }

  /** Inflation 0 … 1: snivel behind the slider, then a rapid spread. High line tension holds the slider up (that is its job). */
  private inflate(dt: number) {
    if (this.stage === 'open' || this.stage === 'landed') { this.f = Math.min(1, this.f + dt * 0.8); return; }
    this.open += dt;
    const o = this.open, r = this.reserve;
    const snivel = r ? 0.12 : 0.95;
    const rate = r ? 1.25 : lerp(0.09, 0.5, smoothstep(snivel * 0.6, snivel * 2.1, o));
    const reef = clamp(1 - (this.load - (r ? 4.0 : 2.5)) / 1.2, 0.03, 1);
    this.f = clamp(Math.max(this.f, 0.05) + rate * reef * dt, 0, 1);
    this.slider = smootherstep(0.5, 1, this.f);
    this.stageT = this.f;
  }

  step(dt: number, t: number, b: Body, rho: number, w: V3, rig: Rig, live: number) {
    this.tau += dt;
    this.inflate(dt);
    const opened = this.stage === 'open';
    if (opened) this.released = Math.min(1, this.released + dt / 1.6);
    // hands take ~0.45 s for a full stroke; up is a little quicker because the wing pulls
    const stow = (this.reserve ? 0.3 : STOWED_BRAKES) * (1 - smootherstep(0, 1, this.released));
    const slewB = (a: number, to: number) => a + clamp(to - a, -3.0 * dt, 2.3 * dt);
    const grip = opened ? smoothstep(0.1, 0.8, this.released) : 0;
    this.brakeL = slewB(this.brakeL, Math.max(stow, clamp(rig.toggleL) * grip));
    this.brakeR = slewB(this.brakeR, Math.max(stow, clamp(rig.toggleR) * grip));
    this.riser = damp(this.riser, opened ? clamp(rig.riser) * (1 - Math.max(this.brakeL, this.brakeR)) : 0, 3, dt);

    const f = this.f, u = this.u, x = this.x, z = this.z, om = this.om, v = b.vel;
    rotate(x, this.q, 1, 0, 0);
    rotate(u, this.q, 0, 1, 0);
    rotate(z, this.q, 0, 0, 1);

    // --- mass distribution (apparent mass of the air moving with the wing) ---
    const fill = f * f;
    const mc = WING_MASS + 13 * fill * rho / 1.15, M = BODY_MASS - WING_MASS + mc, mb = BODY_MASS - WING_MASS;
    const rc = (L * mb) / M, rb = (-L * mc) / M;

    // --- wing velocity through the air ---
    const wux = om[1] * u[2] - om[2] * u[1], wuy = om[2] * u[0] - om[0] * u[2], wuz = om[0] * u[1] - om[1] * u[0];
    const cx = v[0] + wux * L - w[0], cy = v[1] + wuy * L - w[1], cz = v[2] + wuz * L - w[2];
    const V = Math.sqrt(cx * cx + cy * cy + cz * cz) + 1e-6;
    const side = cx * x[0] + cy * x[1] + cz * x[2];
    const vu = cx * u[0] + cy * u[1] + cz * u[2];
    const vf = -(cx * z[0] + cy * z[1] + cz * z[2]);
    const sym = Math.min(this.brakeL, this.brakeR), mean = (this.brakeL + this.brakeR) / 2;
    const diff = this.brakeR - this.brakeL;
    // stowed brakes and a half-inflated nose hold the wing back; it only noses into its trim once it flies
    const mu = this.mu = TRIM * lerp(0.3, 1, Math.min(1, f * f * 0.4 + 0.6 * smoothstep(0, 1, this.released))) + this.riser * 7.5 * DEG;
    const cm = Math.cos(mu), sm = Math.sin(mu);
    const va = vf * cm - vu * sm, vn = vu * cm + vf * sm;
    const Vp = Math.sqrt(va * va + vn * vn) + 1e-6;
    const alpha = Math.atan2(-vn, va);

    // --- polar: thin aerofoil with brake camber, blending into a flat plate past the stall ---
    const camber = 0.6 * mean + 0.12 * sym * sym;
    // full brakes can be flown for the length of a flare; held longer the wing gives up
    this.deep = clamp(this.deep + (mean > 0.92 && opened ? dt : -2 * dt), 0, 6);
    const aStall = (23 - 9.5 * mean * mean - 6 * smoothstep(2.8, 4.8, this.deep)) * DEG;
    // flow separation lags the angle of attack (dynamic stall): no force steps when the wing grabs or lets go
    this.sepLag = damp(this.sepLag, smoothstep(aStall - 2 * DEG, aStall + 9 * DEG, alpha) * (1 - smoothstep(2.6, 3.0, Math.abs(alpha))), this.stage === 'open' ? 2.2 : 6, dt);
    const sep = this.sepLag;
    this.stall = damp(this.stall, f > 0.95 ? sep : 0, 3, dt);
    const clA = clamp(2.62 * (alpha + 0.058), -0.35, 1.1) + camber - 0.1 * this.riser;
    const cdA = 0.13 + 0.147 * clA * clA + 0.05 * mean + 0.24 * mean * mean + 0.025 * this.riser;
    const sa = Math.sin(alpha), ca = Math.cos(alpha);
    const cl = lerp(clA, 1.15 * sa * ca + 0.25 * camber, sep);
    const cd = lerp(cdA, 0.12 + 1.15 * sa * sa, sep);
    const wingOn = smoothstep(0.55, 1, f);
    const q = 0.5 * rho * Vp * Vp * S * wingOn;
    // directions: chord c = -z·cosμ - u·sinμ, normal n = u·cosμ - z·sinμ
    const kc = (-cl * vn - cd * va) / Vp, kn = (cl * va - cd * vn) / Vp;
    const kz = q * (-kc * cm - kn * sm), ku = q * (kn * cm - kc * sm);
    // arc anhedral turns sideslip into side force; the sniveling bundle is plain drag
    const kx = -0.5 * rho * V * side * S * 1.32 * wingOn;
    const bundle = (0.5 * rho * V * (0.55 + 11.5 * f * f * f) * (1 - wingOn) + 0.5 * rho * V * 0.3 * (1 - f)) * smoothstep(0, 0.22, this.open + 0.03);
    const gx = 1 + live * 0.05 * (1 - wingOn) * noise1(t * 9, 301);
    const fc = this.fc;
    for (let i = 0; i < 3; i++) fc[i] = kz * z[i] + ku * u[i] + kx * x[i];
    fc[0] -= bundle * gx * cx; fc[1] -= bundle * gx * cy; fc[2] -= bundle * gx * cz;
    fc[1] -= WING_MASS * G0;

    // --- jumper drag ---
    const bx = v[0] - w[0], by = v[1] - w[1], bz = v[2] - w[2];
    const bv = Math.sqrt(bx * bx + by * by + bz * bz);
    const kb = 0.5 * rho * bv * BODY_CDA;
    set3(DRAG, -kb * bx, -kb * by, -kb * bz);

    // --- moments about the common centre of mass ---
    const tb = -mb * G0;
    const dfx = fc[0] * rc + DRAG[0] * rb, dfy = fc[1] * rc + (DRAG[1] + tb) * rb, dfz = fc[2] * rc + DRAG[2] * rb;
    let tx = u[1] * dfz - u[2] * dfy, ty = u[2] * dfx - u[0] * dfz, tz = u[0] * dfy - u[1] * dfx;
    const qs = 0.5 * rho * V * V * S * wingOn;
    const wu = om[0] * u[0] + om[1] * u[1] + om[2] * u[2];
    const wx = om[0] * x[0] + om[1] * x[1] + om[2] * x[2];
    const wf = -(om[0] * z[0] + om[1] * z[1] + om[2] * z[2]);
    const twisted = 1 - smoothstep(2.4, 4.5, Math.abs(this.twist));
    const steer = diff * (1 - 0.19 * Math.abs(diff)) * (1 - 0.5 * this.stall) * twisted + 0.012 * live * noise1(t * 0.23, 305);
    // yaw: drag of the pulled side, weathercock, damping. Right turn = negative about u.
    const yaw = -qs * B * (0.081 * steer + 0.108 * (side / V)) - 0.5 * rho * V * S * B * B * 0.131 * (1 + 2 * wu * wu) * wu * wingOn - 4 * wu;
    // roll: a little direct authority, the arc's stability, damping
    const roll = qs * B * 0.0274 * steer + 135 * x[1] * wingOn - 60 * wf * f;
    const pit = -240 * wx * f;
    tx += yaw * u[0] - roll * z[0] + pit * x[0];
    ty += yaw * u[1] - roll * z[1] + pit * x[1];
    tz += yaw * u[2] - roll * z[2] + pit * x[2];
    const It = mb * rb * rb + mc * rc * rc + 25 * f + 6, Iu = 62 * f + 7;
    // Euler for a body symmetric about u
    const gy = (Iu - It) * wu;
    tx -= gy * (om[1] * u[2] - om[2] * u[1]); ty -= gy * (om[2] * u[0] - om[0] * u[2]); tz -= gy * (om[0] * u[1] - om[1] * u[0]);
    const tu = tx * u[0] + ty * u[1] + tz * u[2];
    const dx = (tx - tu * u[0]) / It + (tu / Iu) * u[0], dy = (ty - tu * u[1]) / It + (tu / Iu) * u[1], dz = (tz - tu * u[2]) / It + (tu / Iu) * u[2];

    // --- integrate: jumper end first, then the frame ---
    const vo = this.vOld;
    set3(vo, v[0], v[1], v[2]);
    const w2x = om[1] * wuz - om[2] * wuy, w2y = om[2] * wux - om[0] * wuz, w2z = om[0] * wuy - om[1] * wux;
    v[0] += ((fc[0] + DRAG[0]) / M + rb * (dy * u[2] - dz * u[1] + w2x)) * dt;
    v[1] += ((fc[1] + DRAG[1] + tb) / M + rb * (dz * u[0] - dx * u[2] + w2y)) * dt;
    v[2] += ((fc[2] + DRAG[2]) / M + rb * (dx * u[1] - dy * u[0] + w2z)) * dt;
    om[0] += dx * dt; om[1] += dy * dt; om[2] += dz * dt;
    spin(this.q, om[0], om[1], om[2], dt);
    for (let i = 0; i < 3; i++) b.pos[i] += v[i] * dt;
    rotate(u, this.q, 0, 1, 0);
    // shorter than full length only while the bag was still paying out; from line stretch on the lines are tight
    for (let i = 0; i < 3; i++) this.pos[i] = b.pos[i] + u[i] * L;
    this.publishWing();

    // --- what the jumper feels ---
    const ax = (v[0] - vo[0]) / dt, ay = (v[1] - vo[1]) / dt + G0, az = (v[2] - vo[2]) / dt;
    set3(b.felt, ax, ay, az);
    const Tx = mb * ax - DRAG[0], Ty = mb * ay - DRAG[1], Tz = mb * az - DRAG[2];
    const T = Math.max(0, Tx * u[0] + Ty * u[1] + Tz * u[2]);
    this.load = T / (mb * G0);
    b.airspeed = bv;
    if (bv > 0.5) set3(b.airDir, bx / bv, by / bv, bz / bv);
    this.hang(dt, b, T, t, live);

    const vh = Math.sqrt((v[0] - w[0]) ** 2 + (v[2] - w[2]) ** 2);
    this.airspeed = V;
    this.sink = -v[1];
    this.glide = damp(this.glide, clamp(vh / Math.max(0.6, -(v[1] - w[1])), 0, 12), 2, dt);
  }

  /** The jumper under the risers: tension at the shoulders stands them up, the riser spread aligns them with the wing. */
  private hang(dt: number, b: Body, T: number, t: number, live: number) {
    const u = this.u, o = b.ang, y = this.x;
    const m = this.measureTwist(b); // leaves wing X in this.x; recompute the body axis below
    let d = m - this.lastTwist;
    if (d > Math.PI) d -= 2 * Math.PI; else if (d < -Math.PI) d += 2 * Math.PI;
    this.twist += d;
    this.lastTwist = m;
    rotate(y, b.quat, 0, 1, 0);
    const reach = CANOPY_GEOMETRY.shoulderUp * Math.min(T, 1500);
    // torque r × F with r = shoulder, F = T·u
    let tx = reach * (y[1] * u[2] - y[2] * u[1]), ty = reach * (y[2] * u[0] - y[0] * u[2]), tz = reach * (y[0] * u[1] - y[1] * u[0]);
    // riser twist: linear while the risers are merely crossed, constant once the lines are wound up
    const wu = o[0] * u[0] + o[1] * u[1] + o[2] * u[2];
    const ww = this.om[0] * u[0] + this.om[1] * u[1] + this.om[2] * u[2];
    const wind = clamp(this.twist, -1.15, 1.15);
    const tw = -wind * (4 + 0.011 * Math.min(T, 1500)) - 8.5 * (wu - ww);
    // flex of the harness, legs and air damp the swing relative to the wing
    const c = 62;
    const IXZ = 11.5, IY = 3.4;
    const px = o[0] - this.om[0], py = o[1] - this.om[1], pz = o[2] - this.om[2], pu = wu - ww;
    const nx = 1.2 * live * noise1(t * 1.1, 311), nz = 1.0 * live * noise1(t * 0.9, 312);
    tx += -c * (px - pu * u[0]) + nx; ty += -c * (py - pu * u[1]); tz += -c * (pz - pu * u[2]) + nz;
    o[0] += (tx / IXZ + (tw / IY) * u[0]) * dt;
    o[1] += (ty / IXZ + (tw / IY) * u[1]) * dt;
    o[2] += (tz / IXZ + (tw / IY) * u[2]) * dt;
    spin(b.quat, o[0], o[1], o[2], dt);
  }
}

/** Component of h perpendicular to the unit vector u. */
function projectOut(h: V3, u: V3): V3 {
  const k = h[0] * u[0] + h[1] * u[1] + h[2] * u[2];
  return [h[0] - u[0] * k, h[1] - u[1] * k, h[2] - u[2] * k];
}

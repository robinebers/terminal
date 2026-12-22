// The three people who leave with the player. They fly as controlled point masses with real aerodynamic limits (drag, a bounded
// amount of control force) and an attitude that follows from what they are doing. 0 = videographer, 1 = friend A (first out),
// 2 = friend B (last out).
import { DEG, clamp, damp, lerp, noise1, quat, smootherstep, smoothstep } from '../engine/math.ts';
import type { Quat, V3 } from '../engine/math.ts';
import type { AircraftKind, AircraftState, BodyPose, CanopyState } from './types.ts';
import type { Air } from './air.ts';
import type { Body } from './body.ts';
import { neutralPose } from './body.ts';
import { AIRCRAFT_GEOMETRY, CANOPY_GEOMETRY, STAND_H, cabinPose, freshAir } from './geometry.ts';
import { CanopyGuide } from './guidance.ts';
import { Turn } from './landing.ts';
import { G0, angDiff, bodyHeading, copy3, rotVec, rotate, set3, spin } from './fast.ts';

export type BuddyStage = 'cabin' | 'freefall' | 'waveoff' | 'track' | 'deploy' | 'canopy' | 'landed';

export interface FormationTarget {
  body: Body;
  /** slowly followed heading of the player, degrees */
  heading: number;
  altAGL: number;
  /** player still in freefall */
  flying: boolean;
  /** seconds since the player touched down, 0 before */
  down: number;
  /** metres by which this site opens higher than the usual 1,200 m; everybody's heights move with it */
  lift: number;
}

interface Role {
  /** formation slot: azimuth from the player's nose (deg), distance, height */
  az: number;
  near: number;
  far: number;
  h: number;
  /** falls past this height → opens, metres AGL */
  openAt: number;
  breakAt: number;
  land: [number, number];
  turn: 1 | -1;
  seed: number;
}

const ROLES: Role[] = [
  { az: 0, near: 3.7, far: 5.5, h: 0.1, openAt: 1020, breakAt: 0, land: [16, -20], turn: 1, seed: 400 },
  { az: -72, near: 2.1, far: 7, h: 0.0, openAt: 1290, breakAt: 1600, land: [-30, 12], turn: -1, seed: 430 },
  { az: 70, near: 2.2, far: 8, h: 0.05, openAt: 1130, breakAt: 1600, land: [34, 27], turn: 1, seed: 460 },
];

const canopyState = (): CanopyState => ({
  stage: 'packed', stageT: 0, inflation: 0, slider: 0, pos: [0, 0, 0], quat: [0, 0, 0, 1], brakeL: 0, brakeR: 0, frontRiser: 0,
  load: 0, airspeed: 0, sink: 0, glide: 0, twist: 0,
});

const VH = 12.6, VS = 5.0;
/** how far the videographer walks up to the player, metres */
const WALK = 9;
const D: V3 = [0, 0, 0], W: V3 = [0, 0, 0], T: V3 = [0, 0, 0];

export class Buddy {
  pos: V3 = [0, 0, 0];
  vel: V3 = [0, 0, 0];
  quat: Quat = [0, 0, 0, 1];
  ang: V3 = [0, 0, 0];
  pose: BodyPose = neutralPose();
  stage: BuddyStage = 'cabin';
  canopy: CanopyState = canopyState();
  felt = 1;
  airspeed = 0;
  airDir: V3 = [0, -1, 0];
  /** 0 belly … 1 on the back, looking up at the player */
  backfly = 0;
  heart = 100;
  readonly index: number;
  private r: Role;
  private st = 0; // seconds in stage
  private freeT = 0;
  private away = 0;
  private heading = 0;
  private bank = 0;
  private spreadHeading = 0;
  private turn: Turn | null = null;
  private walked = 0;
  private guide = new CanopyGuide();
  private guided = false;
  /** left over a ramp, facing aft: the body goes over the top and rides the hill head-down */
  private diver = false;
  private ramp: AircraftKind | null = null;
  private slip: V3 = [0, 0, 0];

  /** seconds since touchdown */
  get onGround() { return this.st; }

  constructor(index: number) {
    this.index = index;
    this.r = ROLES[index];
  }

  reset() {
    this.stage = 'cabin';
    this.st = this.freeT = this.bank = this.backfly = 0;
    this.guided = this.diver = false;
    this.ramp = null;
    Object.assign(this.pose, neutralPose());
    const c = this.canopy;
    c.stage = 'packed';
    c.stageT = c.inflation = c.slider = c.brakeL = c.brakeR = c.load = c.airspeed = c.sink = c.glide = 0;
    set3(this.ang, 0, 0, 0);
    this.felt = 1;
  }

  /** Riding along; returns true at the instant of letting go. */
  cabin(kind: AircraftKind, ac: AircraftState, t: number, dt: number): boolean {
    const track = AIRCRAFT_GEOMETRY[kind].jumpers[this.index + 1];
    const q = quat.mul(ac.quat, cabinPose(kind, this.index + 1, t, T));
    const x = T[0], y = T[1], z = T[2];
    cabinPose(kind, this.index + 1, t - 0.01, T); // backward, so the push survives up to the moment of release
    rotate(D, ac.quat, (x - T[0]) / 0.01, (y - T[1]) / 0.01, (z - T[2]) / 0.01);
    for (let i = 0; i < 3; i++) this.vel[i] = ac.vel[i] + D[i];
    rotate(D, ac.quat, x, y, z);
    for (let i = 0; i < 3; i++) this.pos[i] = ac.pos[i] + D[i];
    rotVec(D, this.quat, q);
    for (let i = 0; i < 3; i++) this.ang[i] = dt > 0 ? clamp(D[i] / dt, -4, 4) : 0;
    for (let i = 0; i < 4; i++) this.quat[i] = q[i];
    this.heading = bodyHeading(this.quat);
    if (t < track.exitAt) return false;
    rotate(D, ac.quat, track.throwVel[0], track.throwVel[1], track.throwVel[2]);
    for (let i = 0; i < 3; i++) this.vel[i] = ac.vel[i] + D[i];
    this.go('freefall');
    this.freeT = 0;
    this.diver = !!track.dive;
    this.ramp = AIRCRAFT_GEOMETRY[kind].doorSide === 0 ? kind : null;
    copy3(this.slip, ac.vel);
    if (track.dive) rotate(this.ang, this.quat, track.dive * DEG, 0, 0);
    return true;
  }

  private go(s: BuddyStage) { this.stage = s; this.st = 0; }

  private slot(out: V3, f: FormationTarget, t: number) {
    const r = this.r, i = this.index;
    const az = r.az + (i === 0 ? 26 : 5) * noise1(t * (i === 0 ? 0.11 : 0.16), r.seed);
    const dock = i === 0 ? 0.6 + 0.4 * noise1(t * 0.13, r.seed + 1) : smoothstep(11, 20, this.freeT);
    const dist = lerp(r.far, r.near, clamp(dock)) + 0.25 * noise1(t * 0.31, r.seed + 2);
    const hgt = r.h + (i === 0 ? 1.0 : 0.18) * noise1(t * 0.14, r.seed + 3) - (i === 0 ? 0.9 * this.backfly : 0);
    const a = (f.heading + az) * DEG;
    out[0] = f.body.pos[0] + Math.sin(a) * dist;
    out[1] = f.body.pos[1] + hgt;
    out[2] = f.body.pos[2] - Math.cos(a) * dist;
  }

  /** Straight into the formation at the player's speed. */
  placeFreefall(f: FormationTarget, t: number) {
    this.reset();
    this.stage = 'freefall';
    this.freeT = Math.max(20, t);
    this.slot(this.pos, f, t);
    copy3(this.vel, f.body.vel);
    this.heading = this.faceHeading(f);
    const q = quat.hpr(this.heading, -90);
    for (let i = 0; i < 4; i++) this.quat[i] = q[i];
  }

  /** Under an open canopy near a point. */
  placeCanopy(x: number, y: number, z: number, heading: number) {
    this.reset();
    this.stage = 'canopy';
    this.st = 10;
    set3(this.pos, x, y, z);
    set3(this.vel, Math.sin(heading * DEG) * VH, -VS, -Math.cos(heading * DEG) * VH);
    this.heading = heading;
    const q = quat.hpr(heading, 0);
    for (let i = 0; i < 4; i++) this.quat[i] = q[i];
    this.canopy.stage = 'open';
    this.canopy.stageT = this.canopy.inflation = this.canopy.slider = 1;
  }

  private faceHeading(f: FormationTarget) {
    return Math.atan2(f.body.pos[0] - this.pos[0], -(f.body.pos[2] - this.pos[2])) / DEG;
  }

  /** Attitude spring toward chest-into-`c` with the head along `heading`. */
  private aim(dt: number, cx: number, cy: number, cz: number, heading: number, flip: number, rate: number, up = 1, top = 3.4) {
    const hx = Math.sin(heading * DEG), hz = -Math.cos(heading * DEG);
    let yx = hx, yy = up, yz = hz;
    const d = yx * cx + yy * cy + yz * cz;
    yx -= d * cx; yy -= d * cy; yz -= d * cz;
    const l = Math.hypot(yx, yy, yz) || 1;
    yx /= l; yy /= l; yz /= l;
    // X = Y × Z with Z = -c
    let q = quat.fromBasis([yz * cy - yy * cz, yx * cz - yz * cx, yy * cx - yx * cy], [yx, yy, yz], [-cx, -cy, -cz]);
    if (flip > 0.001) q = quat.mul(q, quat.axisAngle([0, 1, 0], flip * Math.PI));
    this.follow(dt, q, rate, top);
  }

  private follow(dt: number, q: Quat, rate: number, top = 3.4) {
    rotVec(D, this.quat, q);
    const o = this.ang;
    for (let i = 0; i < 3; i++) o[i] = damp(o[i], clamp(D[i] * rate, -top, top), rate * 2.6, dt);
    spin(this.quat, o[0], o[1], o[2], dt);
  }

  step(dt: number, t: number, air: Air, f: FormationTarget, ground: number) {
    this.st += dt;
    const agl = this.pos[1] - ground, dial = Math.min(agl, this.pos[1] - air.lzAlt);
    air.mean(W, this.pos[1] - air.lzAlt);
    if (this.ramp && this.stage === 'freefall' && this.freeT < 1) {
      const k = freshAir(this.ramp, this.freeT);
      for (let i = 0; i < 3; i++) W[i] = this.slip[i] + (W[i] - this.slip[i]) * k;
    }
    const v = this.vel, d = this.airDir;
    const ax = v[0] - W[0], ay = v[1] - W[1], az = v[2] - W[2];
    const V = Math.hypot(ax, ay, az);
    this.airspeed = V;
    if (V > 0.5) set3(d, ax / V, ay / V, az / V);
    const rho = air.density(this.pos[1]);
    if (this.stage === 'landed') { this.ground(dt, ground, f); return; }
    if (this.stage === 'canopy') { this.canopyFlight(dt, t, air, rho, agl, ground); return; }
    if (this.stage === 'deploy') { this.deploy(dt, t, rho, agl); return; }

    // ---- freefall ----
    this.freeT += dt;
    const p = this.pose, r = this.r, i = this.index;
    const drag = (0.5 * rho * V * V * lerp(0.575, 0.66, p.track)) / 88 * (this.diver ? lerp(0.6, 1, smoothstep(0.3, 1.4, this.freeT)) : 1); // edge-on while going over
    const nx = -d[0] * drag, ny = -d[1] * drag - G0, nz = -d[2] * drag;
    let wx = nx, wy = ny, wz = nz;
    let face = this.heading;

    if (this.stage === 'freefall') {
      // join up: control authority grows as the airspeed does, and the last metres are flown gently
      const w = smoothstep(1.2, 6.5, this.freeT) * clamp(V / 40);
      this.slot(T, f, t);
      const ex = T[0] - this.pos[0], ey = T[1] - this.pos[1], ez = T[2] - this.pos[2];
      const e = Math.hypot(ex, ey, ez);
      const kp = 1.1, kd = 2.1;
      const cap = Math.min(1, 13 / Math.max(1, e)); // closing speed limit ≈ 7 m/s
      const bv = f.body.vel, ba = f.body.felt;
      wx = lerp(nx, kp * ex * cap + kd * (bv[0] - v[0]) + ba[0] * 0.8, w);
      wy = lerp(ny, kp * ey * cap + kd * (bv[1] - v[1]) + (ba[1] - G0) * 0.8, w);
      wz = lerp(nz, kp * ez * cap + kd * (bv[2] - v[2]) + ba[2] * 0.8, w);
      // personal space
      const px = this.pos[0] - f.body.pos[0], py = this.pos[1] - f.body.pos[1], pz = this.pos[2] - f.body.pos[2];
      const pd = Math.hypot(px, py, pz) || 1;
      if (pd < 1.7) { const k = ((9 * (1.7 - pd)) / pd) * (this.ramp ? smoothstep(0.6, 3, this.freeT) : 1); // a ramp stick leaves shoulder to shoulder
        wx += px * k; wy += py * k; wz += pz * k; }
      face = e > 25 && this.freeT > 6 ? Math.atan2(ex, -ez) / DEG : this.faceHeading(f);
      // the videographer rolls onto their back now and then for the shot from below
      const bf = i === 0 && this.freeT > 14 && e < 6 && noise1(t * 0.075, r.seed + 7) > 0.18 ? 1 : 0;
      this.backfly = damp(this.backfly, bf, 1.5, dt);
      const leave = i === 0 ? !f.flying || f.altAGL < 1050 + f.lift : !f.flying || f.altAGL < r.breakAt + f.lift;
      if (leave && this.freeT > 5) { this.go(i === 0 && f.flying ? 'track' : 'waveoff'); this.away = (f.heading + (i === 0 ? 0 : r.az * 1.45) + 360) % 360; }
      p.drive = damp(p.drive, clamp((wx * Math.sin(face * DEG) - wz * Math.cos(face * DEG)) / 5, -1, 1), 5, dt);
      p.arch = damp(p.arch, clamp(0.45 - (wy - ny) * 0.07, 0, 1), 4, dt);
      p.track = damp(p.track, e > 25 ? 0.5 : 0, 2, dt);
    } else {
      this.backfly = damp(this.backfly, 0, 3, dt);
      face = this.stage === 'waveoff' ? this.heading : this.away;
      const go = this.stage === 'track' ? smoothstep(0.3, 1.6, this.st) : 0;
      p.track = damp(p.track, go, 3, dt);
      p.drive = damp(p.drive, 0, 4, dt);
      // wave-off: arms sweep through the airflow, three big waves
      p.turn = this.stage === 'waveoff' ? 0.5 * Math.sin(this.st * 9) : damp(p.turn, 0, 5, dt);
      const hx = Math.sin(this.away * DEG), hz = -Math.cos(this.away * DEG);
      const gt = go * 23;
      wx = lerp(nx, 0.55 * (hx * gt - (v[0] - W[0])), go); wz = lerp(nz, 0.55 * (hz * gt - (v[2] - W[2])), go);
      wy = lerp(ny, 0.6 * (-47 * Math.sqrt(1.06 / rho) - v[1]), go);
      if (this.stage === 'waveoff' && this.st > 1.3) this.go('track');
      if (this.stage === 'track' && ((this.st > (i === 0 ? 2.2 : 4.2) && dial < r.openAt + f.lift) || dial < 780)) { this.go('deploy'); this.canopy.stage = 'pilotchute'; this.canopy.stageT = 0; for (let k = 0; k < 3; k++) this.canopy.pos[k] = this.pos[k]; for (let k = 0; k < 4; k++) this.canopy.quat[k] = this.quat[k]; }
    }

    // bounded control force about the natural drag
    let cx = wx - nx, cy = wy - ny, cz = wz - nz;
    const ch = Math.hypot(cx, cz), lim = 7.5 * clamp(V / 45, 0.12, 1.2);
    if (ch > lim) { cx *= lim / ch; cz *= lim / ch; }
    cy = clamp(cy, -5.2, 4.6);
    const fx = nx + cx, fy = ny + cy, fz = nz + cz;
    this.felt = Math.hypot(fx, fy + G0, fz) / G0;
    v[0] += fx * dt; v[1] += fy * dt; v[2] += fz * dt;
    for (let k = 0; k < 3; k++) this.pos[k] += v[k] * dt;

    // attitude: chest into the airflow, leaned to point the lift where the control force goes
    const turn = clamp(angDiff(face, this.heading), -130 * dt, 130 * dt);
    this.heading = (this.heading + turn * smoothstep(0.8, 3, this.freeT) + 360) % 360;
    if (this.stage === 'freefall') p.turn = damp(p.turn, clamp(turn / dt / 90, -1, 1), 5, dt);
    const lean = 0.055, sway = 0.05;
    let ox = d[0] - cx * lean + sway * noise1(t * 0.5, r.seed + 4), oy = d[1], oz = d[2] - cz * lean + sway * noise1(t * 0.45, r.seed + 5);
    const ol = Math.hypot(ox, oy, oz) || 1;
    this.aim(dt, ox / ol, oy / ol, oz / ol, this.heading, this.backfly, this.diver ? lerp(2.2, 3.4, smoothstep(2, 5, this.freeT)) : 3.4,
      this.diver ? lerp(-1, 1, smoothstep(6, 10, this.freeT)) : 1, this.diver && this.freeT < 3 ? 2.3 : 3.4);
    p.buffet = damp(p.buffet, clamp(V / 55) * (0.22 + 0.25 * p.track) + 0.3 * (1 - smoothstep(0, 5, this.freeT)), 4, dt);
    this.heart = damp(this.heart, 142, 0.1, dt);
  }

  private deploy(dt: number, t: number, rho: number, agl: number) {
    const c = this.canopy, v = this.vel, s = this.st, d = this.airDir;
    const pc = 1.1, inf = 3.0;
    this.pose.pull = s < 0.4 ? s / 0.4 : damp(this.pose.pull, 0, 4, dt);
    this.pose.track = damp(this.pose.track, 0, 5, dt);
    const drag = (0.5 * rho * this.airspeed * this.airspeed * 0.575) / 88;
    let ax = -d[0] * drag, ay = -d[1] * drag - G0, az = -d[2] * drag;
    const k = clamp((s - pc) / inf);
    const hx = Math.sin(this.heading * DEG), hz = -Math.cos(this.heading * DEG);
    if (s >= pc) {
      // speed bleeds off on a smooth opening curve; peak ≈ 3.5 g
      const e = smootherstep(0, 1, k);
      const vy = -lerp(52, 6.5, e), g = smoothstep(0, 0.25, k);
      ay = lerp(ay, clamp((vy - v[1]) * 4, -G0, 27), g);
      ax = lerp(ax, (W[0] + hx * VH * e - v[0]) * 1.4, g); az = lerp(az, (W[2] + hz * VH * e - v[2]) * 1.4, g);
    }
    this.felt = Math.hypot(ax, ay + G0, az) / G0;
    v[0] += ax * dt; v[1] += ay * dt; v[2] += az * dt;
    for (let i = 0; i < 3; i++) this.pos[i] += v[i] * dt;
    // wing: streams down-wind as a bag, then opens overhead
    const up = smoothstep(0, 0.45, k), dist = 0.4 + (CANOPY_GEOMETRY.lineLength - 0.4) * clamp(s / pc) ** 2;
    const swing = Math.sin(k * 9) * (1 - k) * 0.18;
    let ux = lerp(-d[0], hx * swing, up), uy = lerp(-d[1], 1, up), uz = lerp(-d[2], hz * swing, up);
    const l = Math.hypot(ux, uy, uz) || 1;
    ux /= l; uy /= l; uz /= l;
    set3(c.pos, this.pos[0] + ux * dist, this.pos[1] + uy * dist, this.pos[2] + uz * dist);
    c.quat = quat.look([hx - ux * (hx * ux + hz * uz), -uy * (hx * ux + hz * uz), hz - uz * (hx * ux + hz * uz)], [ux, uy, uz]);
    c.stage = s < pc * 0.6 ? 'pilotchute' : s < pc ? 'linestretch' : 'inflating';
    c.stageT = s < pc * 0.6 ? s / (pc * 0.6) : s < pc ? (s / pc - 0.6) / 0.4 : k;
    c.inflation = k <= 0 ? 0 : lerp(0.06, 1, smoothstep(0.15, 1, k));
    c.slider = smoothstep(0.55, 1, k);
    c.load = s >= pc ? Math.max(0, this.felt) : 0;
    c.airspeed = this.airspeed; c.sink = -v[1];
    if (s < pc) this.aim(dt, d[0], d[1], d[2], this.heading, 0, 5);
    else this.follow(dt, quat.hpr(this.heading, 14 * Math.sin(k * 9) * (1 - k)), 5);
    this.pose.buffet = damp(this.pose.buffet, 0.8 * (1 - k), 5, dt);
    this.heart = damp(this.heart, 158, 0.3, dt);
    if (k >= 1 || agl < 2) { this.go('canopy'); c.stage = 'open'; c.stageT = 1; c.inflation = c.slider = 1; }
  }

  private canopyFlight(dt: number, t: number, air: Air, rho: number, agl: number, ground: number) {
    const g = this.guide, c = this.canopy, v = this.vel, r = this.r;
    const k = Math.sqrt(1.15 / rho), vh0 = VH * k, vs0 = VS * k;
    if (!this.guided) {
      this.guided = true;
      air.mean(T, 120);
      g.setup(r.land[0], r.land[1], T[0], T[2], this.heading, vh0, vs0, r.turn);
    }
    const o = g.update(this.pos[0], this.pos[2], this.pos[1] - air.lzAlt - STAND_H);
    const feet = agl - STAND_H;
    const flare = smoothstep(4.6, 1.0, feet);
    const err = angDiff(o.heading, this.heading);
    // a few playful spirals up high, otherwise calm toggle turns
    const play = agl > 420 && o.stage === 'hold' ? 0.5 * noise1(t * 0.09, r.seed + 9) : 0;
    const bankT = clamp(err / 60 + play, -1, 1) * 34 * (1 - flare) * smoothstep(1.2, 4, this.st);
    this.bank = damp(this.bank, bankT, 1.5, dt);
    const vh = Math.hypot(v[0] - W[0], v[2] - W[2]);
    this.heading = (this.heading + ((G0 * Math.tan(this.bank * DEG)) / Math.max(7, vh) / DEG) * dt + 360) % 360;
    const br = Math.max(o.brake, flare);
    const wantV = vh0 * (1 - 0.28 * o.brake) * (1 - 0.72 * flare), dive = 1 + 1.3 * (1 / Math.cos(this.bank * DEG) - 1) * 2;
    const wantS = vs0 * dive * (1 - 0.15 * o.brake) * (1 - 0.8 * flare);
    const hx = Math.sin(this.heading * DEG), hz = -Math.cos(this.heading * DEG);
    const ks = flare > 0.05 ? 3.2 : 1.1;
    const ax = (W[0] + hx * wantV - v[0]) * ks, az = (W[2] + hz * wantV - v[2]) * ks, ay = (-wantS - v[1]) * ks;
    v[0] += ax * dt; v[1] += ay * dt; v[2] += az * dt;
    for (let i = 0; i < 3; i++) this.pos[i] += v[i] * dt;
    this.felt = Math.hypot(ax, ay + G0, az) / G0;
    const pitch = 9 * flare + 1.5 * noise1(t * 0.4, r.seed + 5);
    this.follow(dt, quat.hpr(this.heading, pitch, this.bank + 1.5 * noise1(t * 0.33, r.seed + 6)), 4);
    const q = quat.hpr(this.heading, pitch * 1.4, this.bank);
    rotate(T, q, 0, CANOPY_GEOMETRY.lineLength, 0);
    for (let i = 0; i < 3; i++) c.pos[i] = this.pos[i] + T[i];
    const wing = quat.mul(q, quat.axisAngle([1, 0, 0], -11.8 * DEG));
    for (let i = 0; i < 4; i++) c.quat[i] = wing[i];
    c.brakeL = damp(c.brakeL, clamp(br + Math.max(0, -this.bank / 45)), 6, dt);
    c.brakeR = damp(c.brakeR, clamp(br + Math.max(0, this.bank / 45)), 6, dt);
    c.load = this.felt; c.airspeed = Math.hypot(vh, v[1]); c.sink = -v[1]; c.glide = vh / Math.max(0.5, -v[1]);
    this.pose.buffet = damp(this.pose.buffet, 0.06, 2, dt);
    this.pose.arch = damp(this.pose.arch, 0.1, 2, dt);
    this.heart = damp(this.heart, 112, 0.03, dt);
    if (feet <= 0) {
      this.go('landed');
      c.stage = 'landed'; c.stageT = 0;
      this.pos[1] = ground + STAND_H;
      this.spreadHeading = this.heading;
      this.turn = null;
      this.walked = 0;
    }
  }

  private ground(dt: number, ground: number, f: FormationTarget) {
    const v = this.vel, c = this.canopy, t = this.st;
    // the wing first, then whoever else has made it: everybody turns to the player once the player is down
    const px = f.body.pos[0] - this.pos[0], pz = f.body.pos[2] - this.pos[2], far = Math.hypot(px, pz), near = f.down > 0 && far < 90;
    const stroll = this.index === 0 && near && f.down > 1.2 && t > 3.4 && this.walked < WALK && far > 4.6;
    let vh = Math.hypot(v[0], v[2]);
    if (!stroll) { const k = vh > 1e-3 ? Math.max(0, vh - (this.walked > 0 ? 2 : 2.8) * dt) / vh : 0; v[0] *= k; v[2] *= k; }
    if (!this.turn && near && t > 2.4 + 0.5 * this.index && vh < 0.5) this.turn = new Turn(this.heading, Math.atan2(px, -pz) / DEG, t, 120);
    if (this.turn) this.heading = this.turn.at(t);
    if (stroll && this.turn && t > this.turn.start + this.turn.time) { // the videographer comes closer for the shot
      const to = damp(vh, 1.45, 3, dt);
      v[0] = (px / far) * to; v[2] = (pz / far) * to;
      this.walked += to * dt;
    }
    vh = Math.hypot(v[0], v[2]);
    v[1] = clamp((ground + STAND_H - 0.12 * Math.sin(Math.min(1, this.st / 0.8) * Math.PI) - this.pos[1]) / dt, -9, 9);
    for (let i = 0; i < 3; i++) this.pos[i] += v[i] * dt;
    this.felt = 1;
    this.follow(dt, quat.hpr(this.heading, this.walked > 0 ? 0 : 6 * clamp(vh / 5)), 5);
    c.stageT = clamp(this.st / 4.2);
    const e = smootherstep(0.02, 0.8, c.stageT);
    const hx = Math.sin(this.spreadHeading * DEG), hz = -Math.cos(this.spreadHeading * DEG);
    const L = CANOPY_GEOMETRY.lineLength * (1 - 0.12 * e), a = (e * Math.PI) / 2;
    if (this.walked > 0) { // lying on the ground; the lines only drag it along once they are tight
      const dx = c.pos[0] - this.pos[0], dz = c.pos[2] - this.pos[2], d = Math.hypot(dx, dz), m = Math.min(1, CANOPY_GEOMETRY.lineLength / Math.max(d, 0.1));
      set3(c.pos, this.pos[0] + dx * m, c.pos[1], this.pos[2] + dz * m);
    } else set3(c.pos, this.pos[0] + hx * L * Math.sin(a), Math.max(ground + 0.25, this.pos[1] + L * Math.cos(a)), this.pos[2] + hz * L * Math.sin(a));
    const wing = quat.hpr(this.spreadHeading, -11.8 - 78 * e);
    for (let i = 0; i < 4; i++) c.quat[i] = wing[i];
    c.inflation = 1 - 0.86 * smoothstep(0.05, 0.75, c.stageT);
    c.brakeL = damp(c.brakeL, 0, 1.5, dt); c.brakeR = damp(c.brakeR, 0, 1.5, dt);
    c.load = damp(c.load, 0, 4, dt); c.airspeed = damp(c.airspeed, 0, 3, dt); c.sink = c.glide = 0;
  }
}

// The camera department. Turns SimState into a film: a storyboard for the 30 s before the exit, then playable cameras with weight.
import type { Camera, Engine } from '../engine/engine.ts';
import { clamp, damp, DEG, fbm1, headingDir, lerp, noise1, quat, smoothstep, v3, type Quat, type V3 } from '../engine/math.ts';
import { AIRCRAFT_GEOMETRY } from '../sim/geometry.ts';
import type { SimState } from '../sim/types.ts';
import { storyboard, titleShot, VISTA, type Frame, type Shot, type ShotCtx } from './storyboard.ts';
import type { SiteDef } from '../sites/types.ts';

export type View = 'chase' | 'helmet' | 'flyer' | 'cinema';
export const VIEWS: View[] = ['chase', 'helmet', 'flyer'];

const mix = (a: V3, b: V3, t: number) => v3.lerp(a, b, t);

/** Second-order follower: position with velocity carry so the camera has mass. */
class Spring3 { x: V3 = [0, 0, 0]; v: V3 = [0, 0, 0]; ready = false; to(t: V3, tv: V3, w: number, z: number, dt: number) { if (!this.ready) { this.x = v3.copy(t); this.v = v3.copy(tv); this.ready = true; return this.x; } const n = Math.max(1, Math.ceil(dt * 120)); const h = dt / n; for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { const a = w * w * (t[k] - (dt - (i + 1) * h) * tv[k] - this.x[k]) + 2 * z * w * (tv[k] - this.v[k]); this.v[k] += a * h; this.x[k] += this.v[k] * h; } return this.x; } }

export class Director {
  view: View = 'chase'; shake = 1; /** true while a storyboard shot is running */ scripted = true; shotName = ''; /** current framing, for audio and module visibility */ firstPerson = false; insideAircraft = false; hideHead = false; letterbox = 0;
  private shots: Shot[]; private shot = -1; private sp = new Spring3(); private q: Quat = [0, 0, 0, 1]; private yaw = 0; private pitch = 0; private fov = 60 * DEG; private lastView: View | '' = ''; private time = 0; private off: V3 = [0, 0, 0]; private orbit = 0; private lastPhase = ''; private cineT = 0; private cineK = -1; private land = 0; private kick = 0; private side = 0;
  /** exact eye position of a person once the cast is loaded */ eyes: ((i: number) => V3) | null = null;
  constructor(private e: Engine, private site: SiteDef, private ground: (x: number, z: number) => number) { const G = AIRCRAFT_GEOMETRY[site.aircraft]; this.shots = storyboard(site, G.door, G.doorSize[1], G.span); }
  private eye(s: SimState, i: number): V3 { if (this.eyes) return this.eyes(i); const p = i ? s.buddies[i - 1] ?? s.player : s.player; return v3.add(p.pos, quat.rotate(p.quat, [0, 0.7, -0.1])); }
  /** Replay editing: cuts between angles on its own. `land` = where the jump will end, for the camera on the ground. */
  cinema: { on: boolean; land: V3 | null; landT: number } = { on: false, land: null, landT: 1e9 };
  reset() { this.cutAt = -1e9; this.cineName = ''; this.shot = -1; this.sp = new Spring3(); this.lastView = ''; this.lastPhase = ''; this.land = 0; this.cineK = -1; this.kick = 0; }
  /** Player pressed the camera key. */
  next() { const i = VIEWS.indexOf(this.view); this.view = VIEWS[(i + 1) % VIEWS.length]; return this.view; }
  /** Desired simulation speed for the moment (slow motion on the exit, the opening and the touchdown). */
  timeScale(s: SimState): number {
    if (s.phase === 'exit' && this.scripted) return lerp(0.42, 1, smoothstep(0.9, 2.7, s.t)); if (s.phase === 'landed') return lerp(0.4, 1, smoothstep(0.25, 1.4, s.phaseT)); return 1;
  }

  update(s: SimState, dtReal: number, look: { yaw: number; pitch: number }) {
    const cam = this.e.camera; this.time += dtReal; const a = s.aircraft; const ac = (p: V3): V3 => v3.add(a.pos, quat.rotate(a.quat, p)); const c: ShotCtx = { s, site: this.site, u: 0, t: s.t, time: this.time, ac, acDir: (d) => quat.rotate(a.quat, d), eyes: (i) => this.eye(s, i), ground: this.ground };
    for (const e of s.events) { if (e.type === 'openingshock') this.kick = 1; if (e.type === 'touchdown') this.kick = 0.7; } this.kick = damp(this.kick, 0, 2.6, dtReal);
    let f: Frame | null = null; const k = this.shots.findIndex((x) => s.t >= x.from && s.t < x.to); this.scripted = k >= 0 && (s.phase === 'aircraft' || s.phase === 'exit' || s.phase === 'menu');
    if (s.phase === 'menu') { this.scripted = true; f = titleShot(c); if (this.shot !== -2) { this.shot = -2; this.e.cutTo(); } }
    else if (this.scripted) { const sh = this.shots[k]; if (k !== this.shot) { this.shot = k; this.shotName = sh.name; this.e.cutTo(); } c.u = clamp((s.t - sh.from) / (sh.to - sh.from)); f = sh.fn(c); this.lastView = ''; this.sp.ready = false; }
    if (f) { this.applyShot(f, cam, s, dtReal); this.letterbox = damp(this.letterbox, 0.105, 4, dtReal); return; }
    this.letterbox = damp(this.letterbox, 0, 1.6, dtReal); this.shotName = this.view; this.insideAircraft = false; if (this.shot >= 0 || this.shot === -2) { this.shot = -1; this.e.cutTo(); }
    if (s.phase !== this.lastPhase) { this.lastPhase = s.phase; if (s.phase === 'landed') this.orbit = 0; }
    if (this.cinema.on) { this.film(s, cam, dtReal); return; }
    if (s.phase === 'landed' && s.phaseT > 0.12 && this.view !== 'helmet') { this.landed(s, cam, dtReal, look); return; }
    if (this.view === 'helmet') this.helmet(s, cam, dtReal, look); else if (this.view === 'flyer' && (s.phase === 'freefall' || s.phase === 'exit') && s.buddies[0]) this.flyer(s, cam, dtReal); else this.chase(s, cam, dtReal, look);
  }

  private applyShot(f: Frame, cam: Camera, s: SimState, dt: number) {
    let q = f.quat ?? quat.look(v3.sub(f.target!, f.pos), f.up ?? [0, 1, 0]); q = this.shaken(q, (f.shake ?? 0.3) * this.shake, s, 1); cam.pos = f.pos; cam.quat = q; cam.fovY = f.fov * DEG; cam.aperture = f.aperture ?? 0; cam.focus = damp(cam.focus, f.focus ?? 10, this.e.cut ? 1e9 : 6, dt); cam.ev = f.ev ?? 0; cam.near = f.inside || f.hideHead ? 0.04 : 0.1; cam.shutter = 0.5;
    this.firstPerson = !!f.hideHead; this.hideHead = !!f.hideHead; this.insideAircraft = !!f.inside; this.q = q; this.fov = cam.fovY;
  }
  /** Hand-held noise + aerodynamic buffet, in radians, layered so it never looks like a sine. */
  private shaken(q: Quat, amt: number, s: SimState, scripted: number): Quat {
    const t = this.time; const v = clamp((s.player.airspeed - 25) / 40); const buffet = scripted ? 0 : v * 0.5; const lo = 0.0055 * amt, hi = 0.0011 * amt * (1 + buffet * 2) + this.kick * 0.012;
    const x = lo * fbm1(t * 0.9, 11) + hi * noise1(t * 17, 12) + hi * 0.6 * noise1(t * 31, 13), y = lo * fbm1(t * 0.8, 21) + hi * noise1(t * 15, 22) + hi * 0.6 * noise1(t * 29, 23), z = lo * 0.7 * fbm1(t * 0.6, 31) + hi * 0.8 * noise1(t * 13, 32);
    return quat.mul(q, quat.mul(quat.axisAngle([1, 0, 0], x), quat.mul(quat.axisAngle([0, 1, 0], y), quat.axisAngle([0, 0, 1], z))));
  }

  /** Which way the camera looks in the last picture, as a turn from the final approach (radians): toward the best view, but never along the approach, where the canopy comes down. */
  private finale(approach: number): number { let d = (VISTA[this.site.id] ?? 0) * DEG - approach; d -= Math.round(d / (2 * Math.PI)) * 2 * Math.PI; return Math.abs(d) < 0.95 ? (d < 0 ? -0.95 : 0.95) : clamp(d, -1.9, 1.9); }
  private chase(s: SimState, cam: Camera, dt: number, look: { yaw: number; pitch: number }) {
    const p = s.player; const canopy = s.phase === 'canopy' || s.phase === 'landed'; const deploying = s.phase === 'deploy'; const open = smoothstep(0.1, 1.35, s.phaseT); const first = this.lastView !== 'chase'; const agl = p.altAGL; const hv = Math.hypot(p.vel[0], p.vel[2]);
    // travel direction: body heading in freefall, wing heading from the pull on (with twisted lines the body turns below the wing, twice round at times)
    const wing = quat.rotate(s.canopy.quat, [0, 0, -1]); const hd = canopy || deploying ? Math.atan2(wing[0], -wing[2]) : p.heading * DEG; if (first) { this.yaw = hd; this.pitch = 0; }
    let dy = hd - this.yaw; dy -= Math.round(dy / (2 * Math.PI)) * 2 * Math.PI; this.yaw += dy * (1 - Math.exp(-(canopy ? 2.0 : 2.6) * dt)); const low = canopy ? smoothstep(45, 6, agl) : 0; const yaw = this.yaw + look.yaw + (canopy ? Math.sign(this.finale(hd)) * 0.5 * smoothstep(16, 2, agl) : 0);
    const dist = canopy ? lerp(11.4, 6.2, low) : deploying ? lerp(4.3, 11.4, open) : lerp(4.1, 3.7, clamp((p.airspeed - 56) / 22)); const elev = clamp((canopy ? lerp(13, 5, low) : deploying ? lerp(30, 11, open) : lerp(30, 21, clamp((p.airspeed - 56) / 22))) * DEG + look.pitch * -1, -20 * DEG, 85 * DEG);
    const back: V3 = v3.scale([Math.sin(yaw), 0, -Math.cos(yaw)], -Math.cos(elev)); const want = v3.add(p.pos, v3.add(v3.scale([back[0], Math.sin(elev), back[2]], dist), [0, canopy ? lerp(1.6, 0.4, low) : 0.2, 0]));
    const pos = v3.copy(this.sp.to(want, p.vel, canopy ? 4.2 : 5.2, 0.92, dt)); if (first) { this.sp.ready = false; this.sp.to(want, p.vel, 5, 1, dt); } const g = this.ground(pos[0], pos[2]) + 0.5; if (pos[1] < g) { pos[1] = g; this.sp.x[1] = g; }
    // aim past the jumper so the world, not the backpack, fills the frame
    const fwd: V3 = [Math.sin(yaw), 0, -Math.cos(yaw)]; const aim = canopy ? v3.add(p.pos, v3.add(v3.scale(fwd, lerp(9, 2.2, low)), [0, lerp(1.6, 0.3, low), 0])) : v3.add(p.pos, v3.add(v3.scale(fwd, 1.9), [0, deploying ? lerp(-0.2, 2.7, open) : -0.5, 0]));
    const q = quat.look(v3.sub(aim, pos)); this.q = first ? q : quat.damp(this.q, q, canopy ? 7 : 9, dt); const roll = canopy ? clamp(quat.rotate(s.canopy.quat, [1, 0, 0])[1] * -0.22, -0.2, 0.2) : 0; const out = quat.mul(this.q, quat.axisAngle([0, 0, 1], roll));
    cam.pos = pos; cam.quat = this.shaken(out, 0.55 * this.shake * (canopy ? 0.5 : 1), s, 0); const fv = (canopy ? lerp(66, 58, low) : 70 + 12 * clamp((p.airspeed - 50) / 28)) * DEG; this.fov = first ? fv : damp(this.fov, fv, 2.5, dt); cam.fovY = this.fov; cam.aperture = 0; cam.ev = 0; cam.near = 0.1; cam.shutter = 0.5; cam.focus = dist; this.firstPerson = false; this.hideHead = false; this.lastView = 'chase';
  }

  private helmet(s: SimState, cam: Camera, dt: number, look: { yaw: number; pitch: number }) {
    const p = s.player; const first = this.lastView !== 'helmet'; const eye = v3.add(this.eye(s, 0), quat.rotate(p.quat, [0, 0.02, -0.03])); const canopy = s.phase === 'canopy' || s.phase === 'landed'; const free = s.phase === 'freefall' || s.phase === 'exit' || s.phase === 'deploy';
    // the head stabilises what the body does: follow its heading, filter its pitch and roll
    const bodyUp = quat.rotate(p.quat, [0, 1, 0]), chest = quat.rotate(p.quat, [0, 0, -1]); const face = free ? v3.norm(v3.add(v3.scale(bodyUp, 0.80), v3.scale(chest, 0.62))) : chest; const h = Math.atan2(face[0], -face[2]), pi = Math.asin(clamp(face[1], -1, 1));
    if (first) { this.yaw = h; this.pitch = pi; } let dy = h - this.yaw; dy -= Math.round(dy / (2 * Math.PI)) * 2 * Math.PI; this.yaw += dy * (1 - Math.exp(-7 * dt)); this.pitch = damp(this.pitch, clamp(pi, -1.35, 1.1) + (canopy ? -0.16 : 0), 6, dt);
    const right = quat.rotate(p.quat, [1, 0, 0]); const roll = clamp(right[1], -0.8, 0.8) * 0.55;
    const T = s.phase === 'deploy' ? s.phaseT : s.phase === 'canopy' ? s.phaseT + 5 : 0; const check = 0.62 * smoothstep(0.7, 1.4, T) * (1 - smoothstep(5.2, 6.6, T)); const q = quat.mul(quat.mul(quat.axisAngle([0, 1, 0], -(this.yaw + look.yaw)), quat.axisAngle([1, 0, 0], clamp(this.pitch + check + look.pitch, -1.5, 1.5))), quat.axisAngle([0, 0, 1], roll)); this.q = first ? q : quat.damp(this.q, q, 22, dt);
    cam.pos = eye; cam.quat = this.shaken(this.q, (free ? 1.0 : 0.35) * this.shake, s, 0); cam.fovY = this.fov = damp(first ? 78 * DEG : this.fov, (free ? 82 : 74) * DEG, 3, dt); cam.near = 0.035; cam.aperture = 0; cam.ev = 0; cam.shutter = 0.5; this.firstPerson = true; this.hideHead = true; this.lastView = 'helmet';
  }

  /** What the videographer's helmet camera sees. */
  private flyer(s: SimState, cam: Camera, dt: number) {
    const b = s.buddies[0], p = s.player; const first = this.lastView !== 'flyer'; const eye = v3.add(this.eye(s, 1), quat.rotate(b.quat, [0, 0.14, -0.1])); const q = quat.look(v3.sub(v3.add(p.pos, [0, 0.05, 0]), eye)); this.q = first ? q : quat.damp(this.q, q, 10, dt); cam.pos = eye; cam.quat = this.shaken(this.q, 0.9 * this.shake, s, 0); cam.fovY = 62 * DEG; cam.near = 0.25; cam.aperture = 0; cam.ev = 0; cam.shutter = 0.5; this.firstPerson = false; this.hideHead = false; this.lastView = 'flyer';
  }

  private cutAt = -1e9; private cineName = ''; private seq = 0; private hold: { pos: V3; vel: V3; t: number } | null = null;
  /** One take per beat of the jump; every take moves. Positions are relative to the jumper unless the shot is anchored to the ground. */
  private film(s: SimState, cam: Camera, dt: number) {
    const p = s.player, t = s.t; const sun = this.e.sunDir; const toLand = this.cinema.landT - t; const h = headingDir(p.heading); const r: V3 = [-h[2], 0, h[0]];
    let want = this.cineName; const age = t - this.cutAt; const free = s.phase === 'freefall' || s.phase === 'exit'; const order = free ? ['front', 'under', 'above', 'orbit', 'far', 'helmet'] : ['trail', 'spotter', 'lookup', 'wingorbit', 'high'];
    if (s.phase === 'deploy') want = 'opening'; else if (this.cinema.land && toLand < 9.5) want = 'touchdown'; else if (!order.includes(want) || age > (free ? 6.2 : 11)) { this.seq = order.includes(want) ? (order.indexOf(want) + 1) % order.length : 0; want = order[this.seq]; }
    if (want !== this.cineName) { this.cineName = want; this.cutAt = t; this.e.cutTo(); this.hold = { pos: v3.copy(p.pos), vel: v3.copy(p.vel), t }; this.shotName = want; } const a = t - this.cutAt; const H = this.hold!;
    const f = (pos: V3, target: V3, fov: number, up: V3 = [0, 1, 0], ap = 0): Frame => ({ pos, target, up, fov, aperture: ap, focus: v3.dist(pos, target), shake: 0.35 }); let fr: Frame;
    switch (want) {
      case 'front': fr = f(v3.add(p.pos, v3.add(v3.scale(h, lerp(3.6, 2.7, clamp(a / 6))), v3.add(v3.scale(r, lerp(-1.4, 1.1, a / 6)), [0, 1.15, 0]))), v3.add(p.pos, [0, -0.1, 0]), 52); break;
      case 'under': fr = f(v3.add(p.pos, v3.add(v3.scale([sun[0], 0, sun[2]], -2.6), [0, lerp(-4.4, -3.4, a / 6), 0])), v3.add(p.pos, v3.scale([sun[0], 0.4, sun[2]], 0.7)), 58, v3.norm([sun[0], 0.2, sun[2]])); break;
      case 'above': fr = f(v3.add(p.pos, v3.add(v3.scale(h, lerp(-3, -1.2, a / 6)), [0, lerp(9, 13, a / 6), 0])), p.pos, 56, h); break;
      case 'orbit': { const an = p.heading * DEG + 2.4 + a * 0.42; fr = f(v3.add(p.pos, [Math.sin(an) * 4.1, 0.9 + 0.5 * Math.sin(a * 0.5), -Math.cos(an) * 4.1]), p.pos, 50); break; }
      case 'far': fr = f(v3.add(p.pos, v3.add(v3.scale(r, 74), v3.add(v3.scale(h, 20 - a * 3), [0, 26, 0]))), p.pos, 9.5); break;
      case 'opening': { const k = t - H.t; const fall: V3 = [H.pos[0] + H.vel[0] * k, H.pos[1] + H.vel[1] * k + 0.5 * 6.5 * Math.max(0, k - 0.9) ** 2, H.pos[2] + H.vel[2] * k]; const c = v3.add(fall, v3.add(v3.scale(r, 7.5), v3.scale(h, 3.5))); const m = smoothstep(3.0, 5.5, k); fr = f(mix(c, v3.add(p.pos, v3.add(v3.scale(r, 15), v3.scale(h, 6))), m), v3.add(p.pos, [0, 1.6 * smoothstep(0.6, 2, k), 0]), lerp(56, 48, m)); break; }
      case 'trail': fr = f(v3.add(p.pos, v3.add(v3.scale(quat.rotate(s.canopy.quat, [0, 0, 1]), 17), [0, 5.5, 0])), v3.add(p.pos, [0, 2.2, 0]), 58); break;
      case 'wingorbit': { const an = 0.8 + a * 0.16; fr = f(v3.add(p.pos, [Math.sin(an) * 14, 3.2, -Math.cos(an) * 14]), v3.add(p.pos, [0, 2.3, 0]), 50); break; }
      case 'lookup': fr = { pos: v3.add(this.eye(s, 0), quat.rotate(p.quat, [0, 0.03, -0.03])), target: v3.add(s.canopy.pos, v3.scale(quat.rotate(s.canopy.quat, [0, 0, -1]), 0.8)), up: quat.rotate(p.quat, [0, 0, 1]), fov: 74, shake: 0.4, hideHead: true }; break;
      case 'high': fr = f(v3.add(p.pos, v3.add(v3.scale(r, 10), [0, 22, 0])), v3.add(p.pos, [0, -8, 0]), 54, h); break;
      case 'helmet': this.helmet(s, cam, dt, { yaw: 0, pitch: 0 }); return;
      default: { // spotter / touchdown: a person with a long lens standing by the target
        const L = this.cinema.land ?? [0, 0, 0]; const w = headingDir((this.site.wind[0]?.from ?? 0) + (want === 'touchdown' ? 38 : 80)); const base: V3 = [L[0] + w[0] * (want === 'touchdown' ? 11 : 40), 0, L[2] + w[2] * (want === 'touchdown' ? 11 : 40)]; base[1] = this.ground(base[0], base[2]) + 1.55; const d = v3.dist(base, p.pos);
        fr = f(base, v3.add(p.pos, [0, d > 25 ? 1.8 : 0.4 + 1.4 * clamp((d - 8) / 17), 0]), clamp((2 * Math.atan((want === 'touchdown' ? 5.2 : 7.5) / d)) / DEG, 3, 52)); }
    }
    this.applyShot(fr, cam, s, dt); this.insideAircraft = false;
  }

  /** The last picture: round to the side of the best view, clear of the canopy that comes down behind the jumper. */
  private landed(s: SimState, cam: Camera, dt: number, look: { yaw: number; pitch: number }) {
    const p = s.player; const turn = (x: number) => x - Math.round(x / (2 * Math.PI)) * 2 * Math.PI;
    if (this.lastView !== 'cinema') { // angle = where the camera stands, seen from the jumper, 0 = south of them; it looks the other way
      this.lastView = 'cinema'; this.orbit = Math.atan2(cam.pos[0] - p.pos[0], cam.pos[2] - p.pos[2]); this.off = v3.sub(cam.pos, p.pos); const wing = quat.rotate(s.canopy.quat, [0, 0, -1]), hd = s.phaseT < 1 ? Math.atan2(wing[0], -wing[2]) : p.heading * DEG; this.side = -(hd + this.finale(hd));
    }
    const T = s.phaseT; const goal = this.side + 0.12 * Math.sin(this.time * 0.09) - 0.05 * clamp((T - 4) / 20) * Math.sign(turn(this.side - this.orbit) || 1); this.orbit += turn(goal - this.orbit) * (1 - Math.exp(-dt * 2.6 * (0.35 + 0.65 * smoothstep(0, 0.7, T)) * smoothstep(9, 5, T * 1.2 + 0.5)) ); if (T > 3.5) this.orbit += turn(goal - this.orbit) * (1 - Math.exp(-dt * 0.9));
    const r = lerp(6.4, 5.4, smoothstep(1, 5, T)), a = this.orbit + look.yaw; const want: V3 = [Math.sin(a) * r, lerp(1.9, 0.42, smoothstep(0.8, 4.2, T)) + look.pitch * -2, Math.cos(a) * r]; this.off = v3.damp(this.off, want, 5, dt); const h = Math.hypot(this.off[0], this.off[2]); if (h < 4.6) { this.off[0] *= 4.6 / h; this.off[2] *= 4.6 / h; } // round them, not through them
    const pos = v3.add(p.pos, this.off); const g = this.ground(pos[0], pos[2]) + 0.45; if (pos[1] < g) pos[1] = g;
    const q = quat.look(v3.sub(v3.add(p.pos, [0, lerp(0.38, 0.86, smoothstep(0.8, 4.2, T)), 0]), pos)); this.q = quat.damp(this.q, q, 7, dt); cam.pos = pos; cam.quat = this.shaken(this.q, 0.35 * this.shake, s, 1); cam.fovY = this.fov = damp(this.fov, 46 * DEG, 1.2, dt); cam.aperture = 4; cam.focus = damp(cam.focus, v3.dist(pos, p.pos), 5, dt); cam.near = 0.1; this.firstPerson = false; this.hideHead = false;
  }
}

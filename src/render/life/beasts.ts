// Camels and horses: every hoof stays planted while it carries weight. Camels pace (both legs of one side swing together), horses trot (diagonal pairs);
// kneeling camels rest on folded legs. Positions are pure functions of time on closed tracks, so strings, riders, ropes and carriages never drift apart.
import { noise1, rng, type V3 } from '../../engine/math.ts';
import type { Kit } from './kit.ts';
import { Actor, arc, attach, limb, mulTo, setEuler } from './skin.ts';

const TAU = Math.PI * 2, T = new Float32Array(16); const ss = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); }; const frac = (x: number) => x - Math.floor(x);

/** Closed course through way points (Catmull-Rom, resampled to even steps). */
export class Track {
  readonly len: number; private n: number; private p: Float64Array;
  /** road: way points are the bends of a mapped road, straight in between; otherwise a free curve through them */
  constructor(W: [number, number][], road = false, step = 0.5) {
    if (road) { let P: [number, number][] = []; W.forEach((a, i) => { const b = W[(i + 1) % W.length], m = Math.max(1, Math.round(Math.hypot(b[0] - a[0], b[1] - a[1]) / 2)); for (let k = 0; k < m; k++) P.push([a[0] + ((b[0] - a[0]) * k) / m, a[1] + ((b[1] - a[1]) * k) / m]); }); for (let q = 0; q < 4; q++) P = P.map((p, i) => { const a = P[(i + P.length - 1) % P.length], b = P[(i + 1) % P.length]; return [(a[0] + 2 * p[0] + b[0]) / 4, (a[1] + 2 * p[1] + b[1]) / 4]; }); W = P; }
    const raw: number[] = []; const n = W.length; for (let i = 0; i < n; i++) { const a = W[(i + n - 1) % n], b = W[i], c = W[(i + 1) % n], d = W[(i + 2) % n]; const m = Math.max(road ? 3 : 8, Math.ceil(Math.hypot(c[0] - b[0], c[1] - b[1]))); for (let k = 0; k < m; k++) { const t = k / m; for (const q of [0, 1] as const) raw.push(0.5 * (2 * b[q] + (c[q] - a[q]) * t + (2 * a[q] - 5 * b[q] + 4 * c[q] - d[q]) * t * t + (3 * b[q] - a[q] - 3 * c[q] + d[q]) * t * t * t)); } }
    const m = raw.length / 2; const s = [0]; for (let i = 0; i < m; i++) { const j = (i + 1) % m; s.push(s[i] + Math.hypot(raw[j * 2] - raw[i * 2], raw[j * 2 + 1] - raw[i * 2 + 1])); } this.len = s[m]; this.n = Math.round(this.len / step); this.p = new Float64Array(this.n * 2); let k = 0; for (let i = 0; i < this.n; i++) { const w = (i / this.n) * this.len; while (s[k + 1] < w) k++; const f = (w - s[k]) / (s[k + 1] - s[k] || 1), j = (k + 1) % m; this.p[i * 2] = raw[k * 2] + (raw[j * 2] - raw[k * 2]) * f; this.p[i * 2 + 1] = raw[k * 2 + 1] + (raw[j * 2 + 1] - raw[k * 2 + 1]) * f; } }
  /** x, z and heading (compass, radians) */
  at(s: number, o: V3) { const u = frac(s / this.len) * this.n, i = Math.floor(u), f = u - i, n = this.n, P = this.p; const g = (k: number, q: number) => P[(((k % n) + n) % n) * 2 + q]; const px = (d: number, q: number) => g(i + d, q) + (g(i + d + 1, q) - g(i + d, q)) * f; o[0] = px(0, 0); o[2] = px(0, 1); o[1] = Math.atan2(px(2, 0) - px(-2, 0), -(px(2, 1) - px(-2, 1))); }
}

interface Gait { stride: number; /** share of the cycle on the ground */ st: number; /** left hind, left fore, right hind, right fore */ ph: [number, number, number, number]; heave: number; roll: number; sway: number; pitch: number; up: [front: number, hind: number]; /** shoulder blade travel */ blade: number; low: number }
const GAIT: Record<'camel' | 'horse', Gait> = { camel: { stride: 1.78, st: 0.63, ph: [0, 0.9, 0.5, 0.4], heave: 0.028, roll: 0.034, sway: 0.045, pitch: 0.024, up: [0.21, 0.15], blade: 0.3, low: 0.035 }, horse: { stride: 2.05, st: 0.41, ph: [0.5, 0, 0, 0.5], heave: 0.04, roll: 0.008, sway: 0.006, pitch: 0.012, up: [0.24, 0.19], blade: 0.4, low: 0.03 } };
/** One animal's state, shared by its body, rider, rope and shadow. */
export interface Mount { kind: 'camel' | 'horse'; pos: V3; yaw: number; slope: number; phase: number; act: 'go' | 'stand' | 'lie'; seed: number; scale: number; /** world point the lead rope runs to */ lead: V3 | null; body: { x: number; y: number; roll: number; pitch: number }; feet: Float32Array }
const newMount = (kind: Mount['kind'], act: Mount['act'], seed: number): Mount => ({ kind, act, pos: [0, 0, 0], yaw: 0, slope: 0, phase: 0, seed, scale: 0.95 + 0.1 * rng(seed * 77 + 1)(), lead: null, body: { x: 0, y: 0, roll: 0, pitch: 0 }, feet: new Float32Array(4) });
const foot = { f: 0, y: 0, pitch: 0, fold: 0 };
const leg = (p: number, G: Gait, lift: number, go: boolean) => { if (!go) { foot.f = foot.y = foot.pitch = foot.fold = 0; return; } p = frac(p); const S = G.stride * G.st; if (p < G.st) { const k = p / G.st, h = ss(0.72, 1, k); foot.f = S * (0.5 - k); foot.y = 0.085 * h; foot.pitch = -0.55 * h + 0.12 * (1 - ss(0, 0.1, k)); foot.fold = 0; } else { const u = (p - G.st) / (1 - G.st), e = u * u * (3 - 2 * u), a = Math.sin(Math.PI * Math.pow(u, 0.8)); foot.f = S * (e - 0.5); foot.y = 0.085 * (1 - u) * (1 - u) + lift * a; foot.pitch = -0.55 * (1 - ss(0, 0.8, u)) - 0.75 * a * (1 - u) + 0.12 * ss(0.75, 1, u); foot.fold = a; } };
const joint = (a: Actor, j: number, p: number, y: number, x: number, z: number) => { setEuler(T, 0, y, x, z); mulTo(a.q, j * 4, a.q, p * 4, T, 0); attach(a, j, p); };
const swing = (a: Actor, j: number, c: number, dx: number, dy: number, dz: number) => { const r = a.rest, x = a.x, l = Math.hypot(r[c * 3] - r[j * 3], r[c * 3 + 1] - r[j * 3 + 1], r[c * 3 + 2] - r[j * 3 + 2]) / Math.hypot(dx, dy, dz); arc(a.q, j * 4, r[c * 3] - r[j * 3], r[c * 3 + 1] - r[j * 3 + 1], r[c * 3 + 2] - r[j * 3 + 2], dx, dy, dz); x[c * 3] = x[j * 3] + dx * l; x[c * 3 + 1] = x[j * 3 + 1] + dy * l; x[c * 3 + 2] = x[j * 3 + 2] + dz * l; };
/** fore F, F+1, F+2 and hind H … H+3 joints of one side on their planted or swinging hooves */
function walkLegs(a: Actor, m: Mount, G: Gait, F: number, H: number, sd: number) {
  const r = a.rest, x = a.x, go = m.act === 'go', o = sd < 0 ? 0 : 2; const pit = m.slope;
  leg(m.phase + G.ph[o + 1], G, G.up[0], go); attach(a, F, 0); x[F * 3 + 2] -= foot.f * G.blade; limb(a, F, F + 1, F + 2, r[F * 3 + 6] * 0.9, r[F * 3 + 7] + foot.y + m.feet[o + 1], r[F * 3 + 8] - foot.f, sd * 0.04, 0, -1); setEuler(a.q, F * 4 + 8, 0, foot.pitch + pit, 0);
  leg(m.phase + G.ph[o], G, G.up[1], go); attach(a, H, 0); const fx = r[H * 3 + 9] * 0.9, fy = r[H * 3 + 10] + foot.y + m.feet[o], fz = r[H * 3 + 11] - foot.f; const th = Math.atan2(foot.f, 1.4) * 0.8 - foot.fold * 0.62 + Math.min(0, foot.pitch) * 0.3, c = Math.cos(th), s = Math.sin(th), uy = r[H * 3 + 7] - r[H * 3 + 10], uz = r[H * 3 + 8] - r[H * 3 + 11];
  limb(a, H, H + 1, H + 2, fx, fy + uy * c - uz * s, fz + uy * s + uz * c, sd * 0.12, 0, -1); swing(a, H + 2, H + 3, fx - x[H * 3 + 6], fy - x[H * 3 + 7], fz - x[H * 3 + 8]); setEuler(a.q, H * 4 + 12, 0, foot.pitch + pit, 0);
}
const restOf = (kit: Kit, n: string) => Float32Array.from((kit.head.rest as Record<string, number[][]>)[n].flat());

const LOW = 1.215, SEAT: V3 = [0, 2.06, -0.03];
export function camel(kit: Kit, m: Mount, layer: number, look: () => V3 | null): Actor {
  const G = GAIT.camel, R = rng(m.seed * 313 + 7), ph = R() * 90; let ly = 0, lp = 0; const B = m.body, side = R() < 0.5 ? -1 : 1;
  const a = new Actor(kit, kit.mesh('camel'), restOf(kit, 'camel'), 24, layer, (a, t, dt) => {
    const q = a.q, x = a.x, r = a.rest, go = m.act === 'go' ? 1 : 0, lie = m.act === 'lie'; const w = TAU * m.phase, u = t * 0.8 + ph; a.pos[0] = m.pos[0]; a.pos[1] = m.pos[1]; a.pos[2] = m.pos[2]; a.yaw = m.yaw;
    setEuler(q, 0, go * 0.02 * Math.sin(w), B.pitch, B.roll); x[0] = B.x; x[1] = r[1] + B.y; x[2] = r[2];
    if (!lie) { walkLegs(a, m, G, 6, 12, -1); walkLegs(a, m, G, 9, 16, 1); }
    else for (const sd of [-1, 1]) { // folded under: forearms forward, cannons back beneath them; hind shanks lie along the ground beside the belly
      const F = sd < 0 ? 6 : 9, H = sd < 0 ? 12 : 16; attach(a, F, 0); swing(a, F, F + 1, sd * 0.05, -0.1, -1); swing(a, F + 1, F + 2, -sd * 0.1, -0.03, 1); setEuler(q, F * 4 + 8, 0, -1.5, 0); attach(a, H, 0); swing(a, H, H + 1, sd * 0.34, -0.42, -0.86); swing(a, H + 1, H + 2, -sd * 0.06, -0.08, 1); swing(a, H + 2, H + 3, sd * 0.1, -0.05, -1); setEuler(q, H * 4 + 12, 0, 1.15, 0); }
    // neck and head: the long neck reaches forward and back twice per stride, the head stays level; at rest slow looks around and at the jumper
    let wy = (go ? 0.10 : 0.75) * noise1(u * 0.10, 3), wp = 0.05 * noise1(u * 0.13, 4); const p = look(); if (p && !go && noise1(u * 0.05, 8) > -0.3) { const dx = p[0] - a.pos[0], dz = p[2] - a.pos[2]; let d = Math.atan2(dx, -dz) - m.yaw; d = Math.atan2(Math.sin(d), Math.cos(d)); if (Math.abs(d) < 2) { wy = -Math.max(-1.3, Math.min(1.3, d)); wp = Math.min(0.45, 0.6 * Math.atan2(p[1] - a.pos[1] - 1.5, Math.hypot(dx, dz))); } } const k = 1 - Math.exp(-dt * 1.3); ly += (wy - ly) * k; lp += (wp - lp) * k;
    const nod = go * Math.sin(2 * w + 0.7), n1 = -0.05 * go + 0.055 * nod - B.pitch * 0.7 + (lie ? 0.07 : 0) + lp * 0.15, n2 = 0.02 - 0.035 * nod + lp * 0.1, n3 = 0.03 * nod + lp * 0.2; const cud = go ? 0.012 * Math.sin(w) : 0.03 * Math.sin(u * 5.4) * Math.max(0, noise1(u * 0.12, 12) + 0.35);
    joint(a, 1, 0, ly * 0.22, n1, -B.roll * 0.4); joint(a, 2, 1, ly * 0.26 + go * 0.03 * Math.sin(w + 1), n2, -B.roll * 0.4); joint(a, 3, 2, ly * 0.26, n3, 0); joint(a, 4, 3, ly * 0.26, lp * 0.45 - (n1 + n2 + n3 - lp * 0.45) * 0.85 - go * 0.04, cud); { const chew = go ? 0 : Math.max(0, noise1(u * 0.12, 12) + 0.35); joint(a, 23, 4, 0.10 * chew * Math.sin(u * 5.4), 0.60 - 0.13 * chew * (0.5 - 0.5 * Math.cos(u * 5.4)), 0); }
    joint(a, 5, 0, 0.2 * Math.sin(u * 2.1) * Math.max(0.15, noise1(u * 0.3, 6)), 0, 0.3 * Math.sin(u * 2.1 + 1) * Math.max(0.15, noise1(u * 0.3, 6)));
    for (const sd of [-1, 1]) { const j = sd < 0 ? 21 : 22; attach(a, j, 0); if (lie) setEuler(q, j * 4, 0, 0.12, sd * 1.32); else setEuler(q, j * 4, 0, go * 0.13 * Math.sin(2 * w - 0.6), sd * 0.03 + go * 0.10 * Math.sin(w - 0.9) + 0.02 * noise1(u * 0.7, 9)); }
    attach(a, 20, 4); let dx = 0, dy = -1, dz = 0; if (m.lead) { const c = Math.cos(m.yaw), s = Math.sin(m.yaw), gx = m.lead[0] - a.pos[0], gz = m.lead[2] - a.pos[2]; dx = gx * c + gz * s - x[60] * a.scale; dy = m.lead[1] - a.pos[1] - x[61] * a.scale; dz = -gx * s + gz * c - x[62] * a.scale; } else if (lie || m.act === 'stand') { const h = Math.min(0.97, Math.max(0.05, (x[61] - 0.03) / 1.84)), g = Math.sqrt(1 - h * h); dx = side * g * 0.8; dy = -h; dz = -g * 0.6; } arc(q, 80, 0, -1, 0, dx, dy, dz);
  }); a.scale = m.scale; a.far = 2600; a.cast = a; a.tint = [1, 1, 1]; return a;
}
export function horse(kit: Kit, m: Mount, layer: number): Actor {
  const G = GAIT.horse, ph = m.seed * 17.3, B = m.body; const a = new Actor(kit, kit.mesh('horse'), restOf(kit, 'horse'), 19, layer, (a, t) => {
    const q = a.q, x = a.x, r = a.rest, go = m.act === 'go' ? 1 : 0, w = TAU * m.phase, u = t + ph; a.pos[0] = m.pos[0]; a.pos[1] = m.pos[1]; a.pos[2] = m.pos[2]; a.yaw = m.yaw; setEuler(q, 0, 0, B.pitch, B.roll); x[0] = B.x; x[1] = r[1] + B.y; x[2] = r[2]; walkLegs(a, m, G, 5, 11, -1); walkLegs(a, m, G, 8, 15, 1);
    const n = go * Math.sin(2 * w), idle = 1 - go; joint(a, 1, 0, idle * 0.25 * noise1(u * 0.12, 3), 0.03 * n - 0.05 * go - idle * 0.35 * Math.max(0, noise1(u * 0.07, 5) + 0.4), 0); joint(a, 2, 1, idle * 0.3 * noise1(u * 0.12, 3), -0.02 * n, 0); joint(a, 3, 2, 0, -0.02 * n - 0.04, 0.03 * noise1(u * 0.5, 7)); joint(a, 4, 0, 0.2 * Math.sin(u * 2.4) * Math.max(0.1, noise1(u * 0.35, 6)), -0.22 * go + 0.03 * n, 0.25 * Math.sin(u * 2.4) * Math.max(0.1, noise1(u * 0.35, 6)));
  }); a.scale = m.scale; a.far = 2200; a.cast = a; return a;
}

export interface Member { m: Mount; /** metres behind the reference point */ off: number; steps: [number, number, number, number] }
interface Team { track: Track; v: number; s0: number; crew: Member[] }
/** A follower on a team's track: a walking handler, a carriage, a car. */
export interface Follower { team: Team; off: number; pos: V3; yaw: number; slope: number; s: number }
export class Caravan {
  readonly mounts: Mount[] = []; readonly teams: Team[] = []; readonly followers: Follower[] = []; /** a hoof came down */ step: ((x: number, y: number, z: number, k: number) => void) | null = null; private o: V3 = [0, 0, 0]; private seed = 1;
  constructor(readonly ground: (x: number, z: number) => number) {}
  team(W: [number, number][], v: number, s0: number, road = false): Team { const t = { track: new Track(W, road), v, s0, crew: [] }; this.teams.push(t); return t; }
  join(team: Team, kind: Mount['kind'], off: number): Mount { const m = newMount(kind, 'go', this.seed++); team.crew.push({ m, off, steps: [0, 0, 0, 0] }); this.mounts.push(m); return m; }
  follow(team: Team, off: number): Follower { const f = { team, off, pos: [0, 0, 0] as V3, yaw: 0, slope: 0, s: 0 }; this.followers.push(f); return f; }
  rest(kind: Mount['kind'], act: 'lie' | 'stand', x: number, z: number, h: number): Mount { const m = newMount(kind, act, this.seed++); m.pos = [x, this.ground(x, z), z]; m.yaw = (h * Math.PI) / 180; m.phase = 0; this.mounts.push(m); this.settle(m); if (act === 'lie') m.body.y = -LOW; return m; }
  private settle(m: Mount) { // slope under the body and ground under each hoof
    const g = this.ground, s = Math.sin(m.yaw), c = -Math.cos(m.yaw), y = m.pos[1], k = m.scale; const L = m.kind === 'camel' ? 0.6 : 0.55; m.slope = Math.atan2(g(m.pos[0] + s * L, m.pos[2] + c * L) - g(m.pos[0] - s * L, m.pos[2] - c * L), 2 * L); const X = 0.2 * k; [[-1, -1], [-1, 1], [1, -1], [1, 1]].forEach(([sd, fr], i) => { const f = (fr > 0 ? 0.42 : -0.95) * k; m.feet[i] = Math.max(-0.3, Math.min(0.3, (g(m.pos[0] + s * f - c * sd * X, m.pos[2] + c * f + s * sd * X) - y) / k)); }); m.body.pitch = m.slope * 0.85;
  }
  update(t: number, cam: V3) {
    const o = this.o; for (const T of this.teams) for (const c of T.crew) { const m = c.m, G = GAIT[m.kind]; const s = T.s0 + T.v * t - c.off; T.track.at(s, o); m.pos[0] = o[0]; m.pos[2] = o[2]; m.yaw = o[1]; m.pos[1] = this.ground(o[0], o[2]); m.phase = frac((s / m.scale) / G.stride + m.seed * 0.37); const d = Math.hypot(o[0] - cam[0], m.pos[1] - cam[1], o[2] - cam[2]); if (d < 700) this.settle(m); else m.feet.fill(0);
      const w = TAU * m.phase, w0 = TAU * 0.81; m.body.x = G.sway * Math.cos(w - w0); m.body.roll = -G.roll * Math.cos(w - w0); m.body.y = (m.kind === 'camel' ? G.heave * Math.cos(2 * (w - w0)) : -G.heave * Math.cos(2 * w - 1.2)) - G.low + (m.feet[0] + m.feet[1] + m.feet[2] + m.feet[3]) / 4; m.body.pitch = m.slope * 0.85 + G.pitch * Math.sin(2 * (w - w0));
      if (this.step && d < 160) for (let i = 0; i < 4; i++) { const p = frac(m.phase + G.ph[i]); if (p < c.steps[i]) { const f = (i & 1 ? 0.42 : -0.95) * m.scale + G.stride * G.st * 0.5, sd = (i < 2 ? -0.2 : 0.2) * m.scale; const sn = Math.sin(m.yaw), cs = Math.cos(m.yaw), x = o[0] + sn * f + cs * sd, z = o[2] - cs * f + sn * sd; this.step(x, this.ground(x, z), z, m.kind === 'horse' ? 0.7 : 1); } c.steps[i] = p; } }
    for (const f of this.followers) { f.s = f.team.s0 + f.team.v * t - f.off; f.team.track.at(f.s, o); f.pos[0] = o[0]; f.pos[2] = o[2]; f.yaw = o[1]; f.pos[1] = this.ground(o[0], o[2]); const s = Math.sin(f.yaw), c = -Math.cos(f.yaw); f.slope = Math.atan2(this.ground(o[0] + s, o[2] + c) - this.ground(o[0] - s, o[2] - c), 2); }
  }
}
/** world point fixed to the body of an animal, x right, y up, z back, in its own metres */
export function onBody(m: Mount, x: number, y: number, z: number, o: V3) { const B = m.body, k = m.scale; const cr = Math.cos(B.roll), sr = Math.sin(B.roll), cp = Math.cos(B.pitch), sp = Math.sin(B.pitch); const by = m.kind === 'camel' ? 1.617 : 1.15; const X = x * cr - (y - by) * sr, Y = x * sr + (y - by) * cr; const Y2 = Y * cp - z * sp, Z2 = Y * sp + z * cp; const wx = (X + B.x) * k, wy = (Y2 + by + B.y) * k, wz = Z2 * k; const c = Math.cos(m.yaw), s = Math.sin(m.yaw); o[0] = m.pos[0] + wx * c - wz * s; o[1] = m.pos[1] + wy; o[2] = m.pos[2] + wx * s + wz * c; }
/** saddle: where a rider's hips are */
export const saddle = (m: Mount, o: V3) => onBody(m, SEAT[0], SEAT[1], SEAT[2], o);

// The ending: what a jumper does from the touchdown on. A pure function of the time since touchdown, so a cut, a replay or a jump
// in time always shows the same moment. The sim turns the body to the falling wing (src/sim/landing.ts); everything else is here.
//   run out or slide · toggles up · look back, turn · reel in a brake line · visor up · joy, one of four · then a living idle
import { clamp, lerp, quat, smoothstep, v3 } from '../../engine/math.ts';
import type { Quat, V3 } from '../../engine/math.ts';

export type Kind = 'up' | 'low' | 'wet';
export type Joy = 'fists' | 'pump' | 'helmet' | 'bow' | 'film';
export type Idle = 'gather' | 'hips' | 'sky' | 'view' | 'wave';
export type Look = 'front' | 'wing' | 'lens' | 'sky' | 'down' | 'hands' | 'view' | 'mate';
const JOYS: Joy[] = ['fists', 'pump', 'helmet', 'bow'];
/** hand positions of the finale */
type Act = 'reel' | 'visor' | 'knees' | 'thumb' | 'splash' | 'wave' | 'fists' | 'pump' | 'thighs' | 'helmet' | 'open' | 'bow' | 'film' | 'hips' | 'shade';
export interface Beat {
  /** seconds since the jumper is on their feet and still */ q: number; joy: Joy; look: Look;
  /** 0 … 1: hands still on the toggles; visor or goggles raised; body turned to whoever is watching */ toggles: number; lift: number; face: number;
  /** what each hand does, right then left, and how far into it (seconds) */ hands: [{ act: Act; w: number; a: number } | null, { act: Act; w: number; a: number } | null];
  gather: number; laugh: number; joyful: number; /** body: additive hips x y z, pelvis pitch, spine pitch / twist, head pitch / yaw, shrug */ body: number[];
}

const hash = (n: number, s: number) => { let t = Math.imul((n + 1) ^ (s * 374761393), 668265263); t = Math.imul(t ^ (t >>> 13), 1274126177); return ((t ^ (t >>> 16)) >>> 0) / 4294967296; };
/** weight of something that lasts from a to b, eased over `e` seconds at both ends */
const span = (t: number, a: number, b: number, e = 0.35) => smoothstep(a, a + e, t) * (1 - smoothstep(b - e, b, t));

/** Which joy: by chance, but a perfect landing is not a moment for irony and a hard one not for a bow. */
export function pickJoy(who: number, kind: Kind, seed: number, great: boolean): Joy {
  if (who === 1) return 'film'; const r = hash(who * 7 + 3, seed);
  if (kind === 'low') return r < 0.5 ? 'pump' : 'helmet'; if (great) return r < 0.45 ? 'fists' : r < 0.75 ? 'helmet' : 'pump'; return JOYS[Math.min(3, Math.floor(r * 4))];
}

const IDLE = 4.8;
/** One idle action after another, never the same twice in a row. */
export function idleAt(q: number, seed: number): { act: Idle; w: number; a: number } {
  const n = Math.max(0, Math.floor(q / IDLE)), a = q - n * IDLE; const all: Idle[] = ['gather', 'sky', 'hips', 'gather', 'view', 'wave']; const k = (Math.floor(hash(0, seed) * 6) + n * 5) % 6; return { act: all[k], w: span(a, 0, IDLE, 0.5), a };
}

/** @param T seconds since touchdown  @param t0 when the jumper stands still (for 'low': on their feet again) */
export function beatAt(T: number, t0: number, kind: Kind, joy: Joy, who: number, seed: number, t: number): Beat {
  // a long run-out has used up time already: turn, line and visor follow each other faster
  const q0 = T - t0, pre = 2 - (kind === 'up' ? clamp((t0 - 1.5) * 0.6, 0, 0.8) : 0), q = q0 <= 0 ? q0 : q0 < pre ? (q0 * 2) / pre : q0 - pre + 2; const b: Beat = { q, joy, look: 'front', toggles: 1 - smoothstep(-0.1, 0.35, q), lift: 0, face: 0, hands: [null, null], gather: 0, laugh: 0, joyful: clamp(0.25 + 0.6 * smoothstep(1.2, 3.4, T)), body: new Array(9).fill(0) };
  const B = b.body; const put = (i: 0 | 1 | 2, act: Act, w: number, a: number) => { if (w <= 0.01) return; for (const k of i === 2 ? [0, 1] : [i]) if (!b.hands[k] || b.hands[k]!.w <= w) b.hands[k] = { act, w, a }; };
  // hard breathing that calms down over half a minute
  const br = Math.sin(t * 3.7) * (0.012 + 0.03 * Math.exp(-T / 11)); B[4] += br; B[8] += Math.max(0, br) * 1.6;

  if (kind === 'wet') {
    b.toggles = 1 - smoothstep(0.4, 0.9, T); b.lift = smoothstep(2.2, 2.55, T); b.face = smoothstep(1.8, 3.2, T); b.look = T < 1.6 ? 'front' : T < 2.4 ? 'sky' : T < 14 ? 'lens' : 'wing';
    put(1, 'visor', span(T, 1.8, 2.7), T - 1.8); put(2, 'splash', span(T, 2.8, 4.3), T - 2.8); put(0, 'wave', span(T, 4.2, 7.0), T - 4.2); b.laugh = span(T, 2.6, 5.4, 0.5);
    const c = (T - 9) % 9; if (T > 9) put(0, 'wave', span(c, 3, 5.4), c - 3); return b;
  }

  let j0 = 2.0; const J = 3.5; // the joy starts here, after q = 0
  if (kind === 'low') { // on the seat of the pants: both knees still there? thumbs up. Then up on the feet.
    b.toggles = 1 - smoothstep(0.7, 1.2, T); b.lift = smoothstep(2.55, 2.9, T); j0 = 1.8; const rise = t0 - 0.7;
    put(2, 'knees', span(T, 1.3, 2.5), T - 1.3); put(1, 'visor', span(T, 2.25, 3.0, 0.28), T - 2.25); put(0, 'thumb', span(T, 2.75, rise + 0.3), T - 2.75); b.laugh = 0.6 * span(T, 2.8, rise + 0.4);
    b.look = T < 1.2 ? 'front' : T < 2.4 ? 'down' : q < -0.2 ? 'lens' : 'wing'; b.face = span(T, 2.3, rise + 0.5, 0.6) * 0.5;
  } else { b.lift = smoothstep(1.78, 2.1, q); put(1, 'visor', span(q, 1.45, 2.3, 0.28), q - 1.45); B[1] -= 0.05 * span(T, 0.1, 1.3, 0.4); b.look = q < -0.35 ? 'front' : 'wing'; }
  const reel = span(q, 0.5, 1.75, 0.25); put(0, 'reel', reel, q - 0.5); B[5] -= 0.16 * reel * Math.sin((q - 0.5) * 9.6);
  b.face = Math.max(b.face, smoothstep(1.5, 2.5, q)); if (q > j0 - 0.35) b.look = 'lens';

  const a = q - j0, live = span(q, j0, j0 + J, 0.3);
  if (live > 0.001) {
    b.joyful = 1;
    if (joy === 'fists') { // both fists to the sky, bouncing in the knees, then the laugh
      const up = span(a, 0, 2.3, 0.32); put(2, 'fists', up, a); B[4] += 0.16 * up; B[6] += 0.12 * up; B[1] -= (0.02 + 0.055 * Math.abs(Math.sin(a * 5.4))) * up * (1 - smoothstep(1.3, 2.1, a)); B[8] += 0.12 * up; if (a < 1.0) b.look = 'sky';
      const l = span(a, 1.9, 3.5, 0.4); put(2, 'open', span(a, 1.85, 3.4, 0.35) * 0.85, a - 1.85); b.laugh = l; B[4] -= 0.12 * l;
    } else if (joy === 'pump') { // yes! yes! … hands on the thighs, laughing
      const p = span(a, 0, 1.55, 0.2), hit = pumpAt(a); put(0, 'pump', p, a); B[1] -= 0.075 * hit * p; B[4] -= 0.10 * hit * p; B[5] -= 0.18 * hit * p; const l = span(a, 1.25, 3.4, 0.45); put(2, 'thighs', l, a - 1.25); B[4] -= 0.46 * l; B[3] -= 0.22 * l; B[1] -= 0.075 * l; B[2] += 0.05 * l; B[6] += 0.42 * l; b.laugh = l;
    } else if (joy === 'helmet') { // did that just happen? hands on the helmet, a slow shake of the head, arms thrown open
      const h = span(a, 0, 2.05, 0.35); put(2, 'helmet', h, a); B[4] += 0.07 * h; B[7] += 0.24 * h * Math.sin(a * 4.3) * smoothstep(0.35, 0.8, a); B[1] -= 0.03 * h; if (a < 0.8) b.look = 'wing'; const o = span(a, 1.55, 3.4, 0.35); put(2, 'open', o, a - 1.55); B[4] += 0.05 * o; b.laugh = span(a, 1.5, 3.5, 0.4);
    } else if (joy === 'bow') { // to the crowd, one arm across the belly
      put(2, 'open', span(a, 0, 0.75, 0.3), a); const d = span(a, 0.35, 2.05, 0.5); put(2, 'bow', d, a - 0.35); B[4] -= 0.62 * d; B[3] -= 0.42 * d; B[2] += 0.11 * d; B[6] -= 0.12 * d; if (a > 0.6 && a < 1.7) b.look = 'down'; put(0, 'wave', span(a, 1.75, 3.45, 0.3), a - 1.75); b.laugh = 0.7 * span(a, 1.9, 3.5, 0.4);
    }
  }
  if (joy === 'film') { put(0, 'film', smoothstep(1.7, 2.3, q), q); put(1, 'thumb', span(q % 11, 3.4, 5.0), (q % 11) - 3.4); b.look = q > 0 ? 'mate' : b.look; b.face = 0; b.joyful = 0.7; return b; }

  if (q > j0 + J) {
    const d = idleAt(q - j0 - J, seed); b.joyful = 0.62; const on = d.w; b.look = 'lens';
    if (d.act === 'gather') { b.gather = on; b.look = 'hands'; B[4] -= 0.16 * on; }
    else if (d.act === 'hips') { put(2, 'hips', on, d.a); b.look = d.a > 2.4 ? 'view' : 'lens'; B[4] += 0.04 * on; }
    else if (d.act === 'sky') { put(0, 'shade', on, d.a); b.look = 'sky'; B[4] += 0.05 * on; }
    else if (d.act === 'view') { b.look = d.a < 3 ? 'view' : 'wing'; put(1, 'hips', on, d.a); }
    else { put(0, 'wave', on * (d.a < 3.4 ? 1 : 0), d.a); b.look = 'mate'; }
  }
  return b;
}
/** 0 … 1: how far the fist of the pump has come down; two hard ones */
const pumpAt = (a: number) => { const c = a < 0.8 ? a : a - 0.72; return smoothstep(0.24, 0.40, c) * (1 - smoothstep(0.58, 0.74, c)) * (a > 1.5 ? 0 : 1); };

export interface HandGoal { p: V3; w: number; dir: V3; palm: V3; pole: V3; curl: number; thumb?: number; fast?: boolean; exact?: boolean }
/** Everything a hand needs to find its place, model space. */
export interface Body { G: Quat; chest: V3; head: V3; headRot: Quat; eyes: V3; hip: [V3, V3]; thigh: [V3, V3]; knee: [V3, V3]; /** hinge of what gets lifted: visor or goggles */ lid: V3; lidRot: Quat; full: boolean; h: number; up: V3; /** direction to the canopy on the ground */ wing: V3 }

export function handGoal(act: Act, i: number, w: number, a: number, o: Body, t: number): HandGoal {
  const m = i ? -1 : 1, h = o.h; const g = (x: V3) => quat.rotate(o.G, x), gn = (x: V3) => quat.rotate(o.G, v3.norm(x)); const at = (x: V3) => v3.add(o.chest, g(v3.scale(x, h))); const f = (x: V3) => quat.rotate(o.headRot, v3.scale(x, h)), fn = (x: V3) => quat.rotate(o.headRot, v3.norm(x));
  const helm = v3.add(o.head, f([0, 0.105, -0.015])); const side = gn([m * 0.85, -0.5, 0.15]);
  switch (act) {
    case 'reel': { const c = (a * 1.55) % 1, out = 0.5 + 0.5 * Math.cos(c * 2 * Math.PI); const far = v3.add(at([m * 0.14, 0.06, -0.12]), v3.scale(v3.norm([o.wing[0], o.wing[1] - 0.12, o.wing[2]]), 0.40 * h)), near = at([m * 0.27, -0.14, -0.10]); return { p: v3.lerp(near, far, out), w, dir: gn([-0.12 * m, 0.1 - 0.3 * out, -1]), palm: gn([-0.75 * m, -0.6, 0]), pole: gn([m * 0.6, -0.7, 0.5]), curl: 0.95 - 0.5 * smoothstep(0.55, 0.9, c), fast: true }; }
    case 'visor': { const tab = v3.add(o.lid, quat.rotate(o.lidRot, v3.scale(o.full ? [0, -0.055, -0.155] : [m * 0.05, -0.03, -0.01], h))); return { p: v3.add(tab, f([m * 0.055, -0.04, -0.035])), w, dir: fn([-0.62 * m, 0.72, 0.1]), palm: fn([-0.35 * m, 0.1, 0.93]), pole: side, curl: 0.42, thumb: 0.6, fast: true }; }
    case 'knees': { const s = Math.sin(a * 7 + i * 1.5) * 0.03; return { p: v3.add(v3.lerp(o.thigh[i], o.knee[i], 0.93), v3.add(v3.scale(o.up, 0.088 * h), g([0, 0, s]))), w, dir: v3.norm(v3.sub(o.knee[i], o.thigh[i])), palm: v3.neg(o.up), pole: gn([m * 0.9, 0.1, 0.4]), curl: 0.34 }; }
    case 'thumb': return { p: at([m * 0.26, 0.20, -0.42]), w, dir: gn([-0.72 * m, 0.1, -0.68]), palm: gn([-0.62 * m, 0, 0.78]), pole: side, curl: 1, thumb: -0.45 };
    case 'splash': { const k = Math.sin(a * 11 + i * Math.PI); return { p: at([m * (0.42 + 0.05 * k), 0.06 + 0.14 * k, -0.30]), w, dir: gn([0.35 * m, -0.1 + 0.3 * k, -0.9]), palm: gn([0, -1, 0.1]), pole: gn([m * 0.9, 0.2, 0.3]), curl: 0.06, fast: true }; }
    case 'wave': { const k = Math.sin(a * 8.2); return { p: at([m * (0.40 + 0.11 * k), 0.66, -0.12]), w, dir: gn([m * 0.42 * k, 1, -0.05]), palm: gn([0, 0.05, -1]), pole: gn([m * 0.95, -0.2, 0.2]), curl: 0.03, thumb: 0, fast: true }; }
    case 'fists': { const k = Math.abs(Math.sin(a * 5.4)) * (1 - smoothstep(1.4, 2.0, a)); return { p: at([m * (0.34 - 0.03 * k), 0.70 + 0.07 * k, -0.07]), w, dir: gn([-0.10 * m, 1, -0.05]), palm: gn([-0.88 * m, 0, 0.48]), pole: gn([m, -0.1, 0.1]), curl: 1, thumb: 0.9, fast: true }; }
    case 'pump': { const k = pumpAt(a); return { p: at([m * lerp(0.27, 0.25, k), lerp(0.52, -0.02, k), lerp(-0.30, -0.20, k)]), w, dir: gn([-0.12 * m, lerp(1, 0.75, k), lerp(-0.15, -0.65, k)]), palm: gn([-0.55 * m, lerp(0, 0.5, k), lerp(0.85, 0.7, k)]), pole: gn([m * 0.7, -0.6, 0.45]), curl: 1, thumb: 0.9, fast: true }; }
    case 'thighs': { const d = v3.norm(v3.sub(o.knee[i], o.thigh[i])), n = v3.norm(v3.mad(gn([0, 0.2, -1]), d, -v3.dot(gn([0, 0.2, -1]), d))); return { p: v3.mad(v3.lerp(o.thigh[i], o.knee[i], 0.74), n, 0.098 * h), w, dir: v3.norm(v3.add(d, v3.scale(gn([-m, 0, 0]), 0.5))), palm: v3.neg(n), pole: gn([m * 0.95, 0.1, 0.3]), curl: 0.28 }; }
    case 'helmet': return { p: v3.add(helm, f([m * 0.120, 0.088, 0.0])), w, dir: fn([-0.42 * m, 0.85, 0.12]), palm: fn([-0.93 * m, -0.35, 0]), pole: gn([m, 0.1, -0.35]), curl: 0.2, thumb: 0.1, exact: w > 0.95 };
    case 'open': return { p: at([m * 0.56, 0.10 + 0.03 * Math.sin(t * 5), -0.24]), w, dir: gn([m * 0.72, 0.32, -0.6]), palm: gn([-0.1 * m, 0.72, -0.66]), pole: gn([m * 0.3, -0.9, 0.3]), curl: 0.12, thumb: 0 };
    case 'bow': return i ? { p: at([-0.52, 0.06, 0.20]), w, dir: gn([-0.85, 0.05, 0.5]), palm: gn([0, 1, -0.2]), pole: gn([-0.4, -0.8, 0.3]), curl: 0.12 } : { p: at([-0.02, -0.12, -0.29]), w, dir: gn([-1, 0.05, 0.05]), palm: gn([0, 0, 1]), pole: gn([0.8, -0.4, -0.3]), curl: 0.18 };
    case 'film': return { p: v3.add(helm, f([m * 0.165, -0.01, -0.05])), w, dir: fn([-0.15 * m, 0.75, -0.6]), palm: fn([-1, 0, 0]), pole: gn([m * 0.9, -0.35, -0.2]), curl: 0.3, thumb: 0.3 };
    case 'hips': return { p: v3.add(o.hip[i], g(v3.scale([m * 0.055, 0.055, 0.045], h))), w, dir: gn([-0.45 * m, -0.45, -0.77]), palm: gn([-0.9 * m, 0.05, 0.4]), pole: gn([m * 0.8, 0.1, 0.65]), curl: 0.45 };
    case 'shade': return { p: v3.add(o.eyes, f([m * 0.075, 0.075, -0.115])), w, dir: fn([-0.95 * m, 0.12, -0.2]), palm: fn([0, -0.95, 0.3]), pole: side, curl: 0.05, thumb: 0 };
  }
}

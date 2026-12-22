// Cows and yaks grazing, birds soaring and flapping.
import { noise1, rng, type V3 } from '../../engine/math.ts';
import type { Kit } from './kit.ts';
import { Actor, attach, mulTo, setEuler } from './skin.ts';

const T = new Float32Array(16); const restOf = (kit: Kit, n: string) => Float32Array.from((kit.head.rest as Record<string, number[][]>)[n].flat());
const joint = (a: Actor, j: number, p: number, y: number, x: number, z: number) => { setEuler(T, 0, y, x, z); mulTo(a.q, j * 4, a.q, p * 4, T, 0); attach(a, j, p); };

/** a grazing animal: head down and tearing grass, sometimes up and looking at the player; walks a few steps now and then */
export function grazer(kit: Kit, name: 'cow' | 'yak', x: number, z: number, h: number, layer: number, seed: number, ground: (x: number, z: number) => number, look: () => V3 | null, tint: V3, scale = 1): Actor {
  const R = rng(seed * 131 + 5); const ph = R() * 200, k = 0.8 + 0.4 * R(); let down = 1, heading = (h * Math.PI) / 180, stepT = 0, ly = 0, lp = 0; const reach = name === 'cow' ? -1.02 : -0.72;
  const a = new Actor(kit, kit.mesh(name), restOf(kit, name), 14, layer, (a, t, dt) => {
    const u = t * k + ph; const wantUp = noise1(u * 0.035, 1) > 0.18; down += ((wantUp ? 0 : 1) - down) * (1 - Math.exp(-dt * 1.1)); const walk = !wantUp && noise1(u * 0.06, 2) > 0.35 ? 1 : 0; if (walk) { const v = 0.32 * dt; heading += noise1(u * 0.1, 7) * dt * 0.25; a.pos[0] += Math.sin(heading) * v; a.pos[2] -= Math.cos(heading) * v; a.pos[1] = ground(a.pos[0], a.pos[2]); stepT += dt * 2.6; } a.yaw = heading;
    const L = 1.2; const gf = ground(a.pos[0] + Math.sin(heading) * L, a.pos[2] - Math.cos(heading) * L), gb = ground(a.pos[0] - Math.sin(heading) * L, a.pos[2] + Math.cos(heading) * L); a.pitch += (Math.atan2(gf - gb, 2 * L) - a.pitch) * Math.min(1, dt * 2 + (a.prev ? 0 : 1));
    let wy = 0.35 * noise1(u * 0.2, 3), wp = 0.05; const p = look(); if (p && wantUp) { const dx = p[0] - a.pos[0], dz = p[2] - a.pos[2]; let d = Math.atan2(dx, -dz) - heading; d = Math.atan2(Math.sin(d), Math.cos(d)); if (Math.abs(d) < 1.9) { wy = -Math.max(-1.1, Math.min(1.1, d)); wp = Math.min(0.5, Math.atan2(p[1] - a.pos[1] - 1, Math.hypot(dx, dz)) * 0.6); } } ly += (wy - ly) * (1 - Math.exp(-dt * 1.4)); lp += (wp - lp) * (1 - Math.exp(-dt * 1.4));
    const q = a.q, x = a.x, r = a.rest; setEuler(q, 0, 0, 0, 0.012 * noise1(u * 0.3, 4)); x[0] = r[0]; x[1] = r[1] + 0.006 * Math.sin(u * 1.3); x[2] = r[2]; const chew = down * Math.sin(u * 3.1); joint(a, 1, 0, ly * 0.55 * (1 - down) + down * 0.22 * noise1(u * 0.35, 5), down * reach + (1 - down) * lp * 0.4 + 0.03 * chew, 0); joint(a, 2, 1, ly * 0.45 * (1 - down), down * (name === 'cow' ? 0.12 : 0.10) + (1 - down) * lp * 0.5 + 0.05 * chew, 0.04 * Math.sin(u * 5.2) * down);
    joint(a, 3, 0, 0.25 * Math.sin(u * 2.3) * Math.max(0, noise1(u * 0.4, 6)) * 2, 0.05, 0.35 * Math.sin(u * 2.3) * Math.max(0, noise1(u * 0.4, 6)) * 2); for (let i = 0; i < 4; i++) { const c = stepT + [0, Math.PI, Math.PI * 1.5, Math.PI * 0.5][i]; const j = 4 + i * 2; joint(a, j, 0, 0, walk * 0.26 * Math.sin(c), 0); joint(a, j + 1, j, 0, walk * (i < 2 ? -0.5 : 0.35) * Math.max(0, Math.cos(c)), 0); } joint(a, 12, 2, 0, 0, 0); joint(a, 13, 2, 0, 0, 0);
  }); a.pos = [x, ground(x, z), z]; a.yaw = heading; a.scale = scale; a.tint = tint; a.far = 2200; return a;
}

export interface FlockSpec { kind: 'gull' | 'chough' | 'raven' | 'condor' | 'kite' | 'pigeon'; n: number; /** circle centre */ x: number; z: number; /** metres above ground at the centre */ up: number; r: number; /** m/s */ v: number; spread: number; /** share of time gliding */ glide: number; visit?: boolean }
/** birds follow slowly wandering circles; wings flap in bursts, otherwise glide with a slight dihedral and bank into the turn */
export function flock(kit: Kit, s: FlockSpec, seed: number, ground: (x: number, z: number) => number, player: () => V3 | null): Actor[] {
  const R = rng(seed * 977 + 3); const out: Actor[] = []; const mesh = s.kind === 'condor' ? 'raven' : s.kind; const base = Math.max(ground(s.x, s.z), 0) + s.up; const size = { gull: 1, chough: 1, raven: 1, condor: 2.35, kite: 1, pigeon: 1 }[s.kind]; const f = { gull: 3.1, chough: 4.2, raven: 3.4, condor: 1.2, kite: 2.3, pigeon: 6.2 }[s.kind]; const mid: V3 = [s.x, base, s.z];
  for (let i = 0; i < s.n; i++) {
    const a0 = R() * 6.283, rr = s.r * (0.55 + 0.7 * R()), dy = (R() - 0.5) * s.spread, dir = s.kind === 'condor' || R() < 0.75 ? 1 : -1, ph = R() * 50, w = (s.v * (0.9 + 0.2 * R())) / rr; let flap = 0, beat = R() * 6;
    const at = (t: number, o: V3) => { const g = a0 + dir * w * t; const e = rr * (1 + 0.25 * noise1(t * 0.05 + ph, 2)); o[0] = mid[0] + Math.sin(g) * e + 14 * noise1(t * 0.09 + ph, 3); o[1] = mid[1] + dy + s.spread * 0.5 * noise1(t * 0.07 + ph, 4); o[2] = mid[2] - Math.cos(g) * e + 14 * noise1(t * 0.09 + ph, 5); }; const n: V3 = [0, 0, 0];
    const A = new Actor(kit, kit.mesh(mesh), restOf(kit, mesh), 13, 0, (a, t, dt) => {
      if (i === 0 && s.visit) { const p = player(); if (p) { const gy = Math.max(ground(p[0], p[2]), 0); const h = p[1] - gy; if (h > 25 && h < 900) { const k = 1 - Math.exp(-dt * 0.05); mid[0] += (p[0] - mid[0]) * k; mid[2] += (p[2] - mid[2]) * k; mid[1] += (Math.max(p[1] - 12, gy + 14) - mid[1]) * k; } } }
      at(t, a.pos); at(t + 0.35, n); const vx = (n[0] - a.pos[0]) / 0.35, vy = (n[1] - a.pos[1]) / 0.35, vz = (n[2] - a.pos[2]) / 0.35; const h = Math.hypot(vx, vz); a.yaw = Math.atan2(vx, -vz); a.pitch = Math.atan2(vy, h) * 0.8 + 0.04; a.roll = dir * Math.atan((h * h) / (9.81 * rr)) * 1.1 + 0.08 * noise1(t * 0.4 + ph, 6);
      const on = noise1(t * 0.32 + ph, 7) * 0.5 + 0.5 > s.glide ? 1 : 0; flap += (on - flap) * (1 - Math.exp(-dt * 3)); beat += dt * f * 6.283 * (0.85 + 0.3 * flap); const q = a.q, x = a.x, r = a.rest; const c = Math.sin(beat), c2 = Math.sin(beat - 0.9), c3 = Math.sin(beat - 1.5); setEuler(q, 0, 0, 0, 0); x[0] = r[0]; x[1] = r[1] - 0.012 * size * c * flap; x[2] = r[2]; joint(a, 1, 0, 0, 0, 0); joint(a, 2, 1, 0, 0, 0); joint(a, 3, 2, -a.roll * 0.3 + 0.4 * noise1(t * 0.6 + ph, 8), -a.pitch * 0.5, a.roll * 0.4); joint(a, 4, 0, 0, 0.05 * noise1(t * 0.9 + ph, 9), 0.12 * noise1(t * 0.7 + ph, 10));
      const d1 = 0.16 + flap * (0.10 + 0.55 * c), d2 = 0.03 - flap * (0.10 - 0.30 * c2), d3 = -0.13 + flap * 0.42 * c3, tw = flap * 0.22 * Math.cos(beat), sw = 0.06 + flap * 0.12 * Math.max(0, -c); for (const g of [-1, 1]) { const o = g < 0 ? 5 : 9; joint(a, o, 1, g * sw, tw, g * d1); joint(a, o + 1, o, -g * sw * 1.4, tw * 0.5, g * d2); joint(a, o + 2, o + 1, 0, tw * 0.5, g * d3 * 0.6); joint(a, o + 3, o + 2, 0, 0, g * (d3 * 0.6 + 0.03)); }
    }); A.scale = size; A.shadow = false; A.far = s.kind === 'condor' ? 2500 : s.kind === 'kite' ? 1500 : 1100; A.tint = [1, 1, 1]; out.push(A);
  } return out;
}

/** a stray dog: trots between a few places, stops to sniff and look around, wags */
export function stray(kit: Kit, W: [number, number][], seed: number, ground: (x: number, z: number) => number, tint: V3): Actor {
  const R = rng(seed * 401 + 9), ph = R() * 60; let to = 1, wait = 2 + 5 * R(), gait = 0, go = 0, heading = 0, ly = 0, down = 0; const V = 1.5;
  const a = new Actor(kit, kit.mesh('dog'), restOf(kit, 'dog'), 14, 0, (a, t, dt) => {
    const [tx, tz] = W[to], dx = tx - a.pos[0], dz = tz - a.pos[2], d = Math.hypot(dx, dz); if (wait > 0) wait -= dt; else if (d < 0.6) { wait = 3 + 9 * R(); to = (to + 1 + Math.floor(R() * (W.length - 1))) % W.length; } const run = wait > 0 ? 0 : 1; go += (run - go) * (1 - Math.exp(-dt * 3));
    if (go > 0.03) { let e = Math.atan2(dx, -dz) - heading; e = Math.atan2(Math.sin(e), Math.cos(e)); if (run) heading += Math.max(-1.6 * dt, Math.min(1.6 * dt, e)); a.pos[0] += Math.sin(heading) * V * go * dt; a.pos[2] -= Math.cos(heading) * V * go * dt; a.pos[1] = ground(a.pos[0], a.pos[2]); gait += (dt * V * go * 6.283) / 0.72; } a.yaw = heading; const s = Math.sin(heading) * 0.25, c = Math.cos(heading) * 0.25; a.pitch = Math.atan2(ground(a.pos[0] + s, a.pos[2] - c) - ground(a.pos[0] - s, a.pos[2] + c), 0.5);
    const u = t + ph, q = a.q, x = a.x, r = a.rest; ly += ((1 - go) * 0.9 * noise1(u * 0.25, 3) - ly) * (1 - Math.exp(-dt * 3)); down += ((noise1(u * 0.11, 5) > 0.15 ? 1 - go * 0.7 : 0) - down) * (1 - Math.exp(-dt * 2)); setEuler(q, 0, 0, 0, 0); x[0] = 0; x[1] = r[1] - 0.012 * go + 0.012 * go * Math.sin(gait * 2); x[2] = r[2];
    joint(a, 1, 0, ly * 0.5, -0.75 * down + 0.04 * Math.sin(gait * 2) * go, 0); joint(a, 2, 1, ly * 0.5, 0.35 * down + 0.05 * Math.sin(u * 7) * down, 0.1 * noise1(u * 0.4, 6)); joint(a, 3, 0, 0.45 * Math.sin(u * 9) * (0.25 + 0.6 * Math.max(0, noise1(u * 0.3, 8))), 0.25 * go, 0);
    for (let i = 0; i < 4; i++) { const f = gait + [0, Math.PI, Math.PI, 0][i], j = 4 + i * 2; joint(a, j, 0, 0, go * 0.48 * Math.sin(f), 0); joint(a, j + 1, j, 0, go * (i < 2 ? -0.9 : -0.7) * Math.max(0, Math.cos(f)), 0); } joint(a, 12, 2, 0, 0, 0); joint(a, 13, 2, 0, 0, 0);
  }); a.pos = [W[0][0], ground(W[0][0], W[0][1]), W[0][1]]; heading = a.yaw = R() * 6; a.scale = 0.92 + 0.16 * R(); a.tint = tint; a.far = 700; return a;
}

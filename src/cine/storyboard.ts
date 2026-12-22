// The thirty seconds before the exit, shot by shot. Positions are aircraft-local metres (+X right, +Y up, -Z forward) unless noted.
import { clamp, headingDir, lerp, quat, smootherstep, smoothstep, v3, type Quat, type V3 } from '../engine/math.ts';
import { AIRCRAFT_GEOMETRY } from '../sim/geometry.ts';
import type { SimState } from '../sim/types.ts';
import type { SiteDef } from '../sites/types.ts';

export interface ShotCtx {
  s: SimState; site: SiteDef; /** 0 … 1 through the shot */ u: number; /** mission clock */ t: number; time: number;
  /** aircraft-local point / direction to world */ ac(p: V3): V3; acDir(d: V3): V3;
  /** world position between a jumper's eyes: 0 player, 1 videographer, 2-3 friends */ eyes(i: number): V3; ground(x: number, z: number): number;
}
export interface Frame { pos: V3; target?: V3; quat?: Quat; up?: V3; fov: number; aperture?: number; focus?: number; /** hand-held amount */ shake?: number; ev?: number; inside?: boolean; hideHead?: boolean }
export interface Shot { from: number; to: number; name: string; fn: (c: ShotCtx) => Frame }

/** What each opening shot is composed against, in world metres. */
export const HERO: Record<string, V3> = { palm: [-1400, 0, -3900], alps: [7200, 3600, 4800], canyon: [2500, 1900, -5200], everest: [21000, 8300, -19500], giza: [860, 130, -440] };

/** What clouds must not hide while the opening looks at it. */
export const SIGHTS: Record<string, V3[]> = { palm: [HERO.palm, [-2300, 0, -3700], [-900, 0, -3000]], alps: [HERO.alps], canyon: [HERO.canyon], everest: [HERO.everest], giza: [[1092, 130, -717], [758, 140, -363], [519, 105, 23]] };

/** Compass bearing the camera turns to once the jumper stands on the ground: the best view from each landing area. */
export const VISTA: Record<string, number> = { palm: 212, alps: 318, canyon: 38, everest: 250, giza: 66 };

const ease = (u: number) => smootherstep(0, 1, u); const mix = (a: V3, b: V3, t: number) => v3.lerp(a, b, t);
/** camera and target both in aircraft space, both allowed to drift */
const rig = (c: ShotCtx, p0: V3, p1: V3, l0: V3, l1: V3, fov: number, o: Partial<Frame> = {}): Frame => ({ pos: c.ac(mix(p0, p1, ease(c.u))), target: c.ac(mix(l0, l1, ease(c.u))), up: c.acDir([0, 1, 0]), fov, ...o });

/** Aircraft against the place itself: the camera sits on the line from the landmark through the ship, however steep that is, and drifts across it. */
const establishing = (from: number, to: number, near: number, far: number, fov: number): Shot => ({ from, to, name: 'establishing', fn: (c) => {
  const hero = HERO[c.site.id] ?? [0, 0, 0]; const a = c.ac([0, 0.8, 0]); const flat = Math.hypot(hero[0] - a[0], hero[2] - a[2]); let d: V3 = [(hero[0] - a[0]) / flat, 0, (hero[2] - a[2]) / flat];
  // never tail-on or nose-on: swing round until the ship shows its flank, keeping the landmark in frame
  const nose = c.acDir([0, 0, -1]); const along = d[0] * nose[0] + d[2] * nose[2]; const side = d[0] * nose[2] - d[2] * nose[0] >= 0 ? 1 : -1; const sw = 0.5 * smoothstep(0.55, 0.95, Math.abs(along)) * side * Math.sign(along || 1); d = [d[0] * Math.cos(sw) + d[2] * Math.sin(sw), 0, -d[0] * Math.sin(sw) + d[2] * Math.cos(sw)]; const r: V3 = [-d[2], 0, d[0]]; const u = c.u; const dist = lerp(far, near, ease(u));
  const down = clamp(Math.atan2(a[1] - hero[1], flat) * 0.86, 0.13, 0.72); const pos = v3.add(v3.add(a, v3.add(v3.scale(d, -dist * Math.cos(down)), [0, dist * Math.sin(down), 0])), v3.scale(r, lerp(-0.34, 0.26, u) * far));
  // keep the ship on the upper third and the landmark under it
  const aim = v3.add(a, v3.add(v3.scale(d, 0.18 * dist * Math.sin(down)), [0, -0.17 * dist * Math.cos(down), 0])); return { pos, target: aim, fov, shake: 0.16 };
} });

/** Down past the ship onto a landmark that lies underneath it. North is up in the picture, the ship above the landmark. */
const overhead = (from: number, to: number, dist: number, fov: number): Shot => ({ from, to, name: 'establishing', fn: (c) => {
  const a = c.ac([0, 0.8, -1]); const d = v3.norm(v3.sub(HERO[c.site.id], a)); const right = v3.norm(v3.cross(d, [0, 0, -1])), up = v3.cross(right, d); const D = lerp(dist * 1.12, dist, ease(c.u));
  const pos = v3.add(v3.add(a, v3.scale(d, -D)), v3.add(v3.scale(up, -0.19 * D), v3.scale(right, lerp(0.13, 0.05, c.u) * D))); const see = v3.add(v3.scale(v3.norm(v3.sub(a, pos)), 0.52), v3.scale(d, 0.48)); return { pos, target: v3.add(pos, see), up, fov, shake: 0.14 };
} });

/** Over the sill with the player's own eyes. `out` = aircraft-local direction out of the door, `down` = how far the look tips over at the end. */
const pov = (from: number, to: number, out: V3, down = 1.15): Shot => ({ from, to, name: 'the drop', fn: (c) => {
  const k = ease(smoothstep(0.02, 0.6, c.u)); const o = v3.norm(c.acDir(out)); const eye = v3.add(c.eyes(0), v3.scale(o, 0.17)); const dir = v3.norm(v3.add(v3.scale(o, lerp(1, 0.62, k)), [0, lerp(-0.28, -down, k), 0]));
  return { pos: eye, target: v3.add(eye, dir), up: v3.norm(v3.add([0, 1, 0], v3.scale(o, 0.6 * down * k))), fov: lerp(70, 76, k), shake: 0.6, hideHead: true };
} });

function sideDoor(D: V3, h: number, span: number): Shot[] {
  const z = D[2];
  return [
    establishing(-30, -24.4, 25, 36, 44),
    { from: -24.4, to: -20.8, name: 'wing', fn: (c) => rig(c, [-span * 0.30, 1.55, -1.2], [-span * 0.30, 1.5, -2.0], [-0.5, 0.15, z + 3.0], [-0.5, 0.2, z + 2.6], 60, { shake: 0.5 }) },
    { from: -20.8, to: -17.0, name: 'cabin', fn: (c) => { const e = c.eyes(0); const f = rig(c, [0.42, h - 0.2, z + 0.75], [0.36, h - 0.24, z + 0.2], [0, h - 0.5, z - 2.3], [0.1, h - 0.45, z - 2.2], 48, { aperture: 3.2, shake: 0.42, inside: true, ev: -0.35 }); f.focus = v3.dist(f.pos, e); return f; } },
    { from: -17.0, to: -14.2, name: 'eyes', fn: (c) => { const e = c.eyes(0); const p = v3.add(e, c.acDir([lerp(0.47, 0.43, ease(c.u)), -0.36, lerp(0.38, 0.45, c.u)])); /* from below and in front: the only side no arm crosses */ return { pos: p, target: v3.add(e, c.acDir([0, 0.035, 0])), up: c.acDir([-0.04, 1, 0]), fov: 37, aperture: 2, focus: v3.dist(p, e), shake: 0.42, inside: true, ev: -0.2 }; } },
    { from: -14.2, to: -11.0, name: 'door', fn: (c) => rig(c, [0.62, 0.78, z + 0.12], [0.5, 0.86, z + 0.02], [-1.6, 0.62, z - 0.1], [-2.2, 0.05, z - 0.05], 72, { shake: 0.55 + 0.6 * c.s.aircraft.door, inside: true, ev: -0.55 }) },
    { from: -11.0, to: -7.7, name: 'outside', fn: (c) => rig(c, [-5.6, -2.5, z + 3.6], [-4.3, -1.7, z + 2.9], [-0.7, 0.85, z - 0.2], [-0.7, 0.9, z - 0.1], 48, { shake: 0.45 }) },
    pov(-7.7, -3.5, [-0.92, 0, -0.18]),
    { from: -3.5, to: -0.5, name: 'ready set', fn: (c) => { const e = c.eyes(0); const f = rig(c, [-6.4, 0.65, z + 0.6], [-5.1, 0.72, z + 0.45], [-0.75, 0.86, z + 0.1], [-0.75, 0.88, z + 0.08], 33, { aperture: 4, shake: 0.4 }); f.focus = v3.dist(f.pos, e); return f; } },
    exitShot(-0.5, 2.9, [-span * 0.36, span > 18 ? 1.75 : 1.12, z - 2.4]),
  ];
}

function skid(D: V3): Shot[] {
  const z = D[2], x = D[0];
  return [
    establishing(-30, -24.4, 13.5, 20, 46),
    { from: -24.4, to: -20.8, name: 'skid', fn: (c) => rig(c, [x - 1.55, -0.55, z - 2.3], [x - 1.45, -0.42, z - 2.0], [x + 0.2, 0.15, z + 1.6], [x + 0.2, 0.25, z + 1.4], 58, { shake: 0.5 }) },
    { from: -20.8, to: -17.3, name: 'cabin', fn: (c) => { const e = c.eyes(0); const f = rig(c, [0.34, 1.2, z - 0.72], [0.22, 1.18, z - 0.62], [-0.42, 0.98, z + 0.45], [-0.5, 1.02, z + 0.4], 62, { aperture: 3.2, shake: 0.5, inside: true, ev: -0.35 }); f.focus = v3.dist(f.pos, e); return f; } },
    { from: -17.3, to: -14.2, name: 'eyes', fn: (c) => { const e = c.eyes(0); const p = c.ac([lerp(-0.08, -0.21, ease(c.u)), 1.25, z - lerp(0.24, 0.31, c.u)]); return { pos: p, target: v3.add(e, c.acDir([0, -0.055, 0])), up: c.acDir([0.02, 1, 0]), fov: 45, aperture: 2, focus: v3.dist(p, e), shake: 0.45, inside: true, ev: -0.2 }; } },
    { from: -14.2, to: -11.0, name: 'cockpit', fn: (c) => rig(c, [0.04, 1.17, z - 0.18], [0.0, 1.19, z - 0.42], [0.06, 0.92, z - 4], [0.0, 0.84, z - 4], 64, { shake: 0.75, inside: true, ev: -0.6 }) },
    { from: -11.0, to: -7.7, name: 'outside', fn: (c) => rig(c, [x - 3.7, -1.7, z - 2.6], [x - 2.7, -1.0, z - 2.1], [x + 0.1, 0.6, z], [x, 0.7, z], 50, { shake: 0.5 }) },
    pov(-7.7, -3.5, [-0.9, 0, -0.25]),
    { from: -3.5, to: -0.5, name: 'ready set', fn: (c) => { const e = c.eyes(0); const f = rig(c, [x - 4.6, 0.35, z - 2.9], [x - 3.7, 0.45, z - 2.5], [x - 0.15, 0.7, z - 0.25], [x - 0.15, 0.72, z - 0.25], 34, { aperture: 4, shake: 0.45 }); f.focus = v3.dist(f.pos, e); return f; } },
    exitShot(-0.5, 2.9, [x - 1.9, 0.9, z - 2.6]),
  ];
}

/** Off the lowered ramp of a transport. `hinge` / `edge`: stations of the ramp hinge and of its rear edge, metres aft of the origin. */
function ramp(hinge: number, edge: number): Shot[] {
  /** a camera hanging on somebody's face: `o` = offset from the eyes, aircraft axes */
  const face = (c: ShotCtx, i: number, o: V3, fov: number, x: Partial<Frame> = {}): Frame => { const e = c.eyes(i), pos = v3.add(e, c.acDir(o)); return { pos, target: v3.add(e, c.acDir([0, -0.03, 0])), up: c.acDir([0, 1, 0]), fov, aperture: 2, focus: v3.dist(pos, e), inside: true, shake: 0.4, ...x }; };
  return [
    overhead(-30, -24.4, 152, 31),
    // red light, net seats, nobody talks
    { from: -24.4, to: -20.8, name: 'hold', fn: (c) => rig(c, [0.62, 1.78, -5.2], [0.42, 1.68, -4.0], [-0.1, 1.05, 2.5], [0, 1.1, 3.4], 58, { aperture: 4, focus: 5, shake: 0.4, inside: true, ev: -2.2 }) },
    { from: -20.8, to: -18.4, name: 'eyes', fn: (c) => { return face(c, 0, [lerp(-0.62, -0.5, ease(c.u)), 0.02, lerp(0.42, 0.34, c.u)], 34, { ev: -1.5 }); } },
    // the wall behind them turns into daylight
    { from: -18.4, to: -14.2, name: 'ramp', fn: (c) => rig(c, [0.15, 1.62, hinge - 7.4], [0, 1.56, hinge - 6.0], [0, 1.5, edge], [0, 1.02, edge + 1], 60, { shake: 0.45 + 0.6 * c.s.aircraft.door, inside: true, ev: lerp(-1.6, -0.9, smoothstep(0.1, 0.9, c.s.aircraft.door)) }) },
    { from: -14.2, to: -11.0, name: 'tail', fn: (c) => rig(c, [4.4, -4.6, edge + 13], [2.4, -3.1, edge + 9.4], [0, 1.4, edge - 0.6], [0, 1.1, edge - 1.2], 44, { shake: 0.4 }) },
    { from: -11.0, to: -7.7, name: 'boots', fn: (c) => rig(c, [0.72, 0.24, edge - 0.55], [0.55, 0.26, edge - 0.75], [-0.25, 0.95, hinge - 3], [-0.1, 1.05, hinge - 2.2], 62, { aperture: 5.6, focus: 3.4, shake: 0.55, inside: true, ev: 0.15 }) },
    pov(-7.7, -3.5, [0, 0, 1], 0.06), // they stand well inside: look out, not down at the ramp
    { from: -3.5, to: -1.75, name: 'shoulder to shoulder', fn: (c) => rig(c, [1.42, 1.5, edge - 0.1], [1.36, 1.46, edge - 0.45], [-0.35, 1.42, hinge - 0.6], [-0.3, 1.42, hinge - 0.4], 40, { aperture: 2.8, focus: v3.dist(c.eyes(0), c.ac([1.4, 1.48, edge - 0.3])), shake: 0.5, inside: true }) },
    { from: -1.75, to: -0.12, name: 'run', fn: (c) => { const p = c.s.player.pos; const f = rig(c, [0.74, 0.46, edge + 0.35], [0.62, 0.4, edge + 0.55], [0, 0.9, hinge], [0, 0.9, hinge], 58, { shake: 0.75 }); f.target = v3.add(v3.lerp(f.target!, p, 0.65), c.acDir([0, 0.25, 0])); return f; } },
    // under the tail: four people come over the edge, the aircraft slides out of the top of the frame
    { from: -0.12, to: 3.4, name: 'exit', fn: (c) => { const lag = Math.max(0, c.t); const pos = c.ac([3.4, -1.5 + lag * 0.5, edge + 6.4 - lag * 0.4]); const p = v3.add(c.s.player.pos, v3.scale(v3.sub(c.s.buddies[1]?.pos ?? c.s.player.pos, c.s.player.pos), 0.25)); return { pos, target: v3.add(p, [0, lerp(0.9, 0, smoothstep(0, 0.8, c.t)), 0]), up: [0, 1, 0], fov: lerp(64, 30, smoothstep(0.35, 2.4, c.t)), shake: 0.45 }; } },
  ];
}

/** Mounted on the airframe, panning down with the falling jumper while the ship flies on. */
const exitShot = (from: number, to: number, mount: V3): Shot => ({ from, to, name: 'exit', fn: (c) => {
  const lag = Math.max(0, c.t); const pos = c.ac([mount[0], mount[1] - lag * 0.16, mount[2]]); /* sinks a little: any higher and the wing comes down over the lens */ const p = c.s.player.pos; const lead = smoothstep(0.0, 1.5, c.t); return { pos, target: v3.add(p, v3.scale(c.s.player.vel, 0.0)), up: [0, 1, 0], fov: lerp(50, 23, lead), shake: 0.42 };
} });

export function storyboard(site: SiteDef, door: V3, doorHeight: number, span: number): Shot[] {
  const R = AIRCRAFT_GEOMETRY[site.aircraft].ramp; if (R) return ramp(R.hinge, R.hinge + R.length);
  return site.aircraft === 'as350' || site.aircraft === 'b3everest' ? skid(door) : sideDoor(door, doorHeight, span);
}

/** Title backdrop: a slow orbit around the ship on its way in. */
export const titleShot = (c: ShotCtx): Frame => { const an = c.time * 0.035 + 0.7, r = 34; const a = c.ac([0, 0.6, 0]); return { pos: [a[0] + Math.cos(an) * r, a[1] + 7 + 4 * Math.sin(c.time * 0.05), a[2] + Math.sin(an) * r], target: v3.add(a, [0, -3, 0]), fov: 44, shake: 0.1 }; };
export { headingDir, clamp, quat };

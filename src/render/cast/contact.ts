// Where hands and feet can hold on. Aircraft-local metres (+X right, +Y up, -Z forward), origin as in src/sim/geometry.ts.
// Built from the anchors the aircraft model publishes; every hand picks the bar it can reach, so choreography changes stay in contact.
import { clamp, v3 } from '../../engine/math.ts';
import type { V3 } from '../../engine/math.ts';
import { AIRCRAFT_GEOMETRY } from '../../sim/geometry.ts';
import type { AircraftKind } from '../../sim/types.ts';

export interface Bar { name: string; a: V3; b: V3; /** people who may use it */ who: number[]; /** made for one hand: 0 right, 1 left */ hand?: number }
export interface Step { who: number[]; /** exact spots for the right and left sole */ feet?: [V3, V3]; y: number; x0: number; x1: number; z0: number; z1: number }
/** side = left rear door, skid = helicopter, ramp = out of the back over a lowered ramp */
export type Layout = 'side' | 'skid' | 'ramp';
export interface Holds { bars: Bar[]; steps: Step[]; layout: Layout; heli: boolean; door: V3 }
export const layoutOf = (kind: AircraftKind): Layout => (AIRCRAFT_GEOMETRY[kind].doorSide === 0 ? 'ramp' : kind === 'as350' || kind === 'b3everest' ? 'skid' : 'side');
export type Anchors = Record<string, { anchors: Record<string, V3>; doorOpening?: { x: number; y: [number, number]; z: [number, number] } }>;

const up = (p: V3, d: number): V3 => [p[0], p[1] + d, p[2]];
const vertical = (name: string, p: V3, h: number, who: number[]): Bar => ({ name, a: up(p, -h), b: up(p, h), who });

export function holds(kind: AircraftKind, all: Anchors | null): Holds {
  const layout = layoutOf(kind); const g = AIRCRAFT_GEOMETRY[kind], heli = layout === 'skid', info = all?.[kind], A = info?.anchors ?? {}, bars: Bar[] = [], steps: Step[] = [], D = g.door;
  if (layout === 'ramp') { // a flat floor to the very edge; the seat frames to hold while sitting, rails along both walls of the ramp, its two hydraulic struts
    (['player', 'cam', 'front', 'friend_b'] as const).forEach((n, who) => { const r = A[`a_${n}_seat_grip_r`], l = A[`a_${n}_seat_grip_l`]; if (r && l) { const a = r[2] < l[2] ? r : l, b = a === r ? l : r; bars.push({ name: 'seat', a: [a[0], a[1], a[2] - 0.1], b: [b[0], b[1], b[2] + 0.1], who: [who] }); } });
    for (const s of ['l', 'r']) { const a = A[`a_hinge_grip_${s}`], b = A[`a_ramp_grip_${s}`]; if (a && b) bars.push({ name: 'wall', a, b, who: [1] }); } bars.push({ name: 'strut', a: [1.43, 0.12, 7.72], b: [1.66, 2.2, 6.45], who: [1] });
    return { bars, steps, layout, heli: false, door: D };
  }
  const open = info?.doorOpening ?? { x: D[0], y: [0, g.doorSize[1]] as [number, number], z: [D[2] - g.doorSize[0] / 2, D[2] + g.doorSize[0] / 2] as [number, number] };
  // grips the aircraft model made for a role and a hand; above the door they lie along the fuselage, beside it they stand upright
  const roles: [string, number[]][] = [['cam', [1]], ['front', [2]], ['player', [0]], ['friend_b', [3]]]; const has: Record<string, boolean> = {};
  for (const [n, who] of roles) {
    (['r', 'l'] as const).forEach((h, hand) => { const p = A[`a_${n}_grip_${h}`]; if (!p) return; has[n] = true; const along: V3 = p[1] > open.y[1] ? [0, 0, 0.09] : [0, 0.07, 0]; bars.push({ name: `${n}_${h}`, a: v3.sub(p, along), b: v3.add(p, along), who, hand: !heli && (n === 'player' || n === 'friend_b') ? undefined : hand }); });
    const sr = A[`a_${n}_step_r`], sl = A[`a_${n}_step_l`]; if (sl && sr) steps.push({ who, feet: [sr, sl], y: (sl[1] + sr[1]) / 2, x0: Math.min(sl[0], sr[0]), x1: Math.max(sl[0], sr[0]), z0: Math.min(sl[2], sr[2]), z1: Math.max(sl[2], sr[2]) });
  }
  const st = A.a_step ?? (heli ? [-1.14, -0.66, -0.95] : [D[0] - 0.35, -0.31, D[2] + 0.2]) as V3;
  if (heli) {
    const fr = A.a_float_grip_l ?? [-1.0, 0.87, -1.6], rr = A.a_float_grip_r ?? [-0.92, 1.33, -0.38];
    for (const s of [1, -1]) { const m = (p: V3): V3 => [p[0] * s, p[1], p[2]]; bars.push({ name: 'pillar' + s, a: m([fr[0], fr[1] - 0.3, fr[2]]), b: m([fr[0], fr[1] + 0.22, fr[2]]), who: [0, 1, 2, 3] }, { name: 'rear' + s, a: m([rr[0], rr[1] - 0.45, rr[2]]), b: m([rr[0], rr[1] + 0.02, rr[2]]), who: [0, 1, 2, 3] }, { name: 'gutter' + s, a: m([open.x, open.y[1] - 0.02, open.z[0] + 0.12]), b: m([open.x, open.y[1] - 0.02, open.z[1] - 0.1]), who: [0, 1, 2, 3] }); steps.push({ who: [0, 1, 2, 3], y: st[1], x0: Math.min(st[0] * s - 0.03, st[0] * s + 0.03), x1: Math.max(st[0] * s - 0.03, st[0] * s + 0.03), z0: st[2] - 1.35, z1: st[2] + 0.9 }); }
  } else {
    const l = A.a_float_grip_l, r = A.a_float_grip_r; const outer = [0, has.cam ? -1 : 1, has.front ? -1 : 2];
    if (l && r) { const d = v3.norm(v3.sub(r, l)); bars.push({ name: 'rail', a: v3.mad(l, d, -0.40), b: v3.mad(r, d, 0.36), who: [outer[1], outer[2]] }); }
    const dl = A.a_float_grip_door_l, dr = A.a_float_grip_door_r; if (dl) bars.push(vertical('doorF', dl, 0.2, [0, outer[2], 3])); if (dr) bars.push(vertical('doorR', dr, 0.2, [outer[1]]));
    const ix = open.x + 0.115; bars.push({ name: 'inF', a: [ix, 0.6, open.z[0] - 0.06], b: [ix, 1.0, open.z[0] - 0.06], who: [0, 2, 3] }, { name: 'inR', a: [ix, 0.6, open.z[1] + 0.06], b: [ix, 1.0, open.z[1] + 0.06], who: [0, 1, 3] });
    const zr = kind === 'twinotter' ? 1.385 : 1.205; for (const x of [-0.33, 0.33]) bars.push({ name: 'over' + x, a: [x, zr, D[2] - 4.2], b: [x, zr, open.z[1] - 0.05], who: [0, 1, 2, 3] });
    steps.push({ who: [1, 2], y: st[1], x0: st[0] - 0.05, x1: st[0] + 0.05, z0: open.z[0] + 0.02, z1: open.z[1] + 0.40 });
  }
  return { bars, steps, layout, heli, door: D };
}

export interface Grip { bar: Bar; p: V3; axis: V3 }
/** Closest point of the best bar to `want`. `keep` is the bar held now, `free` keeps two hands apart on one bar. */
export function pick(h: Holds, who: number, hand: number, want: V3, max: number, keep: Bar | null, free: V3 | null, allow: (b: Bar) => boolean, heads: { c: V3; r: number }[] = [], swap = false): Grip | null {
  let best: Grip | null = null, cost = max;
  for (const bar of h.bars) {
    if (!bar.who.includes(who) || (bar.hand === undefined ? hand : swap ? 1 - bar.hand : bar.hand) !== hand || !allow(bar)) continue; const d = v3.sub(bar.b, bar.a), L = v3.len(d), u = v3.scale(d, 1 / L); let k = clamp(v3.dot(v3.sub(want, bar.a), u), Math.min(0.05, L * 0.3), Math.max(L - 0.05, L * 0.7));
    if (free) { const f = v3.dot(v3.sub(free, bar.a), u); if (v3.dist(v3.mad(bar.a, u, f), free) < 0.06 && Math.abs(k - f) < 0.17) { const s = k >= f ? 1 : -1; k = f + s * 0.17; if (k > L - 0.03 || k < 0.03) k = f - s * 0.17; if (k > L || k < 0) continue; } }
    if (L > 0.5 && heads.some((q) => v3.dist(v3.mad(bar.a, u, k), q.c) < q.r)) { let bk = NaN; for (let o = 0.06; o < 0.55 && Number.isNaN(bk); o += 0.06) for (const s of [1, -1]) { const kk = k + s * o; if (kk > 0.03 && kk < L - 0.03 && !heads.some((q) => v3.dist(v3.mad(bar.a, u, kk), q.c) < q.r)) { bk = kk; break; } } if (Number.isNaN(bk)) continue; k = bk; }
    const p = v3.mad(bar.a, u, k); const c = v3.dist(p, want) - (bar === keep ? 0.16 : 0) - (bar.hand === undefined ? 0 : 0.14); if (c < cost) { cost = c; best = { bar, p, axis: u }; }
  }
  return best;
}
/** Which hand takes which of the two grips made for this person: the crossing-free assignment, with some reluctance to change. */
export function crossed(h: Holds, who: number, side: number, shR: V3, shL: V3, now: boolean): boolean {
  const own = h.bars.filter((b) => b.hand !== undefined && b.who.includes(who) && Math.sign(b.a[0]) === side); const r = own.find((b) => b.hand === 0), l = own.find((b) => b.hand === 1); if (!r || !l) return false; const c = (b: Bar) => v3.scale(v3.add(b.a, b.b), 0.5);
  const straight = Math.max(v3.dist(shR, c(r)), v3.dist(shL, c(l))), cross = Math.max(v3.dist(shR, c(l)), v3.dist(shL, c(r))); return now ? cross < straight + 0.07 : cross < straight - 0.07;
}
/** Middle and foremost station of the grips made for this person, once they are in the opening. */
export function roleGrips(h: Holds, who: number, side: number): { mid: V3; front: number } | null { const own = h.bars.filter((b) => /^(cam|front|player|friend_b)_/.test(b.name) && b.who.includes(who) && Math.sign(b.a[0]) === side); if (!own.length) return null; const c = own.map((b) => v3.scale(v3.add(b.a, b.b), 0.5)); return { mid: v3.scale(c.reduce((a, b) => v3.add(a, b)), 1 / c.length), front: Math.min(...c.map((q) => q[2])) }; }
/** The step a floater stands on, if the body is outside. */
export const stepFor = (h: Holds, who: number, p: V3): Step | null => { let b: Step | null = null, d = 0.62; for (const s of h.steps) if (s.who.includes(who)) { const dx = Math.max(s.x0 - p[0], 0, p[0] - s.x1), dz = Math.max(s.z0 - p[2], 0, p[2] - s.z1); const c = Math.hypot(dx, dz); if (c < d) { d = c; b = s; } } return b; };

/** Move a point out of a set of spheres (helmets, shoulders). */
export function pushOut(p: V3, spheres: { c: V3; r: number }[]): V3 { for (const s of spheres) { const d = v3.sub(p, s.c), l = v3.len(d); if (l < s.r) p = v3.mad(s.c, l > 1e-3 ? v3.scale(d, 1 / l) : [0, 1, 0], s.r); } return p; }

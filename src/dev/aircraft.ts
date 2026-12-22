// Aircraft viewer. ?kind=twinotter|caravan|as350|b3everest&door=0..1&light=red&rate=176&alt=3900&hdg=292&view=q34&light=off&anchors=1
// Views: any cam_* anchor, or q34 side front rear below top nose door engine. `__dev.view('cam_wing', { door: 1, light: 'green' })` between shots.
import { DEG, quat, v3, type V3 } from '../engine/math.ts';
import type { AircraftKind, AircraftState } from '../sim/types.ts';
import { AircraftModule } from '../render/aircraft/index.ts';
import { devPage } from './harness.ts';

const EXT: Record<string, { from: V3; at: V3; fov: number }> = {
  q34: { from: [-13.5, 4.2, -13.5], at: [0, 0.9, 1.3], fov: 42 }, side: { from: [-20, 1.6, 1.6], at: [0, 1, 1.6], fov: 42 }, front: { from: [-3.6, 1.6, -17], at: [0, 1, 0], fov: 42 }, rear: { from: [-11, 5.4, 17], at: [0, 0.8, 1], fov: 42 }, right: { from: [15, 3, -9], at: [0, 0.8, 1.2], fov: 42 },
  below: { from: [-9.5, -11, -7], at: [0, 0.4, 1.2], fov: 46 }, top: { from: [-8, 16, 5], at: [0, 0.4, 1.4], fov: 46 }, nose: { from: [-4.4, 1.4, -6.6], at: [0, 0.75, -2.4], fov: 42 }, door: { from: [-4.6, 1.15, 1.0], at: [-0.75, 0.55, 2.6], fov: 44 }, engine: { from: [-5.6, 1.5, -4.0], at: [-2.2, 1.6, -0.7], fov: 42 }, jumplight: { from: [0.35, 1.05, 1.1], at: [-0.8, 0.85, 2.5], fov: 62 }, sill: { from: [-0.35, 1.25, 2.0], at: [-2.2, -1.2, 2.9], fov: 68 }, far: { from: [-300, 40, -160], at: [0, 0, 0], fov: 8 },
};
/** The storyboard's camera set-ups (src/cine/storyboard.ts, middle of each shot) without the cast: sb_wing sb_cabin sb_door|sb_cockpit sb_outside sb_ready. */
const storyboard = (heli: boolean, z: number, h: number, span: number): typeof EXT => heli
  ? { sb_wing: { from: [-2.38, -0.48, -3.1], at: [-0.68, 0.2, 0.55], fov: 58 }, sb_cabin: { from: [0.28, 1.19, -1.62], at: [-0.46, 1, -0.53], fov: 62 }, sb_cockpit: { from: [0.02, 1.18, -1.25], at: [0.03, 0.88, -4.95], fov: 64 }, sb_outside: { from: [-4.08, -1.35, -3.3], at: [-0.83, 0.65, -0.95], fov: 50 }, sb_ready: { from: [-4.98, 0.4, -3.65], at: [-1.03, 0.71, -1.2], fov: 34 } }
  : { sb_wing: { from: [-span * 0.3, 1.52, -1.6], at: [-0.5, 0.18, z + 2.8], fov: 60 }, sb_cabin: { from: [0.39, h - 0.22, z + 0.5], at: [0.05, h - 0.47, z - 2.25], fov: 48 }, sb_door: { from: [0.56, 0.82, z + 0.07], at: [-1.9, 0.3, z - 0.08], fov: 72 }, sb_outside: { from: [-5, -2.1, z + 3.2], at: [-0.7, 0.88, z - 0.15], fov: 48 }, sb_ready: { from: [-5.7, 0.69, z + 0.5], at: [-0.75, 0.87, z + 0.09], fov: 33 } };
/** C-130: beauty views and the storyboard's ramp set-ups (hinge z 5.3, edge z 8.6). */
const hercules: typeof EXT = {
  q34: { from: [-27, 7, -27], at: [0, 1.8, 2], fov: 44 }, side: { from: [-44, 3, 2], at: [0, 2.6, 2.4], fov: 42 }, front: { from: [-8, 1.5, -40], at: [0, 2.4, 0], fov: 44 }, rear: { from: [-20, 7, 36], at: [0, 2.6, 3], fov: 42 }, right: { from: [30, 5, -20], at: [0, 2, 2], fov: 44 }, below: { from: [-18, -21, -12], at: [0, 1.5, 2.5], fov: 50 }, top: { from: [-16, 32, 12], at: [0, 1.5, 3], fov: 50 },
  nose: { from: [-9.5, 2.6, -17.5], at: [0, 1.6, -7.5], fov: 42 }, engine: { from: [-13.5, 1.9, -9.5], at: [-6.8, 2.5, -1.5], fov: 46 }, far: { from: [-420, 60, -260], at: [0, 0, 0], fov: 8 }, jumplight: { from: [0.3, 1.6, 3.2], at: [-1.6, 1.8, 5.6], fov: 55 },
  sb_hold: { from: [0.52, 1.73, -4.6], at: [-0.05, 1.08, 2.95], fov: 58 }, sb_ramp: { from: [0.08, 1.59, -1.4], at: [0, 1.26, 9.1], fov: 60 }, sb_tail: { from: [3.4, -3.85, 19.8], at: [0, 1.25, 7.7], fov: 44 }, sb_boots: { from: [0.63, 0.25, 7.95], at: [-0.17, 1, 2.7], fov: 62 }, sb_side: { from: [1.39, 1.48, 8.3], at: [-0.32, 1.42, 4.8], fov: 40 }, sb_run: { from: [1.11, 0.43, 9.05], at: [0, 0.9, 5.3], fov: 58 }, sb_exit: { from: [3.4, -1.5, 15], at: [0, 0.9, 8.8], fov: 64 },
};
interface Opts { door?: number; light?: AircraftState['jumpLight']; rate?: number; hdg?: number; bank?: number; pitch?: number; exp?: number; kind?: AircraftKind }

devPage((e, q) => {
  const kind = (q.get('kind') ?? e.site.aircraft) as AircraftKind; const heli = kind === 'as350' || kind === 'b3everest'; const ship = new AircraftModule(kind); e.add(ship); const n = (k: string, d: number) => +(q.get(k) ?? d); let hdg = n('hdg', e.site.jumpRun.heading), bank = 0, pitch = -2.2, view = q.get('view') ?? 'q34';
  const s: AircraftState = { kind, pos: [0, e.site.lzAlt + n('up', e.site.exitAGL), 0], vel: [0, 0, 0], quat: [0, 0, 0, 1], angVel: [0, 0, 0], heading: hdg, airspeed: 50, door: n('door', 1), jumpLight: (q.get('light') ?? 'red') as AircraftState['jumpLight'], power: 0.35, propAngle: 0.3, propRate: n('rate', heli ? 41.3 : kind === 'c130' ? 106.8 : 176) }; ship.state = s;
  Object.assign(EXT, kind === 'caravan' ? storyboard(false, 2.35, 1.32, 15.88) : storyboard(heli, 2.75, 1.5, 19.8));
  if (kind === 'c130') Object.assign(EXT, hercules);
  const place = () => {
    s.quat = quat.hpr(hdg, pitch, bank); const c = e.camera; const v = ship.view(view); if (v) { c.pos = v.pos; c.quat = v.quat; c.fovY = v.fovY; c.near = 0.04; return; }
    const x = EXT[view] ?? EXT.q34; const k = heli ? 0.72 : 1; const from: V3 = view === 'door' && heli ? [-4.2, 0.9, -2.4] : view === 'nose' && heli ? [-3.9, 1.3, -6.4] : kind !== 'c130' && ['q34', 'side', 'front', 'rear', 'right', 'below', 'top'].includes(view) ? v3.scale(x.from, k) : x.from; const at: V3 = view === 'door' && heli ? [-0.6, 0.45, -0.9] : x.at; const d = v3.sub(at, from);
    c.pos = v3.add(s.pos, quat.rotate(s.quat, from)); c.quat = quat.mul(s.quat, quat.hpr(Math.atan2(d[0], -d[2]) / DEG, Math.atan2(d[1], Math.hypot(d[0], d[2])) / DEG, 0)); c.fovY = x.fov * DEG; c.near = 0.05;
  };
  e.shadowFocus = [...s.pos]; e.dynRadius = kind === 'c130' ? [13, 80] : [6, 24];
  Object.assign(window.__dev, { ship, state: s, place, view(name: string, o: Opts = {}) { view = name; if (o.door !== undefined) s.door = o.door; if (o.light) s.jumpLight = o.light; if (o.rate !== undefined) s.propRate = o.rate; if (o.hdg !== undefined) hdg = o.hdg; if (o.bank !== undefined) bank = o.bank; if (o.pitch !== undefined) pitch = o.pitch; e.look.fixedExposure = o.exp ?? e.look.fixedExposure; place(); e.cutTo(); } });
}, (e, dt) => { const d = window.__dev as unknown as { state: AircraftState; place: () => void }; if (!d.state) return; d.state.propAngle += d.state.propRate * dt; d.place(); e.shadowFocus = [...d.state.pos]; });

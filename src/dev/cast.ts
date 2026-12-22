// People viewer. The real sim drives the real animation; the camera orbits a person or rides in the player's eyes.
//   ?phase=freefall|aircraft|exit|deploy|canopy|landed &at=<s into it> &who=0..3 &az=30 &el=10 &dist=3 &up=0.2 &fp=1 &cold=1 &lod=0|1|2
//   __dev.go({phase, at, alt, x, y, toggleL, toggleR, boost, pull})  __dev.orbit({who, az, el, dist, up, fov, fp, look:[yaw,pitch]})  __dev.hint({...})
import { Cast } from '../render/cast/cast.ts';
import { DEG, quat, v3 } from '../engine/math.ts';
import type { V3 } from '../engine/math.ts';
import { createSim, neutralInput } from '../sim/index.ts';
import type { Phase } from '../sim/index.ts';
import { devPage } from './harness.ts';

type Go = { phase?: Phase; at?: number; alt?: number; pull?: number; x?: number; y?: number; toggleL?: number; toggleR?: number; boost?: boolean; /** full brakes below this height, m */ flareAt?: number; surface?: 'grass' | 'water' };
const orb = { who: 0, az: 30, el: 8, dist: 3.2, up: 0, fov: 40, fp: 0, look: [0, 0] as number[], body: 0, at: '' }; let sim: ReturnType<typeof createSim>, cast: Cast; const input = neutralInput(); let run = 1, flareAt = 0; let surf: 'grass' | 'water' = 'grass';
const flare = () => { if (flareAt && sim.state.phase === 'canopy' && sim.state.player.altAGL < flareAt) input.toggleL = input.toggleR = 1; };
devPage((e, q) => {
  const ground = (x: number, z: number) => e.groundAt(x, z); sim = createSim(e.site, { groundAlt: ground, surface: () => surf }, { twistChance: 0 }); const n = (k: string, d: number) => +(q.get(k) ?? d);
  cast = new Cast(() => sim.state, undefined, q.get('cold') ? true : undefined); cast.lod = n('lod', 0); e.add(cast); Object.assign(orb, { who: n('who', 0), az: n('az', 30), el: n('el', 8), dist: n('dist', 3.2), up: n('up', 0), fov: n('fov', 40), fp: n('fp', 0) }); e.dynRadius = [2.2, 14];
  const go = (o: Go) => { surf = o.surface ?? 'grass'; flareAt = o.flareAt ?? 0; Object.assign(input, neutralInput(), { x: o.x ?? 0, y: o.y ?? 0, toggleL: o.toggleL ?? 0, toggleR: o.toggleR ?? 0, boost: !!o.boost }); if (o.phase) sim.debugStart(o.phase, { altAGL: o.alt }); cast.people.length && cast.reset(); const at = o.at ?? 1; const N = Math.round(at * 60); for (let i = 0; i < N; i++) { flare(); sim.step(1 / 60, { ...input, pull: o.pull !== undefined && i === Math.round(o.pull * 60) }); if (N - i < 240 && cast.people.length) cast.animate(1 / 60); } e.cutTo(); };
  Object.assign(window.__dev, { go, orbit: (o: Partial<typeof orb>) => { Object.assign(orb, o); e.cutTo(); }, hint: (h: object, who = orb.who) => { Object.assign(cast.animators[who].hints, h); for (let i = 0; i < 90; i++) { sim.step(1 / 60, input); cast.animate(1 / 60); } }, run: (v: number) => { run = v; }, /** blinkL blinkR smileL smileR open browL browR relax */ face: (w: number[] | null, who = orb.who) => { cast.animators[who].mimic.force = w; e.cutTo(); }, cast: () => cast, sim: () => sim, stats: () => cast.stats }); go({ phase: (q.get('phase') ?? 'freefall') as Phase, at: n('at', 2), alt: q.get('agl') ? n('agl', 0) : undefined });
}, (e, dt) => {
  input.lookYaw = orb.look[0] * DEG; input.lookPitch = orb.look[1] * DEG; flare(); if (run) sim.step(dt * run, input); const s = sim.state; if (!cast.people.length) return; cast.animate(dt * run * s.timeScale); const p = orb.who ? s.buddies[orb.who - 1] : s.player; const c = e.camera; e.shadowFocus = v3.copy(p.pos); c.fovY = orb.fov * DEG; cast.firstPerson = !!orb.fp;
  if (orb.fp) { c.pos = cast.getAttach('eyes'); c.near = 0.03; const h = cast.getAttachRot('head'); c.quat = quat.mul(h, quat.hpr(orb.look[0], orb.look[1])); return; }
  c.near = 0.05; const a = orb.az * DEG, el = orb.el * DEG; const d: V3 = [Math.sin(a) * Math.cos(el), Math.sin(el), -Math.cos(a) * Math.cos(el)]; const hd = quat.axisAngle([0, 1, 0], -p.heading * DEG); const dir = orb.body === 2 ? quat.rotate(cast.getAttachRot('head', orb.who), d) : orb.body ? quat.rotate(p.quat, d) : quat.rotate(hd, d); const at = orb.at ? cast.getAttach(orb.at, orb.who) : v3.add(p.pos, orb.body ? quat.rotate(p.quat, [0, orb.up, 0]) : [0, orb.up, 0]);
  c.pos = v3.mad(at, dir, orb.dist); c.quat = quat.look(v3.neg(dir), orb.body === 2 ? quat.rotate(cast.getAttachRot('head', orb.who), [0, 1, 0]) : orb.body ? quat.rotate(p.quat, [0, 1, 0]) : [0, 1, 0]);
});

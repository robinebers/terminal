// @ts-nocheck — runs in node, which has no type package here
// node src/render/cast/contact.test.ts — the 30 s before the exit, measured: hands on their bars, soles on their floor, no hand inside a helmet.
import fs from 'node:fs';
import path from 'node:path';
import { quat, v3 } from '../../engine/math.ts';
import { createSim, neutralInput } from '../../sim/index.ts';
import { SITES } from '../../sites/index.ts';
import { AIRCRAFT_GEOMETRY } from '../../sim/geometry.ts';
import { CastAnimator } from './anim.ts';
import { holds } from './contact.ts';
import { Skeleton } from './skeleton.ts';
const ROOT = path.resolve(import.meta.dirname, '../../..'); const js = (b) => JSON.parse(fs.readFileSync(`${ROOT}/public/assets/cast/cast_${b}.json`, 'utf8')); const A = JSON.parse(fs.readFileSync(`${ROOT}/public/assets/aircraft/anchors.json`, 'utf8')); if (!A.c130 && fs.existsSync(`${ROOT}/public/assets/aircraft/c130.anchors.json`)) A.c130 = JSON.parse(fs.readFileSync(`${ROOT}/public/assets/aircraft/c130.anchors.json`, 'utf8'));
const verbose = process.argv.includes('-v'); const pc = (a, q) => (a.length ? a.sort((x, y) => x - y)[Math.floor((a.length - 1) * q)] : NaN);
for (const id of ['palm', 'canyon', 'alps', 'giza']) {
  const site = SITES[id]; const ramp = site.aircraft === 'c130', slip = [[], [], [], []], falls = [[], [], [], []], arms = [[], []], prev = [[], [], [], []]; let past = -9; const sim = createSim(site, { groundAlt: () => site.lzAlt, surface: () => 'grass' }, { twistChance: 0 }); const g = holds(site.aircraft, A); const an = ['m', 'm', 'f', 'm'].map((b, i) => new CastAnimator(new Skeleton(js(b)), i)); sim.startJumpRun(); const hand = [[], [], [], []], foot = [[], [], [], []], hit = [], hold = [0, 0, 0, 0]; let N = 0; const log = {};
  for (let f = 0; f < 60 * 31.4; f++) {
    const s = sim.step(1 / 60, neutralInput()); const ac = s.aircraft; const P = (i) => (i ? s.buddies[i - 1] : s.player); const crew = an.map((a, k) => ({ anim: a, p: P(k), canopy: k ? s.buddyCanopies[k - 1] : s.canopy })); an.forEach((a, i) => a.update({ s, index: i, person: P(i), canopy: crew[i].canopy, crew, holds: g }, 1 / 60)); N++;
    if (ramp) an.forEach((a, i) => { // the run: does a boot that carries weight stay where it is, how many footfalls, does one land beyond the edge
      const p = P(i), ex = AIRCRAFT_GEOMETRY.c130.jumpers[i].exitAt; if (i === 1 || s.t < ex - 1.3 || s.t > ex - 0.14) return;
      for (let k = 0; k < 2; k++) { const w = a.world(p, k ? 'toeL' : 'toeR'), L = quat.rotate(quat.conj(ac.quat), v3.sub(w, ac.pos)); const c = (((a.stride + k * 0.5) % 1) + 1) % 1; const down = c < 0.31; const q = prev[i][k]; if (q && down && q.down) { if (c > 0.05 && c < 0.22) slip[i].push(Math.hypot(L[0] - q.L[0], L[2] - q.L[2]) * 60); } if (down && q && !q.down) falls[i].push(+(s.t).toFixed(2)); if (down) past = Math.max(past, L[2]); prev[i][k] = { L, down }; }
    });
    if (ramp && s.t > -4.8 && s.t < -1.5) for (let k = 0; k < 2; k++) { const m = crew[k ? 2 : 3]; arms[k].push(v3.dist(an[0].world(P(0), k ? 'handL' : 'handR'), m.anim.world(m.p, k ? 'ringR' : 'ringL'))); }
    an.forEach((a, i) => {
      if (s.t > AIRCRAFT_GEOMETRY[ac.kind].jumpers[i].exitAt - 0.45) return; const p = P(i); let any = false; const names = [];
      for (let k = 0; k < 2; k++) { const gr = a.grips[k]; if (gr && a.lock[k] > 0.97 && a.handW[k] > 0.9) { any = true; names.push((k ? 'L:' : 'R:') + gr.bar.name); hand[i].push(v3.dist(a.world(p, k ? 'handL' : 'handR'), v3.add(ac.pos, quat.rotate(ac.quat, gr.p)))); }
        const q = a.plants[k]; if (q && q.s < 0 && a.legW > 0.95) { const w = a.world(p, k ? 'soleL' : 'soleR'); const L = quat.rotate(quat.conj(ac.quat), v3.sub(w, ac.pos)); foot[i].push(Math.abs(L[1] - (a.step ? a.step.y : 0))); }
        for (let o = 0; o < 4; o++) { const m = crew[o]; const hq = quat.mul(m.p.quat, m.anim.sk.rot[m.anim.sk.ix.head]); const c = v3.add(m.anim.world(m.p, 'head'), quat.rotate(hq, [0, 0.105, -0.015])); const d = v3.dist(a.world(p, k ? 'handL' : 'handR'), c); if (d < 0.125) hit.push([+s.t.toFixed(1), i, k ? 'L' : 'R', o, +d.toFixed(3)]); } }
      if (any) hold[i]++; if (f % 60 === 0) (log[i] ??= []).push(`${Math.round(s.t)}:${names.join('+') || a.cue.act || '-'}`);
    });
  }
  if (ramp) console.log(`ramp run: planted boot slips p95 ${[0, 2, 3].map((i) => pc(slip[i], 0.95).toFixed(2)).join(' / ')} m/s, footfalls ${[0, 2, 3].map((i) => falls[i].join(',')).join('  |  ')}, furthest sole at z ${past.toFixed(2)} (edge ${AIRCRAFT_GEOMETRY.c130.door[2]}), player's hands to the neighbours' 3-rings p50 ${pc(arms[0], 0.5).toFixed(2)} / ${pc(arms[1], 0.5).toFixed(2)} m`);
  console.log(id, site.aircraft); for (let i = 0; i < 4; i++) console.log(`  person ${i}: gripping ${((hold[i] / N) * 100).toFixed(0)}% of the time, hand-bar p95 ${(pc(hand[i], 0.95) * 1000).toFixed(0)} mm, sole-floor p50 ${(pc(foot[i], 0.5) * 1000).toFixed(0)} p95 ${(pc(foot[i], 0.95) * 1000).toFixed(0)} mm`); const u = new Map(); for (const h of hit) { const k = `${h[1]}${h[2]}->${h[3]}`; if (!u.has(k) || u.get(k)[4] > h[4]) u.set(k, h); } console.log('  hand inside helmet:', hit.length, [...u.values()].slice(0, 6).map((x) => x.join(' ')).join(' | ')); if (verbose) for (let i = 0; i < 4; i++) console.log('  ', i, log[i].join(' '));
}

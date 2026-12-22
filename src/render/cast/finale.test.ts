// @ts-nocheck — runs in node, which has no type package here
// node src/render/cast/finale.test.ts — the ending, measured: every joy and every way to land. Do planted feet stay put, does a hand end up
// inside the helmet or the chest, does anything snap, and does a jump in time show the same pose as playing through?
import fs from 'node:fs';
import path from 'node:path';
import { quat, v3 } from '../../engine/math.ts';
import { createSim, neutralInput } from '../../sim/index.ts';
import { SITES } from '../../sites/index.ts';
import { CastAnimator } from './anim.ts';
import { Skeleton } from './skeleton.ts';
const ROOT = path.resolve(import.meta.dirname, '../../..'); const js = (b) => JSON.parse(fs.readFileSync(`${ROOT}/public/assets/cast/cast_${b}.json`, 'utf8')); const J = { m: js('m'), f: js('f') };
const pc = (a, q) => (a.length ? [...a].sort((x, y) => x - y)[Math.floor((a.length - 1) * q)] : 0); let bad = 0; const site = SITES.palm;
function play(kind, joy, build, from = 0, seconds = 24) {
  const sim = createSim(site, { groundAlt: () => site.lzAlt, surface: () => (kind === 'splash' ? 'water' : 'grass') }, { twistChance: 0 }); sim.debugStart('landed'); if (kind === 'slide' || kind === 'tumble') sim.landing.outcome = sim.state.stats.outcome = kind;
  const an = new CastAnimator(new Skeleton(J[build]), 0); an.joy = joy; const r = { slide: [], sole: [], head: [], chest: [], fast: [0, '', 0], poses: new Map(), under: [9, 0] }; let prev = null, lens = null;
  for (let f = 1; f <= 60 * seconds; f++) {
    const s = sim.step(1 / 60, neutralInput()), p = s.player; lens ??= v3.add(p.pos, quat.rotate(quat.hpr(p.heading + 180 - 45, 0), [0, 0.3, -5.5])); if (s.phaseT < from) continue;
    an.update({ s, index: 0, person: p, canopy: s.canopy, crew: [{ anim: an, p, canopy: s.canopy }], holds: null, lens }, 1 / 60); const sk = an.sk, I = sk.ix; const T = s.phaseT; if (sk.pos.some((q) => !q.every(Number.isFinite))) { console.log('NaN', kind, joy, T); process.exit(1); }
    const foot = [0, 1].map((k) => an.world(p, k ? 'soleL' : 'soleR')); const G = sk.rot[I.spine_03], c0 = sk.pos[I.spine_03];
    if (T > 0.8 && kind !== 'splash') for (let k = 0; k < 2; k++) { const u = foot[k][1] - p.groundAlt; if (u < r.under[0]) r.under = [u, T]; }
    if (prev) {
      if (an.legW > 0.97 && an.runW < 0.02) for (let k = 0; k < 2; k++) { const q = an.plants[k]; if (q && q.s < 0 && prev.s[k] < 0) { r.slide.push(Math.hypot(foot[k][0] - prev.foot[k][0], foot[k][2] - prev.foot[k][2]) * 60); r.sole.push(Math.abs(foot[k][1] - p.groundAlt)); } }
      for (let j = 0; j < sk.n; j++) { const n = J[build].joints[j].name; if (n.startsWith('end_') || /_0\d_|twist/.test(n)) continue; const v = (2 * Math.acos(Math.min(1, Math.abs(sk.rot[j].reduce((a, x, i) => a + x * prev.rot[j][i], 0)))) * 60 * 180) / Math.PI; if (v > r.fast[0]) r.fast = [v, n, T]; }
    }
    for (let k = 0; k < 2; k++) { const h = sk.socket(k ? 'handL' : 'handR'), c = v3.add(sk.pos[I.head], quat.rotate(sk.rot[I.head], [0, 0.105, -0.015])); r.head.push([v3.dist(h, c), +T.toFixed(2), k]); const l = quat.rotate(quat.conj(G), v3.sub(h, c0)); if (l[1] > -0.12 && l[1] < 0.22) r.chest.push([Math.max(Math.abs(l[0]) / (0.095 * J[build].height), Math.abs(l[2] + 0.02) / (0.083 * J[build].height)), +T.toFixed(2), k]); }
    prev = { foot, rot: sk.rot.map((q) => [...q]), s: an.plants.map((q) => q?.s ?? 0) }; r.poses.set(f, sk.pos.map((q) => [...q]));
  }
  return r;
}
for (const [kind, joys] of [['standup', ['fists', 'pump', 'helmet', 'bow']], ['slide', ['pump', 'helmet']], ['tumble', ['pump']], ['splash', ['fists']]]) for (const joy of joys) for (const b of joy === 'fists' || joy === 'helmet' ? ['m', 'f'] : ['m']) {
  const r = play(kind, joy, b), head = r.head.reduce((a, x) => (x[0] < a[0] ? x : a)), chest = r.chest.reduce((a, x) => (x[0] < a[0] ? x : a), [9]);
  const cut = kind === 'standup' ? [3.0, 4.6, 6.0] : kind === 'slide' ? [2.0, 6.5] : [3.6]; let off = 0; for (const t of cut) { const c = play(kind, joy, b, t, t + 0.5), f = Math.round((t + 0.4) * 60); if (c.poses.get(f)) c.poses.get(f).forEach((q, j) => { const d = v3.dist(q, r.poses.get(f)[j]); if (d > off) off = d; }); }
  const ok = pc(r.slide, 0.99) < 0.12 && head[0] > 0.115 && chest[0] > 0.85 && r.fast[0] < 2100 && r.under[0] > -0.06 && off < 0.35; if (!ok) bad++;
  console.log(`${ok ? 'ok  ' : 'BAD '} ${kind} ${joy} ${b}: planted feet p99 ${pc(r.slide, 0.99).toFixed(3)} m/s, sole-ground p95 ${(pc(r.sole, 0.95) * 1000).toFixed(0)} mm, lowest ${(r.under[0] * 1000).toFixed(0)} mm at ${r.under[1].toFixed(2)}; hand-helmet centre min ${head[0].toFixed(3)} at ${head[1]}; hand-chest ${chest[0].toFixed(2)} at ${chest[1]}${chest[2] ? 'L' : 'R'}; fastest ${r.fast[0].toFixed(0)}°/s ${r.fast[1]} at ${r.fast[2].toFixed(2)}; after a cut ${(off * 100).toFixed(0)} cm off`);
}
process.exitCode = bad ? 1 : 0;

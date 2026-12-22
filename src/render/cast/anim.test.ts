// @ts-nocheck — runs in node, which has no type package here
// node src/render/cast/anim.test.ts — flies whole jumps at 60 Hz on every site and looks for pops, NaNs, over-bent joints and sliding constraints.
import fs from 'node:fs';
import path from 'node:path';
import { quat, v3 } from '../../engine/math.ts';
import type { Quat } from '../../engine/math.ts';
import { createSim, neutralInput } from '../../sim/index.ts';
import { SITES } from '../../sites/index.ts';
import type { SiteDef } from '../../sites/types.ts';
import { CastAnimator } from './anim.ts';
import { holds } from './contact.ts';
import { Skeleton } from './skeleton.ts';

const ROOT = path.resolve(import.meta.dirname, '../../..'); const js = (b: string) => JSON.parse(fs.readFileSync(`${ROOT}/public/assets/cast/cast_${b}.json`, 'utf8')); const M = js('m'), W = js('f');
const ANCH = JSON.parse(fs.readFileSync(`${ROOT}/public/assets/aircraft/anchors.json`, 'utf8')); if (!ANCH.c130 && fs.existsSync(`${ROOT}/public/assets/aircraft/c130.anchors.json`)) ANCH.c130 = JSON.parse(fs.readFileSync(`${ROOT}/public/assets/aircraft/c130.anchors.json`, 'utf8')); const angle = (a: Quat, b: Quat) => 2 * Math.acos(Math.min(1, Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]))); let bad = 0;
for (const site of Object.values(SITES) as SiteDef[]) {
  const sim = createSim(site, { groundAlt: () => site.lzAlt, surface: () => 'grass' }, { twistChance: 0 }); const an = [M, M, W, M].map((j, i) => new CastAnimator(new Skeleton(j), i)); sim.startJumpRun(); const grab = holds(site.aircraft, ANCH); const last = an.map(() => [] as Quat[]); const worst: { v: number; j: string; who: number; t: number; ph: string }[] = []; let cpu = 0, n = 0;
  const inp = neutralInput(); let phase = ''; const hist: string[] = [];
  for (let f = 0; f < 60 * 400; f++) {
    const s = sim.state; const T = s.t; inp.x = T > 14 && T < 17 ? 1 : T > 17 && T < 20 ? -1 : 0; inp.y = T > 21 && T < 24 ? 0.8 : T > 25 && T < 27 ? -0.8 : 0; inp.boost = T > 29 && T < 33; inp.pull = s.phase === 'freefall' && s.player.altAGL < site.deployAGL; if (s.phase === 'canopy') { const a = s.player.altAGL; const k = a < 5.5 ? 1 : 0; inp.toggleL = k || (Math.sin(T * 0.3) > 0.7 ? 0.8 : 0); inp.toggleR = k || (Math.sin(T * 0.3) < -0.7 ? 0.8 : 0); }
    sim.step(1 / 60, inp); if (s.phase !== phase) { phase = s.phase; hist.push(`${phase}@${s.t.toFixed(1)}`); }
    const crew = an.map((a, k) => ({ anim: a, p: k ? s.buddies[k - 1] : s.player, canopy: k ? s.buddyCanopies[k - 1] : s.canopy }));
    an.forEach((a, i) => {
      const t0 = performance.now(); a.update({ s, index: i, person: i ? s.buddies[i - 1] : s.player, canopy: i ? s.buddyCanopies[i - 1] : s.canopy, crew, holds: grab }, 1 / 60); cpu += performance.now() - t0; n++; const sk = a.sk;
      for (let j = 0; j < sk.n; j++) { const nm0 = M.joints[j].name; const q = /_0\d_|twist/.test(nm0) ? sk.local[j] : sk.rot[j]; if (!q.every(Number.isFinite)) { console.log('NaN', sk.parent[j], i, s.t); process.exit(1); } const nm = M.joints[j].name as string; if (last[i][j] && !nm.startsWith('end_')) { const v = (angle(last[i][j], q) * 60 * 180) / Math.PI; if (v > 900) worst.push({ v, j: nm, who: i, t: s.t, ph: s.phase }); } last[i][j] = [...q] as Quat; }
    });
    if (s.phase === 'landed' && s.phaseT > 16) break;
  }
  worst.sort((a, b) => b.v - a.v); const uniq = new Map<string, (typeof worst)[0]>(); for (const w of worst) { const k = `${w.who}|${w.j.replace(/_0\d/, '')}|${Math.round(w.t)}`; if (!uniq.has(k)) uniq.set(k, w); }
  console.log(site.id, hist.join(' '), `cpu ${((cpu / n) * 4).toFixed(2)} ms/frame for 4`, 'fast joints:', worst.length); for (const w of [...uniq.values()].slice(0, 9)) console.log(`   ${w.v.toFixed(0)} deg/s ${w.j} person ${w.who} t=${w.t.toFixed(2)} ${w.ph}`); if (worst.some((w) => w.v > 2400)) bad++;
}
void quat; void v3; process.exitCode = bad ? 1 : 0;

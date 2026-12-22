// @ts-nocheck — runs in node, which has no type package here
// node src/render/cast/hands.test.ts — arms under the canopy, with the real flight model, figure and parachute wired together like in src/app/session.ts.
// Once the hands followed the toggles while the toggles followed the hands: nothing ever pulled, and both drifted behind the head.
import fs from 'node:fs';
import path from 'node:path';
import { quat, v3 } from '../../engine/math.ts';
import { createSim, neutralInput } from '../../sim/index.ts';
import { SITES } from '../../sites/index.ts';
import { Rig } from '../canopy/rig.ts';
import { SCHEMES } from '../canopy/schemes.ts';
import { CastAnimator } from './anim.ts';
import { Skeleton } from './skeleton.ts';
const ROOT = path.resolve(import.meta.dirname, '../../..'); const J = { m: 0, f: 0 }; for (const b of ['m', 'f']) J[b] = JSON.parse(fs.readFileSync(`${ROOT}/public/assets/cast/cast_${b}.json`, 'utf8'));
/** seconds, left toggle, right toggle */
const PLAN = [[2, 0, 0], [2.5, 1, 0], [2, 0, 0], [2.5, 0, 1], [2, 0, 0], [2, 0.5, 0.5], [2, 0, 0], [2, 1, 1], [3, 0, 0]]; let bad = 0;
for (const [id, body, seed] of [['palm', 'm', 3], ['alps', 'f', 8], ['everest', 'm', 21]]) {
  const site = SITES[id], ground = () => site.lzAlt; const sim = createSim(site, { groundAlt: ground, surface: () => 'grass' }, { seed, twistChance: 0 }); sim.debugStart('canopy', { altAGL: 1400 });
  const an = new CastAnimator(new Skeleton(J[body]), 0), rig = new Rig(0, SCHEMES[0]); let last = null, step = 0, back = -9, f = 0; const seen = [];
  for (const [sec, l, r] of PLAN) {
    let H; const top = [-9, -9]; for (let i = 0; i < sec * 60; i++, f++) {
      const s = sim.step(1 / 60, { ...neutralInput(), toggleL: l, toggleR: r }), p = s.player, world = (n) => an.world(p, n);
      an.update({ s, index: 0, person: p, canopy: s.canopy, crew: [{ anim: an, p, canopy: s.canopy }], holds: null, lens: null }, 1 / 60);
      const hand = [0, 1].map((k) => v3.add(p.pos, quat.rotate(p.quat, v3.sub(an.toggleAt(k ? 1 : 0), an.root)))); rig.anchors = { riserL: world('riserL'), riserR: world('riserR'), handL: hand[1], handR: hand[0] };
      rig.update(s.canopy, p, s.t, ground); an.toggles = [rig.attach('toggleR', p), rig.attach('toggleL', p)];
      H = hand.map((q) => quat.rotate(quat.conj(p.quat), v3.sub(q, p.pos))); if (!H.flat().every(Number.isFinite)) { console.log('NaN', id, s.t); process.exit(1); }
      if (i > sec * 60 - 80) for (const k of [0, 1]) top[k] = Math.max(top[k], H[k][1]); // idle hands keep working: the highest point of the last 1.3 s counts
      if (last && f > 20) for (const k of [0, 1]) { step = Math.max(step, v3.dist(H[k], last[k])); if (H[k][1] > 0.55) back = Math.max(back, H[k][2]); } last = H;
    }
    const h = J[body].height / 1.8; seen.push([l, r, top[1] / h, top[0] / h]); // as if everybody were 1.80 m tall
  }
  const wrong = seen.filter(([l, r, yl, yr]) => [[l, yl], [r, yr]].some(([b, y]) => (b === 1 ? y > 0.3 : b === 0.5 ? y < 0.35 || y > 0.75 : y < 0.76))); const ok = !wrong.length && back < 0.2 && step < 0.09; if (!ok) bad++;
  console.log(`${ok ? 'ok  ' : 'BAD '} ${id} ${body}: hand height at 0 / half / full brakes ${seen[0][2].toFixed(2)} / ${seen[5][2].toFixed(2)} / ${seen[7][2].toFixed(2)} m, furthest behind the shoulders while up ${back.toFixed(2)} m, fastest ${(step * 60).toFixed(1)} m/s${wrong.length ? ' WRONG ' + JSON.stringify(wrong.map((w) => w.map((x) => +x.toFixed(2)))) : ''}`);
}
process.exitCode = bad ? 1 : 0;

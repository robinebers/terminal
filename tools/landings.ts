// node tools/landings.ts [sites] [runs] [--aim]   (--aim: solves the AIM table of src/sim/autopilot.ts)   Flies the autopilot over the real terrain of the packs, without graphics: where does it land, how hard, how often?
import fs from 'node:fs'; import path from 'node:path'; import zlib from 'node:zlib';
import { SITES } from '../src/sites/index.ts'; import { createAutopilot, createSim } from '../src/sim/index.ts'; import type { WorldQuery } from '../src/sim/types.ts';
const ROOT = path.resolve(import.meta.dirname, '..'); const ids = (process.argv[2] ?? 'palm,alps,canyon,everest,giza').split(','), runs = +(process.argv[3] ?? 6);

/** heights of the inner levels, decoded like src/engine/sitepack.ts does */
export function terrain(site: string) {
  const D = `${ROOT}/public/data/${site}`; const P = JSON.parse(fs.readFileSync(`${D}/pack.json`, 'utf8')); const L = P.levels.slice(0, 7).map((l: any) => {
    const n = l.height.res, b = zlib.gunzipSync(fs.readFileSync(`${D}/${l.height.src}`)), d = new Uint16Array(b.buffer.slice(b.byteOffset, b.byteOffset + n * n * 2)); let r = 0; for (let y = 0; y < n; y++) { let o = y * n; r = (r + d[o]) & 65535; let v = r; d[o] = v; for (let x = 1; x < n; x++) { v = (v + d[++o]) & 65535; d[o] = v; } }
    return { half: l.half, n, d, a: l.height.min, s: (l.height.max - l.height.min) / 65535 }; });
  return (x: number, z: number) => { const m = Math.max(Math.abs(x), Math.abs(z)); const q = L.find((l: any) => m < l.half * 0.97) ?? L[L.length - 1]; const f = (v: number) => Math.min(q.n - 1.001, Math.max(0, ((v + q.half) / (2 * q.half)) * q.n - 0.5)); const u = f(x), v = f(z), i = u | 0, j = v | 0, p = u - i, w = v - j, o = j * q.n + i; return q.a + q.s * ((q.d[o] * (1 - p) + q.d[o + 1] * p) * (1 - w) + (q.d[o + q.n] * (1 - p) + q.d[o + q.n + 1] * p) * w); };
}
if (import.meta.main) for (const id of ids) {
  const site = SITES[id as keyof typeof SITES]; const h = terrain(id);
  if (process.argv.includes('--aim')) { // touchdown as a function of the aim, sampled, then interpolated: 1.5 m before the centre of the cross
    const a = (site.wind[0].from * Math.PI) / 180, f = [Math.sin(a), -Math.cos(a)], sea_ = id === 'palm' ? 0 : -1e9; const W = { groundAlt: (x: number, z: number) => Math.max(h(x, z), sea_), surface: () => 'grass' } as unknown as WorldQuery;
    const fly = (aim: number) => { const sim = createSim(site, W, { seed: 11 }), ap = createAutopilot(sim, { style: 'show', aim }), s = sim.state; sim.startJumpRun(); for (let i = 0; i < 36000 && s.phase !== 'landed'; i++) sim.step(1 / 60, ap.update(1 / 60)); return [s.player.pos[0] * f[0] + s.player.pos[2] * f[1], s.player.pos[0] * -f[1] + s.player.pos[2] * f[0], s.stats.landingSpeed, s.stats.landingSink]; };
    const cost = (aim: number) => { const r = fly(aim); return Math.abs(r[0] + 1.5) + 1.2 * Math.max(0, r[2] - 6.5) + 1.5 * Math.max(0, r[3] - 1.2); }; // close, slow and soft
    let best = [1e9, 0]; for (let aim = -40; aim <= 40; aim += 4) { const e = cost(aim); if (e < best[0]) best = [e, aim]; } for (const d of [-3, -2, -1, 1, 2, 3]) { const m = best[1]; const e = cost(m + d); if (e < best[0]) best = [e, m + d]; } const r = fly(best[1]); console.log(id.padEnd(8), 'aim', best[1], '→ touchdown', r[0].toFixed(1), 'm along,', r[1].toFixed(1), 'm across, at', r[2].toFixed(1) + '/' + r[3].toFixed(1), 'm/s'); continue;
  } const sea = id === 'palm' ? 0 : -1e9; const world = { groundAlt: (x: number, z: number) => Math.max(h(x, z), sea), surface: () => 'grass' } as unknown as WorldQuery; const out: string[] = []; const D: number[] = [];
  for (let k = 0; k < runs; k++) {
    const sim = createSim(site, world, { seed: 11 + k * 7 }); const ap = createAutopilot(sim, { style: 'show' }); sim.startJumpRun(); const s = sim.state; for (let i = 0; i < 60 * 600 && !(s.phase === 'landed' && s.phaseT > 3); i++) sim.step(1 / 60, ap.update(1 / 60));
    const t = s.stats; D.push(t.distanceToTarget); out.push(`${t.distanceToTarget.toFixed(0)} m ${s.phase === 'landed' ? '' : 'NOT DOWN '}${t.landingSpeed.toFixed(1)}/${t.landingSink.toFixed(1)} (${s.player.pos[0].toFixed(0)},${s.player.pos[2].toFixed(0)})`);
  }
  console.log(id.padEnd(8), `median ${D.slice().sort((a, b) => a - b)[runs >> 1].toFixed(0)} m, worst ${Math.max(...D).toFixed(0)} m |`, out.join('  '));
}

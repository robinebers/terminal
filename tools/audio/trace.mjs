// Flies the real simulator with its autopilot over flat ground and records what the audio engine would see.
// node tools/audio/trace.mjs [site …]  →  assets_src/audio/trace/<site>.json  (events + 20 Hz state) and lines.json (spoken text)
import { build } from 'esbuild';
import { writeFileSync, mkdirSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
const root = resolve(fileURLToPath(import.meta.url), '../../..');
const out = `${root}/assets_src/audio/trace`; mkdirSync(out, { recursive: true });
const tmp = `${out}/sim.bundle.mjs`;
await build({ stdin: { contents: `export * from './src/sim/index.ts'; export { SITES } from './src/sites/index.ts'; export { callText } from './src/ui/copy.ts';`, resolveDir: root, loader: 'ts' }, bundle: true, format: 'esm', platform: 'node', outfile: tmp, logLevel: 'error' });
const { createSim, createAutopilot, SITES, callText } = await import(pathToFileURL(tmp).href);
const IDS = ['two_minutes', 'thirty_seconds', 'door', 'spot_check', 'clear', 'climb_out', 'ready', 'set', 'go', 'radio_canopy_good', 'radio_landing_pattern', 'radio_flare', 'radio_welcome'];
writeFileSync(`${out}/lines.json`, JSON.stringify(Object.fromEntries(Object.values(SITES).map((s) => [s.id, Object.fromEntries(IDS.map((i) => [i, callText(s, i)]))])), null, 1));
const want = process.argv.slice(2);
for (const site of Object.values(SITES).filter((s) => !want.length || want.includes(s.id))) {
  const sim = createSim(site, { groundAlt: () => site.lzAlt, surface: () => (site.id === 'palm' || site.id === 'alps' ? 'grass' : 'rock') }, { seed: 3, twistChance: 0 });
  const ap = createAutopilot(sim); sim.startJumpRun();
  const ev = [], rows = []; let n = 0, end = Infinity;
  for (let i = 0; i < 60 * 700 && sim.state.t < end; i++) {
    const s = sim.step(1 / 60, ap.update(1 / 60)), p = s.player;
    for (const e of s.events) { ev.push([+s.t.toFixed(3), e.type, e.phase ?? e.id ?? e.light ?? e.alt ?? e.g ?? '']); if (e.type === 'touchdown') end = s.t + 14; }
    if (n++ % 3 === 0) rows.push([s.t, p.airspeed, p.altAGL, p.gLoad, p.heartRate, s.canopy.airspeed, s.canopy.inflation, s.aircraft.propRate, s.aircraft.power, Math.hypot(...p.pos.map((v, k) => v - s.aircraft.pos[k])), p.pose.buffet, s.canopy.load].map((v) => +v.toFixed(3)));
  }
  writeFileSync(`${out}/${site.id}.json`, JSON.stringify({ ev, rows }));
  console.log(`== ${site.id} end ${sim.state.t.toFixed(1)}`); console.log(ev.map((e) => e.join(' ')).join(' | '));
  console.log(' v(t): ' + [1, 3, 5, 8, 10, 15, 30, 45].map((t) => `${t}s ${rows.find((r) => r[0] >= t)?.[1].toFixed(0)}`).join('  '));
}

// Test page for the interface: a scripted jump with the full arc, over a still or a flat test sky.
// dev-ui.html?site=palm&back=sky|ground&t=-18   then window.dev.* from the console or tools.
import { createUI, type UI } from '../ui/index.ts';
import type { PhotoId } from '../app/photos.ts';
import { siteList } from '../sites/index.ts';
import type { SiteDef, SiteId } from '../sites/types.ts';
import type { SimEvent, SimState } from '../sim/types.ts';
import { createAutopilot, createSim, type Autopilot, type Sim } from '../sim/index.ts';

const DT = 1 / 60;
let flare = false;
class Demo {
  sim: Sim; pilot: Autopilot; hold: boolean;
  constructor(site: SiteDef, noPull = false) {
    this.sim = createSim(site, { groundAlt: () => site.lzAlt, surface: () => 'grass' }, { seed: 3 });
    this.pilot = createAutopilot(this.sim); this.hold = noPull; this.sim.startJumpRun();
  }
  get state() { return this.sim.state; }
  step(dt = DT) { const i = this.pilot.update(dt); if (this.hold) i.pull = false; if (flare) i.toggleL = i.toggleR = 1; this.sim.step(dt, i); }
}

const q = new URLSearchParams(location.search);
const scene = document.getElementById('scene')!;
const back = q.get('back') ?? 'sky';
if (back.startsWith('/')) { scene.style.background = `url(${back}) center/cover`; } else scene.dataset.b = back;
const ui: UI = createUI(document.getElementById('ui')!, siteList, { heroVideos: (q.get('films')?.split(',') ?? []) as SiteId[] });
let shown = false;
let sim: Demo | null = null, run = false, last = 0;
const cost: number[] = [];
function frame(now: number) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (sim && run && !ui.paused) {
    const n = Math.max(1, Math.round(dt / DT)); const ev: SimEvent[] = [];
    for (let i = 0; i < n; i++) { sim.step(); ev.push(...sim.state.events); }
    sim.state.events.push(...ev.slice(0, ev.length - sim.state.events.length));
    const t0 = performance.now(); ui.update(sim.state, n * DT); cost.push(performance.now() - t0);
    if (sim.state.phase === 'landed' && !shown) { shown = true; const st = sim.state.stats; setTimeout(() => { run = false; ui.showResults(sim!.state.site.id, st); }, 2500); }
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

const fly = (id: SiteId, o: { noPull?: boolean; mode?: 'live' | 'watch' } = {}) => { sim = new Demo(siteList.find((s) => s.id === id)!, o.noPull); ui.showFlight(id, o.mode); run = true; shown = false; };
let loadT = 0;
const loading = (id: SiteId, then = true) => { clearInterval(loadT); ui.showLoading(id); let p = 0; loadT = window.setInterval(() => { p += 0.012; ui.setProgress(p, p < 0.3 ? 'Reading the terrain' : p < 0.7 ? 'Unfolding the map' : p < 1 ? 'Warming up the engines' : 'Ready'); if (p >= 1) { clearInterval(loadT); if (then) setTimeout(() => fly(id), 900); } }, 90); };
ui.onBoard = (id) => loading(id);
ui.onRestart = () => fly(sim?.state.site.id ?? 'palm');
ui.onWatch = (id) => { loading(id, false); setTimeout(() => fly(id, { mode: 'watch' }), 9000); };
ui.onRetry = (id) => loading(id);
ui.onFlare = (on) => { flare = on; };
ui.onNext = (id) => ui.showBriefing(id);
ui.onReplay = () => { const st = sim!.state.stats, id = sim!.state.site.id; ui.showFlight(id, 'replay'); setTimeout(() => ui.showResults(id, st), 4000); };
ui.onPull = () => { if (sim) { sim.hold = false; sim.sim.step(DT, { ...sim.pilot.input, pull: true }); } };
ui.onQuit = () => { run = false; };
const dev = {
  ui, cost, fly, loading,
  /** advance the scripted jump without waiting, then hold or keep running */
  seek(id: SiteId, until: (s: SimState) => boolean, o: { noPull?: boolean; mode?: 'live' | 'watch'; hold?: boolean } = {}) {
    fly(id, o); let k = 0; while (!until(sim!.state) && k++ < 60000) { sim!.step(); ui.update(sim!.state, DT); } run = !o.hold; return sim!.state;
  },
  /** hands the results screen its pictures the way the engine does, one at a time */
  async photos(every = 700, ids: PhotoId[] = ['exit', 'freefall', 'canopy', 'landing']) {
    for (const id of ids) {
      const b = await (await fetch(`/shots/ui/test/${id}.jpg`)).blob();
      ui.addPhoto({ id, label: id, url: URL.createObjectURL(b), width: 1620, height: 1080, file: `terminal-canyon-${id}.jpg` });
      await new Promise((r) => setTimeout(r, every));
    }
  },
  tick(n: number) { for (let i = 0; i < n; i++) { sim!.step(); ui.update(sim!.state, DT); } },
  get state() { return sim?.state; },
};
(window as unknown as { dev: typeof dev }).dev = dev;
if (!q.has('manual')) void ui.showBoot();

// The whole experience without the interface, for captures and direction work.
// ?site=palm&t=-28  start time on the jump run · &phase=freefall&agl=2500 · &view=helmet · &auto=1 autopilot (default in the harness)
import { initGPU } from '../engine/gpu.ts';
import { Session } from '../app/session.ts';
import { takePhotos } from '../app/photos.ts';
import { createAutopilot } from '../sim/index.ts';
import type { Phase } from '../sim/types.ts';
import type { View } from '../cine/director.ts';
import { siteDef } from './harness.ts';
import type { SiteId } from '../sites/types.ts';

const q = new URLSearchParams(location.search); const canvas = document.getElementById('view') as HTMLCanvasElement; let S!: Session; let cpu = 0;
const ready = (async () => {
  const gpu = await initGPU(canvas); canvas.width = innerWidth; canvas.height = innerHeight; const site = await siteDef((q.get('site') ?? 'palm') as SiteId);
  S = await Session.create(gpu, site, { perf: !!q.get('perf'), renderScale: +(q.get('scale') ?? 0.75), tier: +(q.get('tier') ?? 2) as 0 | 1 | 2 | 3 }); const pilot = createAutopilot(S.sim, { style: 'show' }); S.director.view = (q.get('view') ?? 'chase') as View;
  let inHand: () => Record<string, unknown> | null = () => null;
  const frame = (dt: number) => { const t0 = performance.now(); const own = pilot.update(dt); S.frame(dt, (inHand() ?? own) as never); cpu = cpu * 0.95 + (performance.now() - t0) * 0.05; };
  /** run the simulation without rendering */ const skip = (sec: number) => { for (let t = 0; t < sec; t += 1 / 60) { S.sim.step(1 / 60, pilot.update(1 / 60)); S.director.update(S.sim.state, 1 / 60, { yaw: 0, pitch: 0 }); } S.engine.cutTo(); };
  const goto = (o: { t?: number; phase?: Phase; agl?: number; view?: View; skip?: number }) => { if (o.view) S.director.view = o.view; S.startJump(); if (o.phase) { S.sim.debugStart(o.phase, { altAGL: o.agl }); S.director.reset(); } else if (o.t !== undefined) skip(o.t + 30); if (o.skip) skip(o.skip); S.engine.warm = true; };
  goto({ t: q.get('phase') ? undefined : +(q.get('t') ?? -30), phase: (q.get('phase') ?? undefined) as Phase | undefined, agl: q.get('agl') ? +q.get('agl')! : undefined });
  /** fly a whole jump in fast forward, then replay it and stop at mission time t */
  const film = (t: number) => { if (S.recorder.empty || S.sim.state.phase !== 'landed') { S.startJump(); for (let i = 0; i < 60 * 420 && !(S.sim.state.phase === 'landed' && S.sim.state.phaseT > 6); i++) { S.sim.step(1 / 60, pilot.update(1 / 60)); S.recorder.push(S.sim.state); } } S.startReplay(); while (S.playback!.t < t && !S.playback!.done) { S.playback!.state.timeScale = 1; S.playback!.step(1 / 30); S.director.update(S.playback!.state, 1 / 30, { yaw: 0, pitch: 0 }); } S.engine.cutTo(); S.engine.warm = true; };
  /** what each module costs right here: ms per frame with it minus ms without, alternating so drift cancels out */
  const cost = async (names?: string[]) => {
    const e = S.engine; const run = async (n = 20) => { await gpu.queue.onSubmittedWorkDone(); const t0 = performance.now(); for (let i = 0; i < n; i++) { frame(1 / 60); if (i % 5 === 4) await gpu.queue.onSubmittedWorkDone(); } await gpu.queue.onSubmittedWorkDone(); return (performance.now() - t0) / n; };
    await run(30); const all = [...e.modules]; const out: Record<string, number> = {}; const med = (a: number[]) => a.sort((x, y) => x - y)[a.length >> 1]; const base: number[] = [];
    for (const m of all) { if (names && !names.includes(m.name)) continue; const d: number[] = []; for (let k = 0; k < 5; k++) { const a = await run(); e.modules.splice(0, 99, ...all.filter((x) => x !== m)); await run(3); const b = await run(); e.modules.splice(0, 99, ...all); await run(3); d.push(a - b); base.push(a); } out[m.name] = +med(d).toFixed(2); }
    return { total: +med(base).toFixed(2), ...out };
  };
  /** the same A/B for engine features: motion blur, dof, ao, and the render scale */
  const knobs = async () => {
    const e = S.engine, q = e.quality; const run = async (n = 24) => { await gpu.queue.onSubmittedWorkDone(); const t0 = performance.now(); for (let i = 0; i < n; i++) { frame(1 / 60); if (i % 5 === 4) await gpu.queue.onSubmittedWorkDone(); } await gpu.queue.onSubmittedWorkDone(); return +((performance.now() - t0) / n).toFixed(2); };
    await run(30); const o: Record<string, unknown> = { base: await run() }; q.motionBlur = false; o.noMotionBlur = await run(); q.motionBlur = true; q.ao = false; o.noAO = await run(); q.ao = true; const v = q.vegetation; q.vegetation = 0; o.veg0 = await run(); q.vegetation = 1; o.veg1 = await run(); q.vegetation = v;
    const c = q.clouds; q.clouds = 0; o.clouds0 = await run(); q.clouds = 1; o.clouds1 = await run(); q.clouds = c; const r = q.renderScale; for (const x of [0.5, 0.6]) { q.renderScale = x; e.resize(); await run(6); o['scale' + x] = await run(); } q.renderScale = r; e.resize(); await run(6); o.baseAgain = await run(); return o;
  };
  /** frame pacing: render `sec` seconds at 60 Hz steps, one GPU round trip per frame, and report the distribution plus the worst frames */
  const pacing = async (sec = 6) => {
    const d: number[] = []; const w: string[] = []; await gpu.queue.onSubmittedWorkDone(); for (let i = 0; i < sec * 60; i++) { const t0 = performance.now(); frame(1 / 60); const c = performance.now() - t0; await gpu.queue.onSubmittedWorkDone(); const ms = performance.now() - t0; d.push(ms); if (i > 5 && ms > 34) w.push(`t${S.state.t.toFixed(1)}:${ms.toFixed(0)}(cpu ${c.toFixed(0)})`); }
    const q = [...d].sort((a, b) => a - b); const at = (x: number) => +q[Math.floor(x * (q.length - 1))].toFixed(1); return { p50: at(0.5), p95: at(0.95), p99: at(0.99), max: at(1), slow: w.slice(0, 14) };
  };
  /** whole jump without rendering, by the autopilot or by a novice who only pulls and flares */
  const trial = (who: 'pilot' | 'novice') => {
    S.startJump(); const inp = { x: 0, y: 0, toggleL: 0, toggleR: 0, boost: false, pull: false, lookYaw: 0, lookPitch: 0 }; let minClear = 1e9, i = 0; const s = S.sim.state;
    for (; i < 60 * 480 && !(s.phase === 'landed' && s.phaseT > 5); i++) { if (who === 'pilot') S.sim.step(1 / 60, pilot.update(1 / 60)); else { inp.pull = s.phase === 'freefall' && s.player.altAGL < S.site.deployAGL; const f = s.phase === 'canopy' && s.player.altAGL < 4.2 ? 1 : 0; inp.toggleL = inp.toggleR = f; S.sim.step(1 / 60, inp); } if (s.phase === 'canopy') minClear = Math.min(minClear, s.player.altAGL); }
    const r = s.stats, p = s.player.pos; return { who, t: Math.round(s.t), out: r.outcome, on: r.landedOn, dist: Math.round(r.distanceToTarget), sink: +r.landingSink.toFixed(1), v: +r.landingSpeed.toFixed(1), open: Math.round(r.deployAltAGL), ff: Math.round(r.freefallTime), at: p.map((x) => Math.round(x)), nan: p.some(Number.isNaN), rating: r.rating };
  };
  /** hold a control for `sec` seconds, then keep holding it while rendering */ let held: Record<string, unknown> | null = null;
  const hold = (inp: Record<string, unknown>, sec: number) => { held = { x: 0, y: 0, toggleL: 0, toggleR: 0, boost: false, pull: false, lookYaw: 0, lookPitch: 0, ...inp }; for (let t = 0; t < sec; t += 1 / 60) { S.sim.step(1 / 60, held as never); S.director.update(S.sim.state, 1 / 60, { yaw: 0, pitch: 0 }); } S.engine.cutTo(); const s = S.sim.state.player; return `fall ${s.fallRate.toFixed(0)} hor ${s.groundSpeed.toFixed(0)} m/s g ${s.gLoad.toFixed(1)}`; };
  const release = () => { held = null; }; inHand = () => held;
  Object.assign(window.__dev, { hold, release });
  /** fly a jump, develop its photos, and lay them out over the page */
  const photos = async () => { film(-7); S.endReplay(); const t0 = performance.now(); const p = await takePhotos(S, { caption: `${S.site.place} · ${S.site.timeLabel}`, credit: 'map credit' }); const d = document.createElement('div'); d.style.cssText = 'position:fixed;inset:0;display:grid;grid-template-columns:1fr 1fr;gap:4px;background:#111;z-index:9'; for (const x of p) { const i = new Image(); i.src = x.url; i.style.cssText = 'width:100%;height:100%;object-fit:contain;min-height:0'; await i.decode(); d.append(i); } document.body.append(d); return `${p.map((x) => `${x.id} ${x.width}x${x.height}`).join(', ')} in ${((performance.now() - t0) / 1000).toFixed(1)} s`; };
  Object.assign(window.__dev, { photos, takePhotos });
  Object.assign(window.__dev, { S, goto, skip, film, trial, cost, knobs, pacing, info: () => { const s = S.state; return { t: +s.t.toFixed(2), phase: s.phase, agl: Math.round(s.player.altAGL), fall: +s.player.fallRate.toFixed(1), shot: S.director.shotName }; } }); window.__dev.e = S.engine;
  Object.assign(window.__dev, { async step(n: number, dt: number) { for (let i = 0; i < n; i++) { frame(dt); if (i % 4 === 3 || i === n - 1) { await gpu.queue.onSubmittedWorkDone(); await new Promise((r) => setTimeout(r)); } } } });
  Object.assign(window.__dev, { async bench(n = 60) { await gpu.queue.onSubmittedWorkDone(); const t0 = performance.now(); for (let i = 0; i < n; i++) { frame(1 / 60); if (i % 8 === 7) await gpu.queue.onSubmittedWorkDone(); } await gpu.queue.onSubmittedWorkDone(); return (performance.now() - t0) / n; } });
  if (!q.get('harness')) { let last = performance.now(); const loop = (t: number) => { frame(Math.min(0.05, (t - last) / 1000)); last = t; requestAnimationFrame(loop); }; requestAnimationFrame(loop); }
})();
window.__dev = { ready, step: async () => {}, cam: () => {}, perf: () => ({ gpu: S.engine.timer.ms, cpu, frame: 0 }), errors: () => S?.engine.gpu.errors ?? [] };

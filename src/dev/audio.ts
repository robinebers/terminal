// Audio bench. Live: pick a jump and listen to the autopilot fly it.  window.renderJump() does the same through an
// OfflineAudioContext, faster than real time, for tools/audio/render.mjs.
import { DEG, lerp, quat, smoothstep, type Quat, type V3 } from '../engine/math.ts';
import { createAudio, type Bus, type GameAudio, type Listener, type UiSound } from '../audio/index.ts';
import { createAutopilot, createSim } from '../sim/index.ts';
import type { SimState } from '../sim/types.ts';
import { Recorder } from '../cine/replay.ts';
import { SITES, siteList, type PlayableSiteId } from '../sites/index.ts';

const flat = (id: PlayableSiteId) => ({ groundAlt: () => SITES[id].lzAlt, surface: () => (id === 'palm' || id === 'alps' ? 'grass' : id === 'giza' ? 'sand' : 'rock') as 'grass' | 'rock' | 'sand' });
/** the director's slow motion */
const slowmo = (s: SimState) => (s.phase === 'exit' ? lerp(0.42, 1, smoothstep(0.9, 2.7, s.t)) : s.phase === 'landed' ? lerp(0.4, 1, smoothstep(0.25, 1.4, s.phaseT)) : 1);
const ear: Listener = { pos: [0, 0, 0], quat: [0, 0, 0, 1], firstPerson: true, insideAircraft: false, inCloud: 0 };
/** a stand-in for the storyboard: outside, cabin, outside, cabin, door, falling, helmet */
function camera(s: SimState, view: string): Listener {
  const p = s.player, t = s.t, a = s.aircraft; const out = s.phase === 'aircraft' && ((t < -25.5) || (t > -20 && t < -17.5)); const away = s.phase === 'exit' && t < 2.6; const off: V3 = out ? [-14, 2, -6] : away ? [1.5, -6 - 3 * t, 4] : [0, 0.62, 0];
  ear.insideAircraft = s.phase === 'aircraft' && !out; ear.firstPerson = !out && !away && view === 'helmet'; const o = out ? quat.rotate(a.quat, off) : off, b = out ? a.pos : p.pos; for (let i = 0; i < 3; i++) ear.pos[i] = b[i] + o[i]; if (!ear.firstPerson && !out && !away) { ear.pos[1] += 1.2; ear.pos[2] += 4; }
  ear.quat = quat.hpr(p.heading + 12 * Math.sin(t * 0.7), s.phase === 'freefall' ? -28 : -8, 0) as Quat; return ear;
}
interface Render { wav: string; log: [number, number, string][]; hitAt: number; exitAt: number; cpu: number; peak: number; music: [number, number][] }
declare global { interface Window { renderJump(id: PlayableSiteId, o?: { from?: number; secs?: number; stem?: Bus | 'all' | 'nomusic'; view?: string; replay?: boolean; hitchAt?: number; land?: 'water' | 'sand' | 'roof' | 'tumble'; cloud?: [number, number]; seeks?: [number, number][] }): Promise<Render>; bench: GameAudio | null } }

window.renderJump = async (id, o = {}) => {
  const from = o.from ?? -30, secs = o.secs ?? 285, sr = 48000, FPS = 60, stem = o.stem ?? 'all'; const c = new OfflineAudioContext(2, secs * sr, sr); const vol = { master: 0.8, music: 0.6, effects: 1, voice: 0.9 }; // the interface's defaults
  if (stem !== 'all') for (const b of ['music', 'effects', 'voice'] as const) if (stem === 'nomusic' ? b === 'music' : b !== stem) vol[b] = 0;
  const au = createAudio(SITES[id], { context: c, volumes: vol }); await au.load(); const world = o.land === 'roof' ? { ...flat(id), obstacleAlt: () => SITES[id].lzAlt + 9 } : o.land && o.land !== 'tumble' ? { ...flat(id), surface: () => o.land as 'water' | 'sand' } : flat(id); const sim = createSim(SITES[id], world, { seed: 3, twistChance: 0 }), ap = createAutopilot(sim); sim.startJumpRun(); if (o.land) sim.debugStart('canopy', { altAGL: 75 });
  /* a recorded jump played back through a second state, with the seeks a viewer makes: [seconds of playback, jump to t] */ const rec = new Recorder(); let pb: ReturnType<Recorder['player']> | null = null; if (o.seeks) { for (let k = 0; k < 60 * 500 && !(sim.state.phase === 'landed' && sim.state.phaseT > 8); k++) { sim.step(1 / 60, ap.update(1 / 60)); rec.push(sim.state); } pb = rec.player(sim.state); pb.seek(from); } let nextSeek = 0;
  if (!o.land && !pb) while (sim.state.t < from) sim.step(1 / 60, ap.update(1 / 60));
  const log: Render['log'] = []; const music: Render['music'] = []; let exitAt = NaN, i = 0, hit = NaN, cpu = 0, n = 0; const total = secs * FPS - 2, dt = 1 / FPS;
  const past: SimState['events'] = []; let hitched = false;
  const frame = () => { sim.setTimeScale(slowmo(sim.state)); if (o.hitchAt !== undefined && !hitched && sim.state.t > o.hitchAt) { hitched = true; for (let k = 0; k < 30; k++) sim.step(dt, ap.update(dt)); } const inp = ap.update(dt); if (o.land === 'tumble') { inp.toggleL = inp.toggleR = 0; inp.boost = sim.state.player.altAGL < 40; } if (pb) { pb.state.timeScale = slowmo(pb.state); const q = o.seeks![nextSeek]; if (q && c.currentTime >= q[0]) { nextSeek++; pb.seek(q[1]); } else pb.step(dt); } const s = pb ? pb.state : sim.step(dt, inp); const now = c.currentTime; for (const e of s.events) { log.push([+now.toFixed(3), +s.t.toFixed(3), e.type + ('id' in e ? ':' + e.id : 'phase' in e ? ':' + e.phase : 'alt' in e ? ':' + e.alt : '')]); if (e.type === 'exit') exitAt = now - s.t; } let e = s; if (o.replay) { past.push(...s.events.filter((x) => x.type !== 'call' && x.type !== 'beep')); e = { ...s, events: [...past] }; } // a replay that repeats its whole history every frame
    const q = performance.now(); const L = camera(s, o.view ?? 'helmet'); if (o.cloud) L.inCloud = smoothstep(o.cloud[0], o.cloud[0] + 0.7, s.t) * (1 - smoothstep(o.cloud[1] - 0.6, o.cloud[1], s.t)); else L.inCloud = 0; au.update(e, L, dt); cpu += performance.now() - q; n++; if (s.phase === 'aircraft') hit = au.music.hitAt; };
  frame(); const next = () => { if (++i >= total) return; void c.suspend(i * dt).then(() => { frame(); next(); void c.resume(); }); }; next();
  const b = await c.startRendering(); const L = b.getChannelData(0), R = b.getChannelData(1), pcm = new Int16Array(L.length * 2); let peak = 0; for (let k = 0; k < L.length; k++) { peak = Math.max(peak, Math.abs(L[k]), Math.abs(R[k])); pcm[2 * k] = Math.max(-1, Math.min(1, L[k])) * 32767; pcm[2 * k + 1] = Math.max(-1, Math.min(1, R[k])) * 32767; }
  const head = new DataView(new ArrayBuffer(44)); const S = (at: number, t: string) => [...t].forEach((x, k) => head.setUint8(at + k, x.charCodeAt(0))); S(0, 'RIFF'); head.setUint32(4, 36 + pcm.byteLength, true); S(8, 'WAVEfmt '); head.setUint32(16, 16, true); head.setUint16(20, 1, true); head.setUint16(22, 2, true); head.setUint32(24, sr, true); head.setUint32(28, sr * 4, true); head.setUint16(32, 4, true); head.setUint16(34, 16, true); S(36, 'data'); head.setUint32(40, pcm.byteLength, true);
  const r = await fetch('/__save', { method: 'POST', body: new Blob([head, pcm]) }); au.dispose(); return { wav: await r.text(), log, hitAt: hit, exitAt, cpu: cpu / n, peak, music };
};

// ---------------------------------------------------------------- live page
if (!new URLSearchParams(location.search).has('headless')) {
  document.body.style.cssText = 'font:14px/1.6 system-ui;background:#0d1117;color:#dbe3ec;padding:24px;overflow:auto'; const el = <K extends keyof HTMLElementTagNameMap>(t: K, x: Partial<HTMLElementTagNameMap[K]> = {}, at: HTMLElement = document.body) => { const e = Object.assign(document.createElement(t), x); at.append(e); return e; };
  el('h2', { textContent: 'Audio bench' }); const au = (window.bench = createAudio(siteList[0], { onLine: (l) => { say.textContent = `${l.speaker}: ${l.text}`; } })); let sim = createSim(siteList[0], flat('palm')), ap = createAutopilot(sim), on = false, view = 'helmet';
  const row = el('p'); for (const s of siteList) el('button', { textContent: s.name, onclick: async () => { await au.unlock(); on = false; au.setSite(s); info.textContent = 'loading'; await au.load((f) => { info.textContent = `loading ${(f * 100) | 0}%`; }); sim = createSim(s, flat(s.id as PlayableSiteId)); ap = createAutopilot(sim); sim.startJumpRun(); on = true; } }, row);
  el('button', { textContent: 'Title', onclick: async () => { await au.unlock(); on = false; sim.reset(); au.update(sim.state, camera(sim.state, view), 0.016); await au.title(); } }, row); el('button', { textContent: 'Pause', onclick: () => { on = !on; if (on) au.resume(); else au.pause(); } }, row); el('button', { textContent: 'Helmet / chase', onclick: () => { view = view === 'helmet' ? 'chase' : 'helmet'; } }, row);
  const r2 = el('p'); for (const p of ['exit', 'freefall', 'canopy', 'landed'] as const) el('button', { textContent: 'Go to ' + p, onclick: () => sim.debugStart(p) }, r2); const r3 = el('p'); for (const k of ['move', 'select', 'back', 'board', 'toggle', 'error', 'result'] as UiSound[]) el('button', { textContent: k, onclick: () => au.ui(k) }, r3);
  for (const b of ['master', 'music', 'effects', 'voice'] as Bus[]) { const l = el('label', { textContent: b + ' ' }); el('input', { type: 'range', min: '0', max: '1', step: '0.01', value: String({ master: 0.8, music: 0.6, effects: 1, voice: 0.9 }[b]), oninput() { au.setVolume(b, +(this as HTMLInputElement).value); } }, l); }
  const info = el('pre'), say = el('p'); let last = performance.now(); const tick = (n: number) => { requestAnimationFrame(tick); const dt = Math.min(0.05, (n - last) / 1000); last = n; if (!on) return; sim.setTimeScale(slowmo(sim.state)); const s = sim.step(dt, ap.update(dt)); au.update(s, camera(s, view), dt); info.textContent = `${s.phase}  t ${s.t.toFixed(1)}  ${s.player.airspeed.toFixed(0)} m/s  ${s.player.altAGL.toFixed(0)} m  cpu ${au.cpu.toFixed(3)} ms`; }; requestAnimationFrame(tick);
}
void DEG;

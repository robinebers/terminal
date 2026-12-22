// TERMINAL: boot, menus, loading, the jump, results.
import { initGPU, WebGPUUnsupported } from './engine/gpu.ts';
import { clamp } from './engine/math.ts';
import { Assist } from './app/assist.ts';
import { installNet, net } from './app/net.ts';
import { takePhotos } from './app/photos.ts';
import { Session } from './app/session.ts';
import { createAudio, spokenCalls, type GameAudio } from './audio/index.ts';
import { createAutopilot, type Autopilot } from './sim/index.ts';
import { createControls, type Controls } from './sim/controls.ts';
import { siteList, SITES, type PlayableSiteId } from './sites/index.ts';
import type { SiteId } from './sites/types.ts';
import { createUI, type Settings } from './ui/index.ts';

installNet();
const canvas = document.getElementById('view') as HTMLCanvasElement;
/** ?demo=1 : the jump flies itself, from the door to the target. Touching any control does nothing; the cameras still work. */
const query = new URLSearchParams(location.search); const film = query.has('film'); const demo = film || query.has('demo'); let pilot: Autopilot | null = null; /** flies the canopy to the target for people who let go of the controls */ let assist: Assist | null = null; /** the next jump is flown by the autopilot */ let watch = false;
const ui = createUI(document.getElementById('ui')!, siteList, { calls: spokenCalls, heroVideos: ['palm', 'alps', 'canyon', 'everest', 'giza'] });
let audio: GameAudio | null = null; let audioReady: Promise<unknown> = Promise.resolve();
let controls: Controls | null = null; let session: Session | null = null; let live: Session | null = null; let loading: { id: SiteId; p: Promise<Session> } | null = null; let token = 0; let flying = false; let shownResults = false; let progress = { f: 0, label: '' };

const TIERS = { low: [0, 0.55], medium: [1, 0.65], high: [2, 0.78], ultra: [3, 1], auto: [2, 0.75] } as const;
const governor = { avg: 16, hold: 0, scale: 0.75, /** output pixels, lowered only when the render scale alone cannot save the frame rate */ cap: 2560 * 1440, /** clouds and plants, lowered last */ tier: 2 as 0 | 1 | 2, /** ms per frame the graphics card needed behind the loading screen */ real: 99, /** highest render scale */ top: 0.8 };
const SMALL = 1600 * 900;
/** One notch less work for a machine that needs `ms` per frame. False when nothing is left to give up. */
function ease(ms: number, step: number): boolean {
  const g = governor, px = canvas.width * canvas.height;
  if (g.scale > 0.5) g.scale = Math.max(0.5, g.scale - step); else if (ms > 21 && px > 1.15 * SMALL) { g.cap = Math.max(SMALL, Math.min(g.cap, px) * (ms > 30 ? 0.55 : 0.72)); g.scale = 0.6; } else if (ms > 29 && g.tier > 0) g.tier--; else return false;
  fit(); applySettings(ui.settings); return true;
}
/** Behind the loading screen: some real frames of this jump at full size, timed. They warm up every pipeline and tell where the resolution has to start, instead of finding out during the opening. */
async function calibrate(s: Session) {
  if (film || ui.settings.quality !== 'auto' || document.hidden) return; const g = governor, q = s.gpu.device.queue, began = performance.now();
  const ms = async (n: number) => { await q.onSubmittedWorkDone(); const t = performance.now(); for (let i = 0; i < n; i++) s.frame(1 / 60); await q.onSubmittedWorkDone(); return (performance.now() - t) / n; };
  s.startJump(1); await ms(4);
  if ((await ms(8)) < 9) { // a strong card: full resolution, up to 4K
    g.top = 1; const dpr = Math.min(devicePixelRatio || 1, 2); if (innerWidth * innerHeight * dpr * dpr > 1.1 * 2560 * 1440) { g.cap = 3840 * 2160; g.scale = 0.7; } else g.scale = 1; fit(); applySettings(ui.settings); await ms(2);
  }
  for (let k = 0; k < 6 && performance.now() - began < 2500; k++) { g.avg = await ms(g.avg > 40 ? 4 : 8); if (g.avg < 17.8 || !ease(g.avg, g.avg > 24 ? 0.13 : 0.07)) break; await ms(2); } g.real = g.avg; g.avg = 16; g.hold = 2.5;
}

function applySettings(s: Settings, e = session?.engine) {
  if (!e) return; const [set, scale] = TIERS[s.quality], tier = s.quality === 'auto' ? governor.tier : set; e.quality.clouds = tier; e.quality.vegetation = tier; e.quality.ao = tier > 0; e.quality.motionBlur = s.motionBlur; e.quality.dof = tier > 0;
  const r = clamp((s.quality === 'auto' ? governor.scale : scale) * s.renderScale, 0.4, 1); if (Math.abs(r - e.quality.renderScale) > 0.01) { e.quality.renderScale = r; if (e.targets) e.resize(); } if (session) session.director.shake = s.cameraShake;
}
function fit() { const e = session?.engine; const dpr = Math.min(devicePixelRatio || 1, 2); let w = innerWidth * dpr, h = innerHeight * dpr; const k = Math.min(1, Math.sqrt((ui.settings.quality === 'auto' ? governor.cap : 3840 * 2160) / (w * h))); w *= k; h *= k; if (e) e.setSize(w, h); else { canvas.width = w; canvas.height = h; } }
addEventListener('resize', fit);

/** Start loading as soon as a jump is looked at; one site lives in memory at a time. */
function load(id: SiteId): Promise<Session> {
  if (loading?.id === id) return loading.p; began = net.loaded;
  if (audio) { audio.setSite(SITES[id as PlayableSiteId]); audioReady = audio.load().catch((x) => console.warn('sound:', String(x))); }
  let before = loading?.p; const mine = ++token; const p = (async () => {
    if (before) { let old = await before.catch(() => null); before = undefined; /* callbacks of the new session share this scope and would keep every earlier jump in memory */ await quiet(); if (old) { live = session = null; pilot = null; assist = null; /* both know the old world */ old.dispose(); old = null; } } if (token !== mine) throw new Error('superseded'); live = session = null; const [tier, scale] = TIERS[ui.settings.quality];
    const gpu = await initGPU(canvas); gpu.device.lost.then((i) => { if (i.reason !== 'destroyed') { flying = false; ui.showUnsupported('reset'); } });
    const s = await Session.create(gpu, SITES[id as PlayableSiteId], { tier, renderScale: scale * ui.settings.renderScale, seed: (Math.random() * 1e9) | 0, twistChance: film && id === 'alps' ? 0 : undefined }, (f, label) => { progress = { f, label }; if (ui.screen === 'loading') ui.setProgress(f, label); }).catch((x) => { gpu.close(); throw x; });
    if (token === mine) { session = s; fit(); applySettings(ui.settings); } return s;
  })(); loading = { id, p }; progress = { f: 0, label: 'Terrain' }; p.catch((x) => { if (token === mine) { loading = null; if (String(x).includes('superseded')) return; console.error(x); if (x instanceof WebGPUUnsupported) ui.showUnsupported(); else if (/memory|allocat/i.test(String(x))) ui.showUnsupported('memory'); else if (ui.screen === 'loading') ui.showLoadFailed(); } }); return p; // in a briefing nothing is said yet: boarding simply tries again
}

/** Megabytes for the loading screen. How much a jump weighs is measured when the game is published (assets/sizes.json). */
const sizes: Promise<Record<string, number>> = fetch('assets/sizes.json').then((r) => (r.ok ? r.json() : {})).catch(() => ({})); let began = 0; void sizes.then((z) => ui.setWeights(z));
function watchTransfer(id: SiteId) {
  void sizes.then((z) => { const h = setInterval(() => { if (ui.screen !== 'loading' || loading?.id !== id) { clearInterval(h); return; } if (z[id]) ui.setTransfer(Math.min(net.loaded - began, z[id]), z[id]); }, 200); });
}

async function board(id: SiteId) {
  ui.showLoading(id); ui.setProgress(progress.f, progress.label); watchTransfer(id); const s = await load(id).catch(() => null); if (!s || loading?.id !== id) return; ui.setProgress(1, 'Sound'); await Promise.race([audioReady, new Promise((r) => setTimeout(r, 9000))]); if (loading?.id !== id || ui.screen !== 'loading') return;
  ui.setProgress(1, 'Ready'); await Promise.all([calibrate(s).catch(() => {}), new Promise((r) => setTimeout(r, 700))]); if (loading?.id !== id || ui.screen !== 'loading') return; void takeoff(s);
}
async function takeoff(s: Session) { await quiet(); live = s; shownResults = false; pilot = demo || watch ? createAutopilot(s.sim, { style: 'show' }) : null; assist = new Assist(s.sim); s.startJump(film ? 7 : (Math.random() * 1e9) | 0); controls!.clear(); ui.showFlight(s.site.id, watch ? 'watch' : 'live'); flying = true; canvas.focus(); }

// Sound can only start inside a click, so the audio engine is born at the gate.
ui.onBegin = () => { const v = ui.settings; audio = createAudio(siteList[0], { volumes: { master: v.master, music: v.music, effects: v.effects, voice: v.voice }, muted: v.muted }); void audio.unlock(); void audio.title(); };
ui.onSound = (k) => audio?.ui(k); ui.onPick = (id) => { flying = false; void load(id).catch(() => {}); }; ui.onBoard = (id) => { watch = false; void board(id); };
// for people who would rather look first: the same jump flown by the autopilot, until they touch the controls
ui.onWatch = (id) => { watch = true; void board(id); }; ui.onTakeOver = () => { watch = false; if (!demo) { pilot = null; controls?.clear(); } }; ui.onRetry = (id) => void board(id);
ui.onPause = () => { controls?.clear(); audio?.pause(); }; ui.onResume = () => { controls?.clear(); audio?.resume(); }; ui.onRestart = () => { if (live) { audio?.resume(); void takeoff(live); } }; ui.onQuit = () => { flying = false; live = null; audio?.resume(); void audio?.title(); ui.showTitle(session?.site.id); }; ui.onNext = (id) => { flying = false; void audio?.title(); ui.showBriefing(id); };
ui.onReplay = async () => { await quiet(); if (!live?.startReplay()) return; ui.showFlight(live.site.id, 'replay'); flying = true; shownResults = true; };
ui.onSettings = (s, k) => { if (k === 'master' || k === 'music' || k === 'effects' || k === 'voice') audio?.setVolume(k, s[k]); if (k === 'muted') audio?.setMuted(s.muted); applySettings(s); }; ui.onCamera = () => { if (live) ui.toast({ chase: 'Chase camera', helmet: 'Helmet camera', flyer: "Videographer's camera", cinema: 'Cinema' }[live.director.next()]); };
let pullTap = 0; let flareHeld = false; ui.onPull = () => (pullTap = 2); ui.onFlare = (held) => (flareHeld = held);

let last = performance.now();
function tick(now: number) { if (!film) requestAnimationFrame(tick); const raw = (now - last) / 1000; last = now; advance(Math.min(raw, 0.05), raw); }
/** Develop the jump's photos while the results are being read. The world behind holds still for those seconds. */
let developing = false; let shoot: Promise<void> = Promise.resolve(); let stopShoot = false;
/** Whoever needs the session next calls this first: the photo shoot borrows its clock, camera and quality settings. */
const quiet = () => { stopShoot = true; return shoot; };
async function photos(s: Session) {
  if (film || developing || live !== s || ui.screen !== 'results') return; developing = true; stopShoot = false;
  try { await takePhotos(s, { caption: `${s.site.place} · ${s.site.timeLabel}`, credit: ui.mapAttribution(s.site.id), onPhoto: (p) => ui.addPhoto(p), cancelled: () => stopShoot || live !== s || ui.screen !== 'results' }); } catch (x) { console.warn('photos:', x); } finally { developing = false; }
}
function advance(dt: number, raw = dt) {
  if (!flying || !live || !controls || developing) return; const s = live.state;
  const hand = controls.update(dt, s.phase); const input = pilot ? { ...pilot.update(dt), lookYaw: hand.lookYaw, lookPitch: hand.lookPitch } : assist && !ui.paused && !live.playback ? assist.blend(dt, hand, ui.settings.assist) : hand; ui.setAssist(film ? 0 : pilot ? 1 : assist?.amount ?? 0); if (flareHeld && s.phase === 'canopy') input.toggleL = input.toggleR = 1; if (pullTap > 0) { input.pull = pullTap === 2; pullTap--; } live.frame(dt, input, ui.paused); ui.setDevice(controls.device); if (!ui.paused) { ui.setBackdropLuma(live.engine.post.brightness); ui.update(s, dt); audio?.update(s, live.listener(dt), dt); }
  if (live.playback?.done) { live.endReplay(); ui.showResults(live.site.id, live.sim.state.stats); return; }
  if (s.phase === 'landed' && s.phaseT > 7 && !shownResults && !live.playback && !film) { shownResults = true; document.exitPointerLock?.(); ui.showResults(live.site.id, s.stats); const l = live; setTimeout(() => { shoot = photos(l); }, 900); }
  // resolution follows the frame rate when quality is on auto
  if (ui.settings.quality === 'auto' && raw < 0.25 && !ui.paused && !film) { governor.avg += (raw * 1000 - governor.avg) * 0.05; governor.hold -= dt; if (governor.hold <= 0) { const g = governor, was = g.scale, saver = Math.abs(g.avg - 33.3) < 1.5 && g.real < 24; /* a browser that saves power shows 30 pictures a second whatever they cost */ if (g.avg > 19 && !saver && ease(g.avg, g.avg > 26 ? 0.08 : 0.04)) g.hold = was > 0.5 ? 1.2 : 4; else if (g.avg < 17.2 && g.scale < g.top) { g.scale = Math.min(g.top, g.scale + 0.025); g.hold = 5; applySettings(ui.settings); } } }
}

/**
 * Film mode (?film=1, driven by tools/film.mjs): the page advances only when told to, with a fixed seed and step, so picture and sound can be
 * made in separate passes. This is the sound pass: the same jump flown again without rendering, mixed by the real audio engine offline.
 */
async function soundtrack(secs: number, fps: number, stem: 'all' | 'music' | 'nomusic' | 'effects'): Promise<{ wav: Blob; t: number[]; phases: Record<string, number> }> {
  const s = live!; const sr = 48000; const c = new OfflineAudioContext(2, Math.ceil(secs * sr), sr); const v = { master: 0.8, music: stem === 'nomusic' || stem === 'effects' ? 0 : 0.6, effects: stem === 'music' ? 0 : 1, voice: stem === 'music' || stem === 'effects' ? 0 : 0.9 };
  const au = createAudio(s.site, { context: c, volumes: v }); await au.load(); const real = s.engine.render; s.engine.render = (dt: number) => { s.engine.time += dt; }; s.startJump(7); const ap = createAutopilot(s.sim, { style: 'show' });
  const dt = 1 / fps, total = Math.floor(secs * fps) - 2; const t: number[] = []; const phases: Record<string, number> = {}; let i = 0; const step = () => { s.frame(dt, ap.update(dt)); t.push(s.state.t); phases[s.state.phase] ??= +s.state.t.toFixed(3); au.update(s.state, s.listener(dt), dt); };
  step(); const next = () => { if (++i >= total) return; void c.suspend(i * dt).then(() => { step(); next(); void c.resume(); }); }; next(); const b = await c.startRendering(); s.engine.render = real; au.dispose();
  const L = b.getChannelData(0), R = b.getChannelData(1), pcm = new Int16Array(L.length * 2); for (let k = 0; k < L.length; k++) { pcm[2 * k] = clamp(L[k], -1, 1) * 32767; pcm[2 * k + 1] = clamp(R[k], -1, 1) * 32767; }
  const h = new DataView(new ArrayBuffer(44)); const w = (at: number, x: string) => [...x].forEach((q, k) => h.setUint8(at + k, q.charCodeAt(0))); w(0, 'RIFF'); h.setUint32(4, 36 + pcm.byteLength, true); w(8, 'WAVEfmt '); h.setUint32(16, 16, true); h.setUint16(20, 1, true); h.setUint16(22, 2, true); h.setUint32(24, sr, true); h.setUint32(28, sr * 4, true); h.setUint16(32, 4, true); h.setUint16(34, 16, true); w(36, 'data'); h.setUint32(40, pcm.byteLength, true);
  return { wav: new Blob([h, pcm]), t, phases };
}

(async () => {
  const ok = await ui.showBoot(); if (!ok) return;
  controls = createControls(canvas, { invertY: ui.settings.invertLook }); fit(); requestAnimationFrame(tick);
  Object.assign(window, { terminal: { ui, get session() { return session; }, get live() { return live; }, get pilot() { return pilot; }, get audio() { return audio; }, advance, soundtrack } });
})();

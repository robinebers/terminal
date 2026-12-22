// createAudio: everything you hear, driven once per frame by the simulation state and the listener (camera).
//
//   wind ─┐                                     ┌─ duck ─ music ─┐
//   aircraft (outside: panned, doppler; cabin) ─┤  voice ────────┤
//   ambience, spots, foley ─ slow/cloud filter ─┴─ duck ─ effects┴─ master ─ limiter ─ out      ui ─ master
//
// Continuous sounds are graph nodes whose parameters are eased toward per-frame targets; one-shots come from a single sprite.
import { clamp, lerp, smoothstep, type Quat, type V3 } from '../engine/math.ts';
import type { CallId, Phase, SimEvent, SimState } from '../sim/types.ts';
import type { SiteDef, SiteId } from '../sites/types.ts';
import { MANIFEST, type LoopDef, type MusicSite } from './manifest.ts';
import { Music } from './music.ts';
import { WORKLET } from './worklet.ts';
import { WORLDS, type AudioSource, type World } from './worlds.ts';

export type Bus = 'master' | 'music' | 'effects' | 'voice';
export type UiSound = 'move' | 'select' | 'back' | 'board' | 'toggle' | 'error' | 'result';
export type { AudioSource } from './worlds.ts';
export interface Listener {
  pos: V3; quat: Quat; /** world m/s; optional, for doppler */ vel?: V3;
  firstPerson: boolean; insideAircraft: boolean; /** boolean, or 0 … 1 = how deep in cloud */ inCloud: boolean | number;
  /** moving sources; hand over a fresh list a few times per second, or omit */ sources?: readonly AudioSource[];
}
export interface Line { site: SiteId; id: CallId; speaker: string; text: string; seconds: number }
export interface AudioOptions {
  /** folder of the audio assets, with trailing slash (default 'assets/audio/') */ base?: string;
  /** render into this context instead of a live one (tests) */ context?: BaseAudioContext;
  /** HRTF for point sources (default true); false = equal power, cheaper */ hrtf?: boolean;
  volumes?: Partial<Record<Bus, number>>; muted?: boolean;
  /** called when a voice line starts, for subtitles */ onLine?: (l: Line) => void;
}
export interface GameAudio {
  readonly context: BaseAudioContext; readonly music: Music; /** CPU of the last update, ms, smoothed */ readonly cpu: number; readonly site: SiteDef;
  /** Fetch and decode everything the current site needs. Safe before a user gesture; update() works with whatever has arrived. */
  load(progress?: (f: number) => void): Promise<void>;
  /** another jump: drops the old site's buffers; call load() afterwards */
  setSite(site: SiteDef): void;
  /** call from a click or key handler */
  unlock(): Promise<void>;
  update(state: SimState, listener: Listener, dtReal: number): void;
  setVolume(bus: Bus, v: number): void; setMuted(m: boolean): void;
  pause(): void; resume(): void;
  /** menu music; it leaves by itself when a jump starts */
  title(): Promise<void>;
  ui(kind: UiSound): void;
  dispose(): void;
}

/** What the voices really say, shaped for createUI({ calls }) */
export const spokenCalls = Object.fromEntries(Object.entries(MANIFEST.voice).map(([s, v]) => [s, Object.fromEntries(Object.entries(v.lines).map(([k, l]) => [k, l.text]))])) as Record<MusicSite, Record<CallId, string>>;

const COMMON = ['flutter_fast', 'flutter_slow', 'gear', 'crowd'];
/** beds that can live at 24 kHz: no content above 12 kHz worth the memory */
const FULL = new Set(['shots', 'flutter_fast', 'waterfall', 'flags', 'river']);

/** An AudioParam that is only touched when its target moves. */
class Ease {
  private last = NaN;
  constructor(private p: AudioParam, private c: BaseAudioContext, private tc = 0.05) {}
  to(v: number, tc = this.tc) { const d = Math.abs(v - this.last); if (d < 1e-5 || d < Math.abs(v) * 0.004) return; this.last = v; this.p.setTargetAtTime(v, this.c.currentTime, tc); }
  snap(v: number) { this.last = v; this.p.cancelScheduledValues(0); this.p.setValueAtTime(v, this.c.currentTime); }
}
interface Loop { src: AudioBufferSourceNode; rate: Ease; gain: Ease; out: GainNode }
interface Spot { name: string; loop: Loop; lp: Ease; pan: PannerNode; live: boolean; vr: number; dist: number; gainNow: number; at: V3 }

/** blend the last 12 ms before the loop end into what precedes the loop start, so that not even codec noise steps at the seam */
function seal(b: AudioBuffer, from: number, to: number) { const n = Math.round(b.sampleRate * 0.012), a = Math.round(from * b.sampleRate), e = Math.round(to * b.sampleRate); if (a < n || e > b.length) return; for (let c = 0; c < b.numberOfChannels; c++) { const x = b.getChannelData(c); for (let i = 0; i < n; i++) { const w = (i + 1) / n; x[e - n + i] = x[e - n + i] * (1 - w) + x[a - n + i] * w; } } }

let shared: AudioContext | null = null;

class Engine implements GameAudio {
  readonly context: BaseAudioContext; readonly music: Music; cpu = 0; site: SiteDef;
  private c: BaseAudioContext; private live: AudioContext | null = null; private base: string; private vol: Record<Bus, number> = { master: 0.8, music: 0.6, effects: 1, voice: 0.9 }; private muted = false;
  private master: GainNode; private mg: Ease; private busG: Record<'music' | 'effects' | 'voice', Ease>; private duckM: Ease; private duckF: Ease; private world: GainNode; private foley: GainNode; private voiceIn: GainNode; private worldLP: Ease; private uiG: GainNode; private fx: GainNode;
  private buf = new Map<string, AudioBuffer>(); private pend = new Map<string, Promise<void>>(); private dead = false; private wired = false; private paused = false;
  private wind: AudioWorkletNode | null = null; private windP!: AudioParamMap; private W!: Record<'tone' | 'flap' | 'hiss' | 'v' | 'ear' | 'buffet' | 'muffle' | 'lines' | 'slow' | 'gain', Ease>; private prop: AudioWorkletNode | null = null; private Q!: Record<'f' | 'power' | 'gain', Ease>;
  private outside!: { g: Ease; lp: Ease; pan: PannerNode }; private cabin!: { g: Ease; lp: Ease }; private loops = new Map<string, Loop>(); private spots = new Map<string, Spot>();
  // run state
  private prev: V3 = [0, 0, 0]; private lvel: V3 = [0, 0, 0]; private hasPrev = false; private lastT = NaN; private lastPhase: Phase = 'menu'; private fired = new Set<string>(); private ts = 1; private in = 0; private fog = 0; private wasFog = false; private voiceEnd = -1; private breathAt = 0; private inhale = true; private beatAt = 0; private stepAt = 0; private cry: Record<string, number> = {}; private bellAt = 0; private gearAt = 0; private under = -99; private swell = 0; private deep = false; private shock = -99; private landedAt = -99; private vm = 0; private amb = 0; private srcs: readonly AudioSource[] = []; private rel: V3 = [0, 0, 0]; private seed = 7; private timer: ReturnType<typeof setTimeout>[] = [];
  private best: Record<string, { d: number; g: number; s: AudioSource | null }> = {};

  constructor(site: SiteDef, private o: AudioOptions) {
    this.site = site; this.base = o.base ?? 'assets/audio/'; if (o.context) this.c = o.context; else { if (!shared || shared.state === 'closed') shared = new AudioContext({ latencyHint: 'interactive', sampleRate: 48000 }); this.live = shared; this.c = shared; }
    const c = (this.context = this.c); Object.assign(this.vol, o.volumes); this.muted = !!o.muted; const G = (v = 1) => { const g = c.createGain(); g.gain.value = v; return g; };
    this.master = G(0); this.mg = new Ease(this.master.gain, c, 0.04); const mus = G(0), fx = (this.fx = G(0)), voi = G(0), dm = G(), df = G(), lp = c.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 20000; lp.Q.value = 0.4; this.world = G(); this.foley = G(); this.voiceIn = G(); this.uiG = G(0.5);
    this.busG = { music: new Ease(mus.gain, c), effects: new Ease(fx.gain, c), voice: new Ease(voi.gain, c) }; this.duckM = new Ease(dm.gain, c, 0.09); this.duckF = new Ease(df.gain, c, 0.09); this.worldLP = new Ease(lp.frequency, c, 0.07);
    this.music = new Music(c); this.music.out.connect(dm).connect(mus).connect(this.master); this.world.connect(lp).connect(df).connect(fx).connect(this.master); this.foley.connect(fx); this.voiceIn.connect(voi).connect(this.master); this.uiG.connect(this.master); this.applyVolumes();
  }

  // ---------------------------------------------------------------- loading
  private async wire() {
    if (this.wired) return; this.wired = true; const c = this.c;
    try {
      const url = URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' })); await c.audioWorklet.addModule(url); URL.revokeObjectURL(url); if (this.dead) return;
      const lim = new AudioWorkletNode(c, 'sky-limit', { outputChannelCount: [2], channelCount: 2, channelCountMode: 'explicit' }); this.master.connect(lim).connect(c.destination);
      const w = (this.wind = new AudioWorkletNode(c, 'sky-wind', { numberOfInputs: 0, outputChannelCount: [2] })); const P = (n: AudioWorkletNode, k: string) => { const p = n.parameters.get(k)!; return new Ease(p, c, 0.03); }; w.connect(this.world); this.windP = w.parameters; this.W = { v: P(w, 'v'), tone: P(w, 'tone'), flap: P(w, 'flap'), hiss: P(w, 'hiss'), ear: P(w, 'ear'), buffet: P(w, 'buffet'), muffle: P(w, 'muffle'), lines: P(w, 'lines'), slow: P(w, 'slow'), gain: P(w, 'gain') };
      const p = (this.prop = new AudioWorkletNode(c, 'sky-prop', { numberOfInputs: 0, outputChannelCount: [1] })); this.Q = { f: P(p, 'f'), power: P(p, 'power'), gain: P(p, 'gain') }; this.Q.gain.snap(1);
    } catch (e) { console.warn('audio: worklets unavailable, running without wind and propeller synthesis', e); this.master.connect(c.destination); }
    // aircraft: one path through the air, one through the cabin wall
    const og = c.createGain(), ol = c.createBiquadFilter(), pan = this.panner(); og.gain.value = 0; ol.type = 'lowpass'; ol.Q.value = 0.3; og.connect(ol).connect(pan).connect(this.world); this.outside = { g: new Ease(og.gain, c), lp: new Ease(ol.frequency, c), pan };
    const cg = c.createGain(), cl = c.createBiquadFilter(); cg.gain.value = 0; cl.type = 'lowpass'; cl.Q.value = 0.3; cg.connect(cl).connect(this.world); this.cabin = { g: new Ease(cg.gain, c, 0.04), lp: new Ease(cl.frequency, c, 0.08) }; this.cabIn = cg; this.outIn = og; if (this.prop) { this.prop.connect(og); this.prop.connect(cg); } this.craft();
  }
  private cabIn!: GainNode; private outIn!: GainNode;
  private get w(): World { return WORLDS[this.site.id]; }
  private get heli() { return this.site.aircraft === 'as350' || this.site.aircraft === 'b3everest'; }
  private get ramp() { return this.site.aircraft === 'c130'; }
  /** the fixed character of this dive: machine, headgear, line set */
  private craft() {
    const t = this.c.currentTime, w = this.w, a = this.prop?.parameters, set = (m: AudioParamMap | undefined, k: string, v: number) => m?.get(k)?.setValueAtTime(v, t); set(a, 'rotor', this.heli ? 1 : 0); set(a, 'twin', w.craft.engines > 1 ? 0.8 : 0); set(a, 'quad', w.craft.engines === 4 ? 0.8 : 0); set(a, 'edge', w.craft.edge); set(a, 'whine', w.craft.whine); set(a, 'whineGain', w.craft.whineGain); set(a, 'rasp', w.craft.rasp);
    if (this.wind) { set(this.windP, 'rumble', w.wind.rumble); set(this.windP, 'cavity', w.wind.cavity); set(this.windP, 'ring', w.wind.ring); set(this.windP, 'lined', w.lines.d); }
  }

  private get(key: string, file: string, half = false): Promise<void> {
    if (this.buf.has(key)) return Promise.resolve(); let p = this.pend.get(key);
    if (!p) { p = (async () => { const r = await fetch(this.base + file); if (!r.ok) throw new Error(`${file}: HTTP ${r.status}`); const d = await r.arrayBuffer(); const b = await (half ? new OfflineAudioContext(1, 1, 24000) : this.c).decodeAudioData(d); const l = MANIFEST.loops[key] ?? (key.startsWith('w:') ? MANIFEST.worlds[key.split(':')[1] as MusicSite].loops[key.split(':')[2]] : null) ?? (key === 'title' ? MANIFEST.title : key.startsWith('m:') ? MANIFEST.music[key.split(':')[1] as MusicSite][key.split(':')[2] as 'fall'] : null); if (l?.a !== undefined && l.b !== undefined) seal(b, l.a, l.b); if (!this.dead) this.buf.set(key, b); })().catch((e) => { console.warn('audio:', e); }).finally(() => this.pend.delete(key)); this.pend.set(key, p); } return p;
  }
  async load(progress: (f: number) => void = () => {}) {
    await this.wire(); const id = this.site.id as MusicSite, site = this.site; const jobs: (() => Promise<void>)[] = []; const M = MANIFEST;
    jobs.push(() => this.get('shots', M.shots.f)); for (const n of COMMON) if (M.loops[n]) jobs.push(() => this.get(n, M.loops[n].f, !FULL.has(n))); const W = M.worlds[id]; if (W) { jobs.push(() => this.get(`w:${id}:shots`, W.shots.f)); for (const n in W.loops) jobs.push(() => this.get(`w:${id}:${n}`, W.loops[n].f, !FULL.has(n))); } if (M.voice[id]) jobs.push(() => this.get('voice:' + id, M.voice[id].f, true));
    const cues = M.music[id]; if (cues) for (const k of ['build', 'fall', 'canopy', 'end'] as const) jobs.push(async () => { await this.get(`m:${id}:${k}`, cues[k].f); const b = this.buf.get(`m:${id}:${k}`); if (b && this.site === site) this.music.set(k, cues[k], b); });
    let done = 0, i = 0; const total = jobs.length; const run = async () => { while (i < total) { await jobs[i++](); progress(++done / total); } }; await Promise.all([run(), run(), run()]);
  }
  setSite(site: SiteDef) {
    if (site.id === this.site.id) { this.site = site; return; } const old = this.site.id; this.site = site; this.music.clearSite(); for (const k of [...this.loops.keys()]) this.kill(k); for (const [k, q] of this.spots) { this.drop(q.loop); q.pan.disconnect(); this.spots.delete(k); } for (const k of [...this.buf.keys()]) if (k.startsWith('m:' + old) || k.startsWith('w:' + old) || k === 'voice:' + old) this.buf.delete(k); if (this.wired && this.c.state === 'running') this.shot('ui_site_' + site.id, 0.85, { dest: this.uiG }); this.restart(); if (this.prop) this.craft();
  }
  async title() { this.music.title(true); await this.wire(); await this.get('title', MANIFEST.title.f); const b = this.buf.get('title'); if (b && !this.music.has('title')) this.music.set('title', MANIFEST.title, b); }
  async unlock() { if (this.live && this.live.state !== 'running' && !this.paused) await this.live.resume().catch(() => {}); void this.get('shots', MANIFEST.shots.f); }
  pause() { this.paused = true; void this.live?.suspend().catch(() => {}); }
  resume() { this.paused = false; void this.live?.resume().catch(() => {}); }
  setVolume(bus: Bus, v: number) { this.vol[bus] = clamp(v, 0, 1); this.applyVolumes(); }
  setMuted(m: boolean) { this.muted = m; this.applyVolumes(); }
  /** sliders are felt loudness: gain = v², unity at the UI defaults' neighbourhood */
  private applyVolumes() { const q = (v: number) => v * v; this.mg.to(this.muted ? 0 : q(this.vol.master) * 1.62); this.busG.music.to(q(this.vol.music) * 1.9); this.busG.effects.to(q(this.vol.effects)); this.busG.voice.to(q(this.vol.voice) * 1.45); }
  dispose() { if (this.dead) return; this.dead = true; for (const t of this.timer) clearTimeout(t); this.music.stopAll(0.05); for (const n of [...this.loops.keys()]) this.kill(n); for (const s of this.spots.values()) this.drop(s.loop); this.wind?.disconnect(); this.prop?.disconnect(); this.master.disconnect(); this.buf.clear(); if (this.live) { void this.live.close().catch(() => {}); if (shared === this.live) shared = null; } }

  // ---------------------------------------------------------------- building blocks
  private rnd() { this.seed = (this.seed * 16807) % 2147483647; return this.seed / 2147483647; }
  private panner() { const p = this.c.createPanner(); p.panningModel = this.o.hrtf === false ? 'equalpower' : 'HRTF'; p.distanceModel = 'linear'; p.rolloffFactor = 0; p.positionZ.value = -1; return p; }
  private loop(key: string, name: string, dest: AudioNode): Loop | null {
    const has = this.loops.get(key); if (has) return has; const l = this.makeLoop(name, dest); if (l) this.loops.set(key, l); return l;
  }
  private makeLoop(name: string, dest: AudioNode): Loop | null {
    const own = `w:${this.site.id}:${name}`, b = this.buf.get(own) ?? this.buf.get(name), d: LoopDef | undefined = MANIFEST.worlds[this.site.id as MusicSite]?.loops[name] ?? MANIFEST.loops[name]; if (!b || !d) return null; const c = this.c, src = c.createBufferSource(), g = c.createGain(); g.gain.value = 0; src.buffer = b; src.loop = true; src.loopStart = d.a; src.loopEnd = d.b; src.connect(g).connect(dest); src.start(c.currentTime, d.a + this.rnd() * (d.b - d.a) * 0.98); return { src, out: g, rate: new Ease(src.playbackRate, c, 0.06), gain: new Ease(g.gain, c, 0.06) };
  }
  private drop(l: Loop) { try { l.src.stop(); } catch { /* idle */ } l.out.disconnect(); }
  private kill(key: string) { const l = this.loops.get(key); if (l) { this.drop(l); this.loops.delete(key); } }
  /** set a bed's level; it is created on first need */
  private bed(key: string, name: string, dest: AudioNode, gain: number, rate = 1, tc?: number) { const l = this.loops.get(key) ?? (gain > 0.0008 ? this.loop(key, name, dest) : null); if (!l) return; l.gain.to(gain < 0.0008 ? 0 : gain, tc); l.rate.to(rate); }

  /** one-shot from the sprite. `rel` = position relative to the listener in head axes. */
  private shot(name: string, gain: number, o: { rate?: number; delay?: number; pan?: number; rel?: V3; dest?: AudioNode; k?: number; lp?: number } = {}) {
    const own = MANIFEST.worlds[this.site.id as MusicSite]?.shots.s[name], b = this.buf.get(own ? `w:${this.site.id}:shots` : 'shots'), s = own ?? MANIFEST.shots.s[name]; if (!b || !s || gain < 0.0015) return 0; const [off, dur] = s[o.k !== undefined ? o.k % s.length : Math.floor(this.rnd() * s.length)]; const c = this.c, at = c.currentTime + 0.005 + (o.delay ?? 0), r = o.rate ?? 1; const src = c.createBufferSource(), g = c.createGain(); src.buffer = b; src.playbackRate.value = r; g.gain.value = gain; let n: AudioNode = src.connect(g);
    if (o.lp) { const f = c.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = o.lp; n = n.connect(f); }
    if (o.rel) { const p = this.panner(); this.place(p, o.rel, true); n = n.connect(p); } else if (o.pan) { const p = c.createStereoPanner(); p.pan.value = o.pan; n = n.connect(p); }
    n.connect(o.dest ?? this.foley); src.onended = () => n.disconnect(); src.start(at, off, dur); return dur / r;
  }
  private place(p: PannerNode, v: V3, now = false) { const l = Math.hypot(v[0], v[1], v[2]) || 1, x = v[0] / l, y = v[1] / l, z = v[2] / l; if (now) { p.positionX.value = x; p.positionY.value = y; p.positionZ.value = z; } else { const t = this.c.currentTime; p.positionX.setTargetAtTime(x, t, 0.03); p.positionY.setTargetAtTime(y, t, 0.03); p.positionZ.setTargetAtTime(z, t, 0.03); } }
  /** world position → head axes in this.rel; returns the distance */
  private toHead(p: V3, L: Listener) {
    const x = p[0] - L.pos[0], y = p[1] - L.pos[1], z = p[2] - L.pos[2], q = L.quat, a = -q[0], b = -q[1], c = -q[2], w = q[3]; const tx = 2 * (b * z - c * y), ty = 2 * (c * x - a * z), tz = 2 * (a * y - b * x); const r = this.rel; r[0] = x + w * tx + b * tz - c * ty; r[1] = y + w * ty + c * tx - a * tz; r[2] = z + w * tz + a * ty - b * tx; return Math.hypot(x, y, z);
  }
  /** a line; resolves the queue by letting radio wait and the count overlap */
  private say(id: CallId, close: number) {
    const v = MANIFEST.voice[this.site.id as MusicSite], b = this.buf.get('voice:' + this.site.id), l = v?.lines[id]; if (!l) return; const now = this.c.currentTime, wait0 = id === 'ready' || id === 'set' || id === 'go', wait = wait0 ? 0 : Math.max(0, this.voiceEnd - now + 0.15); if (wait > 2.5) return;
    if (b) { const c = this.c, s = c.createBufferSource(), g = c.createGain(), p = c.createStereoPanner(); s.buffer = b; g.gain.value = close * (id === 'go' ? 1.2 : wait0 ? 1.12 : l.who === 'jumpmaster' ? 1.35 : 1.15); p.pan.value = l.who === 'jumpmaster' ? 0.22 : l.who === 'radio' ? -0.18 : 0; s.connect(g).connect(p).connect(this.voiceIn); s.onended = () => p.disconnect(); s.start(now + wait, l.o, l.d); this.voiceEnd = now + wait + l.d; }
    const cb = this.o.onLine; if (cb) { const line: Line = { site: this.site.id, id, speaker: l.who, text: l.text, seconds: l.d }; if (wait > 0.02 && this.live) this.timer.push(setTimeout(() => { if (!this.dead) cb(line); }, wait * 1000)); else cb(line); }
  }
  ui(kind: UiSound) { const m: Record<UiSound, [string, number]> = { move: ['ui_hover', 0.35], select: ['ui_select', 0.75], back: ['ui_back', 0.65], board: ['ui_start', 1], toggle: ['ui_toggle', 0.6], error: ['ui_error', 0.7], result: ['ui_result', 0.8] }; const k = m[kind]; if (k) this.shot(k[0], k[1], { dest: this.uiG }); }

  private restart() { this.fired.clear(); this.breathAt = this.beatAt = this.stepAt = this.rampAt = this.bellAt = this.gearAt = this.swell = 0; this.deep = false; this.shock = this.landedAt = this.under = -99; this.voiceEnd = -1; this.cry = {}; this.hasPrev = false; }

  // ---------------------------------------------------------------- events
  private event(e: SimEvent, s: SimState, L: Listener) {
    // each happens once per jump; a source that repeats its list (replays) must not repeat the sound
    const key = e.type + ('id' in e ? e.id : 'alt' in e ? e.alt : 'light' in e ? e.light : ''); if (e.type === 'phase' || e.type === 'cloud' || e.type === 'flare') return; if (this.fired.has(key)) return; this.fired.add(key);
    const near = L.firstPerson ? 1 : 0.62, cab = this.in, F = this.foley;
    switch (e.type) {
      case 'call': this.say(e.id, e.id.startsWith('radio') ? 0.9 : lerp(0.8, 1, cab)); if (e.id === 'climb_out' && this.site.id === 'everest') this.shot('buckle', 0.3, { pan: -0.3, delay: 0.5 }); break;
      case 'light': if (cab > 0.3) this.shot('light', 0.4, { pan: 0.35 }); break;
      case 'door': this.shot('door', 0.3 + 0.58 * cab, { pan: this.ramp ? 0 : 0.4, dest: this.world }); this.shot('rush', 0.12 + 0.5 * cab, { pan: this.ramp ? 0 : 0.25, delay: this.ramp ? 1.6 : 0.4, dest: this.world, rate: this.ramp ? 0.6 : 1 }); break;
      case 'exit': if (this.ramp) { this.shot('whoosh', 1, { rate: 0.4, k: 1, dest: this.world }); this.shot('chute_snap', 0.35, { rate: 0.5, delay: 0.1, dest: this.world }); } this.shot('whoosh', 1, { rate: 0.62, k: 0, dest: this.world }); this.shot('whoosh', 0.8, { rate: 0.45, k: 2, delay: 0.12, dest: this.world }); this.shot('cloth', 0.4 * near, { delay: 0.05 }); break;
      case 'beep': this.shot('beep_' + e.alt, L.firstPerson ? 0.34 : 0.2, { pan: 0.55 }); break;
      case 'pull': this.shot('gear', 0.35 * near, { pan: 0.4 }); this.shot('zip', 0.3 * near, { pan: 0.3, delay: 0.12 }); this.shot('whoosh', 0.7, { delay: 0.32, rate: 1.1, k: 1 }); break;
      case 'aad': this.shot('buckle', 0.6, { rate: 0.6 }); break;
      case 'linestretch': this.shot('line_stows', 0.75 * near); this.shot('chute_snap', 0.6, { delay: 0.55, k: 0 }); this.shot('inflate', 0.5, { delay: 0.35, rel: this.above(s, L) }); break;
      case 'openingshock': this.shock = this.c.currentTime; this.shot('open', clamp(0.5 + e.g * 0.13, 0.55, 1)); this.shot('harness', 0.42 * near, { delay: 0.1, rate: 0.95 }); if (L.firstPerson) this.shot('gasp', 0.13, { delay: 0.75 }); this.breathAt = this.c.currentTime + 1.45; this.inhale = false; break;
      case 'sliderdown': this.shot('slider', 0.17, { rel: this.above(s, L), lp: 3500 }); break;
      case 'open': this.shot('harness', 0.07 * near, { delay: 1.5, rate: 0.7 }); break;
      case 'touchdown': this.land(s, L, F); break;
    }
  }
  private above(s: SimState, L: Listener): V3 { this.toHead(s.canopy.pos, L); return [this.rel[0], this.rel[1], this.rel[2]]; }
  private land(s: SimState, L: Listener, F: AudioNode) {
    this.landedAt = this.c.currentTime; const hard = clamp((s.stats.landingSink - 0.6) / 4), slow = 0.8, wet = s.stats.landedOn === 'water';
    if (wet) { /* in, under for a second, up for air */ this.shot('splash', 1, { rate: 0.78 }); this.shot('land_soft', 0.4, { rate: 0.6 }); this.under = this.landedAt + 0.12; this.shot('gasp', L.firstPerson ? 0.45 : 0.22, { delay: 1.45 }); this.shot('splash', 0.3, { rate: 1.25, delay: 1.35 }); this.shot('splash', 0.16, { rate: 1.1, delay: 3.1 }); this.shot('splash', 0.12, { rate: 1.35, delay: 4.9 }); this.breathAt = this.landedAt + 2.1; } else { this.shot('land_soft', 0.45 + 0.5 * hard, { rate: slow, dest: F }); if (hard > 0.45 || s.stats.outcome === 'slide' || s.stats.outcome === 'tumble') this.shot('slide', 0.5, { delay: 0.12, rate: slow }); if (hard > 0.6) this.shot('harness', 0.5, { delay: 0.1 }); if (s.stats.outcome === 'tumble') { this.shot('land_soft', 0.7, { delay: 0.42, rate: 0.95 }); this.shot('slide', 0.55, { delay: 0.5, rate: 1.05 }); this.shot('land_soft', 0.45, { delay: 0.95, rate: 1.1 }); this.shot('gear', 0.6, { delay: 0.3 }); this.shot('buckle', 0.5, { delay: 0.62 }); this.shot('gasp', L.firstPerson ? 0.4 : 0.2, { delay: 1.5 }); } if (s.stats.landedOn === 'roof') { this.shot('step_rock', 0.8, { rate: 0.7 }); this.shot('buckle', 0.5, { rate: 0.5, delay: 0.05 }); } }
    const up = this.above(s, L); this.shot('collapse', 0.5, { delay: 0.9, rel: up, k: 0 }); this.shot('collapse', 0.34, { delay: 2.5, rel: up, k: 1 }); this.shot('buckle', 0.22, { delay: 4.2, pan: -0.2 }); this.shot('zip', 0.12, { delay: 5.1, pan: 0.2 });
    if (!wet && s.stats.distanceToTarget < 160) { const cr = this.best.crowd?.s; const d = this.toHead(cr ? cr.pos : [10, s.player.pos[1], 6], L); const rel: V3 = [this.rel[0], this.rel[1], this.rel[2]], g = 0.6 / (1 + d / 28); this.shot('cheer', g, { delay: 1.1, k: 0, rel }); if (s.stats.distanceToTarget < 25) { this.shot('cheer', g * 0.7, { delay: 2.4, k: 1, rel }); this.shot('applause', g * 0.5, { delay: 1.9, rel }); } }
  }

  // ---------------------------------------------------------------- the frame
  update(s: SimState, L: Listener, dt: number) {
    if (this.dead || !this.wired || !this.outside) return; const t0 = performance.now(), now = this.c.currentTime, p = s.player, a = s.aircraft, ph = s.phase; dt = clamp(dt, 0.001, 0.1);
    if (Number.isNaN(this.lastT) || s.t < this.lastT - 0.4 || (ph === 'menu') !== (this.lastPhase === 'menu')) this.restart(); else if (s.t > this.lastT + 1.5) this.hasPrev = false; this.lastT = s.t; this.lastPhase = ph; if (L.sources) this.srcs = L.sources;
    const k = 1 - Math.exp(-dt / 0.045); this.ts += (clamp(s.timeScale, 0.2, 1) - this.ts) * (1 - Math.exp(-dt / 0.12)); const slow = this.ts; this.in += ((L.insideAircraft && ph !== 'exit' && ph !== 'menu' ? 1 : 0) - this.in) * k; const fogT = typeof L.inCloud === 'number' ? L.inCloud : L.inCloud ? 1 : 0; this.fog += (fogT - this.fog) * (1 - Math.exp(-dt / 0.15));
    const flying = ph === 'exit' || ph === 'freefall' || ph === 'deploy' || ph === 'canopy'; if (flying && this.fog > 0.3 && !this.wasFog) { this.wasFog = true; this.shot('cloud', 0.5, { rate: 1.1 }); }
    if (flying && this.fog > 0.7 && !this.deep) { this.deep = true; if (ph !== 'canopy') this.shot('fast_in', L.firstPerson ? 0.34 : 0.2, { rate: 0.85, delay: 0.35 }); }
    if (this.deep && this.fog < 0.55) { this.deep = false; if (flying) { this.swell = 1; this.shot('whoosh', ph === 'canopy' ? 0.25 : 0.75, { rate: 0.75, k: 1 }); if (ph !== 'canopy') this.shot('fast_out', L.firstPerson ? 0.3 : 0.16, { rate: 0.8, delay: 0.2 }); } } if (this.fog < 0.1) this.wasFog = false; this.swell *= Math.exp(-dt / 1.5);
    // listener velocity: given, or differentiated and thrown away on camera cuts
    const lv = this.lvel; for (let i = 0; i < 3; i++) { const d = (L.pos[i] - this.prev[i]) / (dt * Math.max(0.1, s.timeScale)); const v = L.vel ? L.vel[i] : this.hasPrev && Math.abs(d) < 130 ? d : p.vel[i]; lv[i] += (v - lv[i]) * (this.hasPrev ? k : 1); this.prev[i] = L.pos[i]; } this.hasPrev = true;
    for (let i = 0; i < s.events.length; i++) this.event(s.events[i], s, L);
    this.music.update(s.t, ph, s.phaseT, s.timeScale);

    const air = ph === 'exit' || ph === 'freefall' || ph === 'deploy', wing = ph === 'canopy', down = ph === 'landed', cab = this.in, door = a.door, agl = Math.max(0, L.pos[1] - p.groundAlt);
    // ---- wind at the ears
    const rho = Math.exp(-p.altMSL / 9300), eq = Math.pow(rho, 0.25); let v = 0, muffle = 0, buffet = 0.25, lines = 0, wg = 1;
    if (ph === 'menu') { v = 13; wg = 0.5; muffle = 0.25; }
    else if (ph === 'aircraft') { const outside = L.firstPerson ? p.airspeed : 0; v = lerp(26, Math.max(outside, a.airspeed * 0.62 * smoothstep(0.05, 0.9, door)), cab); muffle = cab * (0.35 + 0.5 * (1 - door)) * (outside > 30 ? 0.3 : 1); buffet = 0.35 + 0.5 * door * cab; wg = lerp(0.7, 0.72, cab); }
    else if (air) { v = p.airspeed; muffle = L.firstPerson ? 0.16 : 0.05; buffet = 0.35 + 0.5 * p.pose.buffet + 0.25 * p.pose.track; wg = L.firstPerson ? 0.8 : 0.72; if (ph === 'exit') wg *= smoothstep(-0.3, 1.2, s.t) * 0.6 + 0.4; }
    else if (wing) { v = s.canopy.airspeed; const settle = lerp(0.25, 1, smoothstep(2, 9, s.phaseT)); buffet = 0.35 + 0.3 * Math.min(1, s.canopy.load - 0.6); lines = 0.7 + 0.5 * clamp(s.canopy.airspeed / 14 - 0.8, 0, 1); wg = 2.2 * settle; }
    else if (down) { v = 3 + (this.site.wind[0]?.speed ?? 1) * 1.4; wg = 2.2; muffle = 0.2; buffet = 0.9; }
    v *= eq * (0.92 + 0.08 * slow); // equivalent airspeed carries the energy
    // where the relative wind comes from, in head axes: x > 0 = right ear to windward. relWind points along the flow.
    const wn = p.relWind; const lx = L.pos[0], ly = L.pos[1], lz = L.pos[2]; this.probe[0] = lx - wn[0]; this.probe[1] = ly - wn[1]; this.probe[2] = lz - wn[2]; this.toHead(this.probe, L); const ear = air || wing || cab > 0.5 ? clamp(this.rel[0], -1, 1) : 0;
    if (this.wind) { const W = this.W; W.v.to(v); W.ear.to(ear); const f = this.fog, X = this.w.wind, dive = air ? p.pose.dive : 0, track = air ? p.pose.track : 0; W.tone.to(X.body * (1 + 0.3 * track + 0.45 * dive)); W.flap.to(X.flap * (1 + 0.35 * p.pose.arch) * (1 - 0.65 * dive) * (1 - 0.3 * track)); W.hiss.to(X.hiss * (1 + 0.45 * track + 0.3 * dive)); /* belly: broad and flapping; track: thin and fast; head-down: a hard, even roar */ W.buffet.to(clamp(buffet * (1 - 0.6 * f) + 0.3 * this.swell, 0, 1.6)); W.muffle.to(clamp(muffle * (1 - 0.8 * this.swell) + (L.firstPerson ? X.shell : 0) + 0.42 * f + 0.28 * (1 - slow), 0, 1)); W.lines.to(lines * this.w.lines.gain * clamp(s.canopy.load, 0.6, 1.6)); W.slow.to(lerp(0.55, 1, (slow - 0.35) / 0.65)); W.gain.to(wg * (1 - 0.55 * f) * (1 + 0.32 * this.swell)); }
    const rate = lerp(0.62, 1, clamp((slow - 0.35) / 0.65)), vn = clamp(p.airspeed * eq / 50, 0, 1.4); this.vm = vn;
    const dry = (1 - 0.7 * this.fog) * (1 + 0.3 * this.swell); this.bed('body', 'air', this.world, air ? 0.42 * this.w.wind.air * vn ** 2.7 * dry : 0, rate * (0.75 + 0.35 * vn)); this.bed('suit', 'flutter_fast', this.world, air ? 0.30 * this.w.wind.suit * vn ** 2.4 * dry * (0.6 + 0.6 * p.pose.buffet + 0.35 * p.pose.track) : 0, rate * (0.6 + 0.55 * vn));
    this.bed('gust', 'air', this.world, ph === 'aircraft' ? 0.23 * door * cab : wing ? (0.04 + 0.05 * clamp((s.canopy.airspeed - 9) / 8, 0, 1.5)) * smoothstep(1.5, 9, s.phaseT) : ph === 'menu' ? 0.05 : 0, rate);
    // canopy: cloth above, louder in brakes and in turns; the snivel chatters while it opens
    const brake = Math.max(s.canopy.brakeL, s.canopy.brakeR), turn = Math.abs(s.canopy.brakeL - s.canopy.brakeR), snivel = ph === 'deploy' && s.canopy.stage === 'inflating' ? 0.32 * (0.35 + s.canopy.inflation) * clamp(p.airspeed / 45) ** 1.5 : 0;
    this.bed('cloth', 'flutter_slow', this.world, wing ? this.w.lines.cloth * 0.045 * smoothstep(1.5, 8, s.phaseT) + 0.13 * brake + 0.1 * turn + 0.06 * clamp(s.canopy.load - 1.1) : down ? 0.16 * Math.exp(-s.phaseT / 2.2) : snivel, snivel ? 1.7 : 0.85 + 0.2 * clamp(s.canopy.airspeed / 14, 0, 1.4));

    // ---- aircraft
    const D = this.toHead(a.pos, L), rx = a.pos[0] - L.pos[0], ry = a.pos[1] - L.pos[1], rz = a.pos[2] - L.pos[2], vr = ((a.vel[0] - lv[0]) * rx + (a.vel[1] - lv[1]) * ry + (a.vel[2] - lv[2]) * rz) / (D || 1); const dop = 343 / (343 + clamp(vr, -120, 160)); const far = D > 9000, A = this.w.craft, bpf = (a.propRate * A.blades) / (Math.PI * 2);
    const spread = Math.max(1, D / A.near), og = far || down && D > 3500 ? 0 : (ph === 'menu' ? 0.3 : ph === 'aircraft' ? 0.55 : 1) * A.loud / Math.pow(spread, 0.92) * (1 - 0.97 * cab) * (0.45 + 0.55 * a.power); this.outside.g.to(og); this.outside.lp.to(clamp(19000 / (1 + D / 90), 260, 18000)); this.place(this.outside.pan, this.rel);
    const cg = cab * (0.125 + 0.1 * door) * A.cabin; this.cabin.g.to(cg); this.cabin.lp.to(lerp(520, 5200, door)); if (this.prop) { const Q = this.Q; Q.f.to(bpf * lerp(dop, 1, cab) * rate); Q.power.to(a.power); Q.gain.to(og > 0.0005 || cg > 0.001 ? 1 : 0); }
    this.bed('cab', 'cab', this.cabIn, 2.1 * smoothstep(0, 0.2, cab), rate * (0.94 + 0.1 * a.power), 0.05); this.bed('ext', A.ext, this.outIn, og > 0.0005 ? (A.ext === 'ext' ? 1.5 : 0.9) : 0, dop * rate);
    this.bed('gear', 'gear', this.foley, ph === 'aircraft' ? 0.1 * cab + 0.05 * cab * smoothstep(-9, -5, s.t) : 0);

    // ---- companions: cloth in the airstream when they are close
    let bd = 1e9, bi = -1; if (air || wing) for (let i = 0; i < s.buddies.length; i++) { const b = s.buddies[i].pos, d = Math.hypot(b[0] - L.pos[0], b[1] - L.pos[1], b[2] - L.pos[2]); if (d < bd && d > 0.6) { bd = d; bi = i; } }
    if (bi >= 0 || this.spots.has('buddy')) { const b = bi >= 0 ? s.buddies[bi] : null, g = b && bd < 60 ? (0.5 * clamp(b.airspeed / 50, 0, 1.3) ** 2) / (1 + (bd / 3) ** 1.5) : 0; this.spot('buddy', 'flutter_fast', b ? b.pos : L.pos, g, L, rate * 1.1, 0); }

    // ---- the ground: distant life fades in below ~500 m
    const nearG = down ? 1 : wing || air ? smoothstep(620, 40, agl) : 0, Y = this.w, hush = 1 - 0.75 * this.fog, hum = down || wing || air ? smoothstep(Y.hum.from, Y.hum.full, agl) : 0; // the wide hum of the place first, its single voices last
    this.bed('hum', 'hum', this.world, hum * hush * Y.hum.gain * (down ? 0.6 : air ? 0.5 : 1), 1, 0.5); this.bed('amb', 'bed', this.world, Y.bed * nearG * nearG * hush * (down ? 0.3 : 0.36), 1, 0.3); if (Y.second) this.bed('amb2', Y.second.loop, this.world, hush * (down ? Y.second.ground : wing ? Y.second.canopy * (0.5 + nearG) : ph === 'aircraft' ? Y.second.cabin * door * cab : 0), 1, 0.4);
    this.life(s, L, nearG * hush, agl, now);
    this.body(s, L, now, slow, cab, air, wing, down);

    // ---- mix
    const talk = now < this.voiceEnd ? 1 : 0, count = ph === 'aircraft' && s.t > -3.2 || air; this.duckM.to((count ? 1 : talk ? 0.42 : 1) * (flying ? (1 - 0.35 * this.fog) * (1 + 0.35 * this.swell) : 1), talk ? 0.06 : 0.35); /* nothing may duck the hit */ const held = ph === 'aircraft' && s.t > -0.62; this.duckF.to(held ? 0.2 : ph === 'exit' && s.t < 1 ? 1 : talk ? lerp(0.7, 0.46, cab) : 1, held ? 0.09 : ph === 'exit' ? 0.012 : talk ? 0.05 : 0.3); /* the held breath before the hit */ const u = now - this.under; this.worldLP.to(u > 0 && u < 1.15 ? 260 : clamp(20000 * Math.pow(0.09, (1 - slow) * 0.95) * Math.pow(0.14, this.fog), 500, 20000));
    this.cpu += (performance.now() - t0 - this.cpu) * 0.05;
  }
  private probe: V3 = [0, 0, 0];

  /** continuous point source: level by distance, air absorption, doppler, HRTF */
  private spot(key: string, name: string, pos: V3, gain: number, L: Listener, rate: number, vr: number) {
    let q = this.spots.get(key); const d = this.toHead(pos, L); if (!q) { if (gain < 0.002 || !(this.buf.has(name) || this.buf.has(`w:${this.site.id}:${name}`))) return; const c = this.c, lp = c.createBiquadFilter(); lp.type = 'lowpass'; lp.Q.value = 0.3; const pan = this.panner(); lp.connect(pan).connect(this.world); const loop = this.makeLoop(name, lp); if (!loop) return; q = { name, loop, lp: new Ease(lp.frequency, c, 0.1), pan, live: true, vr: 0, dist: d, gainNow: 0, at: [0, 0, 0] }; this.spots.set(key, q); }
    q.loop.gain.to(gain < 0.001 ? 0 : gain, 0.09); if (gain < 0.001) return; q.lp.to(clamp(17000 / (1 + d / 160), 350, 16000)); q.loop.rate.to(rate * (343 / (343 + clamp(vr, -60, 60)))); this.place(q.pan, this.rel);
  }
  private life(s: SimState, L: Listener, near: number, agl: number, now: number) {
    const B = this.best, Y = this.w, cries = agl < 1200 && (s.phase === 'canopy' || s.phase === 'landed'); for (const k in B) { B[k].d = 1e9; B[k].g = 0; B[k].s = null; }
    const pick = (l: readonly AudioSource[], fixed: boolean) => { for (let i = 0; i < l.length; i++) { const q = l[i], kind = q.kind; if (fixed && B[kind]?.s) continue; const y = fixed ? q.pos[1] + s.player.groundAlt : q.pos[1], d = Math.hypot(q.pos[0] - L.pos[0], y - L.pos[1], q.pos[2] - L.pos[2]); const b = (B[kind] ??= { d: 1e9, g: 0, s: null }); if (d < b.d) { b.d = d; b.g = q.gain; b.s = fixed ? this.lift(q, y) : q; } } };
    if (near > 0.001 || cries) { pick(this.srcs, false); pick(Y.fixed, true); }
    for (const k in Y.spots) { const b = B[k], def = Y.spots[k]; if (!b?.s) { const q = this.spots.get(k); if (q) q.loop.gain.to(0, 0.3); continue; } const r = b.d / def[1]; this.spot(k, def[0], b.s.pos, (b.g * def[2] * Math.sqrt(near)) / (1 + r * Math.sqrt(1 + r)), L, def[3], 0); }
    if (cries) for (const k in Y.cries) { const b = B[k], def = Y.cries[k]; if (!b?.s || b.g <= 0 || !def[2]) continue; const at = (this.cry[k] ??= now + 1.2 + this.rnd() * Math.min(def[1], 14)); if (now < at) continue; this.cry[k] = now + def[1] * (0.45 + 1.1 * this.rnd()); const lvl = smoothstep(def[5], def[5] * 0.35, agl), g = (b.g * 2 * def[2] * lvl * (1 - 0.7 * this.fog)) / (1 + b.d / def[3]); if (g < 0.004) continue; this.toHead(b.s.pos, L); this.shot(def[0], g, { rel: [this.rel[0], this.rel[1], this.rel[2]], dest: this.world, rate: def[4] * (0.95 + 0.1 * this.rnd()) }); }
  }
  private lifted = new Map<AudioSource, AudioSource>();
  private lift(q: AudioSource, y: number) { let l = this.lifted.get(q); if (!l) this.lifted.set(q, (l = { kind: q.kind, pos: [q.pos[0], y, q.pos[2]], gain: q.gain })); l.pos[1] = y; return l; }

  /** breath, heart, feet */
  private body(s: SimState, L: Listener, now: number, slow: number, cab: number, air: boolean, wing: boolean, down: boolean) {
    const p = s.player, ph = s.phase, me = L.firstPerson ? 1 : ph === 'aircraft' ? 0.55 * cab : 0.3, hr = p.heartRate; const mask = this.site.id === 'everest' && ph === 'aircraft' && s.t < -5.6;
    const hold = ph === 'aircraft' && s.t > -1.1; // the breath everybody holds
    if (ph !== 'menu' && !hold && (!air || ph === 'deploy' && this.shock > 0) && now >= this.breathAt && (ph !== 'landed' || s.phaseT < 14)) {
      const fast = hr > 118, kind = mask ? 'mask' : fast ? 'fast' : 'calm'; const since = now - this.shock, g = this.w.breath ** 0.5 * (mask ? 0.42 : ph === 'aircraft' ? 0.16 + 0.14 * smoothstep(-9, -2, s.t) : wing ? 0.035 + 0.13 * Math.exp(-since / 7) : 0.14) * me; const d = this.shot(`${kind}_${this.inhale ? 'in' : 'out'}`, g, { rate: 0.92 + 0.14 * this.rnd() }); const len = d || 1; this.breathAt = now + len * (this.inhale ? 1.02 : fast ? 1.12 : 1.5); this.inhale = !this.inhale;
    }
    // heartbeat: the last seconds before the exit, slow motion, the silence after the opening
    const calm = Math.exp(-Math.max(0, now - this.shock - 0.6) / 4), hg = ph === 'aircraft' ? smoothstep(-13, -1.5, s.t) * 0.62 * lerp(0.5, 1, cab) : ph === 'exit' ? 0.7 * clamp((1 - slow) * 2) : wing || ph === 'deploy' ? (this.shock > 0 ? 0.21 * calm * (L.firstPerson ? 1 : 0.6) : 0) : down ? 0.5 * clamp((1 - slow) * 2) : 0;
    if (hg > 0.02 && now >= this.beatAt) { this.shot('heart', hg, { rate: lerp(0.7, 1.05, slow) }); this.beatAt = now + 60 / hr / Math.max(0.45, slow); }
    if (this.ramp && ph === 'aircraft') this.boots(s, now, cab);
    if (ph === 'aircraft' && cab > 0.5 && now > this.gearAt) { if (this.gearAt > 0) this.shot(this.rnd() < 0.35 ? 'buckle' : 'gear', 0.09 + 0.08 * this.rnd(), { pan: this.rnd() * 1.4 - 0.7 }); this.gearAt = now + 1.6 + 3 * this.rnd(); }
    if (wing && now > this.gearAt) { if (this.gearAt > 0) this.shot('harness', 0.07 + 0.1 * clamp(s.canopy.load - 0.9), { rate: 0.8 + 0.2 * this.rnd(), pan: this.rnd() - 0.5 }); this.gearAt = now + 3.5 + 6 * this.rnd() / Math.max(0.6, s.canopy.load); }
    if (down && p.pose.run > 0.12 && s.stats.landedOn !== 'water' && now >= this.stepAt) { const v = Math.max(1.2, p.groundSpeed); this.shot(s.stats.landedOn === 'roof' ? 'step_rock' : 'step', 0.26 + 0.22 * clamp(v / 6), { rate: (0.92 + 0.16 * this.rnd()) * lerp(0.75, 1, slow), pan: this.stepL ? -0.12 : 0.12 }); this.stepL = !this.stepL; this.stepAt = now + clamp(0.86 / Math.sqrt(v), 0.24, 0.62) / Math.max(0.4, slow); }
  }
  private stepL = false; private rampAt = 0;
  /** four people sprinting down a steel ramp: the player in front, the others half a beat off */
  private boots(s: SimState, now: number, cab: number) { if (s.t < -1.42 || now < this.rampAt) return; const g = lerp(0.5, 1, cab) * (0.75 + 0.35 * smoothstep(-1.4, -0.2, s.t)); this.shot('ramp', 0.8 * g, { pan: this.stepL ? -0.1 : 0.1, rate: 0.95 + 0.1 * this.rnd() }); this.shot('ramp', 0.42 * g, { pan: -0.55, rate: 0.86 + 0.1 * this.rnd(), delay: 0.07 + 0.05 * this.rnd() }); this.shot('ramp', 0.42 * g, { pan: 0.55, rate: 1 + 0.1 * this.rnd(), delay: 0.12 + 0.05 * this.rnd() }); this.stepL = !this.stepL; this.rampAt = now + lerp(0.27, 0.2, smoothstep(-1.4, 0, s.t)); }
}

export const createAudio = (site: SiteDef, opts: AudioOptions = {}): GameAudio => new Engine(site, opts);

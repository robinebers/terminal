// The score, locked to the mission clock.
//
// aircraft  build.ogg is placed so that its hit falls on t = 0, whatever t the jump is entered at. The prediction is re-measured every
//           frame: tiny drift is taken out by a playback-rate nudge of at most 0.6 %, anything larger (pause, hitch, seek) by a
//           short cross-fade to the right place.
// freefall  the tail of the build is torn away, the wind has the stage; on a bar line about 9 s after the hit a sparse pulse returns.
// deploy    everything stops with the opening.      canopy  the long cue blooms about 2 s after the wing is open.     landed  it resolves.
import type { Phase } from '../sim/types.ts';
import type { CueDef } from './manifest.ts';

export interface SiteCues { build: CueDef; fall: CueDef; canopy: CueDef; end: CueDef }
type Name = 'title' | 'build' | 'fall' | 'canopy' | 'end';
/** the exit is the loudest music of the jump, the canopy leaves room for air */
const LEVEL: Record<Name, number> = { title: 1, build: 1.32, fall: 0.8, canopy: 0.78, end: 0.8 };
interface Deck { name: Name; src: AudioBufferSourceNode; gain: GainNode; lp: BiquadFilterNode; /** context time at which file position 0 plays (rate 1) */ zero: number; ends: number }

export class Music {
  readonly out: GainNode;
  /** context time of the exit hit currently scheduled, for tests */
  hitAt = NaN;
  private decks: Deck[] = []; private buf: Partial<Record<Name, AudioBuffer>> = {}; private cues: Partial<Record<Name, CueDef>> = {}; private avg = 0; private off = 0; private lastT = NaN; private phase: Phase = 'menu'; private titleOn = false; private nudge = 1; private endAt = Infinity; private bloomAt = Infinity;
  constructor(private ctx: BaseAudioContext) { this.out = ctx.createGain(); }

  set(name: Name, cue: CueDef, b: AudioBuffer) { this.cues[name] = cue; this.buf[name] = b; if (name === 'title' && this.titleOn && !this.find('title')) this.playTitle(); }
  clearSite() { this.stopAll(0.4, 'title'); for (const k of ['build', 'fall', 'canopy', 'end'] as const) { delete this.buf[k]; delete this.cues[k]; } }
  has(name: Name) { return !!this.buf[name]; }
  private find(n: Name) { for (let i = this.decks.length - 1; i >= 0; i--) if (this.decks[i].name === n && this.decks[i].ends === Infinity) return this.decks[i]; return null; }

  title(on = true) { this.titleOn = on; if (!on) this.fade('title', 1.6); else { this.stopAll(1.2, 'title'); this.phase = 'menu'; this.lastT = NaN; if (this.buf.title && !this.find('title')) this.playTitle(); } }
  private playTitle() { this.play('title', this.ctx.currentTime + 0.05, 0, 1, 2.5); }

  /** start a cue at context time `at` from file position `pos` */
  private play(name: Name, at: number, pos: number, gain = 1, fadeIn = 0.02): Deck | null {
    const b = this.buf[name], q = this.cues[name]; if (!b || !q) return null; const c = this.ctx; const src = c.createBufferSource(), g = c.createGain(), lp = c.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 20000; lp.Q.value = 0.5;
    src.buffer = b; if (q.b !== undefined) { src.loop = true; src.loopStart = q.a!; src.loopEnd = q.b; if (pos > q.b) pos = q.a! + ((pos - q.a!) % (q.b - q.a!)); } else if (pos >= b.duration) return null;
    at = Math.max(at, c.currentTime); g.gain.setValueAtTime(0, at); g.gain.linearRampToValueAtTime(gain * LEVEL[name], at + fadeIn); src.connect(lp).connect(g).connect(this.out); src.start(at, Math.max(0, pos)); const d: Deck = { name, src, gain: g, lp, zero: at - pos, ends: Infinity }; src.onended = () => { g.disconnect(); this.decks = this.decks.filter((x) => x !== d); }; this.decks.push(d); return d;
  }
  private end(d: Deck, sec: number, dull = false) {
    if (d.ends < Infinity) return; const t = this.ctx.currentTime, p = d.gain.gain; d.ends = t + sec; if (p.cancelAndHoldAtTime) p.cancelAndHoldAtTime(t); else { p.cancelScheduledValues(t); p.setValueAtTime(p.value, t); } p.setTargetAtTime(0, t, sec / 4.5); if (dull) d.lp.frequency.setTargetAtTime(240, t, sec / 4); try { d.src.stop(t + sec + 0.05); } catch { /* not started */ }
  }
  private fade(n: Name, sec: number, dull = false) { for (const d of this.decks) if (d.name === n) this.end(d, sec, dull); }
  stopAll(sec: number, except?: Name) { for (const d of this.decks) if (d.name !== except) this.end(d, sec); this.hitAt = NaN; this.endAt = this.bloomAt = Infinity; }

  update(t: number, phase: Phase, phaseT: number, timeScale: number) {
    const now = this.ctx.currentTime; if (phase === 'menu') { if (this.phase !== 'menu') this.stopAll(0.8, 'title'); this.phase = phase; this.lastT = t; return; }
    if (this.titleOn) this.title(false);
    const jumped = Number.isNaN(this.lastT) || t < this.lastT - 0.4 || t > this.lastT + 1.5; const entered = phase !== this.phase || jumped; if (jumped) this.stopAll(0.12); this.phase = phase; this.lastT = t;
    if (phase === 'aircraft' || ((phase === 'exit' || phase === 'freefall') && jumped && t < 9)) this.lock(t, timeScale, now);
    if (phase === 'exit' || phase === 'freefall') {
      if (!this.find('fall') && this.buf.fall) {
        if (Number.isNaN(this.hitAt)) { if (jumped || t > 14) this.play('fall', now + 0.05, 0, 0.9, 3); }
        else { const bar = this.cues.fall!.bar ?? 3; this.play('fall', this.hitAt + Math.ceil(9 / bar) * bar, 0, 0.9, 5); }
      }
    } else if (phase === 'deploy') { if (entered) { this.fade('fall', 0.7, true); this.fade('build', 0.7, true); this.fade('canopy', 0.5); this.hitAt = NaN; } }
    else if (phase === 'canopy') { if (entered) { this.fade('fall', 0.5, true); this.fade('build', 0.5, true); this.hitAt = NaN; this.bloomAt = now + (jumped ? 0.1 : 1.9); } if (now >= this.bloomAt - 0.05 && !this.find('canopy')) { this.play('canopy', this.bloomAt, 0, 1, 2.2); this.bloomAt = Infinity; } }
    else if (phase === 'landed') { if (entered) { for (const n of ['fall', 'build'] as const) this.fade(n, 0.6); this.endAt = now + Math.max(0.1, 1.1 - phaseT); } if (now >= this.endAt) { this.endAt = Infinity; this.fade('canopy', 4.5); if (phaseT < 20) this.play('end', now + 0.05, 0, 0.95, 2.2); } }
  }

  /** keep the hit on t = 0 */
  private lock(t: number, ts: number, now: number) {
    const q = this.cues.build; if (!q || !this.buf.build) return; const hit = q.hit!, want = now - t / Math.max(0.05, t < 0 ? ts : 1); const d = this.find('build');
    if (!d || Number.isNaN(this.hitAt)) { const at = now + 0.03; if (this.play('build', at, Math.max(0, hit - (want - at)), 1, t < -29 ? 0.02 : 0.5)) { const k = this.find('build')!; if (hit - (want - at) < 0) { this.end(k, 0.01); this.play('build', want - hit, 0); } this.hitAt = want; this.avg = this.off = 0; this.nudge = 1; } return; }
    if (t >= 0) return; const err = want - this.hitAt; this.avg += (err - this.avg) * 0.08; this.off = Math.abs(err) > 0.07 ? this.off + 1 : 0;
    if (this.off > 14 || (Math.abs(err) > 0.35 && this.off > 2)) { this.end(d, 0.14); this.play('build', now + 0.02, Math.max(0, hit - (want - now - 0.02)), 1, 0.12); this.hitAt = want; this.avg = this.off = 0; this.nudge = 1; return; }
    // a late hit (avg > 0) needs a slower tape; the shift is booked as it accrues, frame by frame
    const rate = t > -0.6 || Math.abs(this.avg) < 0.004 ? 1 : 1 - Math.sign(this.avg) * Math.min(0.006, Math.abs(this.avg) * 0.4); if (this.nudge !== 1) { const s = (now - this.booked) * (1 - this.nudge); this.hitAt += s; this.avg -= s; } this.booked = now; if (rate !== this.nudge) { this.nudge = rate; d.src.playbackRate.setValueAtTime(rate, now); }
  }
  private booked = 0;
}

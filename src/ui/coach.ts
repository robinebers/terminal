// One calm sentence at the right moment, for somebody who has never done this. A sentence retires for good once its control has been used,
// or after it has been read on three jumps.
import type { SimState } from '../sim/types.ts';
import { h, load, save, Txt, Vis } from './dom.ts';
import { altText, windAt, type Units } from './model.ts';

export type Device = 'keyboard' | 'gamepad' | 'touch';
type Keys = Record<Device, string[]>;

const STEER: Keys = { keyboard: ['A', 'D'], gamepad: ['Left stick'], touch: ['Left thumb'] };
const PITCH: Keys = { keyboard: ['W', 'S'], gamepad: ['Left stick'], touch: ['Left thumb'] };
const BOOST: Keys = { keyboard: ['Shift'], gamepad: ['LB'], touch: ['Push further'] };
const PULL: Keys = { keyboard: ['Space'], gamepad: ['A'], touch: ['Tap'] };

interface Tip {
  id: string;
  keys?: Keys;
  secs: number;
  /** may speak over the radio, because waiting would be too late */
  urgent?: boolean;
  when(s: SimState, agl: number): boolean;
  text(s: SimState, agl: number, u: Units): string;
  used?(s: SimState): boolean;
  /** also said while the wing flies itself */
  auto?: boolean;
  /** stays as long as this is true, then a moment longer */
  hold?(s: SimState): boolean;
}

const w: [number, number] = [0, 0];
/** Signed turn in degrees that would point the jumper into the wind near the ground; null when there is hardly any. */
export function intoWind(s: SimState): number | null {
  windAt(s.site, 60, w);
  if (Math.hypot(w[0], w[1]) < 0.8) return null;
  const from = (Math.atan2(-w[0], w[1]) * 180) / Math.PI;
  return ((from - s.player.heading + 900) % 360) - 180;
}

const TIPS: Tip[] = [
  { id: 'turn', keys: STEER, secs: 6, when: (s, a) => s.phase === 'freefall' && s.phaseT > 1 && a > s.site.deployAGL + 1050, text: () => 'Lean left or right to turn', used: (s) => Math.abs(s.input.x) > 0.3 },
  { id: 'pitch', keys: PITCH, secs: 6, when: (s, a) => s.phase === 'freefall' && s.phaseT > 1.2 && a > s.site.deployAGL + 1050, text: () => 'Lean forward to dive, back to slow down', used: (s) => Math.abs(s.input.y) > 0.3 },
  { id: 'track', keys: BOOST, secs: 6, when: (s, a) => s.phase === 'freefall' && s.phaseT > 1.2 && a > s.site.deployAGL + 1050, text: () => 'Sweep your arms back to fly across the ground', used: (s) => s.input.boost },
  { id: 'pull', keys: PULL, secs: 8, urgent: true, when: (s, a) => s.phase === 'freefall' && a < s.site.deployAGL + 950 && a > s.site.deployAGL + 430,
    text: (s, _a, u) => `Your altitude is on the right. Open the parachute at ${altText(s.site.deployAGL, u, u === 'metric' ? 50 : 100)}` },
  { id: 'open', secs: 3.4, urgent: true, when: (s) => s.phase === 'deploy' && s.phaseT > 0.7, text: () => 'The parachute is opening. Let it finish' },
  { id: 'assist', secs: 8, auto: true, when: (s, a) => s.phase === 'canopy' && s.phaseT > 5 && a > 260, text: () => 'Steer whenever you like. Let go, and the wing finds the target by itself' },
  { id: 'steer', keys: STEER, secs: 8, when: (s, a) => s.phase === 'canopy' && s.phaseT > 5 && a > 330, text: () => 'Turn toward the target, the coloured dot on the dial', used: (s) => Math.abs(s.input.x) > 0.3 || Math.abs(s.input.toggleL - s.input.toggleR) > 0.3 },
  { id: 'reach', secs: 7, when: (s, a) => s.phase === 'canopy' && s.phaseT > 14 && a > 330, text: () => 'The circle is as far as you can glide. Keep the dot inside it' },
  { id: 'wind', secs: 6, urgent: true, when: (s, a) => s.phase === 'canopy' && a < 230 && a > 55, hold: (s) => Math.abs(intoWind(s) ?? 0) >= 32, text: (s) => {
    const r = intoWind(s);
    return r == null ? 'There is hardly any wind. Fly straight and land' : Math.abs(r) < 32 ? 'You are facing the wind. Hold this line' : `Turn ${r < 0 ? 'left' : 'right'} until you face the wind, so you land slowly`;
  } },
];

const KEY = 'terminal.learned.v1';

export class Coach {
  readonly v = new Vis(h('div.coach', { 'aria-live': 'polite' }));
  device: Device = 'keyboard';
  /** a real hand touched something during this flight; the demo pilot teaches nobody */
  hands = false;
  /** the assistance is switched on in the settings */
  offered = true;
  /** the wing is flying itself right now: its steering teaches the player nothing */
  itself = false;
  private known = load<Record<string, number>>(KEY, {});
  private seen = new Set<string>();
  private caps = h('span.caps');
  private txt = new Txt();
  private tip: Tip | null = null;
  private left = 0;
  private rest = 0;

  constructor() { this.v.el.append(h('p', null, this.caps, h('span', null, this.txt.node))); this.v.opacity(0); }

  begin() { this.seen.clear(); this.tip = null; this.rest = 0; this.hands = false; this.v.on('in', false); }

  /** `quiet`: somebody is talking, or another message holds the screen */
  update(s: SimState, dt: number, agl: number, u: Units, quiet: boolean, blocked: boolean) {
    const t = this.tip;
    if (t) {
      this.left = t.hold?.(s) ? Math.max(this.left - dt, 2.6) : this.left - dt;
      const c = t.text(s, agl, u); this.txt.set(c);
      if (this.hands && !this.itself && t.used?.(s) && this.left > 0.9) { this.left = 0.9; this.learn(t.id, 3); }
      if (this.left <= 0 || blocked || (this.itself && !t.auto) || (!t.when(s, agl) && this.left > 0.4 && t.secs - this.left > 2.5)) { if (this.hands) this.learn(t.id, 1); this.tip = null; this.rest = 0.9; this.v.on('in', false); }
      return;
    }
    if ((this.rest -= dt) > 0 || blocked) return;
    for (const n of TIPS) {
      if (this.seen.has(n.id) || (this.known[n.id] ?? 0) >= 3 || !n.when(s, agl) || (quiet && !n.urgent) || (this.itself && !n.auto) || (n.auto && !this.offered)) continue;
      this.seen.add(n.id);
      this.tip = n; this.left = n.secs;
      this.caps.replaceChildren(...(n.keys?.[this.device] ?? []).map((k) => h('kbd', null, k)));
      this.txt.set(n.text(s, agl, u));
      this.v.opacity(1); this.v.on('in', true);
      return;
    }
  }
  private learn(id: string, n: number) { this.known[id] = Math.min(3, (this.known[id] ?? 0) + n); save(KEY, this.known); }
}

// Touch: what kind of device this is, and a drawing of the thumbs, so people can see the control they are holding.
// The input itself is read by src/sim/controls.ts; the distances below are the ones it uses.
import type { Phase } from '../sim/types.ts';
import { h, Vis } from './dom.ts';

const coarse = matchMedia('(pointer: coarse)');
/** the main pointer is a finger (phones, tablets; not laptops with a touch screen) */
export const isTouch = () => coarse.matches;

/** full deflection of the left thumb, and the distance past which it means "track" */
const REACH = 64, FAR = 93;
/** travel of the right thumb from hands up to full flare */
const PULL = 142;

export class Thumbs {
  readonly el = h('div.thumbs', { 'aria-hidden': 'true' });
  private ring = new Vis(h('i.ring'));
  private dot = new Vis(h('i.dot'));
  private rail = new Vis(h('i.rail'));
  private knob = new Vis(h('i.dot'));
  private stick: { id: number; x: number; y: number } | null = null;
  private pull: { id: number; x: number; y: number } | null = null;

  constructor(phase: () => Phase | null, signal: AbortSignal) {
    this.el.append(this.ring.el, this.dot.el, this.rail.el, this.knob.el);
    this.hide(); this.drop();
    const o = { passive: true, capture: true, signal } as const;
    addEventListener('touchstart', (e) => {
      const p = phase(); if (!p || (e.target as Element).closest?.('.tm')) return;
      for (const t of e.changedTouches) {
        if (t.clientX < innerWidth / 2) { if (!this.stick) { this.stick = { id: t.identifier, x: t.clientX, y: t.clientY }; this.lean(0, 0); } }
        else if (p === 'canopy' && !this.pull) { this.pull = { id: t.identifier, x: t.clientX, y: t.clientY }; this.haul(0); }
      }
    }, o);
    addEventListener('touchmove', (e) => {
      for (const t of e.changedTouches) {
        if (t.identifier === this.stick?.id) this.lean(t.clientX - this.stick.x, t.clientY - this.stick.y);
        else if (t.identifier === this.pull?.id) this.haul(t.clientY - this.pull.y);
      }
    }, o);
    const end = (e: TouchEvent) => { for (const t of e.changedTouches) { if (t.identifier === this.stick?.id) this.hide(); else if (t.identifier === this.pull?.id) this.drop(); } };
    addEventListener('touchend', end, o); addEventListener('touchcancel', end, o);
  }

  private lean(dx: number, dy: number) {
    const s = this.stick!, d = Math.hypot(dx, dy), k = d > FAR ? FAR / d : 1;
    this.ring.move(s.x, s.y); this.ring.opacity(1); this.ring.on('far', d > FAR && dy < 0);
    this.dot.move(s.x + dx * k, s.y + dy * k); this.dot.opacity(1);
  }
  private haul(dy: number) {
    const s = this.pull!, y = Math.max(0, Math.min(PULL, dy));
    this.rail.move(s.x, s.y); this.rail.opacity(1); this.knob.move(s.x, s.y + y); this.knob.opacity(1);
  }
  private hide() { this.stick = null; this.ring.opacity(0); this.dot.opacity(0); }
  private drop() { this.pull = null; this.rail.opacity(0); this.knob.opacity(0); }
  clear() { this.hide(); this.drop(); }
}
export const THUMB = { REACH, PULL };

/** Fill the screen and turn it sideways where the browser allows it (Android). Must run inside a tap. iPhones simply refuse. */
export function goLandscape() {
  if (!isTouch() || !document.documentElement.requestFullscreen) return;
  document.documentElement.requestFullscreen({ navigationUI: 'hide' })
    .then(() => (screen.orientation as unknown as { lock?(o: string): Promise<void> }).lock?.('landscape'))
    .catch(() => { /* not allowed here: the turn-your-phone page covers it */ });
}

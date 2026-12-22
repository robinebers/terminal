// The Line. One vertical altitude scale at the right edge that never leaves the screen: it compares the four jumps on the
// title, carries the winds on the briefing, fills while loading, and is the altimeter tape in the air.
import { fitCanvas, h, reducedMotion } from './dom.ts';
import type { Layout } from './layout.ts';
import { group, M2FT, type Units } from './model.ts';

export interface Segment { lo: number; hi: number; col: number; on: number }
export interface Mark { alt: number; label: string; red?: boolean }

export interface LineState {
  /** altitude range in metres MSL */
  lo: number; hi: number;
  /** altitude that reads as zero, metres MSL */
  datum: number;
  /** opacity of ticks and labels */
  ticks: number;
  alpha: number;
}

const PAPER = '244,242,236', INK = '8,11,14', RED = '255,74,54';
const MAJOR = { metric: [20, 50, 100, 200, 500, 1000, 2000], imperial: [50, 100, 200, 500, 1000, 2000, 5000] };

export class Line {
  readonly el = h('canvas.line', { 'aria-hidden': 'true' });
  cur: LineState = { lo: 0, hi: 7600, datum: 0, ticks: 0, alpha: 0 };
  private from = { ...this.cur };
  private to = { ...this.cur };
  private k = 1;
  private dur = 1;
  private L!: Layout;
  private w = 0;
  units: Units = 'imperial';
  segments: Segment[] = [];
  marks: Mark[] = [];
  /** everything below this altitude (metres above datum) is drawn red, like the arc on a real altimeter */
  redBelow = 0;
  /** fill the line from the top down to this altitude (metres above datum), or null */
  fillTo: number | null = null;
  dirty = true;

  resize(L: Layout) { this.L = L; this.w = Math.ceil(L.r + 120 * L.u); this.el.style.width = this.w + 'px'; this.el.style.height = L.H + 'px'; this.dirty = true; }

  go(to: Partial<LineState>, seconds = 1.4) {
    this.from = { ...this.cur };
    this.to = { ...this.to, ...to };
    this.k = 0;
    this.dur = reducedMotion() ? 0.01 : seconds;
  }

  /** screen y of an altitude given in metres above the current datum */
  y(a: number): number {
    const { lo, hi, datum } = this.cur;
    return this.L.bottom - ((a + datum - lo) / (hi - lo)) * (this.L.bottom - this.L.top);
  }
  /** the same, for the state the line is moving to */
  yFinal(a: number): number {
    const { lo, hi, datum } = this.to;
    return this.L.bottom - ((a + datum - lo) / (hi - lo)) * (this.L.bottom - this.L.top);
  }
  get moving() { return this.k < 1; }

  step(dt: number) {
    if (this.k < 1) {
      this.k = Math.min(1, this.k + dt / this.dur);
      const e = this.k < 0.5 ? 8 * this.k ** 4 : 1 - (-2 * this.k + 2) ** 4 / 2;
      const { from: a, to: b, cur: c } = this;
      c.lo = a.lo + (b.lo - a.lo) * e; c.hi = a.hi + (b.hi - a.hi) * e; c.datum = a.datum + (b.datum - a.datum) * e;
      c.ticks = a.ticks + (b.ticks - a.ticks) * e; c.alpha = a.alpha + (b.alpha - a.alpha) * e;
      this.dirty = true;
    }
    if (this.dirty && this.L) { this.dirty = false; this.draw(); }
  }

  private draw() {
    const { L, cur } = this, { u } = L;
    const g = fitCanvas(this.el, this.w, L.H);
    g.clearRect(0, 0, this.w, L.H);
    if (cur.alpha < 0.005) return;
    const x = Math.round(L.x - (L.W - this.w)) + 0.5;
    const fat = Math.max(1, u);
    const stroke = (x0: number, y0: number, x1: number, y1: number, rgb: string, a: number, w = fat) => {
      g.lineWidth = w + 2; g.strokeStyle = `rgba(${INK},${a * 0.32 * cur.alpha})`;
      g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
      g.lineWidth = w; g.strokeStyle = `rgba(${rgb},${a * cur.alpha})`;
      g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
    };
    const label = (t: string, lx: number, ly: number, a: number, align: CanvasTextAlign, rgb = PAPER, bold = false) => {
      g.font = `${bold ? 700 : 400} ${Math.max(12, 13.5 * u)}px B612, sans-serif`;
      g.textAlign = align; g.textBaseline = 'middle';
      g.shadowColor = `rgba(${INK},.75)`; g.shadowBlur = 5 * devicePixelRatio;
      g.fillStyle = `rgba(${rgb},${a * cur.alpha})`; g.fillText(t, lx, ly + 0.5);
      g.shadowBlur = 0; g.shadowColor = 'transparent';
    };

    const f = this.units === 'metric' ? 1 : M2FT;
    const span = (cur.hi - cur.lo) * f, px = (L.bottom - L.top) / span;
    const steps = MAJOR[this.units];
    const major = steps.find((st) => st * px >= 74 * u) ?? steps[steps.length - 1]!;
    const minor = major / (String(major)[0] === '2' ? 4 : 5);
    const a0 = (cur.lo - cur.datum) * f, a1 = (cur.hi - cur.datum) * f;
    const yRed = this.redBelow ? this.y(this.redBelow) : Infinity;

    // the line itself
    const filled = this.fillTo != null;
    stroke(x, L.top, x, Math.min(L.bottom, yRed), PAPER, filled ? 0.35 : 0.9);
    if (yRed < L.bottom) stroke(x, yRed, x, L.bottom, RED, 1, 3 * fat);
    if (filled) stroke(x, L.top, x, this.y(this.fillTo!), PAPER, 1, 3 * fat);

    for (let v = Math.ceil(a0 / minor - 1e-6) * minor; v <= a1 + 1e-6; v += minor) {
      const big = Math.abs(v / major - Math.round(v / major)) < 1e-6;
      const y = L.bottom - (v - a0) * px;
      stroke(x, y, x + (big ? 12 : 6) * u, y, PAPER, (big ? 0.9 : 0.5) * cur.ticks);
      if (big) label(group(v), x + 19 * u, y, 0.85 * cur.ticks, 'left');
    }
    // the ground
    stroke(x - 10 * u, L.bottom, x + 12 * u, L.bottom, PAPER, 0.9);

    for (const s of this.segments) {
      if (s.on < 0.01) continue;
      const sx = x - (16 + s.col * 11) * u;
      const yh = this.y(s.hi - cur.datum), yl = this.y(s.lo - cur.datum);
      stroke(sx, yh, sx, yl, PAPER, 0.3 + 0.7 * s.on, (1 + 2 * s.on) * fat);
    }
    for (const mk of this.marks) {
      const y = this.y(mk.alt);
      if (y < L.top - 1 || y > L.bottom) continue;
      stroke(x - 14 * u, y, x, y, mk.red ? RED : PAPER, 1, 1.5 * fat);
    }
  }
}

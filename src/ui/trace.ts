// Flight recorder and the results drawing: altitude over speed on one time axis, with a crosshair readout.
import { clamp } from '../engine/math.ts';
import type { SimState } from '../sim/types.ts';
import { fitCanvas, h } from './dom.ts';
import { alt, altUnit, group, speed, speedUnit, type Units } from './model.ts';

const CAP = 4096, STEP = 0.2;

export class Recorder {
  readonly t = new Float32Array(CAP);
  readonly alt = new Float32Array(CAP);
  readonly v = new Float32Array(CAP);
  n = 0;
  marks: { t: number; label: string }[] = [];
  private last = -1;

  reset() { this.n = 0; this.marks.length = 0; this.last = -1; }

  push(s: SimState) {
    if (s.t < 0 || s.phase === 'menu' || s.phase === 'aircraft') return;
    for (let i = 0; i < s.events.length; i++) {
      const e = s.events[i]!;
      if (e.type === 'pull' || e.type === 'aad') { if (!this.marks.some((m) => m.label === 'Pull' || m.label === 'AAD fired')) this.marks.push({ t: s.t, label: e.type === 'aad' ? 'AAD fired' : 'Pull' }); }
      else if (e.type === 'open') this.marks.push({ t: s.t, label: 'Canopy open' });
      else if (e.type === 'touchdown') { this.marks.push({ t: s.t, label: 'Landing' }); this.add(s); this.last = Infinity; }
    }
    if (s.t - this.last >= STEP) { this.last = s.t; this.add(s); }
  }
  private add(s: SimState) {
    if (this.n >= CAP) return;
    this.t[this.n] = s.t; this.alt[this.n] = Math.max(0, s.player.altimeter); this.v[this.n] = Math.max(0, s.player.fallRate); this.n++;
  }
}

export class Trace {
  readonly canvas = h('canvas.trace-c', { role: 'img', 'aria-label': 'Altitude and fall rate over the time of the jump', tabindex: '0', 'data-axis': 'x' });
  private rec: Recorder;
  private units: Units = 'imperial';
  private u = 1;
  private hover: number | null = null;
  private reveal = 1;
  private raf = 0;

  constructor(rec: Recorder) {
    this.rec = rec;
    const at = (e: PointerEvent) => { this.hover = clamp((e.offsetX - this.x0) / (this.x1 - this.x0)); this.draw(); };
    this.canvas.addEventListener('pointermove', at);
    this.canvas.addEventListener('pointerdown', at);
    this.canvas.addEventListener('pointerleave', () => { this.hover = null; this.draw(); });
    this.canvas.addEventListener('blur', () => { this.hover = null; this.draw(); });
    this.canvas.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      e.preventDefault(); e.stopPropagation();
      this.hover = clamp((this.hover ?? 0) + (e.key === 'ArrowRight' ? 0.01 : -0.01)); this.draw();
    });
  }

  private x0 = 0;
  private x1 = 1;

  show(units: Units, u: number, animate: boolean) {
    this.units = units; this.u = u;
    cancelAnimationFrame(this.raf);
    if (!animate) { this.reveal = 1; this.draw(); return; }
    const t0 = performance.now() + 500;
    const f = (now: number) => {
      const k = clamp((now - t0) / 2600);
      this.reveal = 1 - (1 - k) ** 3; this.draw();
      if (k < 1) this.raf = requestAnimationFrame(f);
    };
    this.reveal = 0; this.draw(); this.raf = requestAnimationFrame(f);
  }

  draw() {
    const { canvas: c, rec, u, units } = this;
    const W = c.clientWidth, H = c.clientHeight;
    if (!W || !H) return;
    const g = fitCanvas(c, W, H);
    g.clearRect(0, 0, W, H);
    const fs = Math.max(12, 13.5 * u);
    g.font = `${fs}px B612, sans-serif`; g.textBaseline = 'middle';
    const paper = (a: number) => `rgba(244,242,236,${a})`;
    const x0 = (this.x0 = Math.max(62 * u, g.measureText('10,000').width + 13 * u)), x1 = (this.x1 = W - 16 * u);
    const aT = Math.max(34 * u, fs * 1.8), aB = H * 0.66, vT = H * 0.76, vB = H - Math.max(26 * u, fs * 1.8);
    if (rec.n < 2) { g.fillStyle = paper(0.8); g.fillText('No flight data was recorded.', x0, H / 2); return; }
    const n = rec.n, tEnd = Math.max(1, rec.t[n - 1]!);
    let aM = 1, vM = 1;
    for (let i = 0; i < n; i++) { aM = Math.max(aM, rec.alt[i]!); vM = Math.max(vM, rec.v[i]!); }
    const X = (t: number) => x0 + (t / tEnd) * (x1 - x0);
    const A = (a: number) => aB - (a / aM) * (aB - aT), V = (v: number) => vB - (v / (vM * 1.06)) * (vB - vT);
    const hair = (x: number, y: number, X2: number, Y2: number, a: number) => { g.strokeStyle = paper(a); g.lineWidth = Math.max(1, u); g.beginPath(); g.moveTo(x, Math.round(y) + 0.5); g.lineTo(X2, Math.round(Y2) + 0.5); g.stroke(); };

    // recessive grid: two or three round values per panel
    const nice = (m: number, k: number) => { const r = m / k, p = 10 ** Math.floor(Math.log10(r)); return [1, 2, 5, 10].map((q) => q * p).find((q) => q >= r)!; };
    g.textAlign = 'right';
    const ua = alt(aM, units), sa = nice(ua, 3);
    for (let v = 0; v <= ua; v += sa) { const y = aB - (v / ua) * (aB - aT); hair(x0, y, x1, y, v ? 0.14 : 0.45); g.fillStyle = paper(0.72); g.fillText(group(v), x0 - 12 * u, y); }
    const uv = speed(vM, units), sv = nice(uv, 1.6);
    for (let v = 0; v <= uv; v += sv) { const y = vB - (v / (uv * 1.06)) * (vB - vT); hair(x0, y, x1, y, v ? 0.14 : 0.45); g.fillStyle = paper(0.72); g.fillText(String(v), x0 - 12 * u, y); }
    g.textAlign = 'left'; g.fillStyle = paper(0.85);
    g.fillText(`Altitude, ${altUnit(units)}`, x0, Math.max(10 * u, fs * 0.6)); g.fillText(`Fall rate, ${speedUnit(units)}`, x0, vT - 16 * u);
    const st = tEnd > 420 ? 120 : tEnd > 200 ? 60 : 30;
    for (let t = 0; t <= tEnd; t += st) { g.textAlign = t ? 'center' : 'left'; g.fillStyle = paper(0.72); g.fillText(clock(t), X(t), H - Math.max(8 * u, fs * 0.6)); }

    // data
    const m = Math.max(2, Math.ceil(n * this.reveal));
    const path = (arr: Float32Array, f: (v: number) => number) => { g.beginPath(); for (let i = 0; i < m; i++) { const x = X(rec.t[i]!), y = f(arr[i]!); if (i) g.lineTo(x, y); else g.moveTo(x, y); } };
    g.lineJoin = 'round'; g.strokeStyle = '#f4f2ec'; g.lineWidth = 2.25 * u;
    path(rec.alt, A); g.stroke();
    g.lineWidth = 1.75 * u; path(rec.v, V); g.stroke();

    // events, each on its own level so neighbours never collide
    const tNow = rec.t[m - 1]!;
    let row = 0, lastX = -1e9;
    for (let q = 0; q < rec.marks.length; q++) {
      const mk = rec.marks[q]!, nx = rec.marks[q + 1];
      if (mk.t > tNow + 0.01) continue;
      const x = X(mk.t), i = this.index(mk.t), y = A(rec.alt[i]!);
      row = x - lastX < 130 * u ? row + 1 : 0; lastX = x;
      const end = mk.label === 'Landing' || (!!nx && X(nx.t) - x < g.measureText(mk.label).width + 8 * u), ly = Math.max(aT + 4 * u, y - 30 * u - row * Math.max(24 * u, fs * 1.5));
      hair(x, y - 5 * u, x, ly + 9 * u, 0.6);
      g.fillStyle = '#f4f2ec'; g.beginPath(); g.arc(x, y, 4 * u, 0, 7); g.fill();
      g.textAlign = end ? 'right' : 'left'; g.fillText(mk.label, end ? x + 4 * u : x - 4 * u, ly);
    }

    if (this.hover != null) {
      const t = this.hover * tEnd, i = this.index(t), x = X(t);
      hair(x, aT - 6 * u, x, vB, 0); g.strokeStyle = paper(0.8); g.lineWidth = 1; g.beginPath(); g.moveTo(Math.round(x) + 0.5, aT - 6 * u); g.lineTo(Math.round(x) + 0.5, vB); g.stroke();
      g.fillStyle = '#f4f2ec';
      for (const y of [A(rec.alt[i]!), V(rec.v[i]!)]) { g.beginPath(); g.arc(x, y, 4.5 * u, 0, 7); g.fill(); }
      const s = `${clock(t)}   ${group(alt(rec.alt[i]!, units))} ${altUnit(units)}   ${Math.round(speed(rec.v[i]!, units))} ${speedUnit(units)}`;
      const w = g.measureText(s).width, lx = clamp(x - w / 2, x0, x1 - w);
      g.textAlign = 'left'; g.fillStyle = 'rgba(10,13,16,.86)'; g.fillRect(lx - 10 * u, aT - 34 * u, w + 20 * u, 27 * u);
      g.fillStyle = '#f4f2ec'; g.fillText(s, lx, aT - 20 * u);
    }
  }

  private index(t: number) { let a = 0, b = this.rec.n - 1; while (a < b) { const m = (a + b) >> 1; if (this.rec.t[m]! < t) a = m + 1; else b = m; } return a; }
}

export const clock = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;

// Loading screen: the real landing area drawn as a plan, contour by contour, from the summits down to the target.
import { clamp, headingDir } from '../engine/math.ts';
import type { SiteDef } from '../sites/types.ts';
import { siteCopy } from './copy.ts';
import { BASE, fitCanvas, h } from './dom.ts';
import type { Layout } from './layout.ts';
import { deg3, estimate } from './model.ts';

interface PlanData { half: number; index?: number; lines: { e?: number; k?: string; p: number[] }[] }

export class Plan {
  readonly el = h('canvas.plan', { 'aria-hidden': 'true' });
  private L!: Layout;
  private site: SiteDef | null = null;
  private data: PlanData | null = null;
  private drawn = 0;
  /** running length of the drawing, so ink appears at a steady rate */
  private cum: number[] = [];
  private ghost = false;
  private p = 0;
  private base = document.createElement('canvas');

  resize(L: Layout) { this.L = L; this.el.style.width = L.W + 'px'; this.el.style.height = L.H + 'px'; this.redraw(); }

  async show(site: SiteDef) {
    this.site = site; this.data = null; this.p = 0; this.redraw();
    try {
      const r = await fetch(`${BASE}assets/ui/plan/${site.id}.json`);
      const d = (await r.json()) as PlanData;
      if (this.site !== site) return;
      let s = 0;
      this.cum = d.lines.map(({ p }) => { for (let i = 2; i < p.length; i += 2) s += Math.hypot(p[i]! - p[i - 2]!, p[i + 1]! - p[i - 1]!); return s; });
      this.data = d; this.redraw();
    } catch { /* without the outline the jump run and range rings still stand on their own */ }
  }

  set(p: number) { this.p = p; this.paint(); }
  redraw() { this.drawn = 0; this.ghost = false; this.base.width = 0; this.paint(); }

  private paint() {
    const { L, site, data } = this;
    if (!L || !site) return;
    const u = L.u, r = Math.min(devicePixelRatio || 1, 2);
    const cx = L.W * 0.56, cy = site.id === 'palm' ? L.H * 0.7 : L.H * 0.5;
    const k = (site.id === 'palm' ? L.H * 0.96 : Math.max(L.H * 1.5, L.W * 0.9) * (site.id === 'giza' ? 1.35 : 1)) / 10000; // px per metre

    // contours accumulate on their own canvas, so each progress step only strokes the new ones
    if (this.base.width !== Math.round(L.W * r)) { this.base.width = Math.round(L.W * r); this.base.height = Math.round(L.H * r); this.drawn = 0; this.ghost = false; }
    if (data) {
      const b = this.base.getContext('2d')!;
      b.setTransform(r * k, 0, 0, r * k, cx * r, cy * r);
      const ink = this.cum[this.cum.length - 1]! * clamp(this.p * 1.08);
      b.lineJoin = 'round';
      if (!this.ghost) { // the whole sheet, barely there, waiting to be inked
        this.ghost = true; b.strokeStyle = 'rgba(244,242,236,.1)'; b.lineWidth = Math.max(1, u) / k; b.beginPath();
        for (const { p: q } of data.lines) { b.moveTo(q[0]!, q[1]!); for (let i = 2; i < q.length; i += 2) b.lineTo(q[i]!, q[i + 1]!); }
        b.stroke();
      }
      for (; this.drawn < data.lines.length && (this.drawn ? this.cum[this.drawn - 1]! : 0) < ink; this.drawn++) {
        const l = data.lines[this.drawn]!, q = l.p;
        const idx = l.e != null && data.index ? l.e % data.index === 0 : l.k !== 'breakwater' && l.k !== 'rail';
        b.strokeStyle = `rgba(244,242,236,${idx ? 0.78 : 0.36})`;
        b.lineWidth = ((idx ? 1.35 : 0.9) * Math.max(1, u)) / k;
        b.beginPath(); b.moveTo(q[0]!, q[1]!);
        for (let i = 2; i < q.length; i += 2) b.lineTo(q[i]!, q[i + 1]!);
        b.stroke();
      }
    }

    const g = fitCanvas(this.el, L.W, L.H);
    g.clearRect(0, 0, L.W, L.H);
    g.save(); g.setTransform(1, 0, 0, 1, 0, 0); g.drawImage(this.base, 0, 0); g.restore();

    const X = (x: number) => cx + x * k, Y = (z: number) => cy + z * k;
    const text = (t: string, x: number, y: number, a = 0.95, align: CanvasTextAlign = 'left') => {
      g.font = `${Math.max(12, 14 * u)}px B612, sans-serif`; g.textAlign = align; g.textBaseline = 'middle';
      g.lineWidth = 5; g.lineJoin = 'round'; g.strokeStyle = 'rgba(10,13,16,.9)'; g.strokeText(t, x, y);
      g.fillStyle = `rgba(244,242,236,${a})`; g.fillText(t, x, y);
    };
    const est = estimate(site), d = headingDir(site.jumpRun.heading);
    const ex = X(est.exit[0]), ez = Y(est.exit[1]);
    // places, revealed with the drawing
    const kx = 111320 * Math.cos((site.lat * Math.PI) / 180);
    for (const [name, la, lo] of siteCopy(site).places) {
      const a = clamp((this.p - 0.35) * 5); if (!a) continue;
      const x = X((lo - site.lon) * kx), y = Y(-(la - site.lat) * 110900);
      // a name never sits on the run
      const along = (x - ex) * -d[0] + (y - ez) * -d[2], off = Math.abs((x - ex) * d[2] - (y - ez) * d[0]);
      if (along > -40 * u && off < 70 * u) continue;
      g.fillStyle = `rgba(244,242,236,${a})`; g.fillRect(x - 2 * u, y - 2 * u, 4 * u, 4 * u);
      text(name, x + 11 * u + (site.id === 'giza' && name !== 'Sphinx' ? 115 * k : 0), y, 0.8 * a);
    }

    // jump run: the aircraft flies in as the last of the data arrives
    const back = 0.4 * L.H, t = clamp((this.p - 0.1) / 0.9);
    const sx = ex - d[0] * back, sy = ez - d[2] * back;
    const px = sx + (ex - sx) * t, py = sy + (ez - sy) * t;
    g.lineWidth = Math.max(1, u); g.strokeStyle = 'rgba(244,242,236,.45)'; g.setLineDash([2 * u, 7 * u]);
    g.beginPath(); g.moveTo(px, py); g.lineTo(ex, ez); g.stroke(); g.setLineDash([]);
    g.strokeStyle = '#f4f2ec'; g.lineWidth = 2 * Math.max(1, u);
    g.beginPath(); g.moveTo(sx, sy); g.lineTo(px, py); g.stroke();
    const nx = -d[2], nz = d[0], c = 8 * u; // tick across the run at the exit point
    g.beginPath(); g.moveTo(ex - nx * c, ez - nz * c); g.lineTo(ex + nx * c, ez + nz * c); g.stroke();
    const w = 7 * u; // aircraft
    g.fillStyle = '#f4f2ec'; g.beginPath(); g.moveTo(px + d[0] * w * 1.7, py + d[2] * w * 1.7); g.lineTo(px + nx * w - d[0] * w, py + nz * w - d[2] * w); g.lineTo(px - nx * w - d[0] * w, py - nz * w - d[2] * w); g.fill();
    // labels sit on the side of the run that faces away from the target
    const side = nx * (cx - ex) + nz * (cy - ez) > 0 ? -1 : 1;
    const lx = nx * side, lz = nz * side;
    const al: CanvasTextAlign = lx < -0.35 ? 'right' : lx > 0.35 ? 'left' : 'center';
    text('Exit', ex + lx * 20 * u, ez + lz * 20 * u, 1, al);
    text(`Jump run ${deg3(site.jumpRun.heading)}`, ex - d[0] * back * 0.55 + lx * 20 * u, ez - d[2] * back * 0.55 + lz * 20 * u, 0.85, al);

    // target and range rings
    g.lineWidth = Math.max(1, u);
    for (const R of [500, 1000]) { g.strokeStyle = 'rgba(244,242,236,.38)'; g.beginPath(); g.arc(cx, cy, R * k, 0, 7); g.stroke(); }
    g.strokeStyle = '#f4f2ec'; g.lineWidth = 2 * Math.max(1, u); g.beginPath(); g.arc(cx, cy, 6 * u, 0, 7); g.stroke();
    g.beginPath(); for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) { g.moveTo(cx + a * 10 * u, cy + b * 10 * u); g.lineTo(cx + a * 17 * u, cy + b * 17 * u); } g.stroke();
    text('Target', cx + 24 * u, cy + 1);
    const qx = ex > cx ? -1 : 1; // on the side the run does not use
    text('1 km', cx + qx * (1000 * k * 0.71 + 8 * u), cy + 1000 * k * 0.71 + 8 * u, 0.7, qx < 0 ? 'right' : 'left');
  }
}

// Small DOM helpers. Everything the per-frame path touches goes through the cached setters below, so the DOM is only
// written when a value actually changed.

type Child = Node | string | null | undefined | false;
type Attrs = Record<string, string | number | boolean | null | undefined | ((e: any) => void)>;

/** h('button.act', { type: 'button', onclick }, 'Board') */
export function h<K extends keyof HTMLElementTagNameMap>(sel: K | `${K}.${string}`, attrs?: Attrs | null, ...kids: Child[]): HTMLElementTagNameMap[K] {
  const [tag, ...cls] = sel.split('.');
  const el = document.createElement(tag!) as HTMLElementTagNameMap[K];
  if (cls.length) el.className = cls.join(' ');
  apply(el, attrs);
  for (const k of kids) if (k) el.append(k);
  return el;
}

const NS = 'http://www.w3.org/2000/svg';
export function s<K extends keyof SVGElementTagNameMap>(sel: K | `${K}.${string}`, attrs?: Attrs | null, ...kids: Child[]): SVGElementTagNameMap[K] {
  const [tag, ...cls] = sel.split('.');
  const el = document.createElementNS(NS, tag!) as SVGElementTagNameMap[K];
  if (cls.length) el.setAttribute('class', cls.join(' '));
  apply(el, attrs);
  for (const k of kids) if (k) el.append(k);
  return el;
}

function apply(el: Element, attrs?: Attrs | null) {
  if (!attrs) return;
  for (const k in attrs) {
    const v = attrs[k];
    if (v == null || v === false) continue;
    if (typeof v === 'function') el.addEventListener(k.slice(2), v as EventListener);
    else el.setAttribute(k, v === true ? '' : String(v));
  }
}

/** Text node that is written only when its content changes. */
export class Txt {
  readonly node = document.createTextNode('');
  private v = '';
  constructor(v = '') { this.set(v); }
  set(v: string) { if (v !== this.v) this.node.data = this.v = v; }
  get value() { return this.v; }
}

/** Integer readout: compares numbers first, so no string is built on frames where nothing changed. */
export class Num {
  readonly node = document.createTextNode('');
  private v = NaN;
  private f: (n: number) => string;
  constructor(f: (n: number) => string) { this.f = f; }
  set(n: number) { if (n !== this.v) { this.v = n; this.node.data = this.f(n); } }
  reset() { this.v = NaN; }
}

/** Opacity / transform / class setter with change detection. */
export class Vis {
  private o = -1;
  private tx = NaN;
  private ty = NaN;
  private cls = new Map<string, boolean>();
  readonly el: HTMLElement;
  constructor(el: HTMLElement) { this.el = el; }
  opacity(o: number) {
    const q = Math.round(o * 100) / 100;
    if (q !== this.o) this.el.style.opacity = String((this.o = q));
  }
  /** position in px, quantised to 1/4 px */
  move(x: number, y: number) {
    x = Math.round(x * 4) / 4; y = Math.round(y * 4) / 4;
    if (x !== this.tx || y !== this.ty) { this.tx = x; this.ty = y; this.el.style.transform = `translate3d(${x}px,${y}px,0)`; }
  }
  on(c: string, v: boolean) { if (this.cls.get(c) !== v) { this.cls.set(c, v); this.el.classList.toggle(c, v); } }
}

export const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

export function load<T extends object>(key: string, dflt: T): T {
  try {
    const v = JSON.parse(localStorage.getItem(key) ?? 'null');
    return v && typeof v === 'object' ? { ...dflt, ...v } : { ...dflt };
  } catch { return { ...dflt }; }
}
export function save(key: string, v: unknown) {
  try { localStorage.setItem(key, JSON.stringify(v)); } catch { /* private window or storage blocked: settings last for this visit */ }
}

/** Fit a canvas to its CSS box at device resolution; returns a context scaled to CSS pixels. */
export function fitCanvas(c: HTMLCanvasElement, w: number, hh: number): CanvasRenderingContext2D {
  const r = Math.min(devicePixelRatio || 1, 2);
  const W = Math.round(w * r), H = Math.round(hh * r);
  if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  const g = c.getContext('2d')!;
  g.setTransform(r, 0, 0, r, 0, 0);
  return g;
}

/** Vite's base path, '/' under any other bundler */
export const BASE: string = (import.meta as { env?: { BASE_URL?: string } }).env?.BASE_URL ?? '/';

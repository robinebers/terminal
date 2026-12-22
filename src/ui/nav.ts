// Keyboard and gamepad movement through whatever screen is on top. Tab keeps working as the browser does it.
const SEL = 'button:not([disabled]), input:not([disabled]), a[href], [tabindex="0"]';
export type Dir = 'up' | 'down' | 'left' | 'right';

export function focusables(scope: HTMLElement): HTMLElement[] {
  return [...scope.querySelectorAll<HTMLElement>(SEL)].filter((e) => !e.closest('[inert]') && e.offsetParent !== null);
}

/** Move focus to the nearest control in a direction. Controls marked data-axis="x" consume left/right themselves. */
export function move(scope: HTMLElement, dir: Dir): boolean {
  const all = focusables(scope);
  const cur = document.activeElement as HTMLElement | null;
  if (!cur || !all.includes(cur)) { (scope.querySelector<HTMLElement>('[data-first]') ?? all[0])?.focus(); return true; }
  const r = cur.getBoundingClientRect(), cx = r.left + Math.min(r.width / 2, 60), cy = r.top + r.height / 2;
  const v = dir === 'up' || dir === 'down', sg = dir === 'down' || dir === 'right' ? 1 : -1;
  let best: HTMLElement | null = null, bd = Infinity;
  for (const e of all) {
    if (e === cur) continue;
    const q = e.getBoundingClientRect(), dx = q.left + Math.min(q.width / 2, 60) - cx, dy = q.top + q.height / 2 - cy;
    const along = (v ? dy : dx) * sg, across = Math.abs(v ? dx : dy);
    if (along < 6) continue;
    const d = along + across * (v ? 1.4 : 4);
    if (d < bd) { bd = d; best = e; }
  }
  best?.focus();
  best?.scrollIntoView({ block: 'nearest' });
  return !!best;
}

export interface PadEvents { dir(d: Dir): void; accept(): void; back(): void; start(): void; view(): void; y(): void; up(): void; steer(): void }

/** Edge-triggered gamepad reader with auto-repeat on the stick. */
export class Pad {
  private prev: boolean[] = [];
  private held: Dir | null = null;
  private next = 0;
  active = false;
  poll(ev: PadEvents, menu: boolean) {
    const pads = navigator.getGamepads?.();
    let p: Gamepad | null = null;
    if (pads) for (let i = 0; i < pads.length; i++) if (pads[i]?.connected) { p = pads[i]!; break; }
    if (!p) return;
    const b = (i: number) => p!.buttons[i]?.pressed ?? false;
    const hit = (i: number) => { const n = b(i), was = this.prev[i]; this.prev[i] = n; if (n && !was) this.active = true; return n && !was; };
    const a = hit(0), bk = hit(1), st = hit(9), vw = hit(8), y3 = hit(3), up = hit(12);
    if (st) ev.start();
    if (!menu) { if (vw) ev.view(); if (y3) ev.y(); if (up) ev.up(); if (a || Math.hypot(p.axes[0] ?? 0, p.axes[1] ?? 0) > 0.5) ev.steer(); return; }
    if (a) ev.accept();
    if (bk) ev.back();
    const x = p.axes[0] ?? 0, y = p.axes[1] ?? 0;
    const d: Dir | null = b(12) || y < -0.55 ? 'up' : b(13) || y > 0.55 ? 'down' : b(14) || x < -0.55 ? 'left' : b(15) || x > 0.55 ? 'right' : null;
    const now = performance.now();
    if (d && (d !== this.held || now > this.next)) { this.next = now + (d === this.held ? 130 : 380); this.active = true; ev.dir(d); }
    this.held = d;
  }
}

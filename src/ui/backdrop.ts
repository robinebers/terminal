// Full-bleed pictures behind the title and the briefing. Every site has a still; sites with a film play it on top of the still once its first
// frame is on screen, so a slow or missing film is never visible as a gap. Changes always fade over an opaque picture, never through black.
import type { SiteId } from '../sites/types.ts';
import { BASE, h, reducedMotion } from './dom.ts';

const FADE = 1100;
interface Shot { box: HTMLElement; film: HTMLVideoElement | null; ready: Promise<unknown>; z: number }

export class Backdrop {
  readonly el = h('div.bg');
  private shots = new Map<SiteId, Shot>();
  private films: ReadonlySet<SiteId>;
  private at: SiteId | null = null;
  private live = false;
  private top = 0;
  private timer = 0;

  constructor(films: readonly SiteId[]) {
    this.films = new Set(films);
    document.addEventListener('visibilitychange', this.sync);
  }

  private shot(id: SiteId): Shot {
    let s = this.shots.get(id);
    if (s) return s;
    const src = `${BASE}assets/ui/hero/${id}`, still = h('img', { src: src + '.jpg', alt: '' });
    const box = h('div.shot', null, still);
    let film: HTMLVideoElement | null = null;
    if (this.films.has(id) && !reducedMotion()) {
      const v = (film = h('video', { src: src + '.mp4', loop: true, playsinline: true, preload: 'auto', 'aria-hidden': 'true', tabindex: '-1' }));
      v.muted = true;
      v.addEventListener('playing', () => v.classList.add('in'), { once: true });
      v.addEventListener('error', () => { v.remove(); if (s) s.film = null; });
      box.append(v);
    } else box.classList.add('drift');
    s = { box, film, ready: still.decode().catch(() => still.remove()), z: 0 };
    this.shots.set(id, s);
    this.el.append(box);
    return s;
  }

  /** `live` = the backdrop is on screen; films only run then. */
  set(id: SiteId | null, live: boolean) {
    this.live = live;
    if (id && id !== this.at) {
      this.at = id;
      const s = this.shot(id);
      void s.ready.then(() => { if (this.at === id) this.raise(s); });
    }
    this.sync();
  }

  private raise(s: Shot) {
    clearTimeout(this.timer);
    if (s.box.classList.contains('in')) { // still there underneath: lift off whatever lies above it
      for (const o of this.shots.values()) if (o.z > s.z) o.box.classList.remove('in');
    } else {
      s.z = ++this.top; s.box.style.zIndex = String(s.z);
      void s.box.offsetWidth;
      s.box.classList.add('in');
    }
    this.sync();
    this.timer = window.setTimeout(() => {
      for (const o of this.shots.values()) if (o !== s) o.box.classList.remove('in');
      this.sync(true);
    }, FADE + 60);
  }

  private sync = (settled: unknown = false) => {
    const on = this.live && !document.hidden;
    for (const [id, s] of this.shots) {
      const v = s.film; if (!v) continue;
      if (on && id === this.at) { if (v.paused) v.play().catch(() => { /* autoplay refused: the still stays */ }); }
      else if (!v.paused && (!on || settled === true)) v.pause();
    }
  };

  /** Fetch the other sites one after another while the player is choosing. Stops as soon as `go` says so. */
  async preload(ids: SiteId[], go: () => boolean) {
    for (const id of ids) {
      if (!go()) return;
      if (this.shots.has(id)) continue;
      const s = this.shot(id); await s.ready;
      const v = s.film;
      if (v && v.readyState < 4) await new Promise<void>((r) => { const t = setTimeout(r, 8000), f = () => { clearTimeout(t); r(); }; v.addEventListener('canplaythrough', f, { once: true }); v.addEventListener('error', f, { once: true }); });
    }
  }

  dispose() { clearTimeout(this.timer); document.removeEventListener('visibilitychange', this.sync); for (const s of this.shots.values()) s.film?.pause(); }
}

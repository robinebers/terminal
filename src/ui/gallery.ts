// The four pictures of the jump: a contact sheet on the results screen whose frames develop as they arrive, and a full-screen viewer.
import type { Photo, PhotoId } from '../app/photos.ts';
import { h, Txt } from './dom.ts';

const ORDER: PhotoId[] = ['exit', 'freefall', 'canopy', 'landing'];
const NAME: Record<PhotoId, string> = { exit: 'The exit', freefall: 'Freefall', canopy: 'Under canopy', landing: 'The landing' };
/** A frame that has waited this long since the last arrival is not coming: not every jump yields all four. */
const PATIENCE = 25_000;

export class Gallery {
  /** open the viewer overlay; set by the host screen */
  onOpen: (() => void) | null = null;
  /** no picture came at all: the host gives the space back */
  onEmpty: (() => void) | null = null;

  private photos = new Map<PhotoId, Photo>();
  private frames = new Map<PhotoId, HTMLButtonElement>();
  private thumbs = new Map<PhotoId, HTMLButtonElement>();
  private timer = 0;
  private at: PhotoId = 'exit';
  private title = new Txt();
  private saveAllA = h('button.link', { type: 'button', disabled: true, onclick: () => this.saveAll() }, 'Save all');
  readonly el: HTMLElement;

  // viewer
  private stage = h('button.stage', { type: 'button', 'data-first': true, 'aria-label': 'Picture. Left and right change it.' });
  private prev = h('button.turn.l', { type: 'button', 'aria-label': 'Previous picture', onclick: () => this.step(-1) }, '\u2190');
  private next = h('button.turn.r', { type: 'button', 'aria-label': 'Next picture', onclick: () => this.step(1) }, '\u2192');
  private strip = h('div.strip');
  readonly viewer: HTMLElement[];

  constructor(back: () => void, act: (label: string, fn: () => void, o: { key?: string; sound?: 'select' | 'back' }) => HTMLElement) {
    const grid = h('div.sheet');
    for (const id of ORDER) {
      const f = h('button.frame', { type: 'button', disabled: true, 'aria-label': NAME[id], onclick: () => { this.show(id); this.onOpen?.(); } }, h('span', null, NAME[id]));
      this.frames.set(id, f); grid.append(f);
      const t = h('button.thumb', { type: 'button', 'aria-label': NAME[id], onclick: () => this.show(id) });
      this.thumbs.set(id, t);
    }
    this.el = h('section.photos', { 'aria-label': 'Pictures of this jump' }, h('header', null, h('h3', null, 'Your pictures'), this.saveAllA), grid);
    this.viewer = [this.stage, this.prev, this.next, h('div.pbar', null, h('p.name', null, this.title.node), this.strip,
      h('div.row', null, act('Save photo', () => this.save(), { key: 'S' }), act('Save all', () => this.saveAll(), {}), act('Back', back, { key: 'Esc', sound: 'back' })))];

    // the left third of the picture goes back, the rest goes on; a swipe follows the finger
    let x0 = 0, swiped = false;
    this.stage.addEventListener('pointerdown', (e) => { x0 = e.clientX; swiped = false; });
    this.stage.addEventListener('pointerup', (e) => { const d = e.clientX - x0; if (Math.abs(d) > 45) { swiped = true; this.step(d < 0 ? 1 : -1); } });
    this.stage.addEventListener('click', (e) => {
      if (swiped || !e.detail) return; // detail 0 = keyboard or gamepad: the picture itself does nothing
      const r = this.stage.getBoundingClientRect(); this.step(e.clientX - r.left < r.width / 3 ? -1 : 1);
    });
  }

  /** Four empty frames, waiting. */
  begin() { for (const f of this.frames.values()) f.className = 'frame wait'; this.el.classList.remove('none'); this.wait(PATIENCE); }
  /** Back from the replay: whatever has not arrived was cancelled. */
  resume() { this.wait(this.photos.size < 4 ? 1500 : 0); }

  add(p: Photo) {
    const old = this.photos.get(p.id); if (old && old.url !== p.url) URL.revokeObjectURL(old.url);
    this.photos.set(p.id, p);
    const f = this.frames.get(p.id)!, img = h('img', { src: p.url, alt: '', draggable: 'false' });
    const show = () => {
      if (this.photos.get(p.id) !== p) return;
      f.querySelector('img')?.remove(); f.prepend(img); f.disabled = false; f.className = 'frame in'; this.saveAllA.disabled = false;
      const t = this.thumbs.get(p.id)!; t.replaceChildren(h('img', { src: p.url, alt: '', draggable: 'false' }));
      this.strip.replaceChildren(...this.list().map((id) => this.thumbs.get(id)!));
      this.mark();
    };
    img.decode().then(show, show);
    this.el.classList.remove('none');
    this.wait(PATIENCE);
  }

  clear() {
    clearTimeout(this.timer);
    for (const p of this.photos.values()) URL.revokeObjectURL(p.url);
    this.photos.clear();
    for (const f of this.frames.values()) { f.querySelector('img')?.remove(); f.disabled = true; f.className = 'frame'; }
    for (const t of this.thumbs.values()) t.replaceChildren();
    this.strip.replaceChildren(); this.stage.replaceChildren(); this.saveAllA.disabled = true;
  }

  private wait(ms: number) {
    clearTimeout(this.timer);
    this.timer = window.setTimeout(() => {
      for (const [id, f] of this.frames) if (!this.photos.has(id)) f.className = 'frame gone';
      if (!this.photos.size) { this.el.classList.add('none'); this.onEmpty?.(); }
    }, ms);
  }

  private list() { return ORDER.filter((id) => this.photos.has(id)); }
  private mark() {
    for (const [id, t] of this.thumbs) t.setAttribute('aria-pressed', String(id === this.at));
    const l = this.list(); this.prev.disabled = l.indexOf(this.at) <= 0; this.next.disabled = l.indexOf(this.at) >= l.length - 1;
  }

  private show(id: PhotoId) {
    const p = this.photos.get(id); if (!p) return;
    this.at = id; this.title.set(NAME[id]); this.mark();
    const last = [...this.stage.children], img = h('img', { src: p.url, alt: `${NAME[id]}, picture from this jump`, draggable: 'false' });
    this.stage.append(img);
    const swap = () => { img.classList.add('in'); setTimeout(() => last.forEach((e) => e.remove()), 420); };
    img.decode().then(swap, swap);
  }
  step(d: 1 | -1): boolean { const l = this.list(), i = l.indexOf(this.at) + d; if (!l[i]) return false; this.show(l[i]!); return true; }
  /** left and right turn the pictures unless the focus is on the actions */
  get turning() { return !document.activeElement?.closest('.pbar .row'); }

  save(id = this.at) { const p = this.photos.get(id); if (p) h('a', { href: p.url, download: p.file }).click(); }
  /** one download at a time: browsers drop simultaneous ones */
  private saveAll() { this.list().forEach((id, i) => setTimeout(() => this.save(id), i * 350)); }
}

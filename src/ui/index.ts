// TERMINAL — the interface. createUI(root, sites) builds every screen once; the host switches between them and calls
// update(state, dt) each frame while flying. No dependencies.
import './ui.css';
import { BINDINGS, type Binding } from '../sim/controls.ts';
import type { JumpStats, SimState } from '../sim/types.ts';
import type { SiteDef, SiteId } from '../sites/types.ts';
import { AIRCRAFT, FIRST_JUMP, siteCopy, softness, verdict, type CallText } from './copy.ts';
import { BASE, h, Num, reducedMotion, s, Txt } from './dom.ts';
import type { Photo } from '../app/photos.ts';
import { Backdrop } from './backdrop.ts';
import { Gallery } from './gallery.ts';
import { groundedPage, type Grounded } from './grounded.ts';
import { Hud, type Device } from './hud.ts';
import { computeLayout, type Layout } from './layout.ts';
import { goLandscape, isTouch, Thumbs } from './touch.ts';
import { Line } from './line.ts';
import {
  alt, altText, altUnit, cloudText, coord, deg3, distText, estimate, group, loadBests, loadSettings, point, saveBests, saveSettings, signed, speed, speedUnit, tempAt, windAt,
  type Settings,
} from './model.ts';
import { focusables, move, Pad, type Dir } from './nav.ts';
import { controlsTable, creditsPanel, loadCredits, settingsPanel, type CreditsFile } from './panels.ts';
import { Plan } from './plan.ts';
import { clock, Recorder, Trace } from './trace.ts';

export type { Settings } from './model.ts';
export type { CreditsFile } from './panels.ts';
export type { CallText } from './copy.ts';
export type { Grounded } from './grounded.ts';

export type ScreenName = 'boot' | 'title' | 'brief' | 'loading' | 'flight' | 'results';
type OverlayName = 'pause' | 'settings' | 'credits' | 'photo';

export interface UIOptions {
  /** overrides for the subtitle text, per site and call */
  calls?: Partial<Record<SiteId, CallText>>;
  /** default: BINDINGS from src/sim/controls.ts */
  bindings?: readonly Binding[];
  /** sites whose backdrop is assets/ui/hero/<id>.mp4 (the .jpg is then its poster) */
  heroVideos?: SiteId[];
  /** false = the host handles H C P F M R Tab itself (by default the interface consumes them and controls.onAction stays silent) */
  keys?: boolean;
}

export interface UI {
  readonly el: HTMLElement;
  /** live object, persisted per browser; read it at any time */
  readonly settings: Settings;
  readonly screen: ScreenName;
  readonly paused: boolean;

  /** Checks WebGPU itself, then shows the gate or the explanation. Resolves true when WebGPU is available. */
  showBoot(): Promise<boolean>;
  /** The page for visitors who cannot play, with the film: no WebGPU (default), out of graphics memory, device reset, or your own sentence. */
  showUnsupported(why?: Grounded | string): void;
  showTitle(site?: SiteId, intro?: boolean): void;
  showBriefing(site: SiteId): void;
  showLoading(site: SiteId): void;
  setProgress(p: number, label?: string): void;
  /** Measured download per jump in bytes, for the note on phones. */
  setWeights(bytes: Record<string, number>): void;
  /** Bytes so far and in all. Adds megabytes and a calm estimate, and notices when the connection goes quiet. */
  setTransfer(loaded: number, total: number): void;
  /** Loading failed for good: says so on the loading screen and offers to try again (onRetry). */
  showLoadFailed(message?: string): void;
  /** Clears the menus and starts the in-flight layer. 'replay' keeps the letterbox and hides the instruments; 'watch' = the autopilot flies,
   *  the player may take over. Watched jumps never count as personal bests. */
  showFlight(site: SiteId, mode?: 'live' | 'replay' | 'watch'): void;
  update(state: SimState, dt: number): void;
  showPause(): void;
  hidePause(): void;
  showResults(site: SiteId, stats: JumpStats): void;
  /** One picture of the current jump, in any order. The interface owns its object URL from here on. */
  addPhoto(p: Photo): void;
  /** Drops the pictures and revokes their URLs. A new live flight does this itself. */
  clearPhotos(): void;
  /** what the persistent attribution line says for a site */
  mapAttribution(site: SiteId): string;
  showCredits(): void;
  showSettings(): void;
  /** Replace the persistent map attribution line (null = back to credits.json) */
  setMapAttribution(text: string | null): void;
  /** what the player touched last (controls.device); decides which prompts are shown. Cheap enough for every frame. */
  setDevice(d: Device): void;
  /** How much the canopy flies itself: 0 the player … 1 the assistance or the autopilot. Every frame. Says so quietly and keeps the prompts away. */
  setAssist(amount: number): void;
  /** Average brightness of the finished picture as displayed: mean of the sRGB-encoded luma, 0 black … 1 white. Any rate, smoothed here. */
  setBackdropLuma(l: number): void;
  say(who: string, text: string, seconds?: number): void;
  toast(text: string): void;
  dispose(): void;

  /** the user passed the gate: unlock audio here (called inside the click) */
  onBegin?: () => void;
  onPick?: (site: SiteId) => void;
  onBoard?: (site: SiteId) => void;
  /** "Watch it flown": load like onBoard, then fly it on autopilot with showFlight(id, 'watch'). The button is only shown when this is set. */
  onWatch?: (site: SiteId) => void;
  /** the player touched a steering key while watching: drop the autopilot. The interface has already switched to live. */
  onTakeOver?: () => void;
  /** "Try again" after a failed or stalled load */
  onRetry?: (site: SiteId) => void;
  onPause?: () => void;
  onResume?: () => void;
  onRestart?: () => void;
  /** back to the title from pause or results */
  onQuit?: () => void;
  onSettings?: (s: Settings, changed: keyof Settings) => void;
  onReplay?: () => void;
  onNext?: (site: SiteId) => void;
  onCamera?: () => void;
  /** the pull prompt was tapped or clicked */
  onPull?: () => void;
  /** touch: the flare prompt is held (true) or released (false). Pull both toggles while it is held. */
  onFlare?: (held: boolean) => void;
  /** menu feedback for the audio module */
  onSound?: (kind: 'move' | 'select' | 'back' | 'board') => void;
}

class UIImpl implements UI {
  readonly el = h('div.tm');
  readonly settings = loadSettings();
  screen: ScreenName = 'boot';
  onBegin?: () => void; onPick?: (s: SiteId) => void; onBoard?: (s: SiteId) => void; onPause?: () => void; onResume?: () => void;
  onRestart?: () => void; onQuit?: () => void; onSettings?: (s: Settings, k: keyof Settings) => void; onReplay?: () => void;
  onWatch?: (s: SiteId) => void; onTakeOver?: () => void; onRetry?: (s: SiteId) => void; onFlare?: (held: boolean) => void;
  onNext?: (s: SiteId) => void; onCamera?: () => void; onPull?: () => void; onSound?: (k: 'move' | 'select' | 'back' | 'board') => void;

  private sites: SiteDef[];
  private opts: UIOptions;
  private L!: Layout;
  private line = new Line();
  private hud: Hud;
  private plan = new Plan();
  private rec = new Recorder();
  private trace = new Trace(this.rec);
  private pad = new Pad();
  private scr = new Map<ScreenName, HTMLElement>();
  private over = new Map<OverlayName, HTMLElement>();
  private stack: { name: OverlayName; from: HTMLElement | null }[] = [];
  private site: SiteDef;
  private raf = 0;
  private prev = 0;
  private bg: Backdrop;
  private gallery = new Gallery(() => this.closeOver(), (l, f, o) => this.action(l, f, o));
  private attr = new Txt();
  private attrOver: string | null = null;
  private credits: CreditsFile | null = null;
  private creditsBox = h('div.scroll');
  private panels: { el: HTMLElement; sync(): void }[] = [];
  private listeners = new AbortController();
  private ro: ResizeObserver;

  constructor(root: HTMLElement, sites: SiteDef[], opts: UIOptions) {
    this.sites = sites; this.opts = opts; this.site = sites[0]!;
    this.line.units = this.settings.units;
    this.bg = new Backdrop(opts.heroVideos ?? []);
    this.hud = new Hud(this.line, this.settings);
    this.hud.onPull = () => this.onPull?.();
    this.hud.onFlare = (on) => this.onFlare?.(on); this.hud.canFlare = () => !!this.onFlare;
    this.line.el.classList.add('z');
    const sig = { signal: this.listeners.signal };
    this.thumbs = new Thumbs(() => (this.screen === 'flight' && !this.paused && !this.hud.replay && !this.hud.watching ? this.phase : null), sig.signal);
    this.el.append(this.probe, this.bg.el, h('div.veil'), this.buildLoading(), this.hud.back, this.line.el, this.thumbs.el, this.hud.el, this.buildTools(), this.buildBoot(), this.buildTitle(), this.buildBrief(), this.buildResults(),
      h('p.attr', null, this.attr.node), this.buildPause(), this.buildSettings(), this.buildCredits(), this.overEl('photo', ...this.gallery.viewer), this.buildTurn());
    this.gallery.onOpen = () => this.open('photo');
    this.gallery.onEmpty = () => this.trace.draw();
    for (const e of [...this.scr.values(), ...this.over.values()]) e.inert = true;
    root.append(this.el);
    // Safari zooms the page on a pinch whatever the viewport tag says
    document.addEventListener('gesturestart', (e) => e.preventDefault(), { ...sig, passive: false });
    addEventListener('offline', () => this.quiet(true), sig); addEventListener('online', () => this.quiet(false), sig);
    addEventListener('keydown', (e) => this.key(e), { ...sig, capture: true });
    for (const t of ['keydown', 'pointerdown', 'touchstart']) addEventListener(t, () => { this.hud.coach.hands = true; }, { ...sig, capture: true, passive: true });
    // Esc under pointer lock never reaches the page as a key: losing the lock in flight is the player asking for the menu
    document.addEventListener('pointerlockchange', () => { if (!document.pointerLockElement && document.hasFocus()) this.showPause(); }, sig);
    document.addEventListener('visibilitychange', () => { if (document.hidden && !this.hud.replay) this.showPause(); }, sig);
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(this.el);
    this.resize();
    void document.fonts?.ready.then(() => { this.line.dirty = true; this.plan.redraw(); this.trace.draw(); });
    for (const f of ['400 16px B612', '700 16px B612']) void document.fonts?.load(f).then(() => { this.line.dirty = true; });
    void loadCredits(`${BASE}assets/credits.json`).then((c) => { this.credits = c; this.creditsBox.replaceChildren(creditsPanel(c)); this.attribute(); });
    this.wake();
  }

  // ================================================================ frame
  /** Menus run their own small loop (line, gamepad). In flight the host's update() drives everything. */
  private wake() {
    if (this.raf) return;
    this.prev = performance.now();
    const f = (now: number) => {
      const flying = this.screen === 'flight' && !this.stack.length;
      this.raf = 0;
      if (flying) return;
      const dt = Math.min(0.05, (now - this.prev) / 1000); this.prev = now;
      this.line.step(dt);
      if (this.leaderOn) this.drawLeader();
      this.pad.poll(this.padEv, true);
      this.raf = requestAnimationFrame(f);
    };
    this.raf = requestAnimationFrame(f);
  }
  private padEv = {
    dir: (d: Dir) => { if (this.turnPicture(d)) return; const a = document.activeElement as HTMLElement; if ((d === 'left' || d === 'right') && a?.dataset.axis === 'x') this.nudge(a, d); else if (move(this.top, d)) this.onSound?.('move'); },
    accept: () => { const a = document.activeElement as HTMLElement | null; if (a && this.top.contains(a)) a.click(); else (this.top.querySelector('[data-first]') as HTMLElement | null)?.click(); },
    back: () => this.back(),
    view: () => { if (this.screen === 'flight') this.restart(); }, y: () => this.onCamera?.(), up: () => this.toggleHud(), steer: () => this.takeOver(),
    start: () => { if (this.screen === 'flight') { if (this.paused) this.hidePause(); else this.showPause(); } },
  };
  /** left and right belong to the pictures while the viewer is open */
  private turnPicture(d: Dir | null): boolean {
    if (this.top.dataset.n !== 'photo' || (d !== 'left' && d !== 'right') || !this.gallery.turning) return false;
    if (this.gallery.step(d === 'right' ? 1 : -1)) this.onSound?.('move');
    return true;
  }
  private nudge(a: HTMLElement, d: Dir) {
    if (a instanceof HTMLInputElement) { if (d === 'right') a.stepUp(); else a.stepDown(); a.dispatchEvent(new Event('input')); }
    else a.dispatchEvent(new KeyboardEvent('keydown', { key: d === 'right' ? 'ArrowRight' : 'ArrowLeft' }));
  }

  update(state: SimState, dt: number) {
    if (this.screen !== 'flight' || this.paused) return;
    this.line.step(dt);
    if (this.hud.replay) { this.hud.update(state, dt); this.pad.poll(this.padEv, false); return; }
    this.phase = state.phase;
    if (state.phase === 'canopy') this.letGo = this.hud.itself;
    this.rec.push(state);
    this.hud.update(state, dt);
    this.pad.poll(this.padEv, false);
    if (this.pad.active) { this.hud.device = 'gamepad'; this.hud.coach.hands = true; }
    this.phase = state.phase;
  }
  private phase: SimState['phase'] = 'menu';

  private resize() {
    const r = this.el.getBoundingClientRect();
    const c = getComputedStyle(this.probe), px = (v: string) => parseFloat(v) || 0; // the probe's padding is the safe area
    const L = (this.L = computeLayout(r.width || innerWidth, r.height || innerHeight, { top: px(c.paddingTop), right: px(c.paddingRight), bottom: px(c.paddingBottom), left: px(c.paddingLeft) }));
    const st = this.el.style;
    st.setProperty('--u', L.u + 'px'); st.setProperty('--m', L.m + 'px'); st.setProperty('--r', L.r + 'px'); st.setProperty('--bar', L.bar + 'px');
    this.el.classList.toggle('narrow', L.W / L.H < 1.2); this.el.classList.toggle('short', L.H < 560 && L.W / L.H >= 1.2); this.el.classList.toggle('touch', isTouch());
    this.checkTurn(); this.leaderD = '';
    this.line.resize(L); this.hud.resize(L); this.plan.resize(L);
    this.leader.setAttribute('viewBox', `0 0 ${L.W} ${L.H}`);
    if (this.screen === 'brief') this.fillWinds();
    if (this.screen === 'results') this.trace.show(this.settings.units, L.u, false);
    if (this.screen === 'loading') this.placeFall();
  }

  // ================================================================ screens
  private get top(): HTMLElement { const o = this.stack[this.stack.length - 1]; return o ? this.over.get(o.name)! : this.scr.get(this.screen) ?? this.hud.el; }
  get paused() { return this.turning || this.menuOpen; }
  private get menuOpen() { return this.stack.some((o) => o.name === 'pause'); }

  private go(name: ScreenName) {
    while (this.stack.length) this.closeOver(false);
    this.screen = name; this.el.dataset.s = name;
    if (name !== 'flight' && document.pointerLockElement) document.exitPointerLock();
    for (const [n, e] of this.scr) { const on = n === name; e.classList.toggle('on', on); e.inert = !on; }
    this.leaderOn = name === 'title';
    this.thumbs.clear(); this.checkTurn();
    this.el.classList.toggle('leading', this.leaderOn);
    if (name === 'flight') (document.activeElement as HTMLElement | null)?.blur?.(); else this.wake();
    this.bg.set(null, name === 'title' || name === 'brief');
    this.attribute();
  }
  private screenEl(name: ScreenName, label: string, ...kids: (Node | null)[]) { const e = h('section.scr', { 'data-n': name, 'aria-label': label }, ...kids); this.scr.set(name, e); return e; }

  private action(label: string, fn: () => void, o: { key?: string; first?: boolean; sound?: 'select' | 'back' | 'board'; lamp?: boolean } = {}) {
    return h('button.act', { type: 'button', 'data-first': o.first, onclick: () => { this.onSound?.(o.sound ?? 'select'); fn(); } },
      o.lamp ? h('i.lamp') : null, h('span', null, label), o.key ? h('kbd', { 'aria-hidden': 'true' }, o.key) : null);
  }
  private link(label: string, fn: () => void) { return h('button.link', { type: 'button', onclick: () => { this.onSound?.('select'); fn(); } }, label); }

  private backdrop(id: SiteId | null) { this.bg.set(id, this.screen === 'title' || this.screen === 'brief'); }

  // ---------------------------------------------------------------- boot
  private bootMsg!: HTMLElement;
  private bootAct!: HTMLElement;
  private buildBoot() {
    this.bootMsg = h('div.msg'); this.bootAct = h('div.row');
    return this.screenEl('boot', 'Start', h('div.boot', null, this.bootMsg, this.bootAct));
  }
  async showBoot() {
    this.go('boot'); this.backdrop(null);
    this.line.segments = []; this.line.go({ alpha: 1, ticks: 0 }, 2.4);
    const boot = this.scr.get('boot')!;
    boot.classList.remove('ready', 'stay');
    let ok = false;
    try { ok = !!(await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })); } catch { ok = false; }
    if (!ok) { this.showUnsupported(); return false; }
    this.bootMsg.replaceChildren(h('p.epi', null, 'Terminal velocity is the speed at which the air pushes back exactly as hard as the earth pulls.'));
    const b = this.action('Begin', () => { this.onBegin?.(); this.showTitle(undefined, true); }, { first: true, key: 'Enter' });
    this.bootAct.replaceChildren(b, h('p.note', null, 'Put headphones on. Much of the fall is in the sound.'));
    boot.classList.add('ready'); b.focus({ preventScroll: true });
    return true;
  }
  showUnsupported(why?: Grounded | string) {
    this.go('boot'); this.backdrop(null); this.line.go({ alpha: 0 }, 0.2);
    this.bootMsg.replaceChildren(groundedPage(why, (l, f, o) => this.action(l, f, o), (l, f) => this.link(l, f)));
    this.bootAct.replaceChildren();
    const b = this.scr.get('boot')!; b.classList.add('ready', 'stay'); b.querySelector<HTMLElement>('[data-first]')?.focus({ preventScroll: true });
  }

  // ---------------------------------------------------------------- title
  private names = new Map<SiteId, HTMLElement>();
  private leader = s('svg.leader', { 'aria-hidden': 'true' }, s('path.u'), s('path.o'));
  private leaderOn = false;
  private leaderD = '';
  private tPlace = new Txt(); private tTag = new Txt(); private tExit = new Txt(); private tGround = new Txt();
  private lblExit = h('div.seg-l', null, this.tExit.node);
  private lblGround = h('div.seg-l', null, this.tGround.node);
  private word!: HTMLElement;
  private detail!: HTMLElement;
  private buildTitle() {
    const order = [...this.sites].sort((a, b) => b.lzAlt + b.exitAGL - a.lzAlt - a.exitAGL);
    const list = h('div.names', { 'data-n': this.sites.length, role: 'group', 'aria-label': 'Choose a jump' }, ...order.map((d) => {
      const b = h('button.name', { type: 'button', 'aria-label': `${d.name}. ${d.place}, ${d.country}`, onclick: () => { if (this.swiped) return; this.onSound?.('select'); this.showBriefing(d.id); }, onfocus: () => this.select(d.id), onpointermove: (e: PointerEvent) => { if (e.pointerType !== 'mouse') return; if (this.site.id !== d.id || document.activeElement !== b) { this.onSound?.('move'); b.focus({ preventScroll: true }); } } }, d.name);
      this.names.set(d.id, b); return b;
    }));
    this.detail = h('div.detail', null, h('p.place', null, this.tPlace.node), h('p.tag', null, this.tTag.node));
    this.word = h('div.word', { 'aria-hidden': 'true' }, ...'TERMINAL'.split('').map((c, i) => h('span', { 'aria-hidden': 'true', style: `--i:${i}` }, c)));
    const how = h('p.how', null, 'Swipe to look around. Tap a name to open it.');
    const e = this.screenEl('title', 'Choose a jump', this.leader as unknown as HTMLElement, this.lblExit, this.lblGround,
      h('h1.mark', null, 'TERMINAL'), list, this.detail, how,
      h('nav.foot', { 'aria-label': 'More' }, this.link('Settings', () => this.showSettings()), this.link('Credits', () => this.showCredits()), document.fullscreenEnabled ? this.link('Full screen', () => this.fullscreen()) : null), this.word);
    this.swipe(e); return e;
  }
  /** A swipe in any direction moves to the next jump, in the order of the list. */
  private swiped = false;
  private swipe(e: HTMLElement) {
    let x = 0, y = 0, on = false;
    e.addEventListener('pointerdown', (p) => { on = p.pointerType === 'touch'; x = p.clientX; y = p.clientY; this.swiped = false; });
    e.addEventListener('pointerup', (p) => {
      if (!on || e.classList.contains('intro')) return; on = false;
      const dx = p.clientX - x, dy = p.clientY - y; if (Math.max(Math.abs(dx), Math.abs(dy)) < 40) return;
      this.swiped = true; setTimeout(() => (this.swiped = false), 350);
      const ids = [...this.names.keys()], d = (Math.abs(dx) > Math.abs(dy) ? dx : dy) < 0 ? 1 : -1;
      this.names.get(ids[(ids.indexOf(this.site.id) + d + ids.length) % ids.length]!)!.focus({ preventScroll: true }); this.onSound?.('move');
    });
  }
  private select(id: SiteId, instant = false) {
    const d = this.sites.find((q) => q.id === id)!;
    const changed = this.site !== d || !this.segOn;
    this.site = d;
    for (const [n, b] of this.names) b.classList.toggle('sel', n === id);
    this.backdrop(id);
    if (!changed && !instant) return;
    const u = this.settings.units;
    this.tPlace.set(`${d.place}, ${d.country}`); this.tTag.set(d.tagline);
    this.tExit.set(altText(d.lzAlt + d.exitAGL, u, u === 'metric' ? 10 : 100)); this.tGround.set(d.lzAlt < 20 ? 'Sea level' : altText(d.lzAlt, u, u === 'metric' ? 10 : 100));
    this.detail.classList.remove('in'); requestAnimationFrame(() => this.detail.classList.add('in'));
    this.segOn = true;
    this.attribute();
  }
  private segOn = false;
  private segs = () => {
    const o = [...this.sites].sort((a, b) => b.lzAlt + b.exitAGL - a.lzAlt - a.exitAGL);
    return o.map((d, i) => ({ id: d.id, lo: d.lzAlt, hi: d.lzAlt + d.exitAGL, col: i, on: 0 }));
  };
  private titleSegs: ReturnType<UIImpl['segs']> = [];

  /** the hairline from the chosen name across the picture to its exit altitude */
  private drawLeader() {
    const b = this.names.get(this.site.id); if (!b) return;
    let dirty = this.line.moving;
    for (const g of this.titleSegs) { const t = g.id === this.site.id ? 1 : 0; if (Math.abs(g.on - t) > 0.004) { g.on += (t - g.on) * 0.14; dirty = true; } else g.on = t; }
    if (dirty) this.line.dirty = true;
    if (!dirty && this.leaderD) return;
    const L = this.L, u = L.u, g = this.titleSegs.find((q) => q.id === this.site.id); if (!g) return;
    const r = b.getBoundingClientRect(), x0 = r.right + 26 * u, y0 = r.top + r.height * 0.53;
    const y1 = this.line.y(g.hi - this.line.cur.datum), yl = this.line.y(g.lo - this.line.cur.datum), x2 = L.x - (16 + g.col * 11) * u;
    const x1 = Math.max(x0 + 20 * u, x2 - 250 * u - Math.abs(y1 - y0) * 0.5), xe = Math.max(x1, x2 - 250 * u);
    const d = `M${x0.toFixed(1)} ${y0.toFixed(1)}H${x1.toFixed(1)}L${xe.toFixed(1)} ${y1.toFixed(1)}H${x2.toFixed(1)}`;
    if (d !== this.leaderD) {
      this.leaderD = d;
      for (const p of this.leader.children) p.setAttribute('d', d);
      const X = L.x - (30 + this.titleSegs.length * 11) * u; // clear of every column
      this.lblExit.style.transform = `translate(${X}px,${y1}px) translate(-100%,-128%)`;
      this.lblGround.style.transform = `translate(${X}px,${yl}px) translate(-100%,-50%)`;
    }
  }

  showTitle(id: SiteId = this.site.id, intro = false) {
    this.go('title');
    this.titleSegs = this.segs(); this.line.segments = this.titleSegs; this.line.marks = []; this.line.redBelow = 0; this.line.fillTo = null;
    this.leaderD = '';
    this.select(id, true);
    setTimeout(() => void this.bg.preload(this.sites.map((d) => d.id), () => this.screen === 'title'), 1200);
    const t = this.scr.get('title')!;
    const top = Math.max(...this.sites.map((d) => d.lzAlt + d.exitAGL));
    const st = { lo: 0, hi: top * 1.04, datum: 0, ticks: 1, alpha: 1 };
    t.classList.remove('intro', 'settled');
    if (!intro || reducedMotion()) { t.classList.add('settled'); this.line.go(st, 1.2); this.focusName(); return; }
    t.classList.add('intro');
    const done = () => {
      removeEventListener('pointerdown', done, true); removeEventListener('keydown', dk, true); clearTimeout(tm);
      if (!t.classList.contains('intro')) return;
      t.classList.remove('intro'); t.classList.add('settled'); this.line.go(st, 1.6);
      if (this.screen === 'title' && !this.stack.length) this.focusName();
    };
    const dk = (e: KeyboardEvent) => { e.preventDefault(); e.stopPropagation(); done(); };
    const tm = setTimeout(done, 4300);
    setTimeout(() => { if (t.classList.contains('intro')) { addEventListener('pointerdown', done, true); addEventListener('keydown', dk, true); } }, 350);
  }
  private focusName() { this.names.get(this.site.id)?.focus({ preventScroll: true }); }

  // ---------------------------------------------------------------- briefing
  private bName = new Txt(); private bPlace = new Txt(); private bCoord = new Txt(); private bText = new Txt();
  private bSize = new Txt(); private weights: Record<string, number> = {};
  setWeights(bytes: Record<string, number>) { this.weights = bytes; if (this.screen === 'brief') this.fillBrief(); }
  private facts = h('dl.facts');
  private winds = h('div.winds', { role: 'table', 'aria-label': 'Winds aloft' });
  private boardBtn!: HTMLElement;
  private watchBtn = h('button.act.quiet', { type: 'button', onclick: () => { this.onSound?.('board'); goLandscape(); this.watch = true; this.onWatch?.(this.site.id); } }, h('span', null, 'Watch it flown'));
  private watch = false;
  private buildBrief() {
    this.boardBtn = this.action('Board', () => { goLandscape(); this.watch = false; this.onBoard?.(this.site.id); }, { first: true, key: 'Enter', lamp: true, sound: 'board' });
    return this.screenEl('brief', 'Briefing', h('div.col', null,
      h('header', null, h('h1.big', null, this.bName.node), h('p.place', null, this.bPlace.node), h('p.coord', null, this.bCoord.node)),
      h('p.text', null, this.bText.node), this.facts,
      h('div.row', null, this.boardBtn, this.watchBtn, this.link('Choose another jump', () => this.showTitle()), h('p.size', null, this.bSize.node))), this.winds);
  }
  showBriefing(id: SiteId) {
    this.go('brief'); this.select(id);
    if (!isTouch()) this.onPick?.(id); // on a phone nothing is downloaded before the player has read how much it is
    this.watchBtn.hidden = !this.onWatch;
    this.fillBrief();
    const d = this.site;
    this.line.segments = []; this.line.marks = []; this.line.fillTo = null; this.line.redBelow = 0;
    this.line.go({ lo: d.lzAlt, hi: d.lzAlt + d.exitAGL, datum: d.lzAlt, ticks: 1, alpha: 1 }, 1.5);
    this.fillWinds();
    this.boardBtn.focus({ preventScroll: true });
  }
  private fillBrief() {
    const d = this.site, u = this.settings.units, c = siteCopy(d), e = estimate(d), r = u === 'metric' ? 10 : 100;
    this.bName.set(d.name); this.bPlace.set(`${d.place}, ${d.country}`); this.bCoord.set(coord(d.lat, d.lon)); this.bText.set(c.brief);
    this.bSize.set(`About ${Math.round((this.weights[d.id] || 135e6) / 5e6) * 5} MB to load. Wi-Fi is a good idea.`);
    const [time, date] = d.timeLabel.split(/\s*\u00b7\s*/);
    const nice = (t?: string) => (t ?? '').toLowerCase().replace(/[a-z]/, (q) => q.toUpperCase());
    const rows: [string, string, string][] = [
      ['Exit', altText(d.lzAlt + d.exitAGL, u, r), d.lzAlt > 20 ? `${altText(d.exitAGL, u, r)} above the landing` : 'above the sea'],
      ['Freefall', `${Math.round(e.freefall)} seconds`, `pulling at ${altText(d.deployAGL, u, r)}`],
      ['Local time', (time ?? '').replace(/^(\S+) .*/, '$1'), `${(time ?? '').split(' ')[1] ?? ''}, ${nice(date)}`],
      ['Sun', `${Math.round(e.sunEl)}\u00b0 high`, `bearing ${deg3(e.sunAz)} ${point(e.sunAz)}`],
      ['Temperature', `${signed(tempAt(d, d.exitAGL))} \u00b0C`, `at the door, ${signed(d.tempC)} \u00b0C on the ground`],
      ['Aircraft', AIRCRAFT[d.aircraft].name, AIRCRAFT[d.aircraft].exit],
      ['Landing', d.lzAlt < 20 ? 'Sea level' : altText(d.lzAlt, u, r), c.landing.replace(/^[A-Z](?=[a-z])/, (q) => q.toLowerCase())],
      ['Cloud', '', cloudText(d, u)],
    ];
    this.facts.replaceChildren(...rows.map(([k, v, w]) => h('div', { class: v ? null : 'wide' }, h('dt', null, k), h('dd', null, v ? h('b', null, v) : null, h('span', null, w)))));
  }
  private fillWinds() {
    const d = this.site, u = this.settings.units, w: [number, number] = [0, 0], n = 6;
    const max = Math.max(...Array.from({ length: n }, (_, i) => Math.hypot(...windAt(d, (d.exitAGL * i) / (n - 1), w))), 1);
    const rows = Array.from({ length: n }, (_, i) => {
      const a = (d.exitAGL * i) / (n - 1); windAt(d, a, w);
      const v = Math.hypot(w[0], w[1]), to = (Math.atan2(w[0], -w[1]) * 180) / Math.PI, from = (to + 180 + 360) % 360, len = 14 + 28 * (v / max);
      const g = s('svg', { viewBox: '-22 -22 44 44', 'aria-hidden': 'true' }, s('g', { transform: `rotate(${to.toFixed(1)})` }, s('path', { d: `M0 ${len / 2}V${-len / 2 + 5}`, class: 'sh' }), s('path', { d: `M0 ${-len / 2}l4.2 8h-8.4z`, class: 'hd' })));
      const r = h('div.w', { role: 'row' }, h('span', { role: 'cell' }, `${signed(tempAt(d, a))}\u00b0`), h('span', { role: 'cell' }, point(from)), h('span.sp', { role: 'cell' }, h('b', null, String(Math.round(speed(v, u))))), h('span.ar', { role: 'cell' }, g as unknown as HTMLElement));
      r.style.transform = `translateY(${this.line.yFinal(a)}px) translateY(-50%)`;
      r.style.setProperty('--i', String(n - i));
      return r;
    });
    const hd = h('div.w.hd', { role: 'row' }, h('span', { role: 'columnheader' }, '\u00b0C'), h('span', { role: 'columnheader' }, 'From'), h('span', { role: 'columnheader' }, speedUnit(u)), h('span', { role: 'columnheader' }));
    hd.style.transform = `translateY(${this.L.top - 46 * this.L.u}px) translateY(-50%)`;
    const cap = h('p.cap', null, 'Winds aloft'); cap.style.transform = `translateY(${this.L.top - 78 * this.L.u}px) translateY(-50%)`;
    this.winds.replaceChildren(cap, hd, ...rows);
  }

  // ---------------------------------------------------------------- loading
  private lName = new Txt(); private lCopy = new Txt(); private lStep = new Txt();
  private lAlt = new Num(group); private lUnit = new Txt();
  private fall = h('div.fall', null, h('i.caret'), h('div.big', null, h('b', null, this.lAlt.node), h('small', null, this.lUnit.node)));
  private lCopyEl = h('p.copy', null, this.lCopy.node);
  private prog = 0; private shown = 0; private lRaf = 0;
  private ready = h('div.ready', { role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-label': 'Loading' }, h('i.lamp'), h('span', null, this.lStep.node));
  private lNet = new Txt();
  private failT = new Txt();
  private fail = h('div.fail', { role: 'alert', hidden: true }, h('p', null, this.failT.node), h('div.row', null, this.action('Try again', () => this.retry()), this.link('Choose another jump', () => { this.onQuit?.(); this.showTitle(); })));
  private turnLine = h('p.turnline', null, phoneIcon(), h('span', null, 'Turn your phone sideways for the jump.'));
  private buildLoading() {
    return this.screenEl('loading', 'Loading', this.plan.el, h('div.shade'), h('div.col', null, h('h1.big', null, this.lName.node), this.lCopyEl, this.fail, this.turnLine,
      h('div.net', null, this.ready, h('p.mb', null, this.lNet.node))), this.fall);
  }
  private net = { at: 0, bytes: 0, total: 0, rate: 0, said: 0, moved: 0 };
  setTransfer(loaded: number, total: number) {
    const n = this.net, now = performance.now();
    n.total = total;
    if (loaded <= n.bytes && n.at) return;
    if (n.at && now > n.at) { // bytes per second, smoothed over about four seconds
      const dt = (now - n.at) / 1000, r = (loaded - n.bytes) / dt;
      n.rate = n.rate ? n.rate + (r - n.rate) * (1 - Math.exp(-dt / 4)) : r;
    } else if (!n.at) n.said = now;
    n.at = n.moved = now; n.bytes = loaded;
    if (!this.stuck) this.sayTransfer(now);
    else this.quiet(false);
  }
  private sayTransfer(now: number) {
    const n = this.net, mb = (b: number) => Math.round(b / 1e6);
    if (!n.total) return;
    if (n.bytes >= n.total) { this.lNet.set(`${mb(n.total)} MB loaded`); return; }
    if (now - n.said < 900 && this.lNet.value) return;
    const first = !this.lNet.value; n.said = now;
    const s = (n.total - n.bytes) / Math.max(1, n.rate);
    const left = first || !n.rate ? '' : s > 100 ? `, about ${Math.round(s / 60)} minutes left` : s > 55 ? ', about a minute left' : s > 8 ? `, about ${Math.ceil(s / 10) * 10} seconds left` : ', a few seconds left';
    this.lNet.set(`${mb(n.bytes)} of ${mb(n.total)} MB${left}`);
  }
  private stuck = false;
  /** the connection has gone quiet, or came back */
  private quiet(on: boolean) {
    if (this.screen !== 'loading' || this.failed || on === this.stuck) return;
    this.stuck = on;
    if (on) { this.failT.set(navigator.onLine === false ? 'You are offline. The jump goes on loading when the connection is back.' : 'The connection has gone quiet. It may come back by itself.'); this.lNet.set(''); }
    else { this.net.rate = 0; this.net.moved = performance.now(); }
    this.fail.hidden = !on; this.lCopyEl.hidden = on;
  }
  private failed = false;
  showLoadFailed(message?: string) {
    if (this.screen !== 'loading') this.showLoading(this.site.id);
    this.failed = true; this.stuck = false; this.fail.hidden = false; this.lCopyEl.hidden = true; this.lNet.set('');
    this.failT.set(message ?? (navigator.onLine === false ? 'You are offline, so the jump could not finish loading.' : 'The connection dropped before the jump was ready.'));
    this.lStep.set('Loading stopped'); this.fail.querySelector('button')?.focus({ preventScroll: true });
  }
  private retry() { const id = this.site.id; this.showLoading(id); (this.onRetry ?? (this.watch ? this.onWatch : this.onBoard))?.(id); }
  showLoading(id: SiteId) {
    this.site = this.sites.find((q) => q.id === id)!;
    const d = this.site;
    this.rookie = !Object.values(loadBests()).some((b) => b.jumps);
    this.go('loading'); this.prog = this.shown = 0; this.fact = this.factT = 0; this.failed = this.stuck = false; this.fail.hidden = true; this.lCopyEl.hidden = false;
    this.net = { at: 0, bytes: 0, total: 0, rate: 0, said: 0, moved: 0 }; this.lNet.set('');
    this.lName.set(d.name); this.lStep.set('Preparing the aircraft'); this.ready.classList.remove('go');
    this.line.segments = []; this.line.marks = []; this.line.redBelow = 0; this.line.fillTo = d.exitAGL;
    this.line.go({ lo: d.lzAlt, hi: d.lzAlt + d.exitAGL, datum: d.lzAlt, ticks: 1, alpha: 1 }, 0.8);
    void this.plan.show(d);
    this.lUnit.set(altUnit(this.settings.units));
    this.nextFact(); this.placeFall();
    cancelAnimationFrame(this.lRaf);
    let prev = 0;
    const f = (now: number) => {
      if (this.screen !== 'loading') return;
      const dt = prev ? Math.min(0.1, (now - prev) / 1000) : 0; prev = now;
      if ((this.factT += dt) > 10) { this.factT = 0; this.nextFact(); }
      const n = this.net; if (n.at && n.bytes < n.total && !this.stuck && now - n.moved > 12000) this.quiet(true);
      if (Math.abs(this.prog - this.shown) > 0.0004) { this.shown += (this.prog - this.shown) * (1 - Math.exp(-dt * 5)); if (this.prog - this.shown < 0.0008) this.shown = this.prog; this.placeFall(); }
      this.lRaf = requestAnimationFrame(f);
    };
    this.lRaf = requestAnimationFrame(f);
  }
  /** the altitude that is left is the work that is left */
  private placeFall() {
    const d = this.site, a = d.exitAGL * (1 - this.shown), u = this.settings.units, L = this.L;
    this.fall.style.transform = `translate3d(${L.x}px,${L.bottom - (1 - this.shown) * (L.bottom - L.top)}px,0)`;
    this.lAlt.set(Math.round(alt(a, u) / 10) * 10);
    this.line.fillTo = a; this.line.dirty = true;
    this.plan.set(this.shown);
  }
  private rookie = false;
  private fact = 0; private factT = 0;
  private nextFact() {
    const c = siteCopy(this.site).loading, t = this.rookie && !this.watch ? [FIRST_JUMP, ...c] : c, i = this.fact++;
    this.lCopyEl.classList.remove('in');
    setTimeout(() => { this.lCopy.set(t[i % t.length]!); this.lCopyEl.classList.add('in'); }, i ? 550 : 0);
  }
  setProgress(p: number, label?: string) {
    if (this.failed) return;
    this.prog = Math.max(this.prog, Math.min(1, p));
    if (label) this.lStep.set(label);
    this.ready.setAttribute('aria-valuenow', String(Math.round(this.prog * 100)));
    if (this.prog >= 1) { this.ready.classList.add('go'); if (!label) this.lStep.set('Ready to climb aboard'); }
  }

  // ---------------------------------------------------------------- flight
  showFlight(id: SiteId, mode: 'live' | 'replay' | 'watch' = 'live') {
    this.site = this.sites.find((q) => q.id === id)!;
    this.go('flight'); this.backdrop(null);
    this.phase = 'menu';
    this.hud.calls = this.opts.calls?.[id] ?? {};
    if (mode !== 'replay') { this.rec.reset(); this.gallery.clear(); this.watched = mode === 'watch'; this.letGo = false; }
    this.hud.begin(this.site, mode === 'replay', mode === 'watch'); this.el.classList.toggle('watching', mode === 'watch');
    this.setDevice('keyboard');
    if (mode === 'replay') this.hud.toast('Replay');
  }
  /** the wing flew itself to the ground: distance and touchdown are not the player's records */
  private letGo = false;
  /** the jump on the results screen was flown, or started, by the autopilot */
  private watched = false;
  private takeOver() {
    if (!this.hud.watching || this.paused) return;
    this.hud.takeOver(); this.el.classList.remove('watching');
    this.hud.toast('You have control'); this.onTakeOver?.();
  }

  // ---------------------------------------------------------------- touch
  private probe = h('i.safe', { 'aria-hidden': 'true' });
  private thumbs: Thumbs;
  /** what keys do elsewhere: pause, camera, and taking over while watching */
  private buildTools() {
    const b = (label: string, d: string, fn: () => void) => h('button.tool', { type: 'button', 'aria-label': label, onclick: fn }, s('svg', { viewBox: '0 0 24 24', 'aria-hidden': 'true' }, s('path', { d })) as unknown as HTMLElement);
    return h('div.tools', null, b('Pause', 'M8 5v14M16 5v14', () => this.showPause()), b('Change camera', 'M3.5 7.5h4l1.5-2h6l1.5 2h4v11h-17zM12 9.6a3.3 3.3 0 1 0 .01 0z', () => this.onCamera?.()),
      h('button.tool.wide', { type: 'button', onclick: () => this.takeOver() }, 'Take over'));
  }
  private turning = false;
  private upright = false;
  private turnEl!: HTMLElement;
  private buildTurn() {
    this.turnEl = h('section.turnme', { role: 'dialog', 'aria-label': 'Turn your phone' }, phoneIcon(), h('h2', null, 'Turn your phone sideways'), h('p', null, 'The jump is waiting for you.'),
      h('button.link', { type: 'button', onclick: () => { this.upright = true; this.checkTurn(); } }, 'Fly upright anyway'));
    this.turnEl.inert = true; return this.turnEl;
  }
  /** Held upright in flight: the jump waits until the phone is turned. */
  private checkTurn() {
    if (!this.turnEl) return;
    const on = this.screen === 'flight' && isTouch() && this.L.W < this.L.H && Math.min(this.L.W, this.L.H) < 600 && !this.upright;
    if (on === this.turning) return;
    this.turning = on; this.turnEl.classList.toggle('on', on); this.turnEl.inert = !on; this.thumbs.clear();
    if (this.menuOpen || this.screen !== 'flight') return;
    if (on) this.onPause?.(); else this.onResume?.();
  }
  say(who: string, text: string, seconds?: number) { this.hud.say(who, text, seconds); }
  toast(t: string) { this.hud.toast(t); }
  setDevice(d: Device) { this.hud.device = d === 'keyboard' && isTouch() ? 'touch' : d; this.pad.active = d === 'gamepad'; }
  setAssist(a: number) { this.hud.assist = a; }
  setBackdropLuma(l: number) { this.hud.luma = Math.max(0, Math.min(1, l)); }

  // ---------------------------------------------------------------- overlays
  private overEl(name: OverlayName, ...kids: Node[]) { const e = h('section.over', { 'data-n': name, role: 'dialog', 'aria-modal': 'true', 'aria-label': { pause: 'Paused', settings: 'Settings', credits: 'Credits', photo: 'Pictures of this jump' }[name] }, ...kids); this.over.set(name, e); return e; }
  private open(name: OverlayName) {
    if (this.stack.some((o) => o.name === name)) return;
    const from = document.activeElement as HTMLElement | null;
    this.top.inert = true;
    this.stack.push({ name, from });
    const e = this.over.get(name)!; e.inert = false; e.classList.add('on');
    this.el.classList.add('modal');
    this.panels.forEach((p) => p.sync());
    e.querySelector('.scroll')?.scrollTo(0, 0);
    (e.querySelector<HTMLElement>('[data-first]') ?? focusables(e)[0])?.focus({ preventScroll: true });
    this.wake();
  }
  private closeOver(refocus = true) {
    const o = this.stack.pop(); if (!o) return;
    const e = this.over.get(o.name)!; e.inert = true; e.classList.remove('on');
    this.el.classList.toggle('modal', this.stack.length > 0);
    this.top.inert = false;
    if (refocus) o.from?.focus?.({ preventScroll: true });
  }
  private panel() { const p = settingsPanel(this.settings, (k) => this.changed(k)); this.panels.push(p); return p.el; }
  private buildPause() {
    return this.overEl('pause', h('div.menu', null, h('h1.big', null, 'Paused'),
      this.action('Resume', () => this.hidePause(), { first: true, key: 'P' }), this.action('Restart the jump', () => this.restart(), { key: 'R' }),
      this.action('Choose another jump', () => { this.closeOver(false); this.onQuit?.(); this.showTitle(); })),
    h('div.scroll', null, this.panel(), controlsTable(this.opts.bindings ?? BINDINGS, isTouch())));
  }
  private buildSettings() {
    return this.overEl('settings', h('div.menu', null, h('h1.big', null, 'Settings'), this.action('Back', () => this.closeOver(), { first: true, key: 'Esc', sound: 'back' })),
      h('div.scroll', null, this.panel(), controlsTable(this.opts.bindings ?? BINDINGS, isTouch())));
  }
  private buildCredits() {
    return this.overEl('credits', h('div.menu', null, h('h1.big', null, 'Credits'), h('p.lead', null, 'The places are real. These are the people and agencies whose data and work they are built from.'),
      this.action('Back', () => this.closeOver(), { first: true, key: 'Esc', sound: 'back' })), this.creditsBox);
  }
  showSettings() { this.open('settings'); }
  showCredits() { this.open('credits'); }
  showPause() { if (this.screen !== 'flight' || this.menuOpen || this.turning) return; this.onPause?.(); this.open('pause'); if (document.pointerLockElement) document.exitPointerLock(); }
  hidePause() { if (!this.menuOpen) return; while (this.menuOpen) this.closeOver(false); (document.activeElement as HTMLElement | null)?.blur?.(); this.onResume?.(); }
  private restart() { while (this.stack.length) this.closeOver(false); if (this.screen === 'results') this.again(); else this.onRestart?.(); }
  private back() {
    if (this.stack.length) { this.onSound?.('back'); if (this.top.dataset.n === 'pause') this.hidePause(); else this.closeOver(); return true; }
    if (this.screen === 'brief') { this.onSound?.('back'); this.showTitle(); return true; }
    return false;
  }

  // ---------------------------------------------------------------- results
  private rHead = new Txt(); private rTail = new Txt();
  private rStats = h('dl.stats');
  private rNext = new Txt();
  private rAgain = new Txt('Jump again');
  private againBtn = this.action('', () => this.again(), { first: true, key: 'R' });
  /** after a watched jump the obvious next thing is to fly it */
  private again() { if (this.watched && this.onBoard) { this.watch = false; goLandscape(); this.onBoard(this.site.id); } else this.onRestart?.(); }
  private buildResults() {
    this.againBtn.querySelector('span')!.append(this.rAgain.node);
    const next = () => { const i = this.sites.indexOf(this.site); return this.sites[(i + 1) % this.sites.length]!; };
    const nb = this.action('', () => { const n = next(); if (this.onNext) this.onNext(n.id); else this.showBriefing(n.id); });
    nb.querySelector('span')!.append(this.rNext.node);
    return this.screenEl('results', 'Results', h('div.res', null, h('header', null, h('h1.big', null, this.rHead.node), h('p.lead', null, this.rTail.node)),
      h('div.mid', null, this.trace.canvas, this.gallery.el), this.rStats,
      h('div.row', null, this.againBtn, this.action('Watch the replay', () => this.onReplay?.()), nb, this.link('All jumps', () => { this.onQuit?.(); this.showTitle(); }))));
  }
  private lastStats: JumpStats | null = null;
  private fresh = new Set<string>();
  showResults(id: SiteId, st: JumpStats) {
    this.site = this.sites.find((q) => q.id === id)!;
    const again = this.lastStats === st && this.screen !== 'results'; // back from the replay: same jump, not a new record
    this.lastStats = st;
    if (again) this.gallery.resume(); else this.gallery.begin();
    this.rAgain.set(this.watched ? 'Fly it yourself' : 'Jump again');
    if (!again) this.fresh.clear();
    if (!again && !this.watched) {
      const all = loadBests(), b = { ...all[id] }; this.fresh.clear();
      const first = !b.jumps, ok = st.landedOn !== 'water' && st.landedOn !== 'roof' && !this.letGo;
      const low = (k: 'distance' | 'sink', v: number) => { if (b[k] == null || v < b[k]!) { if (!first) this.fresh.add(k); b[k] = v; } };
      const high = (k: 'speed' | 'freefall', v: number) => { if (b[k] == null || v > b[k]!) { if (!first) this.fresh.add(k); b[k] = v; } };
      if (ok) { low('distance', st.distanceToTarget); low('sink', st.landingSink); }
      high('speed', st.maxFallRate); high('freefall', st.freefallTime);
      b.jumps = (b.jumps ?? 0) + 1; all[id] = b; saveBests(all);
    }
    const v = verdict(st); this.rHead.set(v.head); this.rTail.set(v.tail);
    const i = this.sites.indexOf(this.site); this.rNext.set(`Next: ${this.sites[(i + 1) % this.sites.length]!.name}`);
    this.fillStats();
    this.line.go({ alpha: 0 }, 0.6);
    this.go('results');
    this.trace.show(this.settings.units, this.L.u, !reducedMotion());
    this.scr.get('results')!.querySelector<HTMLElement>('[data-first]')?.focus({ preventScroll: true });
  }
  private fillStats() {
    const st = this.lastStats; if (!st) return;
    const u = this.settings.units, b = loadBests()[this.site.id] ?? {};
    const sp = (v: number) => `${Math.round(speed(v, u))} ${speedUnit(u)}`;
    const note = (k: 'distance' | 'speed' | 'freefall' | 'sink', f: (v: number) => string) => (this.fresh.has(k) ? 'Personal best' : (b.jumps ?? 0) > 1 && b[k] != null ? `Best ${f(b[k]!)}` : '');
    const rows: [string, string, string, boolean?][] = [
      ['From the target', distText(st.distanceToTarget, u), note('distance', (v) => distText(v, u)), this.fresh.has('distance')],
      ['Touchdown', softness(st), note('sink', (v) => `${v.toFixed(1)} m/s`), this.fresh.has('sink')],
      ['Top speed', sp(st.maxFallRate), note('speed', sp), this.fresh.has('speed')],
      ['Freefall', `${Math.round(st.freefallTime)} s`, note('freefall', (v) => `${Math.round(v)} s`), this.fresh.has('freefall')],
      ['Pulled at', altText(st.deployAltAGL, u, u === 'metric' ? 5 : 10), ''],
      ['Peak load', `${st.maxG.toFixed(1)} g`, ''],
      ['Under canopy', clock(st.canopyTime), ''],
    ];
    this.rStats.replaceChildren(...rows.map(([k, val, n, pb]) => h('div', null, h('dt', null, k), h('dd', null, h('b', null, val), n ? h('small', { class: pb ? 'pb' : null }, n) : null))));
  }

  // ================================================================ settings, keys, attribution
  private changed(k: keyof Settings) {
    const st = this.settings; saveSettings(st);
    if (k === 'units') this.applyUnits();
    this.onSettings?.(st, k);
  }
  private applyUnits() {
    this.line.units = this.settings.units; this.line.dirty = true; this.hud.units();
    if (this.screen === 'title') { this.leaderD = ''; this.select(this.site.id, true); }
    if (this.screen === 'brief') { this.fillBrief(); this.fillWinds(); }
    if (this.screen === 'loading') { this.lUnit.set(altUnit(this.settings.units)); this.placeFall(); }
    if (this.screen === 'results') { this.fillStats(); this.trace.show(this.settings.units, this.L.u, false); }
  }
  private fullscreen() { if (document.fullscreenElement) void document.exitFullscreen(); else void document.documentElement.requestFullscreen?.().catch(() => { /* refused by the browser: stay windowed */ }); }
  private hudWas: Settings['hud'] = 'full';
  private toggleHud() { const st = this.settings; if (st.hud !== 'off') { this.hudWas = st.hud; st.hud = 'off'; } else st.hud = this.hudWas; this.changed('hud'); }

  private key(e: KeyboardEvent) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key, st = this.settings, fly = this.screen === 'flight', menu = !fly || this.stack.length > 0;
    const eat = () => { e.preventDefault(); e.stopPropagation(); };
    if (menu) {
      const d = k === 'ArrowUp' ? 'up' : k === 'ArrowDown' ? 'down' : k === 'ArrowLeft' ? 'left' : k === 'ArrowRight' ? 'right' : null;
      if (d) {
        const a = document.activeElement as HTMLElement | null;
        if ((d === 'left' || d === 'right') && a?.dataset.axis === 'x') return;
        eat(); if (!this.turnPicture(d) && move(this.top, d)) this.onSound?.('move'); return;
      }
      if (this.top.dataset.n === 'photo' && (k === 's' || k === 'S') && !e.repeat) { eat(); this.gallery.save(); this.onSound?.('select'); return; }
      if (k === 'Escape') { if (!e.repeat && this.back()) eat(); return; }
      if (this.paused && (k === 'p' || k === 'P')) { eat(); this.hidePause(); return; }
    }
    if (this.opts.keys === false || e.repeat) return;
    const c = k.toLowerCase();
    if (c === 'f') { eat(); this.fullscreen(); }
    else if (c === 'm') { eat(); st.muted = !st.muted; this.changed('muted'); this.hud.toast(st.muted ? 'Sound off' : 'Sound on'); }
    else if (c === 'r' && (fly || this.screen === 'results') && !(this.stack.length && !this.paused)) { eat(); this.restart(); }
    else if (!menu) {
      if (this.hud.watching && STEERING.has(e.code)) { if (e.code === 'Space') eat(); this.takeOver(); } // Space only takes over; pulling comes with the next press
      else if (c === 'p' || k === 'Escape') { eat(); this.showPause(); }
      else if (c === 'c') { eat(); this.onCamera?.(); }
      else if (c === 'h') { eat(); this.toggleHud(); }
      else if (k === 'Tab') { eat(); st.units = st.units === 'metric' ? 'imperial' : 'metric'; this.changed('units'); this.hud.toast(st.units === 'metric' ? 'Metres, km/h' : 'Feet, mph'); }
    }
  }

  setMapAttribution(t: string | null) { this.attrOver = t; this.attribute(); }
  mapAttribution(id: SiteId): string { return this.credits?.mapAttribution?.[id] ?? this.sites.find((q) => q.id === id)?.credits.join('  ') ?? ''; }
  private attribute() { this.attr.set(this.screen === 'boot' ? '' : this.attrOver ?? this.mapAttribution(this.site.id)); }
  addPhoto(p: Photo) { this.gallery.add(p); }
  clearPhotos() { this.gallery.clear(); }

  dispose() { cancelAnimationFrame(this.raf); cancelAnimationFrame(this.lRaf); this.listeners.abort(); this.ro.disconnect(); this.bg.dispose(); this.gallery.clear(); this.el.remove(); }
}

/** keys that steer, by code: any of them takes a watched jump over */
const STEERING = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'ShiftLeft', 'ShiftRight', 'Space']);

const phoneIcon = () => s('svg.phone', { viewBox: '0 0 48 48', 'aria-hidden': 'true' }, s('rect', { x: 15, y: 7, width: 18, height: 34, rx: 3 }), s('path', { d: 'M22 37h4' })) as unknown as HTMLElement;

export function createUI(root: HTMLElement, sites: readonly SiteDef[], opts: UIOptions = {}): UI { return new UIImpl(root, [...sites], opts); }

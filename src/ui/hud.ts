// Everything drawn over the live flight. One path: the mission clock travels level along the top edge like the aircraft on
// jump run, reaches the exit corner at T-0, turns, and falls down the right edge as the altimeter.
import { clamp, damp, smoothstep } from '../engine/math.ts';
import { HARD_DECK_AGL } from '../sim/sim.ts';
import type { AircraftState, CallId, SimState } from '../sim/types.ts';
import type { SiteDef } from '../sites/types.ts';
import { Coach, intoWind, type Device } from './coach.ts';
import { callText, speaker, type CallText } from './copy.ts';
import { fitCanvas, h, Num, Txt, Vis } from './dom.ts';
import type { Layout } from './layout.ts';
import type { Line } from './line.ts';
import { alt, altText, altUnit, deg3, distText, group, point, speed, speedUnit, windAt, type HudLevel, type Settings, type Units } from './model.ts';
import { clock } from './trace.ts';

/** Decision altitude, metres AGL: below this the pull prompt and the altimeter turn red. */
const HARD_DECK = HARD_DECK_AGL;

export type { Device } from './coach.ts';

export class Hud {
  readonly el = h('div.hud');
  /** the filters; belongs under the line */
  readonly back = h('div.hud');
  private L!: Layout;
  private site!: SiteDef;
  private line: Line;
  private set: Settings;
  calls: CallText = {};
  get device() { return this.coach.device; }
  set device(d: Device) { this.coach.device = d; }
  replay = false;
  /** the autopilot flies; prompts and coaching stay out of the way */
  watching = false;
  onFlare: ((held: boolean) => void) | null = null;
  canFlare: () => boolean = () => false;
  private held = false;
  /** 0 the player flies the canopy … 1 it flies itself */
  assist = 0;
  get itself() { return this.assist > 0.5; }
  private auto = new Vis(h('p.auto', null, 'Flying itself. Steer to take over.'));
  private watch = new Vis(h('p.watch', null, h('span.caps', null, h('kbd', null, 'A'), h('kbd', null, 'D')), h('span', null, 'You are watching. Any steering key puts you in control.')));

  // graduated filters at the edges, like ND grads on a lens: they darken only where instruments sit
  private ndR = new Vis(h('div.nd.r'));
  private ndT = new Vis(h('div.nd.t'));
  private ndB = new Vis(h('div.nd.b'));
  private ndC = new Vis(h('div.nd.c'));
  private ndBa = 0;
  /** brightness of the picture behind the instruments, 0 … 1 as displayed; scales the filters */
  luma = 0.45;
  private lum = 0.45;

  // pre-jump
  private film = new Vis(h('div.film'));
  private barT = h('div.bar.t');
  private barB = h('div.bar.b');
  private run = h('canvas.run', { 'aria-hidden': 'true' });
  private runV = new Vis(this.run);
  private runEvents: { t: number; label: string; light?: string }[] = [];
  private runDrawn = NaN;
  private lamps = new Vis(h('div.lamps', { role: 'status' }));
  private lampTxt = new Txt();
  private card = new Vis(h('div.card'));
  private cardA = new Txt();
  private cardB = new Txt();
  private cardC = new Txt();

  // the rider: clock, then altimeter
  private rider = new Vis(h('div.rider'));
  private tick = new Vis(h('i.caret'));
  private clk = new Vis(h('div.clk'));
  private clkN = new Num((n) => (n > 0 ? `T\u2212${String(n).padStart(2, '0')}` : 'Exit'));
  private altB = new Vis(h('div.altb'));
  private altN = new Num(group);
  private altU = new Txt();
  private spdN = new Num(String);
  private spdU = new Txt();
  private second = new Vis(h('div.second'));

  // instruments
  private time = new Vis(h('div.time'));
  private timeN = new Num((n) => clock(n));
  private timeL = new Txt('Freefall');
  private head = new Vis(h('div.head'));
  private tape = new Vis(h('div.tape'));
  private headN = new Num((n) => `${deg3(n)}  ${point(n)}`);
  private scope = new Vis(h('div.scope'));
  private scopeC = h('canvas', { 'aria-hidden': 'true' });
  private reach = new Txt();
  private reachV = new Vis(h('p.reach'));
  private tgt = new Txt();
  private gs = new Num(String);
  private gsU = new Txt();
  private windT = new Txt();
  private marks = [new Vis(h('div.mark')), new Vis(h('div.mark.hard'))];
  private markT = [new Txt(), new Txt()];

  // prompt
  private prompt = new Vis(h('button.prompt', { type: 'button', tabindex: '-1' }));
  private pA = new Vis(h('i.rule.a'));
  private pB = new Vis(h('i.rule.b'));
  private pBand = h('i.band');
  private pWord = new Txt();
  private pSub = new Txt();
  private pKey = new Txt();

  private sub = new Vis(h('div.sub', { 'aria-live': 'polite' }));
  private subWho = new Txt();
  private subT = new Txt();
  private subUntil = 0;
  readonly coach = new Coach();
  private toastV = new Vis(h('div.toast', { role: 'status' }));
  private toastT = new Txt();
  private toastLeft = 0;

  // state
  private last: SimState | null = null;
  private now = 0;
  private bars = 1;
  private turn = 0;
  private headIdle = 0;
  private headRef = 0;
  private headA = 1;
  private pullA = 0;
  private flareA = 0;
  private flared = false;
  private zoomed = false;
  private scopeT = 0;
  private w: [number, number] = [0, 0];
  private stride = 1e9;
  private light: AircraftState['jumpLight'] = 'off';
  onPull: (() => void) | null = null;

  constructor(line: Line, settings: Settings) {
    this.line = line; this.set = settings;
    const lamp = (c: string) => h(`i.${c}` as 'i');
    this.lamps.el.append(h('span', null, lamp('r'), lamp('a'), lamp('g')), h('em', null, this.lampTxt.node));
    this.film.el.append(this.barT, this.barB);
    this.card.el.append(h('h2', null, h('span', null, this.cardA.node)), h('p.where', null, h('span', null, this.cardB.node)), h('p.what', null, h('span', null, this.cardC.node)));
    this.clk.el.append(this.clkN.node);
    this.second.el.append(h('b', null, this.spdN.node), h('small', null, this.spdU.node));
    this.altB.el.append(h('div.big', null, h('b', null, this.altN.node), h('small', null, this.altU.node)), this.second.el);
    this.rider.el.append(this.tick.el, this.clk.el, this.altB.el);
    this.time.el.append(h('b', null, this.timeN.node), h('small', null, this.timeL.node));
    for (let d = -180; d < 900; d += 10) {
      const n = ((d % 360) + 360) % 360, big = n % 30 === 0;
      const t = h(big ? 'i.big' as 'i' : 'i', { style: `--d:${d + 180}` });
      if (big) t.append(h('b', null, n % 90 === 0 ? 'NESW'[n / 90]! : String(n / 10)));
      this.tape.el.append(t);
    }
    this.head.el.append(h('div.win', null, this.tape.el), h('i.needle'), h('b', null, this.headN.node));
    this.reachV.el.append(this.reach.node);
    this.scope.el.append(this.scopeC, h('div.read', null, this.auto.el, this.reachV.el, h('p', null, this.tgt.node),
      h('p.gs', null, h('b', null, this.gs.node), h('small', null, this.gsU.node)), h('p', null, this.windT.node)));
    this.marks.forEach((m, i) => m.el.append(this.markT[i]!.node));
    this.prompt.el.append(this.pBand, this.pA.el, h('span.word', null, h('i.lamp'), h('b', null, this.pWord.node)), h('span.why', null, h('kbd', null, this.pKey.node), h('span', null, this.pSub.node)), this.pB.el);
    this.prompt.el.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      if (this.pullA > this.flareA) this.onPull?.();
      else if (this.canFlare()) { this.held = true; this.onFlare?.(true); this.prompt.el.setPointerCapture(e.pointerId); }
    });
    for (const t of ['pointerup', 'pointercancel'] as const) this.prompt.el.addEventListener(t, () => this.release());
    this.sub.el.append(h('p', null, h('small', null, this.subWho.node), h('span', null, this.subT.node)));
    this.toastV.el.append(this.toastT.node);
    this.back.append(this.ndR.el, this.ndT.el, this.ndB.el, this.ndC.el);
    this.el.append(this.film.el, this.run, this.lamps.el, this.card.el, ...this.marks.map((m) => m.el), this.rider.el, this.time.el, this.head.el, this.scope.el, this.prompt.el, this.sub.el, this.coach.v.el, this.watch.el, this.toastV.el);
    for (const v of [this.sub, this.toastV, this.prompt, this.scope, this.time, this.head, this.altB, this.lamps, this.second, ...this.marks]) v.opacity(0);
    this.prompt.el.style.pointerEvents = 'none';
  }

  resize(L: Layout) {
    this.L = L; this.runDrawn = NaN;
    this.run.style.width = L.W + 'px'; this.run.style.height = L.bar + 40 * L.u + 'px';
    this.units();
  }

  /** labels that depend on the unit setting */
  units() {
    const u = this.set.units;
    this.altU.set(altUnit(u)); this.spdU.set(speedUnit(u)); this.gsU.set(`${speedUnit(u)} over the ground`);
    this.altN.reset(); this.spdN.reset(); this.gs.reset();
    if (this.site) {
      this.markT[0]!.set(`Pull ${altText(this.site.deployAGL, u, u === 'metric' ? 50 : 100)}`);
      this.markT[1]!.set(`Not below ${altText(HARD_DECK, u, u === 'metric' ? 50 : 100)}`);
      this.cardC.set(`${altText(this.site.lzAlt + this.site.exitAGL, u, u === 'metric' ? 10 : 100)}   ${this.site.timeLabel.split(/\s/)[0]}`);
    }
  }

  begin(site: SiteDef, replay: boolean, watch: boolean) {
    this.site = site; this.replay = replay; this.watching = watch; this.assist = 0; this.release();
    const [a, ...b] = site.place.split(/,\s*/);
    this.cardA.set(a!); this.cardB.set([...b, site.country].join(', '));
    this.runEvents.length = 0; this.runDrawn = NaN;
    this.bars = 1; this.turn = 0; this.flared = false; this.zoomed = false; this.pullA = this.flareA = 0; this.light = 'off';
    this.subUntil = 0; this.sub.opacity(0); this.timeL.set('Freefall');
    this.card.on('in', false); this.card.on('out', false);
    this.coach.begin(); this.ndC.opacity(0);
    this.line.marks = [{ alt: site.deployAGL, label: '' }, { alt: HARD_DECK, label: '', red: true }];
    this.line.redBelow = HARD_DECK; this.line.fillTo = null; this.line.segments = [];
    this.line.cur.alpha = 0;
    this.line.go({ lo: site.lzAlt, hi: site.lzAlt + site.exitAGL, datum: site.lzAlt, alpha: 0, ticks: 1 }, 0.01);
    this.units();
  }

  say(who: string, text: string, seconds?: number) {
    this.subWho.set(who); this.subT.set(text);
    this.subUntil = this.now + (seconds ?? 1.6 + text.length * 0.055);
    if (this.set.subtitles) { this.sub.el.classList.remove('in'); void 0; requestAnimationFrame(() => this.sub.el.classList.add('in')); }
  }

  toast(text: string) { this.toastT.set(text); this.toastLeft = 1.8; }

  event(s: SimState) {
    for (let i = 0; i < s.events.length; i++) {
      const e = s.events[i]!;
      if (e.type === 'call') { this.say(speaker(s.site, e.id), callText(s.site, e.id, this.calls)); this.mark(s.t, e.id); }
      else if (e.type === 'door') this.runEvents.push({ t: s.t, label: this.ramp ? 'Ramp' : 'Door' }), (this.runDrawn = NaN);
      else if (e.type === 'light') { if (s.t < 0) this.runEvents.push({ t: s.t, label: '', light: e.light }); this.runDrawn = NaN; }
      else if (e.type === 'aad') this.say('AAD', 'Too low. The canopy was opened for you.', 4);
      else if (e.type === 'flare') this.flared = true;
    }
  }
  private get ramp() { return this.site.aircraft === 'c130'; }
  private mark(t: number, id: CallId) {
    const l = id === 'climb_out' ? (this.ramp ? 'To the edge' : 'Climb out') : id === 'spot_check' ? 'Spot' : null;
    if (l && t < 0) { this.runEvents.push({ t, label: l }); this.runDrawn = NaN; }
  }

  update(s: SimState, dt: number) {
    if (s.events.length) this.event(s);
    this.last = s; this.now += dt;
    const { L, set } = this, u = L.u, p = s.player, agl = Math.max(0, p.altimeter);
    const pre = s.phase === 'aircraft' || s.phase === 'menu';
    const fall = s.phase === 'exit' || s.phase === 'freefall';
    const fly = s.phase === 'canopy', done = s.phase === 'landed';
    const level: HudLevel = this.replay ? 'off' : set.hud;
    const show = level !== 'off', full = level === 'full';

    // ---- letterbox
    this.bars = damp(this.bars, pre || this.replay ? 1 : 0, pre ? 4 : 2.6, dt);
    const slide = Math.round((1 - this.bars) * (L.bar + 2));
    if (slide !== this.slide) { this.slide = slide; this.barT.style.transform = `translate3d(0,${-slide}px,0)`; this.barB.style.transform = `translate3d(0,${slide}px,0)`; }

    // ---- title card, T-28 … T-21
    this.card.on('in', pre && s.t > -28.5); this.card.on('out', !pre || s.t > -20.5);

    // ---- the path
    this.turn = pre ? 0 : Math.min(1, this.turn + dt / 0.9);
    const x0 = L.m + 190 * u, k = clamp((s.t + 30) / 30);
    if (pre) {
      this.rider.move(x0 + (L.x - x0) * k, L.top);
      this.clkN.set(Math.max(0, Math.ceil(-s.t - 1e-6)));
      const sec = Math.floor(s.t);
      if (sec !== this.runDrawn) { this.runDrawn = sec; this.drawRun(s.t, x0); }
    } else {
      const y = this.line.y(agl);
      this.rider.move(L.x, clamp(y, L.top, L.bottom));
    }
    this.rider.on('v', !pre);
    this.rider.opacity(show && !done ? 1 : 0);
    this.clk.opacity(pre ? 1 : 1 - smoothstep(0, 0.35, this.turn));
    this.altB.opacity(pre ? 0 : smoothstep(0.35, 0.9, this.turn));
    this.runV.opacity(show ? (pre ? smoothstep(-30, -28.6, s.t) : 1 - smoothstep(0, 0.7, this.turn)) : 0);
    this.line.cur.alpha = damp(this.line.cur.alpha, show && !done ? (pre ? 0 : 1) : 0, 3.5, dt);
    if (Math.abs(this.line.cur.alpha - this.lineA) > 0.012) { this.lineA = this.line.cur.alpha; this.line.dirty = true; }

    // ---- jump lights, above the exit corner
    this.lamps.opacity(show ? (pre ? smoothstep(-26, -25, s.t) : 1 - smoothstep(0, 0.5, this.turn)) : 0);
    if (s.aircraft.jumpLight !== this.light) {
      this.light = s.aircraft.jumpLight; this.lamps.el.dataset.l = this.light;
      this.lampTxt.set(this.light === 'red' ? 'Stand by' : this.light === 'amber' ? 'Get ready' : this.light === 'green' ? 'Go' : '');
    }

    // ---- altimeter
    if (!pre) {
      const a = alt(agl, set.units), q = a > 1000 && s.phase !== 'canopy' ? 10 : a > 200 ? 5 : 1;
      this.altN.set(Math.round(a / q) * q);
      this.spdN.set(Math.round(speed(Math.max(0, p.fallRate), set.units)));
      this.second.opacity(full && !fly ? 1 : 0);
      this.rider.on('crit', fall && agl < HARD_DECK);
      if ((fly || (s.phase === 'deploy' && s.phaseT > 2)) && !this.zoomed) {
        this.zoomed = true;
        this.line.marks = []; this.line.redBelow = 0;
        const hi = Math.max(300, Math.ceil((agl * 1.08) / 50) * 50);
        this.line.go({ hi: s.site.lzAlt + hi, ticks: 1 }, 1.8);
      }
    }
    for (let i = 0; i < 2; i++) {
      const a = i ? HARD_DECK : s.site.deployAGL, y = this.line.y(a);
      this.marks[i]!.move(L.x - 22 * u, y);
      this.marks[i]!.opacity(full && fall && !this.zoomed ? smoothstep(0.4, 1, this.turn) * smoothstep(64 * u, 130 * u, Math.abs(y - this.line.y(agl) - (y > this.line.y(agl) ? 26 * u : 0))) : 0);
    }

    // ---- time and heading
    const secs = fly || done ? s.stats.canopyTime || s.phaseT : Math.max(0, s.t);
    if (!pre) { this.timeN.set(Math.floor(secs)); this.timeL.set(fly ? 'Under canopy' : s.phase === 'deploy' ? 'Opening' : 'Freefall'); }
    this.time.opacity(full && !pre && !done ? this.turn * 0.92 : 0);
    if (Math.abs(((p.heading - this.headRef + 540) % 360) - 180) > 3) { this.headRef = p.heading; this.headIdle = 0; } else this.headIdle += dt;
    this.headA = damp(this.headA, this.headIdle > 3.5 ? 0.72 : 1, this.headIdle > 3.5 ? 1.2 : 8, dt);
    this.head.opacity(full && (fall || fly || s.phase === 'deploy') ? this.turn * this.headA : 0);
    if (full && !pre) { this.tape.move(-(((p.heading % 360) + 360) % 360 + 180) * 4 * u, 0); this.headN.set(Math.round(p.heading) % 360); }

    // ---- canopy
    this.scope.opacity(full && fly ? smoothstep(0.5, 2, s.phaseT) : 0);
    if (fly && full && (this.scopeT -= dt) <= 0) { this.scopeT = 0.066; this.drawScope(s); }

    this.updatePrompt(s, dt, fall, fly, Math.max(0, fall ? Math.min(p.altAGL, p.altimeter) : p.altAGL), show); // prompts care about real clearance

    // ---- filters
    this.lum = damp(this.lum, this.luma, 1.5, dt);
    const f = 0.3 + 0.7 * this.lum, prompting = Math.max(this.pullA, this.flareA) > 0.25;
    const talking = set.subtitles && this.now < this.subUntil && !prompting; // the prompt says it louder
    this.ndBa = damp(this.ndBa, talking || (pre && s.t > -28.5 && s.t < -20) ? 1 : 0, 4, dt);
    this.ndC.opacity(full && fly ? smoothstep(0.5, 2, s.phaseT) * f : 0);
    this.ndR.opacity(show && !pre && !done ? this.turn * f : 0);
    this.ndT.opacity(show && !done ? (pre ? 1 : full ? this.turn : 0) * f : 0);
    this.ndB.opacity(this.ndBa * f);

    // ---- words
    this.sub.opacity(talking ? 1 : 0);
    this.watch.opacity(this.watching && !done ? smoothstep(-29, -28, s.t) * 0.95 : 0);
    this.auto.on('in', this.itself && fly && !this.watching);
    this.coach.itself = this.itself; this.coach.offered = set.assist;
    if (show && !this.watching) this.coach.update(s, dt, agl, set.units, talking, prompting || this.toastLeft > 0); else this.coach.v.on('in', false);
    if (this.toastLeft > 0) { this.toastLeft -= dt; this.toastV.opacity(clamp(this.toastLeft * 3)); }
  }
  private slide = -1;
  private lineA = 0;

  /** the player has taken over from the autopilot */
  takeOver() { this.watching = false; this.coach.hands = true; }
  private release() { if (this.held) { this.held = false; this.onFlare?.(false); } }
  private updatePrompt(s: SimState, dt: number, fall: boolean, fly: boolean, agl: number, show: boolean) {
    const u = this.L.u, dep = s.site.deployAGL, hard = agl < HARD_DECK;
    const flareH = 1.4 + 1.2 * clamp(s.canopy.sink, 3, 8), wantPull = fall && !this.watching && !this.itself && agl < dep + 420 && (show || (hard && !this.replay));
    const brake = Math.min(s.canopy.brakeL, s.canopy.brakeR);
    if (brake > 0.55 && agl < 14) this.flared = true;
    const wantFlare = fly && !this.watching && !this.itself && agl < 46 && show && (!this.flared || this.held);
    this.pullA = damp(this.pullA, wantPull ? 1 : 0, wantPull ? 7 : 11, dt);
    this.flareA = damp(this.flareA, wantFlare ? 1 : 0, wantFlare ? 7 : 5, dt);
    const isPull = fall || this.pullA > this.flareA, a = Math.max(this.pullA, this.flareA);
    this.prompt.opacity(a < 0.01 ? 0 : a);
    if (a < 0.01) { if (this.stride) { this.stride = 0; this.prompt.el.style.pointerEvents = 'none'; } return; }
    const go = isPull ? agl <= dep : agl <= flareH;
    const c = isPull ? clamp((agl - dep) / 420) : clamp((agl - flareH) / 40);
    this.prompt.on('go', go); this.prompt.on('late', isPull && hard);
    const open = Math.max(42, 74 * u) + (s.phase === 'deploy' ? 76 : c * 60) * u;
    if (Math.abs(open - this.stride) > 0.2) { this.stride = open; this.pA.move(0, -open); this.pB.move(0, open); this.pBand.style.transform = `scaleY(${(open / 100).toFixed(3)})`; this.prompt.el.style.pointerEvents = isPull || (this.device === 'touch' && this.canFlare()) ? 'auto' : 'none'; }
    if (wantPull) {
      this.prompt.on('nokey', false);
      this.pWord.set(hard ? 'Pull now' : 'Pull');
      this.pSub.set(go ? 'opens the parachute' : `at ${altText(dep, this.set.units, this.set.units === 'metric' ? 50 : 100)}, when this turns green`);
      this.pKey.set(this.device === 'gamepad' ? 'A' : this.device === 'touch' ? 'Tap' : 'Space');
    } else if (wantFlare) {
      this.pWord.set('Flare'); this.pSub.set(go ? (this.device === 'touch' ? 'until you stand' : 'Hold it down until you stand') : 'Hands off, look ahead. Flare when this turns green'); this.prompt.on('nokey', !go); this.pKey.set(this.device === 'gamepad' ? 'A' : this.device === 'touch' ? (this.canFlare() ? 'Hold here' : 'Right thumb down') : 'Space');
    }
  }

  /** The jump-run line: one tick per second, spent seconds dim, with what happened written above it. Redrawn once a second. */
  private drawRun(t: number, x0: number) {
    const { L } = this, u = L.u, hh = L.bar + 40 * u;
    const g = fitCanvas(this.run, L.W, hh);
    g.clearRect(0, 0, L.W, hh);
    const y = L.top + 0.5, X = (q: number) => x0 + (L.x - x0) * clamp((q + 30) / 30), W = Math.max(1, u);
    g.lineWidth = W; g.strokeStyle = 'rgba(244,242,236,.9)'; g.beginPath(); g.moveTo(L.m, y); g.lineTo(L.x, y); g.stroke();
    for (let q = -30; q <= 0; q++) {
      const past = q <= t, big = q % 10 === 0;
      g.strokeStyle = `rgba(244,242,236,${past ? 0.35 : 0.9})`;
      g.beginPath(); g.moveTo(Math.round(X(q)) + 0.5, y); g.lineTo(Math.round(X(q)) + 0.5, y - (big ? 14 : 7) * u); g.stroke();
    }
    g.font = `${Math.max(12, 14 * u)}px B612, sans-serif`; g.textBaseline = 'alphabetic'; g.textAlign = 'center';
    for (const e of this.runEvents) {
      const x = X(e.t);
      if (e.light) { if (e.light === 'off') continue; g.fillStyle = e.light === 'green' ? '#3ee08f' : e.light === 'amber' ? '#ffb02e' : '#ff4a36'; g.beginPath(); g.arc(x, y, 4.5 * u, 0, 7); g.fill(); }
      else { g.fillStyle = 'rgba(244,242,236,.82)'; g.fillText(e.label, x, y - 24 * u); }
    }
  }

  /** Heading-up plan: the ring is every point the canopy can still glide to in this wind. */
  private drawScope(s: SimState) {
    const u = this.L.u, S = 230 * u, g = fitCanvas(this.scopeC, S, S), c = S / 2, p = s.player, un = this.set.units;
    if (this.scopeC.style.width !== S + 'px') this.scopeC.style.width = this.scopeC.style.height = S + 'px';
    const agl = Math.max(0, p.altimeter), sink = Math.max(3, s.canopy.sink || 5), air = Math.sqrt(Math.max(9, (s.canopy.airspeed || 12) ** 2 - sink * sink));
    const T = agl / sink, w = windAt(s.site, agl * 0.45, this.w);
    const R = air * T * 0.9 + 25, wx = w[0] * T, wz = w[1] * T;            // reach circle relative to the player; the flare floats another 25 m
    const tx = -p.pos[0], tz = -p.pos[2], dist = Math.hypot(tx, tz);
    const spare = R - Math.hypot(tx - wx, tz - wz), ok = spare > 0;
    const want = Math.max(dist * 1.15, Math.hypot(wx, wz) + R * 0.75, 30);
    this.span = this.span ? this.span + (want - this.span) * 0.08 : want;
    const k = (c - 12 * u) / this.span, a = (-p.heading * Math.PI) / 180, ca = Math.cos(a), sa = Math.sin(a);
    const X = (x: number, z: number) => c + (x * ca - z * sa) * k, Y = (x: number, z: number) => c + (x * sa + z * ca) * k;
    g.clearRect(0, 0, S, S);
    const paper = (o: number) => `rgba(244,242,236,${o})`, lw = Math.max(1, u);
    g.fillStyle = 'rgba(8,11,14,.34)'; g.beginPath(); g.arc(c, c, c - 1, 0, 7); g.fill();
    g.strokeStyle = paper(0.55); g.lineWidth = lw; g.beginPath(); g.arc(c, c, c - 1, 0, 7); g.stroke();
    g.save(); g.beginPath(); g.arc(c, c, c - 2, 0, 7); g.clip();
    g.fillStyle = paper(0.12); g.strokeStyle = paper(0.95); g.lineWidth = 1.5 * lw;
    g.beginPath(); g.arc(X(wx, wz), Y(wx, wz), Math.max(2, R * k), 0, 7); g.fill(); g.stroke();
    // target
    const X1 = X(tx, tz), Y1 = Y(tx, tz), col = ok ? '#3ee08f' : '#ff4a36';
    g.strokeStyle = col; g.fillStyle = col; g.lineWidth = 2 * lw;
    g.beginPath(); g.arc(X1, Y1, 7 * u, 0, 7); g.stroke(); g.beginPath(); g.arc(X1, Y1, 2.4 * u, 0, 7); g.fill();
    g.restore();
    // you
    g.fillStyle = '#f4f2ec'; g.beginPath(); g.moveTo(c, c - 11 * u); g.lineTo(c + 7 * u, c + 8 * u); g.lineTo(c, c + 4 * u); g.lineTo(c - 7 * u, c + 8 * u); g.fill();
    // wind: an arrow on the rim, pointing where the air is going
    const ws = Math.hypot(w[0], w[1]), face = agl < 300 ? intoWind(s) : null;
    if (ws > 0.3) {
      const dx = (w[0] * ca - w[1] * sa) / ws, dy = (w[0] * sa + w[1] * ca) / ws, r0 = c - 4 * u, r1 = c - 32 * u;
      g.strokeStyle = g.fillStyle = face != null && Math.abs(face) < 32 ? '#3ee08f' : '#f4f2ec'; g.lineWidth = (face == null ? 2 : 3) * lw;
      g.beginPath(); g.moveTo(c - dx * r0, c - dy * r0); g.lineTo(c - dx * r1, c - dy * r1); g.stroke();
      const e = 7 * u; g.beginPath(); g.moveTo(c - dx * (r1 - e), c - dy * (r1 - e)); g.lineTo(c - dx * r1 - dy * e * 0.7, c - dy * r1 + dx * e * 0.7); g.lineTo(c - dx * r1 + dy * e * 0.7, c - dy * r1 - dx * e * 0.7); g.fill();
    }
    const brg = ((Math.atan2(tx, -tz) * 180) / Math.PI + 360) % 360, rel = ((brg - p.heading + 540) % 360) - 180, ar = Math.abs(rel);
    const side = rel < 0 ? 'left' : 'right';
    const where = ar < 12 ? 'dead ahead' : ar < 60 ? `ahead, ${side}` : ar < 120 ? `to your ${side}` : ar < 165 ? `behind, ${side}` : 'behind you';
    this.reachV.on('no', !ok);
    this.reach.set(ok ? 'Target in reach' : `Short by ${distText(round(-spare), un)}`);
    this.tgt.set(`${distText(round(dist), un)} ${where}`);
    this.gs.set(Math.round(speed(p.groundSpeed, un)));
    const f = ((Math.atan2(-w[0], w[1]) * 180) / Math.PI + 360) % 360;
    this.windT.set(`Wind ${point(f)} ${Math.round(speed(ws, un))} ${speedUnit(un)}`);
  }
  private span = 0;
}

const round = (m: number) => (m > 100 ? Math.round(m / 10) * 10 : Math.round(m / 2) * 2);
export type { Units };

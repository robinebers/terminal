// One parachute from the container to the wing: decides what every part does for a given CanopyState and fills the cage and the line list.
// Everything here is relative to CanopyState.pos (the canopy origin) in world axes, so 32-bit floats are plenty.
import { clamp, lerp, noise1, smoothstep, v3, type Quat, type V3 } from '../../engine/math.ts';
import { rotate, unrotate } from '../../sim/fast.ts';
import { CANOPY_GEOMETRY as G } from '../../sim/geometry.ts';
import type { CanopyState, PlayerState } from '../../sim/types.ts';
import { Cloth, jerk } from './cloth.ts';
import { CAGE, LINE_ROWS, NC, NR, SKIN, deployCage, flightCage, groundCage, stabilisers, unfurl, type FlightParams } from './shape.ts';
import type { Scheme } from './schemes.ts';

export const SEG = 20, MAX_SEG = 128;
const RISER = 0.53, BRIDLE = 2.15, CHUTE_R = 0.36;
export type Anchors = { riserL?: V3; riserR?: V3; /** hand holding the pilot chute, while it is thrown */ throwHand?: V3; handL?: V3; handR?: V3 };
export type AttachName = 'toggleL' | 'toggleR' | 'riserFL' | 'riserFR' | 'riserRL' | 'riserRR' | 'slider' | 'pilotChute' | 'bag' | 'bridle';
export const ATTACH: AttachName[] = ['toggleL', 'toggleR', 'riserFL', 'riserFR', 'riserRL', 'riserRR', 'slider', 'pilotChute', 'bag', 'bridle'];

const lerp3 = (a: ArrayLike<number>, b: ArrayLike<number>, t: number): V3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const perp = (d: V3, hint: V3): V3 => { const p = v3.mad(hint, d, -v3.dot(hint, d)); const l = v3.len(p); return l > 1e-4 ? v3.scale(p, 1 / l) : v3.norm(v3.cross(d, Math.abs(d[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0])); };
const step01 = smoothstep;

export class Rig {
  cage = new Float32Array(CAGE.size * 4);
  segs = new Float32Array(MAX_SEG * SEG);
  nSeg = 0;
  origin: V3 = [0, 0, 0];
  /** parts to draw this frame */
  show = { wing: false, rig: false, bag: false, chute: false, slider: false };
  visible = false;
  /** history is meaningless: suppress motion vectors for one frame */
  reset = true;
  /** twist field: axis point, axis, angle, start height, end height */
  twist = { m: [0, 0, 0] as V3, u: [0, 1, 0] as V3, a: 0, h0: 0.95, h1: 4 };
  sagDir: V3 = [0, -1, 0];
  /** 0 = taut aerofoil, 1 = crumpled cloth: wrinkle strength in the shader */
  crumple = 0;
  inflated = 0;
  speed = 0;
  ground: [number, number, number] = [0, 0, -1e6];
  /** within reach of shadows from trees and buildings */ nearGround = false;
  anchors: Anchors = {};
  hero: boolean;
  cloth: Cloth | null = null;
  /** milliseconds spent in the cloth solver, last update */
  solveMs = 0;
  private flight = new Float32Array(CAGE.size * 4); private guide = new Float32Array(CAGE.size * 4);
  private lastT = NaN; private lastStage = ''; private tIn = 0; private tOpen = 0; private landT = 0; private tick = 0; private mix = 0; private lastO: V3 = [0, 0, 0];
  private back: V3 = [0, 1, 0]; private pump = 0; private pumpV = 0; private loadLP = 1; private rough = 0; private seed: number;
  private att: Record<AttachName, V3> = Object.fromEntries(ATTACH.map((k) => [k, [0, 0, 0]])) as unknown as Record<AttachName, V3>;
  private hasAtt = false;
  private reach = new Float32Array(40);
  private hgrid = new Float32Array(81); private hx = 0; private hz = 0;

  readonly index: number; readonly scheme: Scheme;
  constructor(index: number, scheme: Scheme) { this.index = index; this.scheme = scheme; this.hero = index === 0; this.seed = 100 + index * 37; if (this.hero) this.cloth = new Cloth(); }

  /** World position of a grip point for the current pose of its owner, or null while it does not exist. */
  attach(name: AttachName, p: PlayerState): V3 | null {
    if (!this.hasAtt) return null; const o: V3 = [0, 0, 0], a = this.att[name]; rotate(o, p.quat, a[0], a[1], a[2]); return v3.add(p.pos, o);
  }

  private seg(a: ArrayLike<number>, b: ArrayLike<number>, hw: number, sag: number, vib: number, col: ArrayLike<number>) {
    if (this.nSeg >= MAX_SEG) return; const o = this.nSeg++ * SEG, s = this.segs;
    s[o] = a[0]; s[o + 1] = a[1]; s[o + 2] = a[2]; s[o + 3] = hw; s[o + 4] = b[0]; s[o + 5] = b[1]; s[o + 6] = b[2]; s[o + 7] = sag;
    s[o + 16] = col[0]; s[o + 17] = col[1]; s[o + 18] = col[2]; s[o + 19] = vib;
  }

  private field(p: ArrayLike<number>, sign = 1): V3 {
    const T = this.twist; if (Math.abs(T.a) < 0.01) return [p[0], p[1], p[2]]; const r = v3.sub(p as V3, T.m), h = v3.dot(r, T.u);
    const a = sign * T.a * (1 - step01(T.h0, T.h1, h)); const x: V3 = v3.mad(r, T.u, -h), c = Math.cos(a), s = Math.sin(a), y = v3.cross(T.u, x);
    const pin = sign > 0 ? 1 - 0.94 * step01(1.3, 3.8, Math.abs(T.a)) * step01(T.h0, T.h0 + 0.35, h) * (1 - step01(T.h1 - 1.6, T.h1, h)) : 1;
    return v3.add(v3.add(T.m, v3.scale(T.u, h)), v3.scale(v3.add(v3.scale(x, c), v3.scale(y, s)), pin));
  }

  /** Tube with a rounded-rectangle section along `path`; `wide` gives the width direction per row. */
  private tube(off: number, path: V3[], wide: V3[], w: number, t: number) {
    const n = path.length, c = this.cage;
    for (let i = 0; i < n; i++) {
      const d = v3.norm(v3.sub(path[Math.min(n - 1, i + 1)], path[Math.max(0, i - 1)])); const x = perp(d, wide[Math.min(i, wide.length - 1)]), y = v3.cross(d, x);
      for (let k = 0; k < 8; k++) {
        // two points near each corner keep the faces flat
        const sx = k < 2 || k > 5 ? 1 : -1, near = (k === 0 || k === 7 || k === 3 || k === 4) ? 1 : 0.8, sy = k < 4 ? 1 : -1, q = near === 1 ? 0.45 : 1, o = (off + i * 8 + k) * 4;
        for (let a = 0; a < 3; a++) c[o + a] = path[i][a] + x[a] * sx * near * w * 0.5 + y[a] * sy * q * t * 0.5;
      }
    }
  }

  update(c: CanopyState, p: PlayerState, t: number, groundAt: (x: number, z: number) => number) {
    this.solveMs = 0; this.nearGround = p.altAGL < 250;
    // a canopy that is not on the end of its lines is a stale position (companions publish one for the first step of a deployment)
    if (c.stage === 'packed' || v3.dist(c.pos, p.pos) > 9 || !Number.isFinite(c.pos[0] + c.pos[1] + c.pos[2] + c.quat[3])) { this.visible = false; this.hasAtt = false; this.lastStage = 'packed'; this.lastT = t; this.reset = true; return; }
    const O = this.origin; let dt = t - this.lastT; const jump = v3.dist(c.pos, this.lastO);
    const order = ['packed', 'pilotchute', 'linestretch', 'inflating', 'open', 'landed'];
    const cold = !(dt >= -1e-4 && dt < 0.4) || jump > 12 + 90 * Math.max(dt, 0) || order.indexOf(c.stage) < order.indexOf(this.lastStage) || (this.lastStage === 'packed' && c.stage !== 'pilotchute');
    if (cold) {
      dt = 0; this.tIn = c.stage === 'inflating' ? Math.max(0, (c.inflation - 0.05) / 0.09) : 0; this.tOpen = c.stage === 'open' || c.stage === 'landed' ? 20 : 0; this.mix = c.stage === 'inflating' ? 1 : 0;
      this.pump = this.pumpV = this.rough = 0; this.loadLP = c.load; this.back = v3.norm(v3.add(p.relWind, [0, 0.01, 0]));
    }
    dt = clamp(dt, 0, 0.1); this.reset = cold || !this.visible; this.visible = true; this.nSeg = 0;
    const shift: V3 = cold ? [0, 0, 0] : v3.sub(c.pos, this.lastO); for (let i = 0; i < 3; i++) { O[i] = c.pos[i]; this.lastO[i] = c.pos[i]; }
    const entering = c.stage !== this.lastStage; this.lastStage = c.stage; this.lastT = t;
    if (entering && c.stage === 'inflating' && !cold) { this.tIn = 0; this.mix = 1; }
    if (entering && c.stage === 'open' && !cold) { this.tOpen = 0; }
    const flying = c.stage === 'inflating' || c.stage === 'open' || c.stage === 'landed', landed = c.stage === 'landed';
    if (c.stage === 'inflating') this.tIn += dt; if (c.stage === 'open' || landed) this.tOpen += dt; this.landT = landed ? this.landT + dt : 0;

    const q = c.quat, X: V3 = [0, 0, 0], Y: V3 = [0, 0, 0], Z: V3 = [0, 0, 0]; rotate(X, q, 1, 0, 0); rotate(Y, q, 0, 1, 0); rotate(Z, q, 0, 0, 1);
    const f = clamp(c.inflation), sd = this.seed, open = c.stage === 'open' || landed ? 1 : f;
    const body = (x: number, y: number, z: number): V3 => { const o: V3 = [0, 0, 0]; rotate(o, p.quat, x, y, z); return [p.pos[0] - O[0] + o[0], p.pos[1] - O[1] + o[1], p.pos[2] - O[2] + o[2]]; };
    const world = (w: V3 | undefined, fb: V3): V3 => (w && Number.isFinite(w[0]) ? v3.sub(w, O) : fb);
    const base = [world(this.anchors.riserL, body(-G.shoulderHalf, G.shoulderUp, 0.03)), world(this.anchors.riserR, body(G.shoulderHalf, G.shoulderUp, 0.03))];
    const M = v3.scale(v3.add(base[0], base[1]), 0.5), U = v3.norm(v3.scale(M, -1));
    const across: V3 = [0, 0, 0]; rotate(across, p.quat, 1, 0, 0);

    // airflow past the wing, smoothed
    const flow: V3 = flying && c.stage !== 'inflating' ? v3.norm(v3.add(v3.scale(Z, 1), v3.scale(Y, 0.22))) : v3.norm(v3.add(p.relWind, [0, 1e-3, 0]));
    const rb = 1 - Math.exp(-(flying ? 3.5 : 12) * dt); for (let i = 0; i < 3; i++) this.back[i] += (flow[i] - this.back[i]) * rb; this.back = v3.norm(this.back); this.speed = c.stage === 'inflating' || !flying ? p.airspeed : c.airspeed;

    // pressurisation: a lightly damped spring rings after the snap, load changes and gusts
    const dl = c.load - this.loadLP; this.loadLP += dl * (1 - Math.exp(-3 * dt)); this.rough += (clamp(Math.abs(dl) * 1.6 + (c.stage === 'open' && c.airspeed < 8 ? 0.6 : 0)) - this.rough) * (1 - Math.exp(-2.5 * dt));
    if (entering && c.stage === 'open' && !cold) this.pumpV += 1.5;
    for (let n = Math.ceil(dt / 0.01), h = n ? dt / n : 0; n > 0; n--) { this.pumpV += (-190 * this.pump - 5.5 * this.pumpV + dl * 9) * h; this.pump = clamp(this.pump + this.pumpV * h, -0.16, 0.16); }
    const close = (at: number) => (c.stage === 'open' || landed ? 1 - step01(at, at + 0.22, this.tOpen) - 0.13 * Math.exp(-Math.max(0, this.tOpen - at - 0.22) * 5) * Math.sin(Math.max(0, this.tOpen - at - 0.22) * 21) : 1);
    const lt = landed ? c.stageT : 0;
    const fp: FlightParams = { t, seed: sd, brakeL: c.brakeL, brakeR: c.brakeR, riser: c.frontRiser, pressure: clamp(c.load, 0.3, 2.5) * (1 + this.pump * 3) * (landed ? 1 - 0.8 * step01(0, 0.5, lt) : 1), rough: clamp(this.rough + 0.5 * Math.max(0, 0.6 - lt) * (landed ? 1 : 0)), endL: close(0.45 + 0.1 * (sd % 5)), endR: close(0.85), spread: this.pump * 0.3 + 0.012 * (c.load - 1), skew: 0.10 * (c.brakeR - c.brakeL) * -1 };

    this.show.wing = this.show.slider = flying; this.show.bag = this.show.chute = true; this.show.rig = c.stage !== 'pilotchute';
    this.inflated = landed ? 1 - step01(0.02, 0.45, lt) : f; this.crumple = landed ? step01(0.05, 0.6, lt) : 1 - step01(0.45, 1, f);
    const bolt = (o: Float32Array) => { for (let i = 0, n = SKIN * 2; i < n; i++) { const k = i * 4, x = o[k], y = o[k + 1], z = o[k + 2]; o[k] = X[0] * x + Y[0] * y + Z[0] * z; o[k + 1] = X[1] * x + Y[1] * y + Z[1] * z; o[k + 2] = X[2] * x + Y[2] * y + Z[2] * z; } };

    // ---- risers -------------------------------------------------------------------------------------------------------------
    const er = c.stage === 'linestretch' ? step01(0, 0.4, c.stageT) : 1, spread = step01(0.4, 1, open);
    const tops: V3[] = [];
    for (let k = 0; k < 4; k++) { // FL FR RL RR
      const side = k & 1 ? 1 : -1, rear = k > 1; const aim = v3.add(v3.add(v3.scale(X, side * lerp(0.25, 1.55, spread)), v3.scale(Z, rear ? 0.62 : -0.62)), v3.scale(Y, -0.3 * spread));
      let d = v3.norm(v3.sub(aim, base[k & 1])); if (landed) d = v3.norm(v3.add(v3.scale(d, 1 - 0.75 * step01(0.2, 0.9, lt)), [0, -0.55 * step01(0.3, 0.9, lt), 0]));
      const jit = c.stage === 'inflating' ? 0.02 * (1 - f) : 0.002; tops.push(v3.add(v3.mad(base[k & 1], d, RISER * er), [jit * noise1(t * 11, sd + k), 0, jit * noise1(t * 12, sd + k + 9)]));
    }
    // twist: the jumper has turned under the wing, lines wind up from the risers
    const T = this.twist; T.m = M; T.u = U; T.a = flying && !landed ? c.twist : 0; T.h0 = v3.dot(v3.sub(tops[0], M), U) + 0.02; T.h1 = T.h0 + lerp(1.4, 3.1, step01(0.5, 5, Math.abs(T.a)));
    if (Math.abs(T.a) > 1.2) { const k = step01(1.2, 3.5, Math.abs(T.a)); for (let i = 0; i < 4; i++) tops[i] = lerp3(tops[i], v3.mad(v3.mad(M, U, RISER * 0.97), v3.sub(tops[i], M), 0.12), k * 0.8); }
    const un = tops.map((x) => { const r = v3.sub(x, M), h = v3.dot(r, U), a = -T.a, w = v3.mad(r, U, -h); return v3.add(v3.mad(M, U, h), v3.add(v3.scale(w, Math.cos(a)), v3.scale(v3.cross(U, w), Math.sin(a)))); });

    // ---- slider -------------------------------------------------------------------------------------------------------------
    const sl = c.stage === 'inflating' ? jerk(c.slider, sd) : flying ? 1 : 0, stow = c.stage === 'open' ? step01(2.6, 4.4, this.tOpen) : landed ? 1 : 0;
    const L3 = (x: number, y: number, z: number): V3 => [X[0] * x + Y[0] * y + Z[0] * z, X[1] * x + Y[1] * y + Z[1] * z, X[2] * x + Y[2] * y + Z[2] * z];
    const grom: V3[] = []; for (let k = 0; k < 4; k++) { const top = L3((k & 1 ? 1 : -1) * 0.27, -0.17, k > 1 ? 0.27 : -0.19); grom.push(lerp3(lerp3(top, un[k], sl), base[k & 1], stow * 0.42)); }
    const gFlat = new Float32Array(12); grom.forEach((g, i) => gFlat.set(g, i * 3));

    // ---- wing ---------------------------------------------------------------------------------------------------------------
    if (flying) {
      const F = this.flight; flightCage(F, fp); bolt(F);
      // pilot chute pulls the crown a little
      const cloth = this.cloth, near = groundNear(this, landed || p.altAGL < 12, O, groundAt, p.pos[1] - 0.95 - O[1]), hAt = (x: number, z: number) => this.h(x, z);
      if (cloth) {
        if (cold && c.stage === 'inflating') { deployCage(this.cage, unfurl(f), sd, t); bolt(this.cage); cloth.seed(this.cage); }
        else if (entering && c.stage === 'inflating') { deployCage(this.cage, 0.05, sd, t); for (let i = 0; i < SKIN * 2; i++) { this.cage[i * 4] *= 0.5; this.cage[i * 4 + 1] = this.cage[i * 4 + 1] * 0.22; this.cage[i * 4 + 2] *= 0.4; } bolt(this.cage); cloth.seed(this.cage); }
        else if (entering && landed) { cloth.seed(this.flight); }
        if (landed) this.mix = 1; else if (c.stage === 'open') this.mix = Math.max(0, 1 - this.tOpen / 0.45);
        if (this.mix > 0) {
          const t0 = performance.now(), B = this.bridleTop(F), inf = c.stage === 'inflating';
          for (let r = 0; r < 10; r++) for (let k = 0; k < 4; k++) { const o = (SKIN + LINE_ROWS[k] * NC + r * 4) * 4, g = (r > 4 ? 1 : 0) + (k > 1 ? 2 : 0); const full = Math.hypot(F[o] - un[g][0], F[o + 1] - un[g][1], F[o + 2] - un[g][2]) * 1.012; this.reach[r * 4 + k] = landed ? 5.2 : Math.max(0.05, full - v3.dist(grom[g], un[g])); }
          const wind: V3 = landed ? v3.add(v3.scale(Z, 5 * (1 - step01(0, 0.4, lt))), [0.6 * noise1(t * 0.7, sd), 0, 0.6 * noise1(t * 0.6, sd + 1)]) : v3.scale(p.relWind, Math.min(p.airspeed, 60));
          // the opening is guided by the centre-first shape, loosely at first, and ends exactly in the flying one
          const near1 = step01(0.86, 1, f), lay = landed ? step01(0.3, 0.95, lt) : 0, guide = (inf && near1 < 1) || lay > 0 ? this.guide : F; if (lay > 0) { guide.set(F); const [ax, az] = spanDir(X); groundCage(guide, lay, ax, az, sd, t, hAt); } else if (guide !== F && (cold || entering || near1 > 0 || this.tick++ % (f < 0.45 ? 5 : 2) === 0)) { deployCage(guide, unfurl(f), sd, t); bolt(guide); if (near1 > 0) for (let i = 0; i < SKIN * 8; i++) guide[i] += (F[i] - guide[i]) * near1; }
          cloth.step(dt, { wind, f, pressure: landed ? lerp(0.35, 0.115, step01(0, 0.45, lt)) * (1 - 0.8 * step01(2.4, 4.2, this.landT)) * (1 + 0.25 * noise1(t * 0.5, sd + 5)) : lerp(0.25, 1, f), uneven: landed ? 0.5 * step01(0.1, 0.5, lt) : 0, gravity: 9.8, stack: landed ? step01(0.45, 0.85, lt) : 0, grip: landed ? 6 : 50, attract: landed ? lerp(9, 5, step01(0.1, 0.5, lt)) * (1 - 0.6 * step01(3.6, 6, this.landT)) : inf ? lerp(2.5, 70, step01(0.3, 1, f) ** 2) : 60, target: guide, grommet: landed ? Float32Array.from([...un[0], ...un[1], ...un[2], ...un[3]]) : gFlat, reach: this.reach, bridle: inf && f < 0.6 ? v3.mad(B, this.back, 1.2 * (1 - f)) : null, ground: near ? hAt : null, shift: landed ? shift : [0, 0, 0], t });
          if (landed) { const x = cloth.x, k = (6 * NC + 18) * 4, d = Math.hypot(x[k] - guide[k], x[k + 1] - guide[k + 1], x[k + 2] - guide[k + 2]); if (!(d < 6)) cloth.seed(guide); } // lost: start again from the shape it should have
          this.solveMs = performance.now() - t0;
        }
        const m = this.mix * this.mix * (3 - 2 * this.mix), n = SKIN * 8, w = this.cage, x = cloth.x; if (m <= 0) w.set(F.subarray(0, n)); else for (let i = 0; i < n; i++) w[i] = F[i] + (x[i] - F[i]) * m;
      } else if (c.stage === 'inflating') {
        deployCage(this.cage, unfurl(f), sd, t); const k = step01(-0.05, 0.3, this.tIn); if (k < 1) for (let i = 0; i < SKIN * 8; i++) this.cage[i] *= k; bolt(this.cage);
      } else {
        this.cage.set(F.subarray(0, SKIN * 8));
        if (landed) { const [ax, az] = spanDir(X); groundCage(this.cage, step01(0.12, 0.85, lt), ax, az, sd, t, hAt); }
      }
      const down = landed ? [0, -1, 0] : c.stage === 'inflating' ? this.back : [-Y[0], -Y[1], -Y[2]];
      stabilisers(this.cage, t, clamp(0.25 + this.rough + (1 - open)), landed ? step01(0.1, 0.6, lt) : 1 - step01(0.6, 1, open), down);
      if (near) { const w = this.cage; for (let i = CAGE.stabL; i < CAGE.stabR + 3 * NR; i++) w[i * 4 + 1] = Math.max(w[i * 4 + 1], this.h(w[i * 4], w[i * 4 + 2]) + 0.012); }
    }

    // ---- lines --------------------------------------------------------------------------------------------------------------
    this.sagDir = landed ? [0, -1, 0] : c.stage === 'open' ? v3.norm(v3.add(v3.scale(Z, 1), [0, -0.25, 0])) : v3.norm(v3.add(this.back, v3.scale(X, 0.5)));
    const col = this.scheme.line, w = this.cage, at = (i: number): V3 => [w[i * 4], w[i * 4 + 1], w[i * 4 + 2]];
    const tog: V3[] = [], ring: V3[] = [], rest: V3[] = [];
    if (c.stage === 'linestretch') {
      const s = c.stageT; if (er > 0.05) for (let i = 0; i < 20; i++) { const k = i & 3, r = i >> 2, wv = 1 - s; const b = v3.add(v3.scale(X, 0.03 * (r - 2)), v3.scale(Z, k > 1 ? 0.03 : -0.03)); this.seg(tops[k], b, 0.0011, (0.05 + 0.14 * noise1(i * 1.7 + t * 6, sd)) * wv + 0.004, 0.02 * wv + 0.003, col); }
    } else if (flying) {
      const slack = landed ? step01(0.02, 0.4, lt) : (1 - step01(0.5, 0.95, open)), sagL = (d: number, len: number) => (landed ? clamp(Math.sqrt(Math.max(0, len * len - d * d)) * 0.45, 0, 0.9) * slack : 0.004 + 0.05 * slack);
      const vib = 0.00025 + 0.0045 * slack + 0.0012 * this.rough; // blended lines have no motion vectors: a taut line may hum, not jump
      for (let r = 0; r < 10; r++) for (let g = 0; g < 2; g++) {
        const k = (r > 4 ? 1 : 0) + g * 2, a = at(SKIN + LINE_ROWS[g * 2] * NC + r * 4), b = at(SKIN + LINE_ROWS[g * 2 + 1] * NC + r * 4), G0 = grom[k], mid = lerp3(a, b, 0.5), d = v3.dist(mid, G0);
        const cas = g ? 1.0 : 0.85, below = landed ? false : d <= cas + 0.02, J = below ? G0 : lerp3(mid, G0, cas / Math.max(d, cas)), e = 0.0010;
        const off = v3.scale(across, 0.006 * (r % 5 - 2)), g1 = v3.add(G0, off), u1 = v3.add(un[k], off);
        this.seg(a, J, e * 0.9, sagL(v3.dist(a, J), cas) * 0.5, vib, col); this.seg(b, J, e * 0.9, sagL(v3.dist(b, J), cas) * 0.5, vib, col);
        if (stow > 0.02 || landed) this.seg(J, u1, e, sagL(v3.dist(J, u1), 3.1), vib * 1.4, col); else { if (!below) this.seg(J, g1, e, sagL(d - cas, d), vib * 1.4, col); this.seg(g1, u1, e, sagL(v3.dist(g1, u1), 3.2), vib * 1.4, col); }
      }
      // steering lines: four to the tail of each half, through the rear grommet and the guide ring to the toggle
      const freeT = c.stage === 'open' ? step01(0.25, 1.1, this.tOpen) : landed ? 1 : 0;
      for (let s = 0; s < 2; s++) {
        const k = 2 + s, sg = s ? 1 : -1, br = s ? c.brakeR : c.brakeL, taut = step01(0.02, 0.3, br), rg = lerp3(base[s], tops[k], 0.66), dirB = v3.norm(v3.sub(base[s], tops[k])); ring.push(rg);
        const fwd: V3 = [0, 0, 0]; rotate(fwd, p.quat, 0, 0, -1); const held = s ? this.anchors.handR : this.anchors.handL;
        const free = v3.add(v3.mad(v3.mad(rg, across, sg * (0.05 + 0.09 * br)), fwd, 0.05 + 0.08 * br), v3.scale(U, -(0.05 + 0.6 * br)));
        const stowed = v3.mad(rg, dirB, 0.03), tg = held && freeT > 0.5 ? v3.sub(held, O) : lerp3(stowed, free, freeT); tog.push(tg);
        rest.push(lerp3(stowed, v3.mad(v3.mad(v3.mad(rg, across, sg * 0.05), fwd, 0.05), U, -0.05), freeT)); // where a toggle waits at its ring. The hands start from here and never from `tg`: that one is in the hand already, and a hand that follows itself drifts
        const uw = (x: V3): V3 => { const r = v3.sub(x, M), h = v3.dot(r, U), a = -T.a, ww = v3.mad(r, U, -h); return v3.add(v3.mad(M, U, h), v3.add(v3.scale(ww, Math.cos(a)), v3.scale(v3.cross(U, ww), Math.sin(a)))); };
        const te = [6, 7, 8, 9].map((r) => at(SKIN + 12 * NC + (s ? r * 4 : 36 - r * 4))), mid = v3.scale(v3.add(v3.add(te[0], te[1]), v3.add(te[2], te[3])), 0.25), d = v3.dist(mid, grom[k]);
        const J = lerp3(mid, grom[k], Math.min(0.96, 1.7 / Math.max(d, 1.7))), bow = landed ? 0.3 * slack : lerp(0.13, 0.008, taut);
        for (const e of te) this.seg(e, J, 0.0009, bow * 0.8, vib * 2, col); this.seg(J, stow > 0.02 || landed ? un[k] : grom[k], 0.0012, bow, vib * 2, col); if (!(stow > 0.02 || landed)) this.seg(grom[k], un[k], 0.0012, 0.01, vib, col);
        this.seg(un[k], uw(rg), 0.0012, 0.004, 0.001, col); this.seg(uw(rg), uw(tg), 0.0012, lerp(0.02, 0.002, taut), 0.001, col);
      }
    }

    // ---- slider cloth, risers, links, toggles ---------------------------------------------------------------------------------
    if (flying) {
      const Gt = grom.map((g) => this.field(g)), wd = (v3.dist(Gt[0], Gt[1]) + v3.dist(Gt[2], Gt[3])) / 2, dp = (v3.dist(Gt[0], Gt[2]) + v3.dist(Gt[1], Gt[3])) / 2;
      const slx = Math.sqrt(Math.max(0, 0.36 - wd * wd)), slz = Math.sqrt(Math.max(0, 0.27 - dp * dp)), limp = Math.max(stow, landed ? 1 : 0), bdir = v3.norm(v3.add(v3.scale(this.back, 1), v3.scale(U, lerp(0.5, 0.05, sl)))), amp = (0.42 * slx + 0.22 * slz + 0.05) * (1 - 0.45 * limp), fl = (0.012 + 0.03 * sl * (1 - limp)) * step01(2, 14, this.speed);
      for (let i = 0; i < 7; i++) for (let j = 0; j < 7; j++) {
        const a = j / 6, b = i / 6, e = lerp3(lerp3(Gt[0], Gt[1], a), lerp3(Gt[2], Gt[3], a), b), bu = (1 - (2 * a - 1) ** 2) * 0.75 + (1 - (2 * b - 1) ** 2) * 0.35 * (0.2 + 0.8 * 4 * a * (1 - a)), o = (CAGE.slider + i * 7 + j) * 4;
        const k = amp * bu + fl * bu * (Math.sin(t * 38 - b * 7 + a * 3) + 0.6 * Math.sin(t * 61 + a * 9 - b * 4)), cr = 0.02 * limp * noise1(a * 5 + b * 7, sd + 4); for (let n = 0; n < 3; n++) this.cage[o + n] = e[n] + bdir[n] * (k + cr) - (n === 1 ? 0.1 * limp * bu : 0);
      }
    }
    if (this.show.rig) {
      for (let k = 0; k < 4; k++) {
        const s = k & 1, b = v3.mad(base[s], p.quat ? this.zAxis(p.quat) : Z, k > 1 ? 0.012 : -0.012), path: V3[] = []; for (let i = 0; i < 7; i++) path.push(v3.mad(lerp3(b, tops[k], i / 6), Y, 0)); this.tube(CAGE.riser + k * 56, path, [across, across, across, across, across, across, across], 0.0255, 0.0034);
        const d = v3.norm(v3.sub(tops[k], b)); this.tube(CAGE.link + k * 32, [-0.018, -0.004, 0.012, 0.024].map((h) => v3.mad(tops[k], d, h)), [across], 0.021, 0.0095);
      }
      for (let s = 0; s < 2; s++) {
        const tg = tog[s] ?? lerp3(base[s], tops[2 + s], 0.6), rg = ring[s] ?? tops[2 + s], d = v3.norm(v3.add(v3.sub(tg, rg), v3.scale(U, -0.12))), side = perp(d, across), n = v3.cross(d, side);
        const loop: [number, number][] = [[0, 0], [0.028, 0.035], [0.04, 0.085], [0, 0.135], [-0.04, 0.085], [-0.028, 0.035], [0, 0.004]]; this.tube(CAGE.toggle + s * 56, loop.map(([x, y]) => v3.mad(v3.mad(v3.mad(tg, d, y - 0.03), side, x), n, 0.004 * (x > 0 ? 1 : -1))), [n], 0.022, 0.0045);
      }
    }

    // ---- pilot chute, bridle, bag -------------------------------------------------------------------------------------------
    const B = this.back, K = body(0, 0.22, 0.2); let bag: V3 = [0, 0, 0], pc: V3, puff = 1, bagFull = 1, from: V3 = bag, bsag = 0.02, axis: V3 = B;
    const sway = (k: number): V3 => [0.09 * k * noise1(t * 2.1, sd + 21), 0.09 * k * noise1(t * 1.8, sd + 22), 0.09 * k * noise1(t * 2.4, sd + 23)];
    if (c.stage === 'pilotchute') {
      const s = c.stageT, H = world(this.anchors.throwHand, lerp3(body(0.17, 0.08, 0.06), body(0.78, 0.2, -0.02), step01(0.2, 0.5, s))), e = step01(0.5, 0.76, s), lift = clamp((s - 0.76) / 0.24) ** 1.5;
      bag = lerp3(K, [0, 0, 0], lift); pc = lerp3(H, v3.add(v3.mad(bag, B, BRIDLE), sway(1.5)), e); puff = 0.12 + 0.88 * step01(0.56, 0.76, s); bsag = 0.4 * (1 - e) + 0.03; from = bag; this.show.bag = lift > 0; axis = e < 1 ? v3.norm(v3.add(v3.scale(B, 0.4 + e), v3.scale(v3.sub(pc, K), 0.4))) : B;
    } else if (c.stage === 'linestretch') { pc = v3.add(v3.scale(B, BRIDLE), sway(1.2)); axis = v3.norm(pc); }
    else {
      from = this.bridleTop(this.cage); const pull = 1 - step01(0.45, 0.85, open); puff = Math.max(0.1, pull); bagFull = 0.25;
      const dir = v3.norm(v3.add(landed ? lerp3(B, [B[0] * 0.8, -0.1, B[2] * 0.8], step01(0, 0.5, lt)) : B, v3.scale(sway(1 + 2 * (1 - pull)), 0.9)));
      pc = v3.mad(from, dir, BRIDLE * step01(-0.4, 0.15, c.stage === 'inflating' ? this.tIn : 1)); axis = v3.norm(v3.add(dir, sway(2)));
      if (landed) pc[1] = Math.max(pc[1], this.h(pc[0], pc[2]) + 0.09); bag = v3.add(lerp3(from, pc, 0.72), landed ? [0, 0, 0] : [0, -0.02, 0]); if (landed) bag[1] = Math.max(bag[1], this.h(bag[0], bag[2]) + 0.04); bsag = 0.05 * (1 - pull) + 0.01;
    }
    const wv = 0.03 + 0.05 * (1 - puff); let prev = from; for (let i = 1; i <= 5; i++) { const a = i / 5, n = v3.add(lerp3(from, pc, a), v3.scale([noise1(t * 7 - i, sd + 31), noise1(t * 6 - i, sd + 32), noise1(t * 8 - i, sd + 33)], i < 5 ? wv : 0)); this.seg(prev, n, 0.0075, bsag, 0.004, [0.03, 0.03, 0.034]); prev = n; }
    this.chuteCage(pc, axis, puff, t); this.bagCage(bag, landed ? [B[0], 0.05, B[2]] : axis, bagFull, landed || flying);

    // ---- grips, in the owner's frame so they stay glued between updates ----------------------------------------------------------
    const mid = (k: number) => lerp3(base[k & 1], tops[k], 0.72); const save = (n: AttachName, x: V3) => { const r = v3.sub(v3.add(x, O), p.pos); unrotate(this.att[n], p.quat, r[0], r[1], r[2]); };
    save('toggleL', rest[0] ?? mid(2)); save('toggleR', rest[1] ?? mid(3)); save('riserFL', mid(0)); save('riserFR', mid(1)); save('riserRL', mid(2)); save('riserRR', mid(3)); save('slider', v3.scale(v3.add(v3.add(grom[0], grom[1]), v3.add(grom[2], grom[3])), 0.25)); save('pilotChute', pc); save('bag', bag); save('bridle', from); this.hasAtt = true;
    // plane under the wing, for line vertices
    if (landed) { const g = this.h(0, 0); this.ground = [(this.h(2, 0) - this.h(-2, 0)) / 4, (this.h(0, 2) - this.h(0, -2)) / 4, g]; } else this.ground = [0, 0, -1e6];
    // never upload garbage
    for (let i = 0; i < w.length; i++) if (!(Math.abs(w[i]) < 60)) w[i] = 0;
  }

  private zAxis(q: Quat): V3 { const o: V3 = [0, 0, 0]; rotate(o, q, 0, 0, 1); return o; }
  private bridleTop(c: Float32Array): V3 { const i = (5 * NC + 18) * 4; return [c[i], c[i + 1], c[i + 2]]; }

  private chuteCage(o: V3, up: V3, puff: number, t: number) {
    const d = v3.norm(up), x = perp(d, [0.3, 0.1, 0.9]), y = v3.cross(d, x), c = this.cage, k = puff, sd = this.seed;
    // rows: crown … skirt (nylon), then mesh down to the bridle
    const R = [0.02, 0.5, 0.86, 1, 0.8, 0.4, 0.03], H = [0.3, 0.27, 0.17, 0.02, -0.08, -0.17, -0.24];
    for (let i = 0; i < 7; i++) for (let j = 0; j < 12; j++) {
      const a = (j / 12) * Math.PI * 2, fold = 1 + (1 - k) * 0.75 * noise1(j * 1.9 + t * 1.2, sd + 60 + i) + k * 0.05 * Math.cos(a * 6), r = CHUTE_R * R[i] * lerp(0.24, 1, k) * fold, h = H[i] * lerp(1.15, 1, k) + (1 - k) * 0.05 * noise1(j * 2.3 + t * 5, sd + 70 + i), q = (CAGE.chute + i * 12 + j) * 4;
      const pump = k * 0.02 * Math.sin(t * 27 + i) * R[i]; for (let n = 0; n < 3; n++) c[q + n] = o[n] + x[n] * Math.cos(a) * (r + pump) + y[n] * Math.sin(a) * (r - pump) + d[n] * (h + 0.24);
    }
  }
  private bagCage(o: V3, up: V3, full: number, empty: boolean) {
    const d = v3.norm(up), x = perp(d, [0.8, 0.1, 0.4]), y = v3.cross(d, x), c = this.cage;
    for (let i = 0; i < 5; i++) for (let j = 0; j < 12; j++) {
      const a = (j / 12) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a), e = 0.55, h = [-1, -0.92, 0, 0.92, 1][i], cap = i === 0 || i === 4 ? 0.05 : i === 2 ? 1.04 : 0.93, q = (CAGE.bag + i * 12 + j) * 4;
      const sx = Math.sign(ca) * Math.abs(ca) ** e * 0.19 * cap * (empty ? 0.6 : 1), sy = Math.sign(sa) * Math.abs(sa) ** e * 0.08 * cap * full + (empty ? 0.02 * noise1(j + i * 2, this.seed) : 0); for (let n = 0; n < 3; n++) c[q + n] = o[n] + x[n] * sx + y[n] * sy + d[n] * h * (empty ? 0.1 : 0.13);
    }
  }

  /** bilinear ground height relative to the origin, from a 9 × 9 grid around the wing */
  h(x: number, z: number) {
    const u = clamp((x + 8) / 2, 0, 7.999), v = clamp((z + 8) / 2, 0, 7.999), i = u | 0, j = v | 0, a = u - i, b = v - j, g = this.hgrid, k = j * 9 + i;
    return (g[k] * (1 - a) + g[k + 1] * a) * (1 - b) + (g[k + 9] * (1 - a) + g[k + 10] * a) * b;
  }
  grid(O: V3, groundAt: (x: number, z: number) => number, feet: number) { for (let j = 0; j < 9; j++) for (let i = 0; i < 9; i++) { const y = groundAt(O[0] - 8 + i * 2, O[2] - 8 + j * 2) - O[1]; this.hgrid[j * 9 + i] = clamp(Number.isFinite(y) ? y : feet, feet - 3.5, feet + 3.5); // cliffs and missing data must not fling the cloth away
      } }
}

function groundNear(r: Rig, on: boolean, O: V3, g: (x: number, z: number) => number, feet: number) { if (on) r.grid(O, g, feet); return on; }

/** horizontal span axis of the wing */
function spanDir(X: V3): [number, number] { const l = Math.hypot(X[0], X[2]); return l > 1e-3 ? [X[0] / l, X[2] / l] : [1, 0]; }

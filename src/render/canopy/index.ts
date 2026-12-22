// CanopyModule: draws the parachutes of the player and up to three companions from SimState alone.
//   const canopies = new CanopyModule(() => sim.state); e.add(canopies);
//   canopies.setAnchors(0, { riserL, riserR, handL, handR, throwHand })   world positions from the cast module, all optional
//   canopies.getAttach('toggleL')                                          world position for the hands, null while packed
import type { Engine, EngineModule, FrameInfo, ShadowView } from '../../engine/engine.ts';
import { buffer, computePipeline, group, layout } from '../../engine/gpu.ts';
import { v3, type V3 } from '../../engine/math.ts';
import type { SimState } from '../../sim/types.ts';
import { MAX_SEG, Rig, SEG, type Anchors, type AttachName } from './rig.ts';
import { SCHEMES } from './schemes.ts';
import { CAGE, NC, NR, STATION, chordAt } from './shape.ts';
import { CanopyU, FABRIC_CODE, FABRIC_SHADOW, K, LINES_CODE, LINES_SHADOW, LINE_VERTS, REFINE } from './wgsl.ts';

export type { Anchors, AttachName } from './rig.ts';
export { SCHEMES } from './schemes.ts';

type Part = 'wing' | 'ribs' | 'slider' | 'chute' | 'bag' | 'rig';
interface Lod { fine: GPUBuffer; index: GPUBuffer; count: number; parts: Record<Part, [number, number]> }
interface Slot { rig: Rig; ubo: GPUBuffer; cage: GPUBuffer; segs: GPUBuffer; verts: GPUBuffer; prevSegs: Float32Array; prevN: number; refine: GPUBindGroup[]; obj: GPUBindGroup[]; lod: number; prevO: V3; twist: number[]; seen: boolean; t: number }

const PATCHES: [number, number, number, number, number, number][] = [ // base, columns, rows, mode, wrap, flip
  [CAGE.top, CAGE.bot, NR, 0, 0, 0], [CAGE.bot, CAGE.top, NR, 0, 0, 1], [CAGE.top, CAGE.bot, NR, 1, 0, 1], [CAGE.stabL, NR, 3, 2, 0, 0], [CAGE.stabR, NR, 3, 2, 0, 1], [CAGE.slider, 7, 7, 2, 0, 0], [CAGE.chute, 12, 7, 2, 1, 0], [CAGE.bag, 12, 5, 2, 1, 1],
  ...[0, 1, 2, 3].map((k): [number, number, number, number, number, number] => [CAGE.riser + k * 56, 8, 7, 2, 1, 1]), ...[0, 1].map((k): [number, number, number, number, number, number] => [CAGE.toggle + k * 56, 8, 7, 2, 1, 1]), ...[0, 1, 2, 3].map((k): [number, number, number, number, number, number] => [CAGE.link + k * 32, 8, 4, 2, 1, 1]),
];

/** Fine vertices and triangles. Everything is a grid; panels do not share vertices, so seams stay creased. */
function tessellate(e: Engine, q: { panel: number; chord: number; rib: number; small: number }): Lod {
  const V: number[] = [], I: number[] = []; const parts = {} as Record<Part, [number, number]>; let mark = 0; const close = (p: Part) => { parts[p] = [mark, I.length - mark]; mark = I.length; };
  const chordF = (r: number) => { const i = Math.min(NR - 2, Math.floor(r)), t = r - i; return STATION[i] + (STATION[i + 1] - STATION[i]) * t; };
  const grid = (w: number, h: number, flip: boolean, f: (a: number, b: number) => number[]) => { const o = V.length / 8; for (let j = 0; j <= h; j++) for (let i = 0; i <= w; i++) V.push(...f(i / w, j / h)); for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) { const a = o + j * (w + 1) + i, b = a + 1, c = a + w + 1, d = c + 1; if (flip) I.push(a, b, c, b, d, c); else I.push(a, c, b, b, c, d); } };
  for (let s = 0; s < 2; s++) for (let k = 0; k < 18; k++) grid(q.panel, q.chord, s === 1, (a, b) => { const cu = 2 * (k + a), r = b * (NR - 1), S = cu / 18 - 1; return [cu, r, s, k, 0, chordF(r), s ? K.BOT : K.TOP, chordAt(S)]; });
  for (let s = 0; s < 2; s++) grid(q.chord, 3, s === 1, (a, b) => [a * (NR - 1), b * 2, 3 + s, 0, 0, chordF(a * (NR - 1)), K.STAB, 1]); close('wing');
  for (let k = 0; k <= 18; k++) grid(q.chord, q.rib, true, (a, b) => { const r = a * (NR - 1); return [k * 2, r, 2, b, 0, chordF(r), K.RIB, 1]; }); close('ribs');
  const small = (p: number, w: number, h: number, kind: number, su: number, sv: number) => { const P = PATCHES[p], W = P[4] ? P[1] : P[1] - 1, m = q.small; grid(Math.max(3, Math.round(w * su * m)), Math.max(2, Math.round(h * sv * m)), !!P[5], (a, b) => [P[4] && a >= 1 ? 0 : a * W, b * (P[2] - 1), p, 0, 0, b, kind, 1]); };
  small(5, 7, 7, K.SLIDER, 3, 3); close('slider'); small(6, 12, 7, K.CHUTE, 3, 3); close('chute'); small(7, 12, 5, K.BAG, 2, 2); close('bag');
  for (let k = 0; k < 4; k++) small(8 + k, 8, 7, K.RISER, 2, 2); for (let k = 0; k < 2; k++) small(12 + k, 8, 7, K.TOGGLE, 2, 3); for (let k = 0; k < 4; k++) small(14 + k, 8, 4, K.LINK, 2, 2); close('rig');
  return { fine: buffer(e.gpu, 'canopy fine', new Float32Array(V), GPUBufferUsage.STORAGE), index: buffer(e.gpu, 'canopy index', new Uint32Array(I), GPUBufferUsage.INDEX), count: V.length / 8, parts };
}

export class CanopyModule implements EngineModule {
  name = 'canopy';
  /** draw at full detail below this distance, metres */ lodDistance = 45;
  /** CPU milliseconds of the last update */ cpuMs = 0; solveMs = 0;
  readonly rigs = SCHEMES.map((s, i) => new Rig(i, s));
  private lods: Lod[] = []; private slots: Slot[] = []; private refine!: GPUComputePipeline; private pipes!: Record<'fabric' | 'ribs' | 'lines' | 'fabricS' | 'linesS', GPURenderPipeline>;
  private prevCam: V3 = [0, 0, 0]; private solvedAt = NaN; private ground: (x: number, z: number) => number = () => this.state().player.groundAlt; private last = NaN; private solvedRef: unknown = null;
  constructor(private state: () => SimState) {}

  async init(e: Engine) {
    const { gpu } = e; this.ground = (x, z) => e.groundAt(x, z); this.lods = [tessellate(e, { panel: 6, chord: 27, rib: 2, small: 0.8 }), tessellate(e, { panel: 2, chord: 12, rib: 1, small: 0.5 })];
    const cL = layout(gpu, 'canopy refine', [{ uniform: 'c' }, { storage: 'c' }, { storage: 'c' }, { storage: 'c' }, { rwstorage: 'c' }]), oL = layout(gpu, 'canopy', [{ uniform: 'vf' }, { storage: 'v' }, { storage: 'v' }, { storage: 'v' }]);
    const patches = buffer(gpu, 'canopy patches', new Uint32Array(PATCHES.flatMap(([a, b, c, m, w, f]) => [a, b, c, m | (w << 4) | (f << 5)])), GPUBufferUsage.STORAGE); const most = Math.max(...this.lods.map((l) => l.count));
    this.slots = this.rigs.map((rig, i): Slot => {
      const ubo = buffer(gpu, 'canopy ' + i, CanopyU.size, GPUBufferUsage.UNIFORM), cage = buffer(gpu, 'canopy cage', CAGE.size * 16, GPUBufferUsage.STORAGE), segs = buffer(gpu, 'canopy lines', MAX_SEG * SEG * 4, GPUBufferUsage.STORAGE), verts = buffer(gpu, 'canopy vertices', most * 64, GPUBufferUsage.STORAGE);
      return { rig, ubo, cage, segs, verts, prevSegs: new Float32Array(MAX_SEG * SEG), prevN: 0, refine: this.lods.map((l) => group(gpu, 'canopy refine', cL, [ubo, cage, l.fine, patches, verts])), obj: this.lods.map((l) => group(gpu, 'canopy', oL, [ubo, verts, l.fine, segs])), lod: 0, prevO: [0, 0, 0], twist: new Array(12).fill(0), seen: false, t: 0 };
    });
    const g = { layouts: [oL, e.layouts.light], cull: 'none' as const, code: FABRIC_CODE }, s = { layouts: [oL], cull: 'none' as const, fs: 'fs' };
    const [refine, fabric, ribs, lines, fabricS, linesS] = await Promise.all([computePipeline(gpu, 'canopy refine', [cL], REFINE), e.gbufferPipeline({ ...g, label: 'canopy fabric' }), e.gbufferPipeline({ ...g, label: 'canopy ribs', fs: 'fsRib' }), e.forwardPipeline({ label: 'canopy lines', layouts: [oL], cull: 'none', code: LINES_CODE, velocity: true }), e.shadowPipeline({ ...s, label: 'canopy shadow', code: FABRIC_SHADOW }), e.shadowPipeline({ ...s, label: 'canopy line shadow', code: LINES_SHADOW })]);
    this.refine = refine; this.pipes = { fabric, ribs, lines, fabricS, linesS };
  }

  /** World-space anchor points from the cast module. who: 0 = player, 1 … 3 = buddies[who - 1]. Call before update; persists until replaced. */
  setAnchors(who: number, a: Anchors) { const r = this.rigs[who]; if (r) r.anchors = a; }
  /** World position of a grip point, or null while the canopy is packed. Runs the solver first if the state has moved on. */
  getAttach(name: AttachName, who = 0): V3 | null { this.solve(); const r = this.rigs[who], s = this.state(), p = who ? s.buddies[who - 1] : s.player; return r && p ? r.attach(name, p) : null; }

  /** Advance the parachutes to the current SimState. Idempotent per state time, so modules may call it in any order. */
  solve() {
    const s = this.state(); if (s.t === this.solvedAt && s === this.solvedRef && s.phase !== 'menu') return; this.solvedAt = s.t; this.solvedRef = s; const t0 = performance.now(); this.solveMs = 0;
    this.rigs.forEach((r, i) => { const c = i ? s.buddyCanopies[i - 1] : s.canopy, p = i ? s.buddies[i - 1] : s.player; if (c && p) { r.update(c, p, s.t, this.ground); this.solveMs += r.solveMs; } else r.visible = false; }); this.cpuMs = performance.now() - t0;
  }

  update(e: Engine, f: FrameInfo) {
    this.solve(); const t0 = performance.now(), cam = e.camera.pos, q = e.gpu.queue, U = CanopyU;
    for (const s of this.slots) {
      const r = s.rig; if (!r.visible) { s.seen = false; continue; }
      const d = v3.dist(r.origin, cam), lod = d < this.lodDistance * (s.lod ? 0.92 : 1.08) / Math.max(0.25, Math.tan(e.camera.fovY / 2) / 0.577) ? 0 : 1, fresh = !s.seen || r.reset || lod !== s.lod || f.cut; s.lod = lod;
      const T = r.twist, tw = [...T.m, T.a, ...T.u, T.h0, T.h1, 0, 0, 0], ptw = fresh ? tw : s.twist, o = v3.sub(r.origin, cam), po = fresh ? v3.sub(r.origin, f.cut ? cam : this.prevCam) : v3.sub(s.prevO, this.prevCam);
      // last frame's end points ride along in the segment records
      const g = r.segs, h = s.prevSegs, same = !fresh && s.prevN === r.nSeg; for (let i = 0; i < r.nSeg; i++) { const k = i * SEG, from = same ? h : g; for (let a = 0; a < 3; a++) { g[k + 8 + a] = from[k + a]; g[k + 12 + a] = from[k + 4 + a]; } g[k + 11] = from[k + 7]; } h.set(g); s.prevN = r.nSeg;
      const st = this.state(), sc = r.scheme;
      U.set('origin', o).set('reset', fresh ? 1 : 0).set('prevOrigin', po).set('dtSeg', fresh ? 0 : st.t - s.t).set('twM', tw.slice(0, 4)).set('twU', tw.slice(4, 8)).set('twP', tw.slice(8, 12)).set('ptwM', ptw.slice(0, 4)).set('ptwU', ptw.slice(4, 8)).set('ptwP', ptw.slice(8, 12))
        .set('sag', [...r.sagDir, 0]).set('ground', [...r.ground, r.nearGround ? 1 : 0]).set('info', [r.crumple, r.inflated, r.speed, ((st.t % 600) + 600) % 600]);
      const pack = (c: V3[]) => c.flatMap((x) => [x[0], x[1], x[2], 0]); U.set('top', pack(sc.top)).set('bot', pack(sc.bottom)).set('pal', pack([sc.rib, sc.tape, sc.stab, sc.slider, sc.chute, sc.riser, sc.toggle, sc.line, sc.bag]));
      q.writeBuffer(s.ubo, 0, U.data); q.writeBuffer(s.cage, 0, r.cage); if (r.nSeg) q.writeBuffer(s.segs, 0, g as BufferSource, 0, r.nSeg * SEG); s.prevO = v3.copy(r.origin); s.twist = tw; s.t = st.t; s.seen = true;
    }
    this.prevCam = v3.copy(cam); this.cpuMs += performance.now() - t0;
  }

  compute(e: Engine, enc: GPUCommandEncoder) {
    if (!this.slots.some((s) => s.rig.visible)) return; const p = enc.beginComputePass({ label: 'canopy', ...e.timer.pass('canopy refine') }); p.setPipeline(this.refine);
    for (const s of this.slots) if (s.rig.visible) { p.setBindGroup(0, s.refine[s.lod]); p.dispatchWorkgroups(Math.ceil(this.lods[s.lod].count / 64)); } p.end();
  }
  private draw(p: GPURenderPassEncoder, s: Slot, parts: Part[]) { const l = this.lods[s.lod], w = s.rig.show; for (const k of parts) if (k === 'ribs' ? w.wing : w[k]) p.drawIndexed(l.parts[k][1], 1, l.parts[k][0]); }

  gbuffer(e: Engine, p: GPURenderPassEncoder) {
    const v = this.slots.filter((s) => s.rig.visible); if (!v.length) return; p.setBindGroup(3, e.groups.light);
    p.setPipeline(this.pipes.fabric); for (const s of v) { p.setBindGroup(2, s.obj[s.lod]); p.setIndexBuffer(this.lods[s.lod].index, 'uint32'); this.draw(p, s, ['rig', 'slider', 'bag', 'wing']); }
    p.setPipeline(this.pipes.ribs); for (const s of v) { p.setBindGroup(2, s.obj[s.lod]); p.setIndexBuffer(this.lods[s.lod].index, 'uint32'); this.draw(p, s, ['ribs', 'chute']); }
  }
  /** Lines are thinner than a pixel most of the time: blended with exact coverage they neither crawl nor vanish. */
  forward(_: Engine, p: GPURenderPassEncoder) { let on = false; for (const s of this.slots) if (s.rig.visible && s.rig.nSeg) { if (!on) { p.setPipeline(this.pipes.lines); on = true; } p.setBindGroup(2, s.obj[s.lod]); p.draw(LINE_VERTS, s.rig.nSeg); } }
  shadow(e: Engine, p: GPURenderPassEncoder, view: ShadowView) {
    if (view.kind !== 'dynamic') return;
    for (const s of this.slots) {
      if (!s.rig.visible) continue; const d = v3.sub(s.rig.origin, view.center), a = v3.dot(d, e.sunDir); if (v3.len(v3.mad(d, e.sunDir, -a)) > view.radius * 1.42 + 7) continue;
      p.setPipeline(this.pipes.fabricS); p.setBindGroup(2, s.obj[s.lod]); p.setIndexBuffer(this.lods[s.lod].index, 'uint32'); this.draw(p, s, ['wing', 'slider', 'chute', 'bag', 'rig']);
      if (view.texel < 0.012 && s.rig.nSeg) { p.setPipeline(this.pipes.linesS); p.setBindGroup(2, s.obj[s.lod]); p.draw(LINE_VERTS, s.rig.nSeg); }
    }
  }
  destroy() { for (const s of this.slots) for (const b of [s.ubo, s.cage, s.segs, s.verts]) b.destroy(); for (const l of this.lods) { l.fine.destroy(); l.index.destroy(); } }
}

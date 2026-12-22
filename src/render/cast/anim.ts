// Procedural body animation. Everything follows from SimState (plus a little spring state), so any camera can look at any time.
// Poses are limb DIRECTIONS, arms in the chest frame, legs in the pelvis frame (+X right, +Y to the head, -Z out of the chest), so
// one library fits both builds. Order: blend poses → wind noise + inertia → limb springs → IK constraints → joints.
import { DEG, clamp, damp, fbm1, lerp, noise1, quat, smoothstep, v3 } from '../../engine/math.ts';
import type { Quat, V3 } from '../../engine/math.ts';
import { AIRCRAFT_GEOMETRY, STAND_H, cabinPosture } from '../../sim/geometry.ts';
import type { CanopyState, PlayerState, SimState } from '../../sim/types.ts';
import { crossed, pick, pushOut, roleGrips, stepFor } from './contact.ts';
import { layoutOf } from './contact.ts';
import type { Bar, Holds, Step } from './contact.ts';
import { beatAt, handGoal, pickJoy, type Beat, type Joy, type Kind } from './finale.ts';
import { Hanging } from './hang.ts';
import { Attention, Face, cueAt } from './life.ts';
import type { Cueing, Mood } from './life.ts';
import { Skeleton, frame, scaleRot, twoBone } from './skeleton.ts';

// ------------------------------------------------------------------ pose vector
// 0 hips offset (3) | 3 pelvis pitch,yaw,roll | 6 spine pitch,yaw,roll | 9 head pitch,yaw,roll | 12 arm R (15) | 27 arm L (15) | 42 leg R (9) | 51 leg L (9)
// arm: U upper (3), F fore (3), H hand (3), N palm normal (3), curl, thumb, shrug.   leg: T thigh (3), S shin (3), plantar flexion, flat (0-1), toe
const NCH = 60, ARM = [12, 27], LEG = [42, 51];
export type Pose = Float64Array;
interface Arm { U: V3; F: V3; H?: V3; N?: V3; curl?: number; thumb?: number; shrug?: number }
interface Leg { T: V3; S: V3; plant?: number; flat?: number; toe?: number }
interface Def { hips?: V3; pelvis?: V3; spine?: V3; head?: V3; arm: Arm; armL?: Arm; leg: Leg; legL?: Leg }
const mir = (a: V3): V3 => [-a[0], a[1], a[2]];
function make(d: Def): Pose {
  const o = new Float64Array(NCH); o.set(d.hips ?? [0, 0, 0], 0); o.set(d.pelvis ?? [0, 0, 0], 3); o.set(d.spine ?? [0, 0, 0], 6); o.set(d.head ?? [0, 0, 0], 9);
  [d.arm, d.armL ?? d.arm].forEach((a, i) => { const m = i ? mir : v3.copy; const n = (q: V3) => m(v3.norm(q)); o.set([...n(a.U), ...n(a.F), ...n(a.H ?? a.F), ...n(a.N ?? [0, 0, -1]), a.curl ?? 0.2, a.thumb ?? 0.2, a.shrug ?? 0], ARM[i]); });
  [d.leg, d.legL ?? d.leg].forEach((a, i) => { const m = i ? mir : v3.copy; o.set([...m(v3.norm(a.T)), ...m(v3.norm(a.S)), a.plant ?? 0.4, a.flat ?? 0, a.toe ?? 0], LEG[i]); }); return o;
}
/** o += (b - o) * w */
const mix = (o: Pose, b: Pose, w: number) => { if (w > 0) for (let i = 0; i < NCH; i++) o[i] += (b[i] - o[i]) * w; };

export const POSES: Record<string, Pose> = {
  box: make({ spine: [0.26, 0, 0], head: [0.72, 0, 0], arm: { U: [0.93, 0.14, 0.22], F: [0.34, 0.92, 0.16], H: [0.14, 0.98, 0.02], N: [0.05, 0.06, -1], curl: 0.16 }, leg: { T: [0.27, -0.95, 0.12], S: [0.17, -0.72, 0.67], plant: 0.8 } }),
  arch: make({ spine: [0.56, 0, 0], head: [0.8, 0, 0], arm: { U: [0.9, 0.16, 0.4], F: [0.36, 0.88, 0.32], H: [0.18, 0.96, 0.16], N: [0.05, 0.14, -1], curl: 0.12 }, leg: { T: [0.28, -0.92, 0.28], S: [0.18, -0.74, 0.65], plant: 0.85 } }),
  forward: make({ spine: [0.2, 0, 0], head: [0.74, 0, 0], arm: { U: [0.9, -0.12, 0.26], F: [0.46, 0.87, 0.16], H: [0.2, 0.97, 0.05], N: [0.05, 0.02, -1], curl: 0.16 }, leg: { T: [0.22, -0.97, 0.08], S: [0.14, -0.94, 0.3], plant: 1.0 } }),
  back: make({ spine: [0.14, 0, 0], head: [0.62, 0, 0], arm: { U: [0.86, 0.46, -0.06], F: [0.34, 0.92, -0.16], H: [0.2, 0.95, -0.22], N: [0, -0.2, -1], curl: 0.1 }, leg: { T: [0.3, -0.94, -0.06], S: [0.2, -0.36, 0.91], plant: 0.35 } }),
  track: make({ spine: [-0.12, 0, 0], head: [0.5, 0, 0], arm: { U: [0.6, -0.78, 0.14], F: [0.46, -0.88, -0.08], H: [0.38, -0.92, -0.12], N: [-0.05, -0.12, -1], curl: 0.08, thumb: 0.05, shrug: -0.1 }, leg: { T: [0.15, -0.99, 0.0], S: [0.11, -0.985, 0.12], plant: 1.15 } }),
  dive: make({ spine: [0.05, 0, 0], head: [0.42, 0, 0], arm: { U: [0.78, -0.6, 0.14], F: [0.62, -0.76, -0.16], H: [0.5, -0.84, -0.2], N: [-0.2, -0.3, -0.93], curl: 0.15 }, leg: { T: [0.3, -0.9, -0.3], S: [0.24, -0.95, 0.12], plant: 0.75 }, legL: { T: [0.3, -0.9, 0.24], S: [0.24, -0.9, 0.36], plant: 0.9 } }),
  backfly: make({ spine: [-0.16, 0, 0], head: [-0.12, 0, 0], arm: { U: [0.92, 0.26, -0.2], F: [0.6, 0.74, -0.32], H: [0.5, 0.84, -0.18], N: [0.1, 0.15, 1], curl: 0.14 }, leg: { T: [0.27, -0.8, -0.54], S: [0.18, -0.97, 0.05], plant: 0.35 } }),
  sitfly: make({ spine: [-0.06, 0, 0], head: [0.0, 0, 0], arm: { U: [0.94, 0.24, 0.16], F: [0.62, 0.76, -0.14], H: [0.6, 0.76, -0.24], N: [0.25, -0.5, -0.82], curl: 0.14 }, leg: { T: [0.3, -0.2, -0.93], S: [0.16, -0.98, 0.06], plant: 0.12 } }),
  exit: make({ spine: [0.34, 0, 0], head: [0.36, 0, 0], arm: { U: [0.86, 0.42, 0.02], F: [0.44, 0.88, -0.14], H: [0.3, 0.94, -0.16], N: [0.05, -0.1, -1], curl: 0.18 }, leg: { T: [0.26, -0.95, 0.1], S: [0.18, -0.78, 0.58], plant: 0.7 } }),
  sit: make({ spine: [-0.18, 0, 0], head: [0.1, 0, 0], arm: { U: [0.3, -0.88, -0.36], F: [-0.1, -0.5, -0.86], H: [-0.16, -0.5, -0.85], N: [-0.2, -0.85, 0.45], curl: 0.42 }, leg: { T: [0.2, -0.08, -0.97], S: [0.02, -1, 0.06], plant: 0, flat: 1 } }),
  stand: make({ spine: [-0.04, 0, 0], head: [0, 0, 0], arm: { U: [0.24, -0.96, 0.06], F: [0.1, -0.94, -0.3], H: [0.03, -0.97, -0.22], N: [-0.96, -0.05, 0.15], curl: 0.38 }, leg: { T: [0.1, -0.99, -0.05], S: [0.06, -0.99, 0.09], plant: 0, flat: 1 } }),
  crouch: make({ spine: [-0.42, 0, 0], head: [0.42, 0, 0], arm: { U: [0.46, -0.72, -0.5], F: [0.12, 0.1, -0.99], H: [0.1, 0.2, -0.97], N: [0, -0.95, -0.2], curl: 0.4 }, leg: { T: [0.2, -0.76, -0.6], S: [0.08, -0.88, 0.45], plant: 0, flat: 1 } }),
  open: make({ spine: [-0.12, 0, 0], head: [0.05, 0, 0], arm: { U: [0.66, 0.68, -0.1], F: [0.12, 0.97, -0.2], H: [0.0, 0.98, -0.2], N: [-0.4, 0, -0.9], curl: 0.42, shrug: 0.12 }, leg: { T: [0.2, -0.72, -0.66], S: [0.13, -0.97, 0.16], plant: 0.5 } }),
  hang: make({ spine: [-0.05, 0, 0], head: [0.02, 0, 0], arm: { U: [0.5, 0.7, -0.42], F: [0.02, 0.97, -0.22], H: [0.0, 0.98, -0.16], N: [-0.1, -0.05, -1], curl: 0.85, thumb: 0.7, shrug: 0.1 }, leg: { T: [0.17, -0.83, -0.53], S: [0.08, -0.975, 0.2], plant: 0.5 } }),
  touchdown: make({ spine: [-0.1, 0, 0], head: [-0.12, 0, 0], arm: { U: [0.4, -0.86, -0.1], F: [0.12, -0.7, -0.7], H: [0.06, -0.72, -0.68], N: [-0.3, -0.6, 0.6], curl: 0.85, thumb: 0.7 }, leg: { T: [0.09, -0.86, -0.5], S: [0.05, -0.99, 0.12], plant: -0.1, flat: 0.6 } }),
  link: make({ spine: [-0.12, 0, 0], head: [0.04, 0, 0], arm: { U: [0.8, -0.36, 0.42], F: [0.55, 0.72, 0.1], H: [0.7, 0.2, -0.6], N: [0, -0.95, -0.2], curl: 0.3 }, leg: { T: [0.14, -0.965, -0.22], S: [0.07, -0.965, 0.25], plant: 0, flat: 1 } }),
  // off the ramp: chest thrown out, arms swept back, one leg still driving
  leap: make({ spine: [0.42, 0, 0], head: [0.55, 0, 0], arm: { U: [0.72, -0.34, 0.6], F: [0.62, -0.5, 0.6], H: [0.55, -0.62, 0.55], N: [0.2, -0.55, -0.8], curl: 0.14, thumb: 0.1, shrug: -0.08 }, leg: { T: [0.13, -0.92, 0.36], S: [0.09, -0.93, 0.36], plant: 1.1 }, legL: { T: [0.15, -0.86, -0.48], S: [0.1, -0.72, 0.68], plant: 0.55 } }),
  slide: make({ spine: [-0.3, 0, 0], head: [-0.35, 0, 0], arm: { U: [0.6, -0.72, 0.2], F: [0.4, -0.55, -0.7], H: [0.3, -0.3, -0.9], N: [0.2, -0.9, 0.3], curl: 0.5 }, leg: { T: [0.17, -0.77, -0.62], S: [0.08, -0.92, -0.38], plant: -0.15 } }),
  // sitting in the grass after a hard one, soles down, knees up
  seated: make({ spine: [-0.34, 0, 0], head: [0.1, 0, 0], arm: { U: [0.36, -0.86, -0.3], F: [0.05, -0.35, -0.93], H: [0, -0.4, -0.9], N: [0, -0.9, 0.4], curl: 0.35 }, leg: { T: [0.17, 0.2, -0.97], S: [0.03, -0.80, -0.60], plant: -0.1 } }),
  water: make({ spine: [0.1, 0, 0], head: [0.3, 0, 0], arm: { U: [0.86, 0.1, -0.3], F: [0.6, 0.3, -0.7], H: [0.6, 0.2, -0.75], N: [0, -0.95, -0.2], curl: 0.1 }, leg: { T: [0.24, -0.9, -0.3], S: [0.12, -0.9, 0.42], plant: 0.8 } }),
  cheer: make({ spine: [0.12, 0, 0], head: [0.24, 0, 0], arm: { U: [0.6, 0.78, -0.08], F: [0.24, 0.96, -0.1], H: [0.2, 0.97, -0.06], N: [-0.2, 0, -1], curl: 0.95, thumb: 0.8, shrug: 0.2 }, leg: { T: [0.14, -0.985, -0.04], S: [0.07, -0.99, 0.08], plant: 0, flat: 1 } }),
};

/** raised: offset in metres of a 1.8 m person, then the turn about the ear-to-ear axis */
const VISOR_UP = [0, 0.012, -0.012, 1.0], GOGGLES_UP = [0, 0.098, 0.012, 0.42];

/** What the animation needs to know about one person. `index` 0 = player, 1.. = buddies[index - 1]. */
export interface Mate { anim: CastAnimator; p: PlayerState; canopy: CanopyState }
export interface AnimInput { s: SimState; index: number; person: PlayerState; canopy: CanopyState; /** everybody, by index */ crew?: Mate[]; holds?: Holds | null; /** where the picture is taken from; the jumper plays to it after the landing */ lens?: V3 | null }
interface Goal { p: V3; w: number; dir?: V3; palm?: V3; pole?: V3; curl?: number; thumb?: number; /** hold up this many fingers */ count?: number; fast?: boolean; tight?: boolean; /** holding something that does not move with the body: no lag allowed */ exact?: boolean }
/** one planted foot, in the frame of what it stands on */
interface Plant { p: V3; f: V3; a: V3; af: V3; b: V3; bf: V3; s: number; len: number }
/** Optional art-direction overrides, all 0 … 1, used by the debug page and the director. */
export interface AnimHints { sitfly?: number; waveoff?: number; cheer?: number; altiCheck?: number; gearCheck?: number; gather?: number; look?: V3 | null }

const bump = (t: number, a: number, b: number, c: number, d: number) => smoothstep(a, b, t) * (1 - smoothstep(c, d, t));
const T0: V3 = [0, 0, 0];
const lerpV = (a: V3, b: V3, k: number): V3 => [lerp(a[0], b[0], k), lerp(a[1], b[1], k), lerp(a[2], b[2], k)];
const get = (o: ArrayLike<number>, i: number): V3 => [o[i], o[i + 1], o[i + 2]];
const euler = (p: number, y: number, r: number): Quat => quat.mul(quat.axisAngle([0, 1, 0], y), quat.mul(quat.axisAngle([1, 0, 0], p), quat.axisAngle([0, 0, 1], r)));

/** Rate-limited pursuit: exponential, but never faster than `max` rad/s, so a changing goal can not pop. */
function follow(a: Quat, b: Quat, dt: number, rate: number, max: number): Quat {
  const d = Math.min(1, Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])); const ang = 2 * Math.acos(d); if (ang < 1e-4) return b; return quat.slerp(a, b, Math.min(1 - Math.exp(-rate * dt), (max * dt) / ang));
}
/** signed twist angle about `a`: continuous with `prev`, rate-limited (the decomposition is singular near 180 deg of swing) */
function twistAngle(q: Quat, a: V3, prev: number, dt = 1e3): number {
  let x = 2 * Math.atan2(q[0] * a[0] + q[1] * a[1] + q[2] * a[2], q[3]); x -= 2 * Math.PI * Math.round(x / (2 * Math.PI)); const alt = x - 2 * Math.PI * Math.sign(x); if (Math.abs(alt - prev) < Math.abs(x - prev) && Math.abs(alt) < 3.9) x = alt; const m = 9 * dt; return prev + clamp(x - prev, -m, m);
}

const canopyLanded = (c: CanopyState) => c.stage === 'landed';

export class CastAnimator {
  /** model-space point that sits on PlayerState.pos */
  readonly root: V3; readonly hints: AnimHints = {};
  /** where the toggles wait on the rear risers, in the world [right, left], from the parachute module */
  toggles: [V3 | null, V3 | null] = [null, null];
  /** morph weights and joint bends for the shader; rest positions + axes of elbow, knee, hip, waist */
  readonly flex = new Float32Array(7); readonly foldRest: Float32Array; masked = false; readonly mimic: Face; /** legs, hips and hands under the open wing */ readonly hang: Hanging; private readonly mind: Attention; get face() { return this.mimic.w; }
  private grips: [{ bar: Bar; p: V3; axis: V3 } | null, { bar: Bar; p: V3; axis: V3 } | null] = [null, null]; private lock = [0, 0]; private shift: V3 = [0, 0, 0]; private plants: [Plant | null, Plant | null] = [null, null]; private plantRef = 0; private turnY = 0; private cue: Cueing = { act: null, w: 0, u: 0, mate: 0, age: 0 }; private mood: Mood = { joy: 0, open: 0, effort: 0, laugh: 0, brow: 0 }; private step: Step | null = null; private five = 0; private count = [-1, -1]; private shown = [0, 0, 0, 1]; private lastDt = 0.016; private toBars = 0; private acPos: V3 = [0, 0, 0]; private strideW = 0; private stride = 0; private reachLen = 1.12; private duck = 0; private swap = false;
  private x = new Float64Array(NCH); private v = new Float64Array(NCH); private out = new Float64Array(NCH); private fresh = true; private seed: number;
  /** the performance after the touchdown */ beat: Beat | null = null; private still = 0; private joySeed = 0; /** what is on the head decides what gets pushed up */ helmet: 'full' | 'open' = 'full'; /** 0 … 1 visor or goggles raised */ lift = 0;
  private lastPos: V3 = [0, 0, 0]; private lastVel: V3 = [0, 0, 0]; private acc: V3 = [0, 0, 0]; private twist = 0; private legK: { a: V3; b: V3 }[] = [{ a: [0, -1, 0], b: [0, -1, 0] }, { a: [0, -1, 0], b: [0, -1, 0] }]; private headYaw = 0; private headPitch = 0; private gait = 0; private runW = 0; private lowW = 0; private waterW = 0; private airW = 0; private canW = 0; private lastPull = 0; private reach = 0; private lastTurn = 0; private wave = 0; private legW = 0; private feet: [V3, V3] = [[0, 0, 0], [0, 0, 0]];
  private handW: [number, number] = [0, 0]; private handT: [V3, V3] = [[0, 0, 0], [0, 0, 0]]; private landT = 0; private time = 0; private hinge: [V3, V3] = [[0, 0, 1], [0, 0, 1]]; private tog = 0; private look: V3 = [0, 0, -1]; private groundW = 0; private levelUp: V3 = [0, 1, 0]; private cab = 0;
  private qU: Quat[] = [quat.identity(), quat.identity()]; private qF: Quat[] = [quat.identity(), quat.identity()]; private qU2: Quat[] = [quat.identity(), quat.identity()]; private qF2: Quat[] = [quat.identity(), quat.identity()]; private qH: Quat[] = [quat.identity(), quat.identity()]; private qT: Quat[] = [quat.identity(), quat.identity()]; private qS: Quat[] = [quat.identity(), quat.identity()]; private tU = [0, 0]; private tT = [0, 0]; private tH = [0, 0]; private curl = [0.2, 0.2]; private thumb = [0.2, 0.2];
  private restU: Quat[]; private restF: Quat[]; private restH: Quat[]; private restT: Quat[]; private restS: Quat[]; private armL: [number, number]; private legL: [number, number]; private ankle: number; private seatFix: number;
  readonly sk: Skeleton; readonly index: number;
  constructor(sk: Skeleton, index = 0) {
    this.sk = sk; this.index = index;
    this.mimic = new Face(11 + index * 29); this.mind = new Attention(7 + index * 131); this.hang = new Hanging(13 + index * 41); this.seed = 100 + index * 57; const h = sk.head, I = sk.ix, S = sk.sockets; this.root = [0, STAND_H + S.soleR.p[1], 0]; const sd = ['r', 'l'], SD = ['R', 'L'];
    const dir = (a: string, b: string) => v3.norm(v3.sub(h[I[b]], h[I[a]]));
    const rh = sd.map((s) => v3.norm(v3.cross(dir('upperarm_' + s, 'lowerarm_' + s), dir('lowerarm_' + s, 'hand_' + s))));
    this.restU = sd.map((s, i) => quat.conj(frame(dir('upperarm_' + s, 'lowerarm_' + s), rh[i]))); this.restF = sd.map((s, i) => quat.conj(frame(dir('lowerarm_' + s, 'hand_' + s), rh[i]))); this.restH = SD.map((s) => quat.conj(frame(S['hand' + s].fingers!, S['hand' + s].palm!)));
    this.restT = sd.map((s) => quat.conj(frame(dir('thigh_' + s, 'calf_' + s), [1, 0, 0]))); this.restS = sd.map((s) => quat.conj(frame(dir('calf_' + s, 'foot_' + s), [1, 0, 0])));
    this.armL = [sk.len('upperarm_r', 'lowerarm_r'), sk.len('lowerarm_r', 'hand_r')]; this.legL = [sk.len('thigh_r', 'calf_r'), sk.len('calf_r', 'foot_r')]; this.ankle = h[I.foot_r][1] - S.soleR.p[1]; { const at = (j: string) => h[I[j]], ax = (a: string, b: string, c: string) => v3.norm(v3.add(v3.norm(v3.sub(at(b), at(a))), v3.norm(v3.sub(at(c), at(b))))); const f = this.foldRest = new Float32Array(32); const k = sk.height / 1.8; const put = (i: number, p: V3, rad: number, a: V3) => { f.set([...p, rad * k, ...a, 0], i * 8); };
      put(0, at('lowerarm_r'), 0.055, ax('upperarm_r', 'lowerarm_r', 'hand_r')); put(1, at('calf_r'), 0.078, ax('thigh_r', 'calf_r', 'foot_r')); put(2, v3.add(at('thigh_r'), [0.0, -0.035, -0.02]), 0.10, v3.norm([0.35, -0.94, 0])); put(3, v3.add(at('spine_01'), [0, 0.02, -0.02]), 0.16, [0, 1, 0]); }
    this.seatFix = 0.042 - (h[I.thigh_r][1] - this.root[1]);
  }
  /** Forget all motion history (after a cut or a phase skip). */
  reset() { this.fresh = true; }
  /** world position of a socket or joint for the person at pos/quat */
  world(p: PlayerState, name: string): V3 { const m = this.sk.sockets[name] ? this.sk.socket(name) : this.sk.pos[this.sk.ix[name]]; return v3.add(p.pos, quat.rotate(p.quat, v3.sub(m, this.root))); }

  update(inp: AnimInput, dt: number) {
    const { s, person: p, canopy: c, index } = inp; const sk = this.sk, P = this.out, sd = this.seed; const b = p.pose; const H = this.hints; const h = sk.height / 1.8;
    const landed0 = c.stage === 'landed'; const T0L = landed0 ? (p.landT > 0 ? p.landT : s.phase === 'landed' && index === 0 ? s.phaseT : this.landT + dt) : 0; if (landed0 && Math.abs(T0L - this.landT - dt) > 0.3) this.fresh = true;
    const jump = v3.dist(p.pos, this.lastPos) > 6 + v3.len(p.vel) * Math.max(dt, 0.02) * 4 + (s.phase === 'aircraft' || s.phase === 'menu' ? 60 : 0); if (jump) this.fresh = true; const first = this.fresh, first0 = first; if (first) { this.lastVel = v3.copy(p.vel); this.acc = [0, 0, 0]; this.lastPull = b.pull; this.reach = 0; this.lastTurn = b.turn; this.wave = 0; }
    this.landT = T0L; this.beat = landed0 ? this.script(inp, first0) : null;
    { let want = 0; const bt = this.beat; if (landed0 && bt && bt.face > 0.01 && inp.lens && !this.hints.gather) { const l = quat.rotate(quat.conj(p.quat), v3.sub(inp.lens, p.pos)); if (Math.hypot(l[0], l[2]) > 1.5) want = clamp(Math.atan2(-l[0], -l[2]) * 0.8, -1.25, 1.25) * bt.face; }
      if (index === 0 && s.phase === 'aircraft' && s.t > -20.9 && s.t < -14 && layoutOf(s.aircraft.kind) === 'ramp') { const f = quat.rotate(quat.conj(s.aircraft.quat), quat.rotate(p.quat, [0, 0, -1])); want = -clamp(2.75 - Math.atan2(f[0], -f[2]), 0, 1.05) * smoothstep(-20.9, -20.4, s.t) * (1 - smoothstep(-18.3, -17.5, s.t)); } // the first line of daylight turns the player round
      const m0 = 1.3 * dt; this.turnY = first ? (landed0 ? want : 0) : this.turnY + clamp(damp(this.turnY, want, 2.4, dt) - this.turnY, -m0, m0); }
    const cd = Math.max(dt, 1e-4); this.lastDt = dt; this.time += dt; const t = this.time; const inAc = s.phase === 'aircraft' || s.phase === 'menu'; const hold = inp.holds ?? null; const jt = AIRCRAFT_GEOMETRY[s.aircraft.kind].jumpers[Math.min(index, 3)]; const cabin = (inAc || s.phase === 'exit') && (s.phase === 'menu' || s.t < jt.exitAt);
    const inv = quat.conj(p.quat); const local = (w: V3) => quat.rotate(inv, w); const toModel = (w: V3): V3 => v3.add(this.root, local(v3.sub(w, p.pos)));
    if (dt > 0) { const a = v3.scale(v3.sub(p.vel, this.lastVel), 1 / cd); const lim = 45 / Math.max(45, v3.len(a)); this.acc = v3.damp(this.acc, v3.scale(a, lim), 18, dt); } const acc = cabin ? T0 : local(this.acc); this.lastVel = v3.copy(p.vel); this.lastPos = v3.copy(p.pos);
    const wind = local(p.relWind); const q = clamp(p.airspeed / 54); const q2 = q * q; const ap = (x: number, y: number, r: number) => (first ? y : damp(x, y, r, dt));

    const mt = s.phase === 'menu' ? -30 : s.t; const heli = s.aircraft.kind === 'as350' || s.aircraft.kind === 'b3everest'; const lay = layoutOf(s.aircraft.kind); this.cue = cabin && s.phase !== 'menu' ? cueAt(lay, index, mt) : { act: null, w: 0, u: 0, mate: 0, age: 0 }; const cue = this.cue;
    { // what the feet stand on, and a small correction of the body so that they reach it
      const a = s.aircraft; const L = quat.rotate(quat.conj(a.quat), v3.sub(p.pos, a.pos)); let want: V3 = [0, 0, 0]; this.step = null; this.acPos = L;
      if (cabin && lay === 'ramp') { // a flat metal floor to the edge: nothing to step on, but partners who lean in and a line that stays a line
        this.toBars = 0; const q0 = cabinPosture(s.aircraft.kind, Math.min(index, 3), mt); const tight = (q0.link ?? 0) + (q0.run ?? 0); want[1] = 0.05 * q0.sit; const at = (k: number): V3 => quat.rotate(quat.conj(a.quat), v3.sub((inp.crew?.[k]?.p ?? p).pos, a.pos));
        if (cue.mate !== index && (cue.act === 'check' || cue.act === 'bump' || cue.act === 'tap')) { const o = at(cue.mate), dx = o[0] - L[0], dz = o[2] - L[2], d = Math.hypot(dx, dz), near = cue.act === 'check' ? 0.7 : 0.98; if (d > near) { const k = (clamp((d - near) / 2, 0, 0.36) * cue.w) / d; want[0] += dx * k; want[2] += dz * k; } }
        else if (tight < 0.05 && q0.sit < 0.3) for (let k = 0; k < 4; k++) { if (k === index) continue; const o = at(k), dx = L[0] - o[0], dz = L[2] - o[2], d = Math.hypot(dx, dz); if (d < 0.6) { const f0 = ((0.6 - d) * 0.5) / Math.max(d, 0.08); want[0] += dx * f0; want[2] += dz * f0; } }
        if (index === 1) { const e = smoothstep(-6.6, -5.2, mt) * (1 - smoothstep(jt.exitAt - 0.5, jt.exitAt - 0.15, mt)); want[0] += (0.24 + 0.12 * smoothstep(-2.3, -1.75, mt)) * e; want[2] -= 0.16 * e; want[1] -= 0.45 * smoothstep(-5.9, -4.9, mt) * (1 - smoothstep(jt.exitAt - 0.42, jt.exitAt - 0.06, mt)); } // within reach of the rail, down on the haunches: films up at the line and stays out of the light
      } else if (cabin && hold) { const sg = L[0] < 0 ? -1 : 1; const out = smoothstep(Math.abs(hold.door[0]) - 0.06, Math.abs(hold.door[0]) + 0.14, Math.abs(L[0])); this.step = out > 0.02 ? stepFor(hold, Math.min(index, 3), L) : null; const st = this.step; const go = 1 - smoothstep(jt.exitAt - 0.42, jt.exitAt - 0.06, s.t); if (st) want = [clamp((st.x0 + st.x1) / 2 - sg * 0.12 * smoothstep(jt.exitAt - 7, jt.exitAt - 5.5, mt) - L[0], -0.3, 0.3) * out * go, clamp(st.y + 0.90 - L[1], -0.34, 0.22) * out * go, clamp((st.z1 - st.z0 < 0.3 ? (st.z0 + st.z1) / 2 : clamp(L[2], st.z0 + 0.14, st.z1 - 0.14)) - L[2], -0.3, 0.3) * out * go];
        // at the opening: close enough to the grips for both hands, chest turned to them
        const ready = cabinPosture(s.aircraft.kind, Math.min(index, 3), mt); const at = clamp(ready.hang * 1.2 + ready.crouch) * (1 - ready.sit) * smoothstep(0.75, 0.45, Math.abs(Math.abs(L[0]) - Math.abs(hold.door[0]))) * (1 - smoothstep(jt.exitAt - 0.5, jt.exitAt - 0.1, s.t)); const rg = at > 0.01 ? roleGrips(hold, Math.min(index, 3), sg) : null; this.toBars = 0;
        if (rg) { const fw = quat.rotate(quat.conj(a.quat), quat.rotate(p.quat, [0, 0, -1])); const fz = smoothstep(0.35, 0.75, -fw[2]); want[2] = lerp(want[2], clamp(rg.front + 0.46 - L[2], -0.32, 0.2), at * fz); if (index === 0 && !hold.heli) want[0] = lerp(want[0], -0.13, at * fz); const d = v3.sub(rg.mid, v3.add(L, want)); const hd = Math.atan2(d[0], -d[2]) - Math.atan2(fw[0], -fw[2]); this.toBars = clamp(-Math.atan2(Math.sin(hd), Math.cos(hd)), -1, 1) * at * smoothstep(0.22, 0.46, Math.hypot(d[0], d[2])); }
        if (index === 3 && !hold.heli) { const c0 = smoothstep(-6.6, -5.4, mt) * (1 - smoothstep(-0.6, -0.1, mt)); want[0] -= 0.22 * c0; } // friend B moves up behind the player, hand on the shoulder strap
        if (!this.step && !hold.heli && Math.abs(L[2] - hold.door[2]) > 0.42 && L[0] < -0.3) want[0] = Math.max(want[0], -0.33 - L[0]);
        // two people in one aisle make room for each other
        for (const [k, mm] of (inp.crew ?? []).entries()) { if (k === index) continue; const o = quat.rotate(quat.conj(a.quat), v3.sub(mm.p.pos, a.pos)); const ex = L[0] - o[0], ez = L[2] - o[2], dd = Math.hypot(ex, ez); const gap = index === 3 && k === 0 && mt > -6 ? 0.5 : 0.62; if (dd < gap && Math.abs(L[1] - o[1]) < 0.7) { const f0 = ((gap - dd) * 0.6) / Math.max(dd, 0.08); want[0] = clamp(want[0] + ex * f0, -0.3, 0.3); want[2] += clamp(ez * f0, -0.28, 0.28); if (!this.step) want[0] = clamp(L[0] + want[0], -0.52, 0.52) - L[0]; } }
      } else this.toBars = 0;
      if (cabin) { const on = cabinPosture(s.aircraft.kind, Math.min(index, 3), mt).sit; want = [want[0], want[1] - 0.105 * on, want[2]]; } // the benches are lower than the choreography assumes
      let w = local(quat.rotate(a.quat, want)); if (landed0 && this.lowW > 0.02) { const seat = p.pos[1] - p.groundAlt + quat.rotate(p.quat, v3.sub(sk.socket('seat'), this.root))[1]; w = v3.scale(v3.add(this.shift, local([0, clamp(0.015 - seat, -0.5, 0.3), 0])), this.lowW); } // the seat touches the ground
      this.shift = first ? w : v3.damp(this.shift, w, cabin ? 6 : landed0 ? 12 : 3.2, dt);
    }
    // ---------------------------------------------------------------- 1. blend the library
    const open = c.stage === 'inflating' || c.stage === 'open'; const landed = landed0;
    this.canW = ap(this.canW, open ? clamp(c.inflation * 1.6) : landed ? 1 : 0, 6); this.groundW = ap(this.groundW, landed ? 1 : 0, 7); this.airW = ap(this.airW, cabin || open || landed ? 0 : 1, cabin ? 9 : 5); this.cab = ap(this.cab, cabin ? 1 : 0, cabin ? 9 : 7);
    P.set(POSES.box);
    mix(P, POSES.arch, clamp(b.arch * 1.1 - 0.1)); mix(P, POSES.forward, clamp(b.drive)); mix(P, POSES.back, clamp(-b.drive)); mix(P, POSES.dive, smoothstep(0, 1, b.dive)); mix(P, POSES.track, smoothstep(0, 1, b.track));
    mix(P, POSES.backfly, (1 - this.canW) * smoothstep(0.1, 0.75, -wind[2]) * (1 - b.track)); mix(P, POSES.sitfly, Math.max(H.sitfly ?? 0, smoothstep(0.55, 0.95, wind[1]) * (1 - b.dive) * (1 - this.canW)));
    if (!cabin) { const since = s.phase === 'exit' && index === 0 ? s.phaseT : s.t - jt.exitAt; mix(P, POSES.exit, (s.phase === 'exit' || inAc ? 1 : 0) * (1 - smoothstep(0.9, 3.2, since))); if (lay === 'ramp' && index !== 1 && (s.phase === 'exit' || inAc)) mix(P, POSES.leap, 1 - smoothstep(0.42, 1.25, since)); }
    const tn = b.turn * this.airW;                                              // a turn is flown with elbows, a twist of the torso and a dropped knee
    if (tn) { const calm = 1 - 0.6 * b.track; P[ARM[0] + 2] -= 0.34 * tn * calm; P[ARM[0] + 5] -= 0.3 * tn * calm; P[ARM[1] + 2] += 0.28 * tn * calm; P[ARM[1] + 5] += 0.24 * tn * calm; P[7] -= 0.12 * tn; P[8] -= 0.16 * tn; P[10] -= 0.45 * tn; P[LEG[0] + 2] -= 0.12 * tn; P[LEG[1] + 2] += 0.1 * tn; P[LEG[1] + 5] -= 0.22 * tn; P[LEG[1] + 4] -= 0.1 * tn; P[LEG[0] + 5] += 0.1 * tn; }
    // wave-off: the companions' turn channel oscillates fast; for the player it is a hint from the director
    const rate = Math.abs(b.turn - this.lastTurn) / cd; this.lastTurn = b.turn; this.wave = ap(this.wave, rate > 1.6 && rate < 12 && !cabin ? 1 : 0, rate > 1.6 ? 7 : 2.2); const wo = Math.max(H.waveoff ?? 0, smoothstep(0.25, 0.7, this.wave)) * this.airW;
    if (wo > 0.001) { const w = Math.sin(t * 9); for (let i = 0; i < 2; i++) { const o = ARM[i], m = i ? -1 : 1; const U: V3 = v3.norm([m * (0.62 + 0.26 * w), 0.72, -0.1]), F: V3 = v3.norm([m * (-0.18 + 0.62 * w), 0.92, -0.26]); for (let k = 0; k < 3; k++) { P[o + k] = lerp(P[o + k], U[k], wo); P[o + 3 + k] = lerp(P[o + 3 + k], F[k], wo); P[o + 6 + k] = lerp(P[o + 6 + k], F[k], wo); } } }

    // cabin
    const ph = { sit: 0, crouch: 0, stand: 0, hang: 0, link: 0, run: 0 };
    if (this.cab > 0.001) {
      cabinPosture(s.aircraft.kind, Math.min(index, 3), s.phase === 'menu' ? -30 : s.t, ph); const C = new Float64Array(POSES.stand); const st = p.pos; void st;
      mix(C, POSES.crouch, clamp(ph.crouch * (this.step ? 0.35 : 1) + ph.hang * 0.12)); mix(C, POSES.sit, ph.sit); C[1] += ph.sit * this.seatFix; const rootH = this.floorDist(s, p, ph.hang).h; const low = clamp((STAND_H - rootH) / 0.36) * (1 - ph.sit); C[6] -= 0.34 * low; C[9] += 0.3 * low;
      { // duck only where the helmet would meet an overhead rail
        const a = s.aircraft, hx = first ? 9 : quat.rotate(quat.conj(a.quat), v3.sub(this.world(p, 'head'), a.pos))[0]; const under = heli || ph.sit > 0.5 ? 0 : (1 - smoothstep(0.15, 0.27, Math.abs(Math.abs(hx) - 0.33))) * (1 - ph.hang) * low; this.duck = ap(this.duck, under, 3.5); C[1] -= 0.10 * this.duck; C[6] -= 0.16 * this.duck; C[9] += 0.10 * this.duck; } const sway = (f: number, k: number) => noise1(t * f, sd + k);
      C[0] += 0.012 * sway(0.31, 120) * (1 - ph.sit); C[5] += 0.03 * sway(0.24, 121); C[6] += 0.05 * sway(0.19, 122); C[7] += 0.07 * sway(0.21, 123); C[8] += 0.035 * sway(0.27, 124); for (let i = 0; i < 2; i++) { C[ARM[i] + 14] += 0.03 * sway(0.4, 125 + i); C[LEG[i] + 2] += 0.05 * sway(0.17, 127 + i) * ph.sit; C[LEG[i]] += 0.04 * sway(0.14, 129 + i) * ph.sit; }
      if (heli) { C[3] += 0.07 * ph.sit; C[6] -= 0.12 * ph.sit; C[9] += 0.10 * ph.sit; } // slouching under a low roof
      if (index === 2) C[1] += 0.006 * ph.sit * Math.max(0, sway(0.2, 131)) * Math.sin(t * 27);
      if (cue.act === 'breath') { const b1 = Math.sin(Math.PI * Math.min(1, cue.u * 1.7)) * cue.w; C[6] += 0.13 * b1; C[9] += 0.05 * b1; C[ARM[0] + 14] += 0.13 * b1; C[ARM[1] + 14] += 0.13 * b1; }
      if (cue.act === 'window') { C[7] += 0.16 * cue.w * (index % 2 ? 1 : -1); C[6] -= 0.10 * cue.w; } if (cue.act === 'talk' || cue.act === 'tap' || cue.act === 'bump') C[6] -= 0.09 * cue.w;
      if (lay === 'ramp') {
        mix(C, POSES.link, clamp(ph.link)); const ready = bump(mt, -2.75, -2.3, -2.15, -1.75), set = bump(mt, -1.95, -1.6, -1.42, -1.3); C[1] -= ph.link * (0.03 + 0.045 * ready + 0.05 * set); C[6] -= ph.link * (0.10 * ready - 0.06 * set); // ready, set: down, back
        // the stride comes from the way travelled over the floor, so a boot that is down stays where it is. Same first foot for all, each with a slightly different reach
        const own = [0, 0, 0.055, -0.04][Math.min(index, 3)], reach = [1.12, 1.12, 1.07, 1.16][Math.min(index, 3)]; const line = jt.keys[jt.keys.length - 2].pos[2]; this.reachLen = reach; this.stride = 0.35 + own + Math.max(0, this.acPos[2] - line) / (2 * reach); const rw = this.runW, a0 = this.stride * Math.PI * 2;
        if (rw > 0.001) {
          const hit = Math.exp(-((this.stride * 2) % 1) * 6.5); // both feet, twice per cycle: weight coming down on metal
          C[6] = lerp(C[6], -0.13 - 0.07 * hit, rw); C[9] = lerp(C[9], 0.12 - 0.05 * hit, rw); C[1] -= rw * (0.035 + 0.05 * hit); C[7] += rw * 0.24 * Math.cos(a0 - 0.7); C[4] -= rw * 0.12 * Math.cos(a0 - 0.7); C[8] += rw * 0.05 * Math.sin(a0);
          for (let i = 0; i < 2; i++) { const m = i ? -1 : 1, o = ARM[i], sw = -Math.cos(a0 + i * Math.PI - 0.7); const U = v3.norm([m * (0.30 - 0.06 * sw), -0.86, -0.12 - 0.62 * sw]), F = v3.norm([-m * (0.16 + 0.1 * sw), 0.18 + 0.42 * sw, -0.9]); for (let k = 0; k < 3; k++) { C[o + k] = lerp(C[o + k], U[k], rw); C[o + 3 + k] = lerp(C[o + 3 + k], F[k], rw); C[o + 6 + k] = lerp(C[o + 6 + k], F[k], rw); } C[o + 9] = lerp(C[o + 9], -m, rw); C[o + 10] = lerp(C[o + 10], -0.1, rw); C[o + 11] = lerp(C[o + 11], 0, rw); C[o + 12] = lerp(C[o + 12], 0.72, rw); C[o + 14] += 0.07 * hit * rw; }
        }
        if (index !== 1) mix(C, POSES.leap, smoothstep(jt.exitAt - 0.21, jt.exitAt - 0.01, mt));
        if (cue.act === 'floor') { C[6] -= 0.12 * cue.w; C[9] -= 0.25 * cue.w; } if (cue.act === 'check') { C[6] -= 0.10 * cue.w; C[9] -= 0.12 * cue.w; }
      }
      C[7] += 0.42 * this.toBars; C[4] += 0.38 * this.toBars; mix(P, C, this.cab);
    }
    // opening shock and canopy flight
    if (this.canW <= 0.001) this.hang.since = 0;
    if (this.canW > 0.001) {
      const C = new Float64Array(POSES.hang); mix(C, POSES.open, open && c.stage === 'inflating' ? 1 - smoothstep(0.55, 1, c.stageT) : 0); const agl = p.altAGL; const flare = Math.min(c.brakeL, c.brakeR) * smoothstep(9, 3, agl); mix(C, POSES.touchdown, landed ? 1 : clamp(smoothstep(5, 1.6, agl - 0.95) * 0.75 + 0.4 * flare));
      const lean = clamp(c.brakeR - c.brakeL, -1, 1); C[8] -= 0.12 * lean; C[5] -= 0.08 * lean; C[LEG[0]] += 0.05 * lean; C[LEG[1]] += 0.05 * lean; C[LEG[0] + 2] -= 0.12 * lean; C[LEG[1] + 2] += 0.12 * lean;     // weight shift
      const G = this.hang, id = (1 - this.groundW) * (1 - 0.6 * flare); G.step(dt, first, { quat: p.quat, acc, open: c.stage === 'open', agl, brake: Math.max(c.brakeL, c.brakeR) });
      for (let i = 0; i < 2; i++) { // the shin swings further than the thigh
        const o = LEG[i], m = i ? -1 : 1, [sx, sz] = G.leg[i], w = G.habitW * id, one = G.side === i ? w : 0; C[o] += id * 0.75 * sx; C[o + 2] += id * 0.8 * sz; C[o + 3] += id * 1.15 * sx; C[o + 5] += id * 1.35 * sz; C[o + 6] += id * (0.25 * fbm1(t * 0.4, sd + 36 + i) - 0.5 * sz);
        if (G.habit === 'bend') { C[o + 5] += 0.95 * one; C[o + 2] += 0.12 * one; C[o + 6] += 0.35 * one; } else if (G.habit === 'cross') { C[o] -= 0.20 * m * w; C[o + 3] -= 0.17 * m * w; C[o + 5] += (G.side === i ? -0.16 : 0.10) * w; } else if (G.habit === 'stretch') { C[o + 2] += 0.42 * w; C[o] += 0.07 * m * w; C[o + 5] -= 0.12 * w; C[o + 6] += 0.35 * w; } else if (G.habit === 'hitch') { C[o + 2] -= 0.55 * w; C[o + 1] += 0.38 * w; C[o + 5] += 0.30 * w; C[o + 6] -= 0.35 * w; }
      }
      const y = G.hips; C[3] += id * y[0]; C[4] += id * y[1]; C[5] += id * y[2]; C[6] -= id * 0.55 * y[0]; C[7] -= id * 0.45 * y[1]; C[8] -= id * 0.55 * y[2]; mix(P, C, this.canW);
    }
    // on the ground: run out, stand, look round, cheer, gather the lines
    const gs = Math.hypot(p.vel[0] - 0, p.vel[2]); let cheer = 0, gather = 0;
    const hg0 = p.pos[1] - p.groundAlt; this.waterW = ap(this.waterW, landed ? smoothstep(0.18, -0.05, hg0) : 0, 5); this.lowW = ap(this.lowW, landed ? smoothstep(0.72, 0.46, hg0) * (1 - this.waterW) : 0, 9); const upr = (1 - this.lowW) * (1 - this.waterW); // sitting slide-in, or afloat
    this.runW = ap(this.runW, cabin && lay === 'ramp' ? clamp(ph.run * 2.2) * (1 - smoothstep(jt.exitAt - 0.05, jt.exitAt, mt)) : landed ? upr * smoothstep(0.3, 0.8, gs) : 0, cabin ? 26 : 9);
    const bt = this.beat;
    if (landed || H.gather || H.cheer) {
      const lt = this.landT; const near = landed ? this.neighbour(inp) : null; this.five = near ? bump(lt, 9.4, 10.0, 10.5, 11.2) * (1 - this.runW) : 0; cheer = H.cheer ?? 0; gather = Math.max(H.gather ?? 0, bt ? bt.gather : 0) * (1 - this.runW);
      const st = new Float64Array(POSES.stand); st[7] += 0.10 * noise1(t * 0.23, sd + 3); st[4] += 0.05 * noise1(t * 0.2, sd + 4); st[0] += 0.018 * noise1(t * 0.31, sd + 5); mix(P, st, landed ? this.groundW * smoothstep(0.5, 1.6, lt) * (1 - this.runW) : 0); if (cheer > 0) mix(P, POSES.cheer, cheer);
      if (bt) { // the performance, on top of whatever the legs are doing
        const B = bt.body, k = 1 - this.runW, sh = Math.sin(t * 27) * bt.laugh; P[0] += B[0] * k; P[1] += B[1] * k * upr; P[2] += B[2] * k * upr; P[3] += B[3] * k * upr; P[6] += (B[4] + 0.018 * sh) * k; P[7] += B[5] * k; P[9] += B[6] * k; P[10] += B[7] * k; for (const o of ARM) P[o + 14] += B[8] + (0.05 + 0.05 * sh) * bt.laugh; this.mood.laugh = bt.laugh;
      }
    }
    if (this.runW > 0.001 && landed) {                                                  // trunk and arms of the run-out; the feet are planted in step 5
      const w = this.runW, A = 0.16 + 0.055 * gs, d = lerp(0.62, 0.36, clamp(gs / 7)); this.gait += ((gs * d) / (2 * A)) * Math.PI * 2 * dt; P[6] = lerp(P[6], 0.06 - 0.10 * clamp(1 - gs / 4), w); P[7] += 0.14 * Math.sin(this.gait) * w; P[4] -= 0.08 * Math.sin(this.gait) * w; P[1] += (0.02 * Math.cos(this.gait * 2) - 0.045) * w; for (let i = 0; i < 2; i++) P[LEG[i] + 7] = 1;
    }
    if (this.lowW > 0.001) { const sl = new Float64Array(POSES.slide); mix(sl, POSES.seated, smoothstep(1.0, 1.8, this.landT)); mix(P, sl, this.lowW); }
    if (this.waterW > 0.001) { const w = new Float64Array(POSES.water); const k = Math.sin(t * 2.6), k2 = Math.sin(t * 3.1); w[ARM[0]] += 0.3 * k; w[ARM[1]] -= 0.3 * k; w[LEG[0] + 2] += 0.35 * k2; w[LEG[1] + 2] -= 0.35 * k2; w[LEG[0] + 5] += 0.3 * k2; w[LEG[1] + 5] -= 0.3 * k2; mix(P, w, this.waterW); }

    // ---------------------------------------------------------------- 2. air and inertia
    const calmB = b.track * 0.3; const buf = (b.buffet * (0.4 + 0.6 * q2) + 0.12 * q2) * (1 - calmB) * (cabin ? 0.25 : 1);
    for (let i = 0; i < 2; i++) {
      const o = ARM[i], l = LEG[i], n = (f: number, k: number) => noise1(t * f, sd + k + i * 11); const w1 = buf * 0.1, w2 = buf * 0.05;
      P[o] += w1 * n(1.3, 1); P[o + 1] += w1 * n(1.1, 2); P[o + 2] += w1 * n(1.7, 3) + w2 * n(6.3, 4); P[o + 3] += w1 * 1.3 * n(1.9, 5); P[o + 4] += w1 * n(1.5, 6); P[o + 5] += w1 * 1.5 * n(2.3, 7) + w2 * 1.6 * n(8.1, 8); for (let k = 0; k < 3; k++) P[o + 6 + k] += w1 * 1.2 * n(2.6, 60 + k) + w2 * 1.8 * n(10.3, 63 + k);
      P[o + 12] += 0.1 * n(0.7, 66) * (0.3 + buf) + (cabin ? 0 : q2 * (0.09 + 0.05 * n(8.7, 67)) * this.airW); P[o + 8] += buf * 0.10 * n(12.5, 68); P[l] += w1 * 0.8 * n(1.2, 70); P[l + 2] += w1 * 0.9 * n(1.6, 71) + w2 * 0.7 * n(7.2, 72); P[l + 3] += w1 * n(1.4, 73); P[l + 5] += w1 * 1.4 * n(2.0, 74) + w2 * 1.3 * n(9.2, 75); P[l + 6] += 0.25 * buf * n(2.2, 76);
      // loose limbs lag behind the accelerating trunk
      const k1 = (cabin ? 0 : 0.0065) * (landed ? 0.3 : 1), kc = 1 + 1.6 * this.canW * (1 - this.groundW); for (let k = 0; k < 3; k++) { P[o + k] -= acc[k] * k1; P[o + 3 + k] -= acc[k] * k1 * 1.5; P[l + k] -= acc[k] * k1 * kc; P[l + 3 + k] -= acc[k] * k1 * 1.5 * kc; }
    }
    P[8] += buf * 0.05 * noise1(t * 0.9, sd + 90); P[7] += buf * 0.05 * noise1(t * 0.8, sd + 91); const breath = Math.sin(t * (1.2 + p.heartRate / 90)) * 0.012; P[6] += breath;

    // ---------------------------------------------------------------- 3. limb springs
    const loose = this.canW * (1 - this.groundW); const n = Math.max(1, Math.ceil(dt / 0.008)), hs = dt / n;
    if (first) { this.x.set(P); this.v.fill(0); } else for (let i = 0; i < NCH; i++) {
      const leg = i >= LEG[0], hand = i >= ARM[0] && !leg && (i - 12) % 15 >= 6; let w = leg ? lerp(17, 7.5, loose) : hand ? 26 : i >= ARM[0] ? 19 : i < 12 ? 11 : 15; if (this.runW > 0.05 && leg) w = lerp(w, 40, this.runW); if (this.cab > 0.5) w = Math.min(w, this.runW > 0.05 || ph.run > 0.5 ? (leg ? 40 : 24) : leg ? 14 : 12); const z = leg ? lerp(0.7, 0.42, loose) : 0.68;
      let x = this.x[i], v = this.v[i]; for (let k = 0; k < n; k++) { v += (w * w * (P[i] - x) - 2 * z * w * v) * hs; x += v * hs; } this.x[i] = x; this.v[i] = v;
    }
    const X = this.x;

    // ---------------------------------------------------------------- 4. trunk
    sk.local[0] = quat.identity(); sk.pos[0] = [sk.head[0][0] + X[0] + this.shift[0], sk.head[0][1] + X[1] + this.shift[1], sk.head[0][2] + X[2] + this.shift[2]]; sk.rot[0] = quat.identity(); const I = sk.ix; const pel = I.pelvis; const pr = euler(X[3], X[4] + this.turnY, X[5]);
    sk.local[pel] = pr; sk.one(pel);
    // head: direction from the pose, overridden by what the person looks at
    const lookAt = this.gaze(inp, dt, first, cabin, cheer, gather, ph);
    [['spine_01', 0.3], ['spine_02', 0.35], ['spine_03', 0.35]].forEach(([nm, k]) => { const f = k as number; const j = I[nm as string]; sk.local[j] = euler(X[6] * f, (X[7] + this.twist) * f, X[8] * f); sk.one(j); });
    const ch = I.spine_03, G = sk.rot[ch], Gi = quat.conj(G);
    const ease = (cur: number, want: number) => { if (first) return want; const m = 3.6 * dt; return cur + clamp(damp(cur, want, 7, dt) - cur, -m, m); }; // a head turns at 200 deg/s at most; the first-person camera rides on it
    const free = index === 0 && !this.hints.look ? [clamp(-s.input.lookYaw, -1, 1) * 0.6, clamp(s.input.lookPitch, -0.6, 0.6) * 0.6] : [0, 0];
    this.headYaw = ease(this.headYaw, lerp(X[10], lookAt.yaw, lookAt.w)); this.headPitch = ease(this.headPitch, lerp(X[9], lookAt.pitch, lookAt.w)); this.twist = ease(this.twist, lookAt.twist * (this.grips[0] || this.grips[1] ? 0.35 : 1)); const hy = clamp(this.headYaw + free[0], -1.3, 1.3), hp = clamp(this.headPitch + free[1], -1.1, 1.15); const nk = I.neck_01, hd = I.head; sk.local[nk] = euler(hp * 0.42, hy * 0.4, X[11] * 0.4); sk.one(nk); sk.local[hd] = euler(hp * 0.58, hy * 0.6, X[11] * 0.6 + buf * 0.03 * noise1(t * 5, sd + 95)); sk.one(hd);
    if (cue.act === 'nod') { const nd = -0.20 * cue.w * Math.sin(cue.age * 9.5); sk.local[nk] = quat.mul(sk.local[nk], quat.axisAngle([1, 0, 0], nd * 0.5)); sk.one(nk); sk.local[hd] = quat.mul(sk.local[hd], quat.axisAngle([1, 0, 0], nd * 0.5)); sk.one(hd); }
    { // the eyes go first and take up what the head leaves open
      const l = quat.rotate(quat.conj(sk.rot[hd]), this.eyeDir); const near = l[2] < -0.2; const m = this.mood; const fall = this.airW * q; m.joy = damp(m.joy, this.feeling(cabin, landed, cue, index, mt) * (this.masked ? 0.25 : 1), 2.5, dt); m.open = this.masked ? 0 : fall * [0.12, 0.10, 0.34, 0.2][Math.min(index, 3)] * (0.6 + 0.4 * noise1(t * 0.3, sd + 141)) + 0.42 * m.laugh + (cue.act === 'talk' ? 0.22 * cue.w * (0.5 + 0.5 * Math.sin(t * 13 + 3 * noise1(t * 2, sd))) : 0) + (cue.act === 'breath' ? 0.16 * cue.w * smoothstep(0.5, 0.7, cue.u) : 0); m.effort = cabin ? 0.35 * smoothstep(-6, -1, mt) : 0.35 * fall; m.brow = 0.35 * m.joy + 0.25 * m.laugh; if (!landed) m.laugh = 0;
      this.mimic.step(dt, t, m, near ? [Math.atan2(-l[0], -l[2]), Math.asin(clamp(l[1], -1, 1))] : [0, 0], fall); for (const [nm, k] of [['eye_l', 0.02], ['eye_r', -0.02]] as [string, number][]) { const j = I[nm]; if (j !== undefined) sk.local[j] = euler(this.mimic.eye[1], this.mimic.eye[0] - k, 0); }
    }
    { // visor on its pivots, goggles up onto the front of the helmet
      const L0 = landed ? bt!.lift : 0; this.lift = first ? L0 : damp(this.lift, L0, 16, dt); const k = this.lift; for (const nm of ['visor', 'goggles']) { const j = I[nm]; if (j === undefined) continue; const f = nm === 'visor' ? VISOR_UP : GOGGLES_UP, o0 = this.lidOff[nm] ??= v3.copy(sk.off[j]); sk.local[j] = quat.axisAngle([1, 0, 0], f[3] * k); sk.off[j] = [o0[0] + f[0] * k * h, o0[1] + f[1] * k * h, o0[2] + f[2] * k * h]; sk.one(j); }
    }
    sk.local[I.container] = euler(0.012 * buf * noise1(t * 6, sd + 96) + clamp(-acc[2] * 0.0012, -0.03, 0.03), 0, 0.01 * buf * noise1(t * 5, sd + 97)); sk.one(I.container);

    // ---------------------------------------------------------------- 5. legs
    const fl = this.floorDist(s, p, ph.hang); const plantW = fl.free ? 0 : cabin ? this.cab * (1 - smoothstep(jt.exitAt - (lay === 'ramp' && index !== 1 ? 0.07 : 0.22), jt.exitAt - (lay === 'ramp' && index !== 1 ? 0 : 0.02), mt) * (s.phase === 'menu' ? 0 : 1)) : landed ? this.groundW * (1 - smoothstep(0.5, 0.95, this.lowW)) * (1 - this.waterW) : 0; this.legW = ap(this.legW, plantW, 10); const up = fl.up; const lvlF = v3.norm(v3.sub([0, 0, -1], v3.scale(up, -up[2]))); const lvlR = v3.norm(v3.cross(lvlF, up));
    // body turn after landing (towards the wing), carried by the feet
    const refNow = cabin ? 1 : landed ? 2 : 0; if (refNow !== this.plantRef || first) { this.plantRef = refNow; this.plants = [null, null]; } const ac = s.aircraft; const toRef = (m0: V3): V3 => { const w0 = v3.add(p.pos, quat.rotate(p.quat, v3.sub(m0, this.root))); return refNow === 1 ? quat.rotate(quat.conj(ac.quat), v3.sub(w0, ac.pos)) : w0; }; const fromRef = (q0: V3): V3 => toModel(refNow === 1 ? v3.add(ac.pos, quat.rotate(ac.quat, q0)) : q0); const dirRef = (d0: V3): V3 => { const w0 = quat.rotate(p.quat, d0); return refNow === 1 ? quat.rotate(quat.conj(ac.quat), w0) : w0; }; const dirModel = (d0: V3): V3 => quat.rotate(inv, refNow === 1 ? quat.rotate(ac.quat, d0) : d0);
    const cT = Math.cos(this.turnY), sT = Math.sin(this.turnY); const faceF = v3.norm(v3.add(v3.scale(lvlF, cT), v3.scale(lvlR, -sT))), faceR = v3.norm(v3.cross(faceF, up)); const footF: [V3, V3] = [faceF, faceF]; const runPh = this.gait / (Math.PI * 2);
    for (let i = 0; i < 2; i++) {
      const sN = i ? 'l' : 'r', m = i ? -1 : 1, o = LEG[i]; let pitchF = 0; const jT = I['thigh_' + sN], jS = I['calf_' + sN], jF = I['foot_' + sN], jB = I['ball_' + sN]; const Gp = sk.rot[pel]; sk.local[jT] = quat.identity(); sk.one(jT);
      let T = quat.rotate(Gp, v3.norm(get(X, o))), S = quat.rotate(Gp, v3.norm(get(X, o + 3))); const flat = clamp(X[o + 7]);
      if (this.legW > 0.002 && fl.free) { const k = this.legK[i], w = this.legW; T = v3.norm(lerpV(T, k.a, w)); S = v3.norm(lerpV(S, k.b, w)); }
      if (this.legW > 0.002 && !fl.free) {
        const hip = sk.pos[jT]; const hh = v3.dot(v3.sub(hip, this.root), up) + fl.h; const sit = ph.sit * (cabin ? 1 : 0); const wide = (lerp(0.13, 0.17, clamp((0.95 - fl.h) * 2)) + 0.02 * sit) * h; const step = cabin ? (sit * 0.4 + (1 - sit) * (0.05 + m * 0.07 * (1 - sit))) * h : (0.04 + 0.05 * m) * h;
        const dn = hh - this.ankle; let tg = v3.add(v3.mad(v3.mad(hip, up, -dn), faceR, m * wide - v3.dot(v3.sub(hip, sk.pos[pel]), faceR)), v3.scale(faceF, step)); tg = this.plant(i, tg, faceF, footF, toRef, fromRef, dirRef, dirModel, dt);
        if (this.runW > 0.02 && refNow) { const metal = refNow === 1; const A = metal ? this.reachLen * 0.31 : 0.16 + 0.055 * gs, d = metal ? 0.31 : lerp(0.62, 0.36, clamp(gs / 7)), c0 = (((metal ? this.stride : runPh) + i * 0.5) % 1 + 1) % 1; let al: number, li = 0; if (c0 < d) { al = A * (1 - (2 * c0) / d); pitchF = 0.22 * (1 - smoothstep(0, 0.25, c0 / d)) - 0.55 * smoothstep(0.7, 1, c0 / d); } else { const u = (c0 - d) / (1 - d); al = -A + 2 * A * (u * u * (3 - 2 * u)); li = (metal ? 0.30 : 0.10 + 0.035 * gs) * Math.sin(Math.PI * Math.pow(u, 0.8)); pitchF = lerp(-0.55, 0.25, smoothstep(0.1, 0.9, u)); } const rt = v3.add(v3.mad(v3.mad(hip, up, -dn + li), lvlR, m * 0.07 * h - v3.dot(v3.sub(hip, sk.pos[pel]), lvlR)), v3.scale(lvlF, al)); if (metal) { const q0 = toRef(rt), lim = AIRCRAFT_GEOMETRY[ac.kind].door[2] - 0.20; if (q0[2] > lim && li < 0.14 && (c0 < d || mt < jt.exitAt - 0.2)) { q0[2] = lerp(lim, q0[2], smoothstep(0, 0.14, li)); const cut = fromRef(q0); for (let k = 0; k < 3; k++) rt[k] = cut[k]; } } if (pitchF < 0) { const fj = sk.head[jF], bj = sk.head[jB], L = Math.abs(bj[2] - fj[2]), Hh = fj[1] - bj[1], c1 = Math.cos(pitchF), s1 = -Math.sin(pitchF); for (let k = 0; k < 3; k++) rt[k] += lvlF[k] * (L * (1 - c1) + Hh * s1) + up[k] * (Hh * (c1 - 1) + L * s1); } /* the heel comes up round the ball of the foot */ tg = lerpV(tg, rt, this.runW); footF[i] = v3.norm(lerpV(footF[i], lvlF, this.runW)); }
        pitchF *= this.runW;
        const k = twoBone(hip, tg, this.legL[0], this.legL[1], v3.add(footF[i], v3.scale(faceR, m * 0.16))); const w = this.legW * smoothstep(1.35, 1.08, k.reach); T = v3.norm(lerpV(T, k.a, w)); S = v3.norm(lerpV(S, k.b, w)); this.legK[i] = { a: T, b: S };
      }
      if (landed && this.lowW > 0.02 && !fl.free) { // sliding, sitting, getting up: a boot never goes into the ground
        const hip = sk.pos[jT], ank = v3.mad(v3.mad(hip, T, this.legL[0]), S, this.legL[1]), hgt = v3.dot(v3.sub(ank, this.root), up) + fl.h - this.ankle * 1.15; if (hgt < 0) { const k = twoBone(hip, v3.mad(ank, up, -hgt), this.legL[0], this.legL[1], v3.add(faceF, v3.scale(up, 0.8))); T = k.a; S = k.b; }
      }
      const xh = v3.norm(v3.add(v3.cross(S, T), v3.scale(quat.rotate(Gp, v3.norm([1, 0, m * -0.12])), 0.2))); const Gc = quat.conj(Gp); const tT = quat.mul(Gc, quat.mul(frame(T, xh), this.restT[i])), tS = quat.mul(Gc, quat.mul(frame(S, xh), this.restS[i])); this.qT[i] = first ? tT : follow(this.qT[i], tT, dt, this.runW > 0.05 ? 120 : 60, this.runW > 0.05 ? 26 : 17); this.qS[i] = first ? tS : follow(this.qS[i], tS, dt, this.runW > 0.05 ? 120 : 60, this.runW > 0.05 ? 34 : 21); const gT = quat.mul(Gp, this.qT[i]), gS = quat.mul(Gp, this.qS[i]); sk.setGlobal(jT, gT); const tAx = v3.norm(sk.off[jS]); this.tT[i] = twistAngle(sk.local[jT], tAx, first ? 0 : this.tT[i], first ? 1e3 : dt); sk.local[I['thigh_twist_' + sN]] = quat.axisAngle(tAx, -0.6 * clamp(this.tT[i], -2, 2)); sk.setGlobal(jS, gS);
      const air = quat.mul(gS, quat.axisAngle([1, 0, 0], -X[o + 6])); const fF = footF[i], fR = v3.norm(v3.cross(fF, up)); const lev = quat.mul(quat.fromBasis(fR, up, v3.neg(v3.cross(up, fR))), quat.mul(quat.axisAngle([0, 1, 0], -m * 0.14), quat.axisAngle([1, 0, 0], pitchF))); sk.setGlobal(jF, quat.slerp(air, lev, flat * Math.max(this.legW, this.runW * this.groundW))); sk.local[jB] = quat.axisAngle([1, 0, 0], X[o + 8] + 0.25 * clamp(X[o + 6] - 0.5) * -0.6); sk.one(jB);
    }

    // ---------------------------------------------------------------- 6. arms
    const dP = b.pull - this.lastPull; this.lastPull = b.pull; this.reach = first ? 0 : clamp(this.reach + (dP > 1e-5 ? 1 : -1) * dt * 6); const pullReach = bump(b.pull, 0.02, 0.45, 0.62, 0.95) * this.reach; const thrown = smoothstep(0.55, 1, b.pull) * (1 - this.canW);
    this.tog = ap(this.tog, (c.stage === 'open' ? 1 : c.stage === 'inflating' ? smoothstep(0.75, 1.5, this.hang.since) * 0.95 : /* the jerk throws the arms up, then the hands find the risers */ bt ? bt.toggles : 0), bt ? 12 : 4);
    for (let i = 0; i < 2; i++) {
      const sN = i ? 'l' : 'r', SN = i ? 'L' : 'R', m = i ? -1 : 1, o = ARM[i]; let U = v3.norm(get(X, o)), F = v3.norm(get(X, o + 3)), Hn = v3.norm(get(X, o + 6)), N = v3.norm(get(X, o + 9)); let curl = X[o + 12], thumb = X[o + 13];
      if (pullReach > 0 || thrown > 0) { if (i === 0) { const w = thrown; U = v3.norm(lerpV(U, [0.93, 0.05, 0.36], w)); F = v3.norm(lerpV(F, [0.93, 0.3, 0.2], w)); Hn = v3.norm(lerpV(Hn, [0.9, 0.4, 0.1], w)); curl = lerp(curl, 0.9 - 0.8 * smoothstep(0.85, 1, b.pull), Math.max(pullReach, w)); } else { const w = Math.max(pullReach, thrown); U = v3.norm(lerpV(U, [-0.62, 0.76, 0.1], w)); F = v3.norm(lerpV(F, [0.28, 0.95, -0.1], w)); Hn = v3.norm(lerpV(Hn, [0.35, 0.93, -0.1], w)); } }
      const cl = I['clavicle_' + sN], ua = I['upperarm_' + sN], la = I['lowerarm_' + sN], hj = I['hand_' + sN]; const lift = 0.3 * smoothstep(-0.1, 1, U[1]) + X[o + 14]; const fwd = 0.16 * clamp(-U[2]) - 0.08 * clamp(U[2]); sk.local[cl] = quat.mul(quat.axisAngle([0, 1, 0], m * fwd), quat.axisAngle([0, 0, 1], m * lift)); sk.one(cl); sk.local[ua] = quat.identity(); sk.one(ua);
      // hand constraints: list of model-space goals, strongest wins by weight
      const g = this.goal(inp, i, { cabin, ph, first, dt, pullReach: i === 0 ? pullReach : 0, gather, toModel, G, up, inv }); let wH = g.w; if (first) { this.handW[i] = wH; this.handT[i] = g.p; } this.handW[i] = first ? wH : damp(this.handW[i], wH, g.fast ? 22 : 7, dt); this.lock[i] = g.exact ? (first ? 1 : Math.min(1, this.lock[i] + dt * 2.6)) : 0; const lk = this.lock[i]; if (wH > 0.001) this.handT[i] = first || this.handW[i] < 0.02 ? g.p : v3.damp(this.handT[i], g.p, g.fast ? 40 : lerp(8, 400, lk * lk * lk), dt); if (wH > 0.001 && (!g.exact || lk < 0.9)) this.handT[i] = pushOut(this.handT[i], this.solids(inp, toModel, i)); /* on the way to a bar too, never through a helmet */ wH = this.handW[i];
      if (wH < 0.3 && this.canW < 0.5) { // nothing to do: still never inside a helmet or another jumper
        const free = v3.add(v3.mad(sk.pos[ua], quat.rotate(G, U), this.armL[0]), v3.add(v3.scale(quat.rotate(G, F), this.armL[1]), v3.scale(quat.rotate(G, Hn), 0.09))); const q = pushOut(free, this.solids(inp, toModel, i)); if (v3.dist(q, free) > 0.004) { this.handT[i] = q; wH = 1; this.handW[i] = Math.max(this.handW[i], 0.3); }
      }
      let gH: Quat | null = null;
      if (wH > 0.002) {
        const sh = sk.pos[ua]; const hs2 = sk.sockets['hand' + SN]; const grip = v3.sub(hs2.p, sk.head[hj]); const hd3 = g.dir ?? quat.rotate(G, Hn), pn = g.palm ?? quat.rotate(G, N); gH = quat.mul(frame(hd3, pn), this.restH[i]); const wrist = v3.sub(this.handT[i], quat.rotate(gH, grip)); const pole = g.pole ?? quat.rotate(G, v3.norm([m * 0.7, -0.6, 0.25])); const k = twoBone(sh, wrist, this.armL[0], this.armL[1], pole); const w = wH * smoothstep(1.5, 1.12, k.reach); wH = w; const a = quat.rotate(Gi, k.a), e = quat.rotate(Gi, k.b); U = v3.norm(lerpV(U, a, w)); F = v3.norm(lerpV(F, e, w)); curl = lerp(curl, g.curl ?? curl, w); thumb = lerp(thumb, g.thumb ?? (g.curl !== undefined ? g.curl * 0.8 : thumb), w);
      }
      let hz = v3.cross(U, F); const hl = v3.len(hz); const prev = this.hinge[i]; hz = v3.norm(v3.add(hz, v3.scale(prev, Math.max(0.02, 0.12 - hl)))); this.hinge[i] = hz; const Ug = quat.rotate(G, U), Fg = quat.rotate(G, F), hg = quat.rotate(G, hz);
      // upper arm and forearm chase their goal in the chest frame; the hand in the forearm frame, inside what a wrist can do
      const gU = quat.mul(Gi, quat.mul(frame(Ug, hg), this.restU[i])), gF = quat.mul(Gi, quat.mul(frame(Fg, hg), this.restF[i])); const V = 15; this.qU[i] = first ? gU : follow(this.qU[i], gU, dt, 45, V); this.qF[i] = first ? gF : follow(this.qF[i], gF, dt, 45, V * 1.25);
      const uAx = v3.norm(sk.off[la]), fa = v3.norm(sk.off[hj]); sk.setGlobal(ua, quat.mul(G, this.qU[i])); this.tU[i] = twistAngle(sk.local[ua], uAx, first ? 0 : this.tU[i], first ? 1e3 : dt); sk.local[I['upperarm_twist_' + sN]] = quat.axisAngle(uAx, -0.55 * clamp(this.tU[i], -2.4, 2.4)); sk.setGlobal(la, quat.mul(G, this.qF[i]));
      let q0 = quat.mul(frame(quat.rotate(G, Hn), quat.rotate(G, N)), this.restH[i]); if (gH) q0 = quat.slerp(q0, gH, wH); const lh = quat.norm(quat.mul(quat.conj(sk.rot[la]), q0)); let ta = twistAngle(lh, fa, 0); const sw0 = quat.mul(lh, quat.conj(quat.axisAngle(fa, ta))); ta = clamp(ta, -1.75, 1.75); const an = 2 * Math.acos(clamp(Math.abs(sw0[3]))); const sw = an > 1.05 ? scaleRot(sw0, 1.05 / an) : sw0;
      const gl = quat.mul(sw, quat.axisAngle(fa, ta)); this.qH[i] = first ? gl : follow(this.qH[i], gl, dt, 26, 12); sk.local[hj] = this.qH[i]; sk.one(hj); this.tH[i] = twistAngle(this.qH[i], fa, first ? 0 : this.tH[i], first ? 1e3 : dt); sk.local[I['lowerarm_twist_' + sN]] = quat.axisAngle(fa, 0.82 * clamp(this.tH[i], -2.2, 2.2));
      if (wH > 0.4 && gH && !first) { // the wrist gave way to its limits: solve the arm again for the hand as it really is, so that the palm stays on the bar
        const so = sk.sockets['hand' + SN], sh = sk.pos[ua]; for (let it = 0; it < 2; it++) { const hq = sk.rot[hj]; const wrist = v3.sub(this.handT[i], quat.rotate(hq, v3.sub(so.p, sk.head[hj]))); const k = twoBone(sh, wrist, this.armL[0], this.armL[1], g.pole ?? quat.rotate(G, v3.norm([m * 0.7, -0.6, 0.25]))); const w = clamp((wH - 0.4) / 0.4); const hz2 = v3.norm(v3.add(v3.cross(k.a, k.b), v3.scale(hg, 0.02))); const A = quat.mul(frame(k.a, hz2), this.restU[i]), B = quat.mul(frame(k.b, hz2), this.restF[i]); const tA = quat.slerp(sk.rot[ua], A, w), tB = quat.slerp(sk.rot[la], B, w); sk.setGlobal(ua, tA); sk.setGlobal(la, tB); sk.setGlobal(hj, hq); }
      }
      if (!first) { const hq = sk.rot[hj]; const a2 = follow(this.qU2[i], quat.mul(Gi, sk.rot[ua]), dt, 90, 17), f2 = follow(this.qF2[i], quat.mul(Gi, sk.rot[la]), dt, 90, 20); sk.setGlobal(ua, quat.mul(G, a2)); sk.setGlobal(la, quat.mul(G, f2)); sk.setGlobal(hj, hq); }
      this.qU2[i] = quat.mul(Gi, sk.rot[ua]); this.qF2[i] = quat.mul(Gi, sk.rot[la]);
      const cs = 6 * dt; this.curl[i] = first ? curl : this.curl[i] + clamp(damp(this.curl[i], curl, 16, dt) - this.curl[i], -cs, cs); this.thumb[i] = first ? thumb : this.thumb[i] + clamp(damp(this.thumb[i], thumb, 16, dt) - this.thumb[i], -cs, cs); curl = this.curl[i]; thumb = this.thumb[i];
      this.count[i] = wH > 0.5 ? g.count ?? -1 : -1; this.fingers(sN, SN, clamp(curl, -0.1, 1), clamp(thumb), t, sd + i * 7, g.tight ? wH : 0);
    }
    // ---------------------------------------------------------------- 7. strap ends
    const fw = q2 * 0.9 + 0.08 * this.canW; const strap = (nm: string, k: number) => { const j = I[nm]; if (j === undefined) return; sk.local[j] = euler(fw * (0.35 * noise1(t * 11, sd + k) + 0.22 * Math.sin(t * 47 + k)), fw * 0.3 * noise1(t * 13, sd + k + 1), fw * (0.3 * noise1(t * 9, sd + k + 2) + 0.18 * Math.sin(t * 39 + k * 2))); }; strap('end_chest', 200); strap('end_leg_l', 210); strap('end_leg_r', 220);
    sk.solve(1);
    { // how far the joints are bent: the shader squeezes folds out of it
      const ang = (a: V3, b0: V3) => Math.acos(clamp(v3.dot(v3.norm(a), v3.norm(b0)), -1, 1)); const f = this.flex; for (let i = 0; i < 2; i++) { const sN = i ? 'l' : 'r'; const d = (a: string, b0: string) => v3.sub(sk.pos[I[b0 + sN]], sk.pos[I[a + sN]]); f[i] = smoothstep(0.35, 1.9, ang(d('upperarm_', 'lowerarm_'), d('lowerarm_', 'hand_'))); f[2 + i] = smoothstep(0.35, 1.9, ang(d('thigh_', 'calf_'), d('calf_', 'foot_'))); f[4 + i] = smoothstep(0.35, 1.5, ang(quat.rotate(sk.rot[pel], [0, -1, 0]), d('thigh_', 'calf_'))); } f[6] = clamp(smoothstep(0.1, 0.55, -X[6]) + 0.35 * (f[4] + f[5]) * 0.8 + Math.abs(this.twist + X[7]) * 0.5);
    }
    this.fresh = false;
  }

  /** Foot placement with real steps: a foot stays where it is until the body has moved on, then swings to the new spot. */
  private plant(i: number, want: V3, face: V3, out: [V3, V3], toRef: (a: V3) => V3, fromRef: (a: V3) => V3, dirRef: (a: V3) => V3, dirModel: (a: V3) => V3, dt: number): V3 {
    let w = toRef(want); const f = dirRef(face), st = this.step; const lift: V3 = dirRef(this.levelUp); if (st && this.plantRef === 1) { const s = st, a = this.ankle; w = s.feet ? [s.feet[i][0], s.feet[i][1] + a, s.feet[i][2]] : [clamp(w[0], s.x0, s.x1), s.y + a, clamp(w[2], s.z0, s.z1)]; }
    let q = this.plants[i]; if (!q) q = this.plants[i] = { p: w, f, a: w, af: f, b: w, bf: f, s: -1, len: 0.34 };
    if (q.s < 0) { const d = v3.dist(q.p, w), other = this.plants[1 - i]; const tw = 1 - v3.dot(q.f, f); if ((d > 0.13 || tw > 0.10) && (!other || other.s < 0 || other.s > 0.8 || d > 0.42)) { q.s = 0; q.a = q.p; q.af = q.f; q.len = d > 0.5 ? 0.24 : 0.36; } }
    if (q.s >= 0) { q.s = Math.min(1, q.s + dt / q.len); q.b = w; q.bf = f; const u = q.s, e = u * u * (3 - 2 * u); q.p = v3.mad(lerpV(q.a, q.b, e), lift, Math.sin(Math.PI * u) * Math.min(0.075, 0.03 + 0.25 * v3.dist(q.a, q.b))); q.f = v3.norm(lerpV(q.af, q.bf, e)); if (u >= 1) { q.p = w; q.s = -1; } }
    out[i] = v3.norm(dirModel(q.f)); return fromRef(q.p);
  }
  /** Where in the ending this person is. All of it follows from the time since touchdown. */
  private script(inp: AnimInput, first: boolean): Beat {
    const { s, person: p, index } = inp, T = this.landT, me = index === 0, o = me ? s.stats.outcome : 'runout'; const kind: Kind = o === 'splash' ? 'wet' : o === 'slide' || o === 'tumble' ? 'low' : 'up'; const vh = Math.hypot(p.vel[0], p.vel[2]);
    if (first || T < 0.5) this.joySeed = Math.round((me ? s.stats.landingSpeed * 911 + s.stats.distanceToTarget * 577 : p.pos[0] * 31 + p.pos[2] * 17) + index * 101) & 0xffff;
    // on their feet and still: the sim starts the turn at the same moment
    const floor = kind === 'wet' ? 1.5 : kind === 'low' ? (o === 'tumble' ? 5.3 : 3.9) : me ? 1.5 : 1.9 + 0.5 * index; if (first || T < floor || vh > 0.5 && this.walk < 0.1) this.still = Math.max(floor, vh > 0.5 ? T + (vh - 0.5) / 2.6 : first && me ? 0.2 + (s.stats.landingSpeed - 0.5) / 2.6 : 0);
    if (index === 1 && T > this.still + 0.5) this.walk = 1; else if (T < this.still) this.walk = 0;
    const great = me && s.stats.distanceToTarget < 8 && s.stats.landingSink < 1.6; const b = beatAt(T, this.still, kind, this.joy ?? pickJoy(index, kind, this.joySeed, great), index, this.joySeed, this.time);
    if (index > 1 && b.q > 5.6) { const w = bump(s.player.landT, 5.0 + 0.4 * index, 5.4 + 0.4 * index, 8.2, 8.7); if (w > 0.02) { b.hands = [{ act: 'wave', w, a: s.player.landT - 5 }, null]; b.gather *= 1 - w; b.look = 'mate'; b.joyful = 0.9; } } // the player is down as well: a wave across the field
    return b;
  }
  private lidOff: Record<string, V3> = {}; private walk = 0; /** fixed variant, for the debug page */ joy: Joy | null = null;
  /** Where the canopy finds the toggle: in the hand while flying and reeling, hanging at the riser once it has been let go. Model space. */
  toggleAt(i: number): V3 { const sk = this.sk, hand = sk.socket(i ? 'handL' : 'handR'), k = this.beat ? Math.max(this.beat.toggles, this.beat.hands[i]?.act === 'reel' ? this.beat.hands[i]!.w : 0) : 1; if (k > 0.999) return hand; const G = sk.rot[sk.ix.spine_03], m = i ? -1 : 1; return v3.lerp(v3.add(sk.socket(i ? 'riserL' : 'riserR'), quat.rotate(G, [m * 0.045, -0.10, -0.075])), hand, k); }
  /** A jumper on the ground within reach, for the high five. */
  private neighbour(inp: AnimInput): Mate | null { for (const [k, m] of (inp.crew ?? []).entries()) if (k !== inp.index && m.canopy.stage === 'landed' && v3.dist(m.p.pos, inp.person.pos) < 1.9) return m; return null; }
  private feeling(cabin: boolean, landed: boolean, cue: Cueing, index: number, t: number): number {
    const who = Math.min(index, 3); if (cabin) return Math.max([0.10, 0.16, 0.30, 0.14][who] * (1 - 0.6 * smoothstep(-7, -2, t)), cue.act === 'bump' ? 0.8 * cue.w : cue.act === 'thumb' ? 0.6 * cue.w : cue.act === 'talk' ? 0.4 * cue.w : 0);
    if (landed) return clamp((this.beat?.joyful ?? 0.6) + 0.15 * this.mood.laugh); return this.canW > 0.5 ? 0.45 : [0.45, 0.28, 0.85, 0.55][who];
  }

  private fingers(s: string, S: string, curl: number, thumb: number, t: number, sd: number, tight: number) {
    const sk = this.sk, I = sk.ix, so = sk.sockets['hand' + S]; const ax = v3.norm(v3.cross(so.fingers!, so.palm!)); const fs = ['index', 'middle', 'ring', 'pinky'];
    const show = this.count[s === 'r' ? 0 : 1]; fs.forEach((f, k) => { const free = clamp(curl + (1 - tight) * (0.03 * (k - 1) + 0.05 * noise1(t * 0.8, sd + k)), -0.1, 1.05); const c = s === 'r' ? free : (this.shown[k] = this.fresh ? free : damp(this.shown[k], show < 0 ? free : k < show ? 0 : 1, show < 0 ? 16 : 11, this.lastDt)); const sp = (1 - clamp(curl * 1.6)) * [0.12, 0.03, -0.05, -0.14][k]; const a = [1.25, 1.45, 0.85]; for (let j = 0; j < 3; j++) { const q = quat.axisAngle(ax, c * a[j] - (j === 0 ? 0.12 : 0.18) * (1 - c)); sk.local[I[`${f}_0${j + 1}_${s}`]] = j === 0 ? quat.mul(quat.axisAngle(so.palm!, sp * (s === 'r' ? 1 : -1)), q) : q; } });
    thumb *= 1 + 0.75 * smoothstep(0.85, 1, curl) * smoothstep(0.7, 0.9, thumb); // a real fist: the thumb lies across the fingers
    const td = v3.norm(v3.sub(sk.head[I['thumb_02_' + s]], sk.head[I['thumb_01_' + s]])); const ta = v3.norm(v3.cross(td, so.palm!)); const across = v3.norm(so.fingers!); sk.local[I['thumb_01_' + s]] = quat.mul(quat.axisAngle(across, (s === 'r' ? 1 : -1) * 0.45 * thumb), quat.axisAngle(ta, 0.42 * thumb)); sk.local[I['thumb_02_' + s]] = quat.axisAngle(ta, 0.45 * thumb); sk.local[I['thumb_03_' + s]] = quat.axisAngle(ta, 0.6 * thumb);
  }

  /** height of the (uncorrected) root above what the feet stand on, and the local up vector */
  private floorDist(s: SimState, p: PlayerState, _hang: number): { h: number; up: V3; free: boolean } {
    const inv = quat.conj(p.quat); let up: V3; let r: { h: number; free: boolean };
    if (this.cab > 0.5) { const a = s.aircraft; const L = quat.rotate(quat.conj(a.quat), v3.sub(p.pos, a.pos)); this.floorY = this.fresh ? this.step?.y ?? 0 : this.floorY; const want = this.step?.y ?? 0; this.floorY += (want - this.floorY) * 0.12; up = quat.rotate(inv, quat.rotate(a.quat, [0, 1, 0])); r = { h: L[1] - this.floorY, free: false }; }
    else { up = quat.rotate(inv, [0, 1, 0]); r = { h: p.pos[1] - p.groundAlt, free: p.pos[1] - p.groundAlt > 1.6 }; }
    this.levelUp = up; return { ...r, up };
  }
  private floorY = 0; private eyeDir: V3 = [0, 0, -1];

  /** Helmets and shoulders a hand must not pass through, model space. */
  private solids(inp: AnimInput, toModel: (w: V3) => V3, _hand: number): { c: V3; r: number }[] {
    const sk = this.sk, out: { c: V3; r: number }[] = [{ c: v3.add(sk.pos[sk.ix.head], quat.rotate(sk.rot[sk.ix.head], [0, 0.105, -0.015])), r: this.lock[_hand] > 0 && this.lock[_hand] < 0.9 ? 0.205 : 0.178 }]; const own = out[0];
    for (const [k, m] of (inp.crew ?? []).entries()) if (k !== inp.index && v3.dist(m.p.pos, inp.person.pos) < 1.7) { const a = m.anim, hq = quat.mul(m.p.quat, a.sk.rot[a.sk.ix.head]); out.push({ c: toModel(v3.add(a.world(m.p, 'head'), quat.rotate(hq, [0, 0.105, -0.015]))), r: 0.19 }, { c: toModel(a.world(m.p, 'spine_03')), r: 0.17 }); }
    if (this.beat) { const G = sk.rot[sk.ix.spine_03], h = sk.height / 1.8; out.push({ c: v3.add(sk.pos[sk.ix.spine_03], quat.rotate(G, [0, 0.05 * h, -0.015])), r: 0.205 * h }, { c: v3.add(sk.pos[sk.ix.spine_01], quat.rotate(G, [0, 0.06 * h, -0.015])), r: 0.19 * h }); } // the hands are busy in front of the chest
    if (out.length > 1) out.push(own); return out;
  }

  private gaze(inp: AnimInput, dt: number, first: boolean, cabin: boolean, cheer: number, gather: number, ph: { hang: number }) {
    const { s, index, person: p } = inp; const t = this.time; const people = [s.player, ...s.buddies]; let target: V3 | null = this.hints.look ?? null; let w = 0.85; const eye = v3.add(p.pos, quat.rotate(p.quat, [0, 0.72, 0])); const cn = inp.canopy; const cue = this.cue; const ahead = (x: number, y: number, z: number): V3 => v3.add(p.pos, quat.rotate(p.quat, [x, y, z])); const face = (k: number): V3 => { const m = inp.crew?.[k]; return m ? m.anim.world(m.p, 'eyes') : v3.add(people[k].pos, [0, 0.6, 0]); };
    const at = this.mind.step(t); const alt = this.altiW(inp); const dn = this.world(p, 'handL');
    if (!target) {
      if (cabin) {
        const a = s.aircraft, g = AIRCRAFT_GEOMETRY[a.kind], heli = !!inp.holds?.heli; const ac = (q: V3): V3 => v3.add(a.pos, quat.rotate(a.quat, q)); const tt = s.phase === 'menu' ? -30 : s.t; const rampy = inp.holds?.layout === 'ramp'; const mates = (rampy ? [[2, 3], [0, 2], [0, 1], [0, 2]] : heli ? [[3, 1], [0, 3], [3, 0], [0, 2]] : [[1, 2], [0, 2], [0, 3], [2, 0]])[Math.min(index, 3)];
        const L = quat.rotate(quat.conj(a.quat), v3.sub(p.pos, a.pos)); const ws = L[0] >= 0 ? 1 : -1; const pane = ac([ws * 6, L[1] + 0.2, L[2] + (index % 2 ? 1.5 : -1.5)]);
        target = at < 0.34 ? face(mates[0]) : at < 0.5 ? face(mates[1]) : at < 0.68 ? pane : at < 0.86 ? ahead(0.1, 0.05, -1.6) : ac([g.door[0], 0.7, g.door[2]]);
        if (ph.hang > 0.5 && index) target = index === 1 ? (at < 0.8 ? face(0) : ac([L[0] * 3, -4, L[2] + 2])) : at < 0.55 ? face(0) : ac([L[0] * 2.4, L[1] - 0.5, L[2] - 6]);
        if (index === 0) { const D = g.door; if (tt > -17.6 && tt < -14.0) target = heli ? ac([D[0] * 12, 2.2, D[2] - 9]) : ac([D[0] * 7, 1.3, D[2] + 1]); else if (tt > -9.4 && tt < -5.4) target = ac([D[0] * 2.4, -3.4, D[2]]); else if (tt > -4.4 && tt < -2.1) target = at < 0.6 ? face(1) : ac([D[0] * 5, 0.8, D[2] - 6]); else if (tt >= -2.1) target = ac([D[0] * 4, 1.4, D[2] - 7]); }
        if (rampy) { // red light and each other; then the wall behind them turns into the sky, and nobody looks anywhere else
          const E = g.door[2], light = ac([0.15 * (index - 1), 1.7, E + 24]); if (tt < -20.4) target = at < 0.4 ? face(mates[0]) : at < 0.55 ? face(mates[1]) : at < 0.8 ? ahead(0.05, -0.5, -1.3) : ac([L[0] * 0.3, 1.9, E]); else if (tt < -9) target = at < 0.7 || tt > -16.5 && at < 0.85 ? light : face(mates[0]);
          else if (index === 1) target = tt < -5.6 ? ac([0.6, -5, E + 9]) : face(at < 0.55 ? 0 : at < 0.8 ? 2 : 3); else if (tt < -5.6) target = at < 0.6 ? light : at < 0.8 ? face(1) : face(mates[0]); else target = tt > -1.6 ? ac([L[0], 0.9, E + 16]) : at < 0.6 ? ac([L[0], -3.5, E + 26]) : face(1); if (index === 0 && tt > -20.6 && tt < -18.2) target = light;
        }
        if (cue.act === 'window') target = pane; else if (cue.act === 'bump' || cue.act === 'nod' || cue.act === 'thumb' || cue.act === 'talk') target = face(cue.mate); else if (cue.act === 'handles') target = this.world(p, cue.u < 0.5 ? 'cutaway' : 'reserve'); else if (cue.act === 'floor') target = ahead(0.05, -0.6, -0.8); else if (cue.act === 'check') { const mm = inp.crew?.[cue.mate]; if (mm) target = mm.anim.world(mm.p, cue.u < 0.5 ? 'cutaway' : 'ringL'); } else if (cue.act === 'glove' || cue.act === 'shake') target = dn; else if (cue.act === 'breath') target = ahead(0, 0.9 + 0.4 * Math.sin(Math.PI * cue.u), -4); w = 0.82;
      } else if (cn.stage === 'landed') {
        const near = this.neighbour(inp), bt = this.beat!, lens = inp.lens && v3.dist(inp.lens, p.pos) > 1.5 ? inp.lens : null; const others = people.map((q, k) => ({ q, k })).filter((x) => x.k !== index); const up = others.filter((x) => x.q.altAGL > 6 && x.q.altAGL < 900).sort((x, y) => x.q.altAGL - y.q.altAGL)[0]; const mate = index ? 0 : others.filter((x) => x.q.landT > 0).sort((x, y) => v3.dist(x.q.pos, p.pos) - v3.dist(y.q.pos, p.pos))[0]?.k ?? up?.k ?? 1;
        const front = ahead(0.5 * noise1(t * 0.3, this.seed + 41), 0.9, -9); target = bt.look === 'wing' ? cn.pos : bt.look === 'lens' ? (lens && at < 0.72 ? v3.add(lens, [0, 0.1, 0]) : front) : bt.look === 'sky' ? (up ? up.q.pos : ahead(1.5, 8, -9)) : bt.look === 'down' ? ahead(0, -0.6, -1.1) : bt.look === 'hands' ? (at < 0.7 ? dn : cn.pos) : bt.look === 'view' ? ahead(noise1(t * 0.13, this.seed + 41) * 18, 2, -14) : bt.look === 'mate' ? face(mate) : ahead(0, -1.5, -14);
        if (this.runW > 0.3 && index !== 1) target = ahead(0, -2.4, -14); if (near && this.five > 0.1) target = near.anim.world(near.p, 'eyes');
      } else if (cn.stage === 'inflating' || (cn.stage === 'open' && (this.hang.openFor < 2.1 || at > 0.88))) { target = cn.pos; w = 0.8; } // is it square, is it whole?
      else if (cn.stage === 'open') { // then the air on both sides; later the way ahead, the landing place, the others, the view, the altimeter
        const T1 = this.hang.openFor, out = at * 97 % 1 < 0.5 ? -1 : 1, on = v3.add(p.pos, [p.vel[0] * 6, p.vel[1] * 6 - 4, p.vel[2] * 6]), land: V3 = [0, p.pos[1] - p.altAGL, 0], rel = quat.rotate(quat.conj(p.quat), v3.sub(land, p.pos)); const mate = people.map((m, k) => ({ m, k, d: v3.dist(m.pos, p.pos) })).filter((m) => m.k !== index && m.m.altAGL > 6 && m.d < 420).sort((a, b) => a.d - b.d)[0];
        target = T1 < 3.6 ? ahead(-13, -3, -5) : T1 < 5 ? ahead(13, -3, -5) : at < 0.26 ? on : at < 0.5 ? (rel[2] < 0.4 * Math.abs(rel[0]) ? land : ahead(out * 9, -9, -7)) : at < 0.64 ? (mate ? mate.m.pos : ahead(out * 14, -2, -6)) : at < 0.8 ? ahead(out * 14, -1.5, -5) : at < 0.88 && index === 0 ? this.world(p, 'altimeter') : ahead(0.5, -7, -3.5);
      }
      else { const k = index === 0 ? (at < 0.5 ? 1 : at < 0.72 ? 2 : 3) : at < (index === 1 ? 0.9 : 0.55) ? 0 : at < 0.75 ? 1 : (index % 3) + 1; const d = v3.dist(people[k].pos, p.pos); target = d < 16 && k !== index ? face(k) : v3.lerp(ahead(0, 0.5, -30), v3.add(eye, [0, -8, 0]), 0.5); if (index === 0 && d >= 16) w = 0.3; w *= 1 - 0.8 * Math.max(p.pose.track, p.pose.dive); if (p.pose.pull > 0.05) w *= 0.3; }
      if (alt > 0.35) { target = this.world(p, 'altimeter'); w = 0.75; }
    }
    // eyes jump at once; the head follows, and leaves the last quarter of the way to the eyes; the torso helps with wide angles
    const real = v3.norm(quat.rotate(quat.conj(p.quat), v3.sub(target, this.fresh ? eye : this.world(p, 'eyes')))); this.eyeDir = real; const slow = v3.norm(quat.rotate(quat.conj(p.quat), v3.sub(target, eye)));
    this.look = first ? slow : v3.norm(v3.damp(this.look, slow, 3.4, dt)); const ch = euler(this.x[6], this.x[7], this.x[8]); const l = quat.rotate(quat.conj(quat.mul(euler(this.x[3], this.x[4] + this.turnY, this.x[5]), ch)), this.look);
    const yaw = Math.atan2(-l[0], Math.max(-l[2], 0.12 + 0.6 * Math.max(0, l[1]))), pitch = Math.asin(clamp(l[1], -1, 1)); const wide = clamp(Math.atan2(-l[0], -l[2]), -1.9, 1.9);
    return { yaw: clamp(yaw, -1.2, 1.2) * 0.8, pitch: clamp(pitch, -0.85, 1.0) * 0.86, w, twist: 0.24 * wide * w * (cabin ? 1 : this.beat?.look === 'wing' ? 1.1 : 0.35) };
  }

  /** 0 … 1: the left wrist is up in front of the face */
  private altiW(inp: AnimInput): number {
    const { s, index, person: p } = inp; if (this.hints.altiCheck !== undefined) return this.hints.altiCheck; const st = inp.canopy.stage; if (this.cab > 0.5) return this.cue.act === 'alti' ? this.cue.w : 0; if (s.phase === 'aircraft' || s.phase === 'menu') return 0;
    const b = p.pose; const calm = clamp(1 - Math.abs(b.turn) * 2.2) * (1 - clamp(b.track * 1.5)) * (1 - clamp(b.dive * 2)) * (b.pull > 0.01 ? 0 : 1); const per = 9.5, k = ((s.t + index * 3.7 + 2) % per + per) % per;
    if (st === 'packed' && s.t > 7) return bump(k, 6.2, 6.75, 8.0, 8.6) * calm; if (st === 'open') { const k2 = (s.t + index * 5) % 24; return index ? bump(k2, 12, 13, 14.6, 15.6) * clamp(1 - Math.max(inp.canopy.brakeL, inp.canopy.brakeR) * 3) * smoothstep(120, 200, p.altAGL) : 0; } return 0;
  }

  private goal(inp: AnimInput, i: number, o: { cabin: boolean; ph: { sit: number; crouch: number; stand: number; hang: number }; first: boolean; dt: number; pullReach: number; gather: number; toModel: (w: V3) => V3; G: Quat; up: V3; inv: Quat }): Goal {
    const { s, person: p, canopy: c, index } = inp; const sk = this.sk, m = i ? -1 : 1, h = sk.height / 1.8; const g = (a: V3) => quat.rotate(o.G, a), gn = (a: V3) => quat.rotate(o.G, v3.norm(a)); const none: Goal = { p: this.handT[i], w: 0 }; const hd = sk.rot[sk.ix.head]; const eye = sk.socket('eyes'); const f = (a: V3) => quat.rotate(hd, a), fn = (a: V3) => quat.rotate(hd, v3.norm(a)); const t = this.time;
    const alt = this.altiW(inp);
    if (alt > (o.cabin ? 0.3 : 0.001) && i === 1) return { p: v3.add(eye, f([0.02 * h, -0.1 * h, -0.37 * h])), w: o.cabin ? 1 : alt, dir: fn([0.86, 0.42, 0.12]), palm: fn([0.1, 0.12, -1]), pole: gn([-0.8, -0.55, 0.1]), curl: 0.3 };
    if (o.pullReach > 0) { const a = sk.socket('pcHandle'); return { p: a, w: o.pullReach, dir: gn([-0.35, -0.86, 0.36]), palm: gn([-0.8, 0.1, -0.5]), pole: gn([0.75, 0.1, 0.65]), curl: 0.8, fast: true }; }
    if (this.tog > 0.002 && this.canW > 0.3) {
      const own = i ? c.brakeL : c.brakeR, T1 = c.stage === 'landed' ? 99 : this.hang.openFor; /* stowed brakes are held by the risers, not by the hands */ const br = clamp(Math.max(own * smoothstep(1.0, 1.9, T1), own * smoothstep(0.42, 0.6, own)) + (c.stage === 'landed' ? 0 : this.hang.hand(i, { agl: p.altAGL, brake: Math.max(c.brakeL, c.brakeR) * smoothstep(1.0, 1.9, T1) }))); const r = sk.socket('riser' + (i ? 'L' : 'R')); const hip = sk.socket('hip' + (i ? 'L' : 'R')); const top = v3.add(r, g([m * 0.085 * h, 0.34 * h, -0.17 * h])); const bot = v3.add(hip, g([m * 0.12 * h, 0.04 * h, -0.08 * h])); const e = br * br * (3 - 2 * br) * 0.35 + br * 0.65; const ring = s.phase === 'landed' ? null : this.toggles[i]; /* where the toggle waits on the rear riser */ let start = top; if (ring) { const l = quat.rotate(quat.conj(o.G), v3.sub(o.toModel(ring), r)); l[2] = clamp(l[2], -0.16 * h, -0.07 * h); l[1] = clamp(l[1], 0.24 * h, 0.36 * h); start = v3.add(r, g(l)); } /* beside the face, never behind the head */ const q = lerpV(start, bot, e); const bow = Math.sin(e * Math.PI); const j = 0.008 * noise1(t * 1.7, this.seed + 300 + i); const flat = smoothstep(0.25, 0.9, e);
      return { p: pushOut(v3.add(q, g([m * 0.09 * bow * h, j, -0.17 * bow * h])), this.solids(inp, o.toModel, i).slice(0, 1)), w: this.tog, dir: g(v3.norm(lerpV([-0.12 * m, 0.96, -0.24], [-0.1 * m, -0.35, -0.93], flat))), palm: g(v3.norm(lerpV([-0.2 * m, -0.12, -0.97], [-0.15 * m, -0.93, 0.33], flat))), pole: g(v3.norm(lerpV([m * 0.85, -0.5, 0.1], [m * 0.7, 0.1, 0.7], flat))), curl: 0.92, fast: true, tight: true };
    }
    if (this.five > 0.02 && i === 0) { const nb = this.neighbour(inp); if (nb) { const mid = v3.add(v3.scale(v3.add(p.pos, nb.p.pos), 0.5), [0, 0.66, 0]); const a = o.toModel(mid), d = v3.norm(v3.sub(a, sk.pos[sk.ix.upperarm_r])); return { p: v3.mad(a, d, -0.03 + 0.1 * (1 - this.five)), w: this.five, dir: o.up, palm: d, pole: gn([0.8, -0.6, 0.1]), curl: 0.02, thumb: 0 }; } }
    const hb = this.beat?.hands[i]; if (hb && this.runW < 0.5) {
      const L = (n: string) => sk.pos[sk.ix[n]]; const lid = this.helmet === 'open' ? 'goggles' : 'visor'; const wing = v3.norm(v3.sub(o.toModel(c.pos), sk.pos[sk.ix.spine_03]));
      const q = handGoal(hb.act, i, hb.w, hb.a, { G: o.G, chest: L('spine_03'), head: L('head'), headRot: hd, eyes: eye, hip: [sk.socket('hipR'), sk.socket('hipL')], thigh: [L('thigh_r'), L('thigh_l')], knee: [L('calf_r'), L('calf_l')], lid: L(sk.ix[lid] === undefined ? 'head' : lid), lidRot: sk.ix[lid] === undefined ? hd : sk.rot[sk.ix[lid]], full: this.helmet !== 'open', h, up: o.up, wing }, t); return q;
    }
    if (o.gather > 0.01) { const a = t * 2.6 + i * Math.PI; const u = Math.cos(a), l = Math.sin(a); return { p: v3.add(sk.pos[sk.ix.spine_01], g([m * 0.1 + 0.02 * l, 0.1 + 0.06 * l, -0.37 - 0.12 * u])), w: o.gather, dir: gn([-0.35 * m, -0.05, -0.93]), palm: gn([-0.85 * m, -0.4, 0.1]), pole: gn([m * 0.6, -0.75, 0.25]), curl: 0.55 + 0.4 * smoothstep(-0.2, 0.4, -l) }; }
    if (!o.cabin) return none;
    const ac = s.aircraft, jt = AIRCRAFT_GEOMETRY[ac.kind].jumpers[Math.min(index, 3)], mt = s.phase === 'menu' ? -30 : s.t; if (mt > jt.exitAt - 0.10) { this.grips[i] = null; return none; }
    const act = this.act(inp, i, o); if (act) return act;
    if (inp.holds?.layout === 'ramp') { const q = this.rampHands(inp, i, o); if (q) return q; }
    // ---- hold on to the aircraft
    const H = inp.holds; const toAc = (q: V3) => quat.rotate(quat.conj(ac.quat), v3.sub(q, ac.pos)); const L = toAc(p.pos); const sit = o.ph.sit;
    if (H && H.layout !== 'ramp') {
      const sj = sk.ix['upperarm_' + (i ? 'l' : 'r')]; const shM = sk.pos[sj]; const sh = toAc(v3.add(p.pos, quat.rotate(p.quat, v3.sub(shM, this.root)))); const F3 = quat.rotate(quat.conj(ac.quat), quat.rotate(p.quat, [0, 0, -1])), R3 = quat.rotate(quat.conj(ac.quat), quat.rotate(p.quat, [1, 0, 0])); const hang = o.ph.hang, near = Math.abs(L[0] - H.door[0] * (L[0] < 0 ? 1 : -1) * (H.heli ? 1 : 1)); const atDoor = H.heli ? near < 0.75 : L[0] < -0.12 && Math.abs(L[2] - H.door[2]) < 1.2;
      const mateHold = index === 3 && i === 1 && !H.heli && mt > -6.4 && mt < -0.45 ? inp.crew?.[0] : undefined;
      if (mateHold && v3.dist(mateHold.p.pos, p.pos) < 1.15) { const q = o.toModel(mateHold.anim.world(mateHold.p, 'ringL')), q2 = o.toModel(mateHold.anim.world(mateHold.p, 'ringR')); const tg = v3.dist(q, shM) < v3.dist(q2, shM) ? q : q2; const d = v3.norm(v3.sub(tg, shM)); if (v3.dist(tg, shM) < 1.13 * (this.armL[0] + this.armL[1])) return { p: v3.mad(v3.mad(tg, o.up, 0.055), d, -0.045), w: smoothstep(1.35, 1.05, v3.dist(tg, shM) / (this.armL[0] + this.armL[1])), dir: v3.norm(v3.add(d, v3.scale(o.up, -0.25))), palm: v3.neg(o.up), pole: gn([m * 0.7, -0.7, 0.2]), curl: 0.34 }; }
      const stands = sit < 0.4; const aisle = !H.heli && stands && hang < 0.35 && L[0] > -0.62; const one = i === (index === 0 ? 1 : index === 1 ? 0 : index === 2 ? 0 : 0);
      if ((aisle && one) || (atDoor && stands) || (atDoor && H.heli && mt > -10.8)) {
        const over = aisle && !(atDoor && index === 0 && mt > -11.2); const want = over ? v3.add(v3.add(sh, [0, 0.42, 0]), v3.scale(F3, 0.16)) : v3.add(v3.add(v3.add(sh, v3.scale(F3, 0.30)), v3.scale(R3, m * 0.12)), [0, hang > 0.4 ? 0.16 : 0.02, 0]); const cur = this.grips[i];
        if (i === 0) { const other = toAc(v3.add(p.pos, quat.rotate(p.quat, v3.sub(sk.pos[sk.ix.upperarm_l], this.root)))); this.swap = crossed(H, Math.min(index, 3), L[0] < 0 ? -1 : 1, sh, other, this.swap); }
        const heads = [{ c: toAc(v3.add(this.world(p, 'head'), quat.rotate(quat.mul(p.quat, hd), [0, 0.105, -0.015]))), r: 0.19 }]; for (const [k, mm] of (inp.crew ?? []).entries()) if (k !== index && v3.dist(mm.p.pos, p.pos) < 1.3) heads.push({ c: toAc(v3.add(mm.anim.world(mm.p, 'head'), quat.rotate(quat.mul(mm.p.quat, mm.anim.sk.rot[mm.anim.sk.ix.head]), [0, 0.105, -0.015]))), r: 0.205 });
        const gr = pick(H, Math.min(index, 3), i, want, 0.78, cur?.bar ?? null, this.grips[1 - i]?.p ?? null, (b) => b.name.startsWith('over') === over, heads, this.swap);
        if (gr) { // the hand stays put on the bar and only lets go when the arm would have to stretch
          const keep = cur && cur.bar === gr.bar && v3.dist(cur.p, sh) < (this.armL[0] + this.armL[1]) * 1.05 && v3.dist(cur.p, gr.p) < 0.30 ? cur : gr; if (keep !== cur) this.lock[i] = 0; this.grips[i] = keep; const world = (q: V3) => v3.add(ac.pos, quat.rotate(ac.quat, q)); const a = o.toModel(world(keep.p)); const ax = quat.rotate(o.inv, quat.rotate(ac.quat, keep.axis)); const ov = Math.abs(keep.axis[1]) < 0.5; let ap = v3.norm(v3.sub(a, shM)); if (ov) ap = v3.norm(v3.add(v3.scale(ap, 0.45), v3.scale(v3.norm(v3.sub(quat.rotate(o.inv, quat.rotate(ac.quat, F3)), v3.scale(o.up, 0.1))), 0.6))); const n = v3.norm(v3.mad(ap, ax, -v3.dot(ap, ax)));
          const so = sk.sockets['hand' + (i ? 'L' : 'R')]; const hand = Math.sign(v3.dot(v3.cross(so.fingers!, so.palm!), so.across!)); let cAx = ax; if (!ov && v3.dot(ax, o.up) < 0) cAx = v3.neg(ax); let dir = v3.scale(v3.cross(n, cAx), hand); if (ov && v3.dot(dir, o.up) < 0) dir = v3.neg(dir); const reach = v3.dist(a, shM) / (this.armL[0] + this.armL[1] + 0.07);
          return { p: a, w: smoothstep(1.16, 1.0, reach), dir: v3.norm(dir), palm: n, pole: gn([m * 0.75, -0.65, 0.12]), curl: 0.80, thumb: 0.75, tight: true, exact: true };
        }
      }
      this.grips[i] = null;
    }
    // ---- at rest: on the thighs, or thumb in the harness while standing
    if (sit > 0.01) { const kn = sk.pos[sk.ix['calf_' + (i ? 'l' : 'r')]]; const hp = sk.pos[sk.ix['thigh_' + (i ? 'l' : 'r')]]; const d = v3.norm(v3.sub(kn, hp)); const k = 0.70 + 0.07 * noise1(t * 0.13, this.seed + 310 + i); return { p: v3.add(lerpV(hp, kn, k), v3.scale(o.up, 0.086 * h)), w: 0.95 * sit, dir: v3.norm(v3.add(d, v3.scale(g([-m, 0, 0]), 0.35 + 0.25 * noise1(t * 0.11, this.seed + 312 + i)))), palm: v3.neg(o.up), pole: gn([m * 0.9, -0.2, 0.4]), curl: 0.26 + 0.14 * noise1(t * 0.21, this.seed + 314 + i) }; }
    if (o.ph.stand + o.ph.crouch > 0.3) { const a = sk.socket('ring' + (i ? 'L' : 'R')); return { p: v3.add(a, g([m * 0.012, -0.12 * h, -0.035])), w: 0.95, dir: gn([-0.55 * m, 0.80, 0.1]), palm: gn([-0.25 * m, 0, 0.97]), pole: gn([m * 0.85, -0.5, 0.05]), curl: 0.72 }; }
    return none;
  }

  /** Red-light seats, the rail at the edge, and the line: the middle one lays both arms over the neighbours, they hold the pack in the middle. */
  private rampHands(inp: AnimInput, i: number, o: { ph: { sit: number; link?: number; run?: number; crouch: number; hang: number }; G: Quat; up: V3; inv: Quat; toModel: (w: V3) => V3 }): Goal | null {
    const sk = this.sk, m = i ? -1 : 1, h = sk.height / 1.8, t = this.time, { index, person: p, s } = inp; const g = (a: V3) => quat.rotate(o.G, a), gn = (a: V3) => quat.rotate(o.G, v3.norm(a)); const link = o.ph.link ?? 0; const shM = sk.pos[sk.ix['upperarm_' + (i ? 'l' : 'r')]]; const reach = this.armL[0] + this.armL[1];
    if ((o.ph.run ?? 0) > 0.35) return null;
    if (link > 0.12 && index !== 1) {
      const mid = index === 0; const k = mid ? (i ? 2 : 3) : 0; const mate = inp.crew?.[k]; const inner = mid || (index === 2 ? i === 0 : i === 1);
      if (mate && inner) {
        const w = smoothstep(0.12, 0.6, link);
        if (mid) { const a = o.toModel(mate.anim.world(mate.p, i ? 'ringR' : 'ringL')); const q = v3.add(a, g([m * 0.035, 0.075, 0.075])); return { p: q, w, dir: gn([m * 0.55, -0.15, -0.8]), palm: gn([0.1 * m, -0.95, -0.25]), pole: gn([m * 0.55, -0.35, 0.75]), curl: 0.34 }; }
        const a = o.toModel(mate.anim.world(mate.p, 'packTop')); return { p: v3.add(a, g([-m * 0.10, -0.03, 0.035])), w, dir: gn([m * 0.92, 0.30, -0.05]), palm: gn([0.1 * m, 0, -1]), pole: gn([m * 0.4, -0.6, 0.7]), curl: 0.22 };
      }
    }
    if (link > 0.12 && index !== 1) { const hp = sk.pos[sk.ix['thigh_' + (i ? 'l' : 'r')]]; return { p: v3.add(hp, g([m * 0.17 * h, 0.05 * h, -0.13 * h])), w: smoothstep(0.12, 0.6, link), dir: gn([-0.15 * m, -0.72, -0.66]), palm: gn([-0.96 * m, -0.1, -0.1]), pole: gn([m * 0.7, 0.1, 0.8]), curl: 0.86 }; } // the outer arm: a fist at the hip, elbow back, ready to swing
    const H = inp.holds!; const ac = s.aircraft, toAc = (q: V3) => quat.rotate(quat.conj(ac.quat), v3.sub(q, ac.pos)), out = (q: V3) => o.toModel(v3.add(ac.pos, quat.rotate(ac.quat, q))); const seat = o.ph.sit > 0.85 && i === index % 2, edge = index === 1 && !i && this.acPos[2] > 7.4;
    if (seat || edge) {
      const F3 = quat.rotate(quat.conj(ac.quat), quat.rotate(p.quat, [0, 0, -1])), R3 = quat.rotate(quat.conj(ac.quat), quat.rotate(p.quat, [1, 0, 0])); const base = seat ? v3.add(this.acPos, [0, -0.1, 0]) : toAc(v3.add(p.pos, quat.rotate(p.quat, v3.sub(shM, this.root)))); const squat = !seat && this.shift[1] < -0.2; const want = squat ? base : v3.add(v3.add(base, v3.scale(R3, m * (seat ? 0.27 : 0.4))), v3.scale(F3, 0.2)); const cur = this.grips[i];
      const gr = pick(H, Math.min(index, 3), i, want, 0.95, cur?.bar ?? null, null, (b) => (b.name === 'seat') === seat && (this.shift[1] > -0.2 || b.name !== 'wall'));
      if (gr) { const keep = cur && cur.bar === gr.bar && v3.dist(cur.p, gr.p) < (squat ? 0.08 : 0.22) ? cur : gr; if (keep !== cur) this.lock[i] = 0; this.grips[i] = keep; const a = out(keep.p), ax = quat.rotate(o.inv, quat.rotate(ac.quat, keep.axis)); const fw = quat.rotate(o.inv, quat.rotate(ac.quat, F3)); const ap = v3.norm(v3.sub(a, shM)); const n = seat ? v3.neg(o.up) : v3.norm(v3.mad(ap, ax, -v3.dot(ap, ax))); const dir = seat ? fw : v3.norm(v3.add(v3.mad(o.up, ax, -v3.dot(o.up, ax)), v3.scale(n, 0.1)));
        return { p: a, w: smoothstep(1.2, 1.04, v3.dist(a, shM) / (reach + 0.07)), dir, palm: n, pole: gn([m * 0.8, -0.5, 0.35]), curl: 0.78, thumb: 0.7, tight: true, exact: true }; }
    }
    this.grips[i] = null; void h; void t; return null;
  }

  /** The small actions of the last thirty seconds. */
  private act(inp: AnimInput, i: number, o: { G: Quat; up: V3; toModel: (w: V3) => V3 }): Goal | null {
    const cue = this.cue, sk = this.sk, m = i ? -1 : 1, h = sk.height / 1.8, t = this.time; if (!cue.act || cue.w < 0.3) return null; const g = (a: V3) => quat.rotate(o.G, a), gn = (a: V3) => quat.rotate(o.G, v3.norm(a)); const hd = sk.rot[sk.ix.head], eye = sk.socket('eyes'); const f = (a: V3) => v3.add(eye, quat.rotate(hd, v3.scale(a, h))), fn = (a: V3) => quat.rotate(hd, v3.norm(a)); const ch = sk.pos[sk.ix.spine_03]; const at = (a: V3) => v3.add(ch, g(v3.scale(a, h))); const pole = gn([m * 0.8, -0.6, 0.05]); const mate = inp.crew?.[cue.mate];
    switch (cue.act) {
      case 'handles': { if (i === 0 ? cue.u > 0.62 : cue.u < 0.34) return null; const a = sk.socket(i ? 'reserve' : 'cutaway'); const tug = 0.008 * Math.sin(cue.age * 11); return { p: v3.add(a, g([m * 0.012, tug, -0.034])), w: 1, dir: gn([-0.72 * m, 0.5, -0.2]), palm: gn([-0.22 * m, 0, 0.97]), pole, curl: 0.62 }; }
      case 'pilotchute': if (i) return null; return { p: v3.add(sk.socket('pcHandle'), g([0.02, 0, 0.0])), w: 1, dir: gn([-0.35, -0.86, 0.36]), palm: gn([-0.8, 0.1, -0.5]), pole: gn([0.75, 0.1, 0.65]), curl: 0.55 };
      case 'visor': if (i) return null; return { p: f([0.135, -0.075, 0.035]), w: 1, dir: fn([-0.25, 0.75, -0.55]), palm: fn([-0.95, 0.0, -0.1]), pole, curl: 0.24, thumb: 0.3 };
      case 'camera': if (i) return null; return { p: f([0.105, 0.21, 0.02]), w: 1, dir: fn([-0.35, 0.9, -0.2]), palm: fn([-0.9, -0.25, -0.1]), pole, curl: 0.4 };
      case 'strap': return { p: f([m * 0.052, -0.175, 0.0]), w: 1, dir: fn([-0.5 * m, 0.8, 0.2]), palm: fn([-0.55 * m, 0.1, 0.83]), pole, curl: 0.5 };
      case 'glove': { const w = at([-0.06, -0.10, -0.34]); if (i) return { p: w, w: 1, dir: gn([0.75, 0.25, -0.6]), palm: gn([0.1, -0.95, 0.2]), pole, curl: 0.45 }; return { p: v3.add(w, g([0.0 - 0.055 + 0.012 * Math.sin(cue.age * 7), 0.022, 0.085])), w: 1, dir: gn([-0.8, 0.1, -0.55]), palm: gn([-0.1, -0.95, -0.2]), pole, curl: 0.72 }; }
      case 'shake': { const q = Math.sin(t * 24 + i * 1.3); return { p: at([m * 0.20, -0.16 + 0.018 * q, -0.30]), w: 1, dir: gn([0.1 * m, -0.35 + 0.5 * q, -0.9]), palm: gn([-0.2 * m, -0.9, 0.3 + 0.5 * q]), pole, curl: 0.12 + 0.1 * q }; }
      case 'check': { // hands on the partner's handles and chest strap, a firm tug
        if (!mate) return null; const a = o.toModel(mate.anim.world(mate.p, i ? 'cutaway' : 'reserve')); const from = sk.pos[sk.ix['upperarm_' + (i ? 'l' : 'r')]]; if (v3.dist(a, from) > 0.66) return null; const d = v3.norm(v3.sub(a, from)); return { p: v3.add(v3.mad(a, d, -0.05), g([0, 0.02 * Math.sin(cue.age * 9 + i), 0.012 * Math.sin(cue.age * 13)])), w: 1, dir: v3.norm(v3.add(d, v3.scale(o.up, 0.4))), palm: v3.norm(v3.add(d, v3.scale(o.up, -0.5))), pole, curl: 0.55 }; }
      case 'count': { if (!i) return null; const n = cue.age < 0.95 ? 3 : cue.age < 1.75 ? 2 : cue.age < 2.4 ? 1 : 0; const chop = smoothstep(2.35, 2.6, cue.age); return { p: at([-0.30 - 0.04 * chop, 0.30 - 0.18 * chop, -0.30 - 0.20 * chop]), w: 1, dir: gn([-0.05, 1 - 0.9 * chop, -0.1 - 0.9 * chop]), palm: gn([0.1, -0.3 * chop, -1 + 0.9 * chop]), pole, curl: 1 - chop, count: n ? n : 4, thumb: 0.9, fast: true }; }
      case 'thumb': if (i) return null; return { p: at([0.16, 0.10, -0.38]), w: 1, dir: gn([-0.75, 0.05, -0.62]), palm: gn([-0.6, 0.0, 0.8]), pole, curl: 1, thumb: -0.45 };
      case 'talk': if (i !== inp.index % 2) return null; return { p: at([m * (0.17 + 0.03 * noise1(t * 1.6, this.seed + 320)), -0.05 + 0.06 * noise1(t * 1.9, this.seed + 321), -0.34 + 0.04 * noise1(t * 1.4, this.seed + 322)]), w: 1, dir: gn([-0.2 * m, 0.45, -0.85]), palm: gn([-0.75 * m, 0.45, 0.2]), pole, curl: 0.2 + 0.12 * noise1(t * 2.2, this.seed + 323) };
      case 'tap': { if (!mate) return null; const from = sk.pos[sk.ix['upperarm_' + (i ? 'l' : 'r')]]; const q = o.toModel(mate.anim.world(mate.p, 'ringL')), q2 = o.toModel(mate.anim.world(mate.p, 'ringR')); const a = v3.dist(q, from) < v3.dist(q2, from) ? q : q2; const oth = sk.pos[sk.ix['upperarm_' + (i ? 'r' : 'l')]]; if (v3.dist(a, from) > v3.dist(a, oth) || v3.dist(a, from) > 0.72) return null; const d = v3.norm(v3.sub(a, from)); return { p: v3.mad(v3.mad(a, o.up, 0.05 + 0.03 * Math.abs(Math.sin(cue.age * 8))), d, -0.05), w: 1, dir: d, palm: v3.neg(o.up), pole, curl: 0.12, fast: true }; }
      case 'bump': {
        if (!mate) return null; const rel = v3.sub(o.toModel(mate.p.pos), this.root); const side = rel[0] > 0 ? 0 : 1; if (i !== side) return null; const ac = inp.s.aircraft; const mid = v3.scale(v3.add(inp.person.pos, mate.p.pos), 0.5); const pt = v3.add(mid, quat.rotate(ac.quat, [0, 0.40, 0.10])); const a = o.toModel(pt); const d = v3.norm(v3.sub(a, sk.pos[sk.ix['upperarm_' + (i ? 'l' : 'r')]])); const punch = 0.10 * (1 - smoothstep(0.32, 0.42, cue.u)) + 0.07 * smoothstep(0.52, 0.7, cue.u); return { p: v3.mad(a, d, -0.056 - punch), w: 1, dir: d, palm: gn([-0.3 * m, -0.9, 0.1]), pole: gn([m * 0.7, -0.7, 0.2]), curl: 1, fast: true };
      }
    }
    return null;
  }
}
void DEG;

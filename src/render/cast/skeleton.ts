// Runtime skeleton: identity bind rotations (every joint's axes are the model axes at rest), so a joint rotation is simply
// "how far this bone turned from the rest pose, in model axes". Model axes: +X right, +Y up, -Z forward, origin between the soles.
import { quat, v3 } from '../../engine/math.ts';
import type { Quat, V3 } from '../../engine/math.ts';

export interface Socket { p: V3; j: number[]; w: number[]; palm?: V3; fingers?: V3; across?: V3; up?: V3; n?: V3; r?: number }
export interface CastJson { build: string; height: number; joints: { name: string; parent: number; head: V3; tail: V3 }[]; sockets: Record<string, Socket>; materials: string[] }

/** Orthonormal frame with +Y along `d` and +X as close to `h` as possible. */
export function frame(d: V3, h: V3): Quat {
  const y = v3.norm(d); const k = v3.dot(h, y); let x: V3 = [h[0] - y[0] * k, h[1] - y[1] * k, h[2] - y[2] * k];
  if (v3.len(x) < 1e-4) x = Math.abs(y[0]) < 0.9 ? v3.cross([0, 0, 1], y) : v3.cross([0, 1, 0], y);
  x = v3.norm(x); return quat.fromBasis(x, y, v3.cross(x, y));
}
/** Rotation of `q` about unit axis `a` (swing-twist decomposition). */
export function twistOf(q: Quat, a: V3): Quat {
  const d = q[0] * a[0] + q[1] * a[1] + q[2] * a[2]; const l = Math.hypot(d, q[3]); if (l < 1e-6) return [0, 0, 0, 1];
  const s = q[3] < 0 ? -1 : 1; return [(a[0] * d * s) / l, (a[1] * d * s) / l, (a[2] * d * s) / l, (q[3] * s) / l];
}
export const scaleRot = (q: Quat, k: number): Quat => { const w = Math.min(1, Math.max(-1, q[3])); const a = Math.acos(Math.abs(w)) * 2 * (w < 0 ? -1 : 1); const s = Math.hypot(q[0], q[1], q[2]); return s < 1e-6 ? [0, 0, 0, 1] : quat.axisAngle([q[0] / s, q[1] / s, q[2] / s], a * k); };

export class Skeleton {
  readonly n: number; readonly parent: number[]; readonly head: V3[]; readonly tail: V3[]; readonly off: V3[]; readonly ix: Record<string, number> = {}; readonly sockets: Record<string, Socket>; readonly height: number;
  /** pose: local rotations, then global rotations and positions in model space */
  readonly local: Quat[]; readonly rot: Quat[]; readonly pos: V3[];
  constructor(j: CastJson) {
    this.n = j.joints.length; this.parent = j.joints.map((q) => q.parent); this.head = j.joints.map((q) => q.head); this.tail = j.joints.map((q) => q.tail); this.sockets = j.sockets; this.height = j.height;
    j.joints.forEach((q, i) => { this.ix[q.name] = i; }); this.off = this.head.map((h, i) => (this.parent[i] < 0 ? h : v3.sub(h, this.head[this.parent[i]])));
    this.local = this.head.map(() => quat.identity()); this.rot = this.head.map(() => quat.identity()); this.pos = this.head.map((h) => v3.copy(h));
  }
  /** joints are stored parent-first */
  solve(from = 0) { for (let i = from; i < this.n; i++) this.one(i); }
  one(i: number) {
    const p = this.parent[i]; if (p < 0) { this.rot[i] = this.local[i]; return; }
    const q = this.rot[p]; const o = quat.rotate(q, this.off[i]); const a = this.pos[p]; this.pos[i] = [a[0] + o[0], a[1] + o[1], a[2] + o[2]]; this.rot[i] = quat.mul(q, this.local[i]);
  }
  /** set the global rotation of joint i (its parent must be solved) */
  setGlobal(i: number, g: Quat) { const p = this.parent[i]; this.local[i] = quat.norm(quat.mul(quat.conj(this.rot[p]), g)); this.one(i); }
  /** skinned position of a socket, model space */
  socket(name: string): V3 {
    const s = this.sockets[name]; const o: V3 = [0, 0, 0];
    s.j.forEach((j, k) => { const r = quat.rotate(this.rot[j], v3.sub(s.p, this.head[j])); const w = s.w[k]; const p = this.pos[j]; o[0] += (p[0] + r[0]) * w; o[1] += (p[1] + r[1]) * w; o[2] += (p[2] + r[2]) * w; });
    return o;
  }
  len(a: string, b: string) { return v3.dist(this.head[this.ix[a]], this.head[this.ix[b]]); }
}

/** Two-bone IK. Returns the two bone directions; `pole` is where the middle joint should bend towards. */
export function twoBone(root: V3, target: V3, l1: number, l2: number, pole: V3): { a: V3; b: V3; reach: number } {
  const d = v3.sub(target, root); const raw = v3.len(d); const L = Math.min(Math.max(raw, Math.abs(l1 - l2) + 0.01), (l1 + l2) * 0.9985); const u = raw > 1e-5 ? v3.scale(d, 1 / raw) : ([0, -1, 0] as V3);
  const c = (l1 * l1 + L * L - l2 * l2) / (2 * l1 * L); const s = Math.sqrt(Math.max(0, 1 - c * c)); const k = v3.dot(pole, u); let p: V3 = [pole[0] - u[0] * k, pole[1] - u[1] * k, pole[2] - u[2] * k]; if (v3.len(p) < 1e-4) p = v3.cross(u, [1, 0, 0]); p = v3.norm(p);
  const a: V3 = [u[0] * c + p[0] * s, u[1] * c + p[1] * s, u[2] * c + p[2] * s]; const end = v3.scale(u, L); return { a, b: v3.norm([end[0] - a[0] * l1, end[1] - a[1] * l1, end[2] - a[2] * l1]), reach: raw / (l1 + l2) };
}

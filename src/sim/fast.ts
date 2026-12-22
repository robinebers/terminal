// In-place variants of the math kit for the 120 Hz inner loops (no garbage). Same conventions as src/engine/math.ts.
import type { Quat, V3 } from '../engine/math.ts';

export const G0 = 9.80665;

/** out = q * v (body → world) */
export function rotate(out: V3, q: Quat, vx: number, vy: number, vz: number): V3 {
  const x = q[0], y = q[1], z = q[2], w = q[3];
  const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
  out[0] = vx + w * tx + y * tz - z * ty;
  out[1] = vy + w * ty + z * tx - x * tz;
  out[2] = vz + w * tz + x * ty - y * tx;
  return out;
}

/** out = q⁻¹ * v (world → body) */
export function unrotate(out: V3, q: Quat, vx: number, vy: number, vz: number): V3 {
  const x = -q[0], y = -q[1], z = -q[2], w = q[3];
  const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
  out[0] = vx + w * tx + y * tz - z * ty;
  out[1] = vy + w * ty + z * tx - x * tz;
  out[2] = vz + w * tz + x * ty - y * tx;
  return out;
}

/** Rotate q in place by the world-frame angular velocity (rad/s) over dt. Exact for constant rate. */
export function spin(q: Quat, wx: number, wy: number, wz: number, dt: number): Quat {
  const rate = Math.sqrt(wx * wx + wy * wy + wz * wz);
  const half = rate * dt * 0.5;
  const s = rate > 1e-9 ? Math.sin(half) / rate : dt * 0.5;
  const ax = wx * s, ay = wy * s, az = wz * s, aw = Math.cos(half);
  const x = q[0], y = q[1], z = q[2], w = q[3];
  const nx = aw * x + ax * w + ay * z - az * y;
  const ny = aw * y - ax * z + ay * w + az * x;
  const nz = aw * z + ax * y - ay * x + az * w;
  const nw = aw * w - ax * x - ay * y - az * z;
  const l = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz + nw * nw);
  q[0] = nx * l; q[1] = ny * l; q[2] = nz * l; q[3] = nw * l;
  return q;
}

/** World-frame rotation vector (axis · angle) that takes `a` to `b` along the short way. */
export function rotVec(out: V3, a: Quat, b: Quat): V3 {
  // d = b * conj(a)
  const ax = -a[0], ay = -a[1], az = -a[2], aw = a[3];
  let x = b[3] * ax + b[0] * aw + b[1] * az - b[2] * ay;
  let y = b[3] * ay - b[0] * az + b[1] * aw + b[2] * ax;
  let z = b[3] * az + b[0] * ay - b[1] * ax + b[2] * aw;
  let w = b[3] * aw - b[0] * ax - b[1] * ay - b[2] * az;
  if (w < 0) { x = -x; y = -y; z = -z; w = -w; }
  const s = Math.sqrt(x * x + y * y + z * z);
  const k = s > 1e-7 ? (2 * Math.atan2(s, w)) / s : 2;
  out[0] = x * k; out[1] = y * k; out[2] = z * k;
  return out;
}

export const copy3 = (o: V3, a: V3) => { o[0] = a[0]; o[1] = a[1]; o[2] = a[2]; };
export const copy4 = (o: Quat, a: Quat) => { o[0] = a[0]; o[1] = a[1]; o[2] = a[2]; o[3] = a[3]; };
export const set3 = (o: V3, x: number, y: number, z: number): V3 => { o[0] = x; o[1] = y; o[2] = z; return o; };

/** Shortest signed difference between two compass headings, degrees, in (-180, 180]. */
export const angDiff = (to: number, from: number) => {
  const d = (((to - from) % 360) + 540) % 360 - 180;
  return d === -180 ? 180 : d;
};

/**
 * Compass heading a body "faces": head direction for a belly flyer, chest direction for someone upright, back direction for a
 * head-down flyer. Continuous through all three.
 */
export function bodyHeading(q: Quat): number {
  const x = q[0], y = q[1], z = q[2], w = q[3];
  const yx = 2 * (x * y - z * w), yy = 1 - 2 * (x * x + z * z), yz = 2 * (y * z + x * w);
  const zx = 2 * (x * z + y * w), zz = 1 - 2 * (x * x + y * y);
  const hx = yx - zx * yy, hz = yz - zz * yy;
  return ((Math.atan2(hx, -hz) * 180) / Math.PI + 360) % 360;
}

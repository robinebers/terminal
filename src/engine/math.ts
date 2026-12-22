// Math kit. Positions are JS doubles (V3 = plain number[3]); matrices are column-major Float32Array(16).
//
// WORLD AXES: +X east, +Y up (metres above mean sea level), +Z south. North is -Z. Origin x=z=0 is the landing target.
// LOCAL AXES (camera, aircraft, skydiver, canopy): +X right, +Y up, -Z forward.

export type V3 = [number, number, number];
export type Quat = [number, number, number, number]; // x, y, z, w
export type M4 = Float32Array;

export const DEG = Math.PI / 180;
export const EARTH_R = 6371000;

export const clamp = (x: number, a = 0, b = 1) => (x < a ? a : x > b ? b : x);
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const invLerp = (a: number, b: number, x: number) => clamp((x - a) / (b - a));
export const smoothstep = (a: number, b: number, x: number) => {
  const t = clamp((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
export const smootherstep = (a: number, b: number, x: number) => {
  const t = clamp((x - a) / (b - a));
  return t * t * t * (t * (t * 6 - 15) + 10);
};
/** Frame-rate independent exponential approach. `rate` in 1/s. */
export const damp = (a: number, b: number, rate: number, dt: number) => lerp(b, a, Math.exp(-rate * dt));

export const v3 = {
  add: (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  mul: (a: V3, b: V3): V3 => [a[0] * b[0], a[1] * b[1], a[2] * b[2]],
  scale: (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s],
  /** a + b * s */
  mad: (a: V3, b: V3, s: number): V3 => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s],
  dot: (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  len: (a: V3) => Math.hypot(a[0], a[1], a[2]),
  dist: (a: V3, b: V3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]),
  norm: (a: V3): V3 => {
    const l = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / l, a[1] / l, a[2] / l];
  },
  lerp: (a: V3, b: V3, t: number): V3 => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)],
  damp: (a: V3, b: V3, rate: number, dt: number): V3 => {
    const k = Math.exp(-rate * dt);
    return [lerp(b[0], a[0], k), lerp(b[1], a[1], k), lerp(b[2], a[2], k)];
  },
  neg: (a: V3): V3 => [-a[0], -a[1], -a[2]],
  copy: (a: V3): V3 => [a[0], a[1], a[2]],
};

export const quat = {
  identity: (): Quat => [0, 0, 0, 1],
  axisAngle: (axis: V3, rad: number): Quat => {
    const s = Math.sin(rad / 2);
    return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(rad / 2)];
  },
  /** a * b : applies b first, then a. */
  mul: (a: Quat, b: Quat): Quat => [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ],
  conj: (q: Quat): Quat => [-q[0], -q[1], -q[2], q[3]],
  norm: (q: Quat): Quat => {
    const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
    return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
  },
  rotate: (q: Quat, v: V3): V3 => {
    const [x, y, z, w] = q;
    const tx = 2 * (y * v[2] - z * v[1]);
    const ty = 2 * (z * v[0] - x * v[2]);
    const tz = 2 * (x * v[1] - y * v[0]);
    return [v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx];
  },
  slerp: (a: Quat, b: Quat, t: number): Quat => {
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let s = 1;
    if (d < 0) { d = -d; s = -1; }
    let ka = 1 - t, kb = t;
    if (d < 0.9995) {
      const th = Math.acos(d), si = Math.sin(th);
      ka = Math.sin((1 - t) * th) / si;
      kb = Math.sin(t * th) / si;
    }
    kb *= s;
    return quat.norm([a[0] * ka + b[0] * kb, a[1] * ka + b[1] * kb, a[2] * ka + b[2] * kb, a[3] * ka + b[3] * kb]);
  },
  damp: (a: Quat, b: Quat, rate: number, dt: number): Quat => quat.slerp(a, b, 1 - Math.exp(-rate * dt)),
  /** Orientation whose local -Z points along `fwd` and whose +Y is as close to `up` as possible. */
  look: (fwd: V3, up: V3 = [0, 1, 0]): Quat => {
    const f = v3.norm(fwd);
    let r = v3.cross(f, up);
    if (v3.len(r) < 1e-6) r = v3.cross(f, Math.abs(f[1]) > 0.9 ? [0, 0, -1] : [0, 1, 0]);
    r = v3.norm(r);
    const u = v3.cross(r, f);
    return quat.fromBasis(r, u, v3.neg(f));
  },
  /** From orthonormal basis columns (local X, Y, Z in world space). */
  fromBasis: (x: V3, y: V3, z: V3): Quat => {
    const m00 = x[0], m10 = x[1], m20 = x[2], m01 = y[0], m11 = y[1], m21 = y[2], m02 = z[0], m12 = z[1], m22 = z[2];
    const t = m00 + m11 + m22;
    let q: Quat;
    if (t > 0) {
      const s = Math.sqrt(t + 1) * 2;
      q = [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, s / 4];
    } else if (m00 > m11 && m00 > m22) {
      const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
      q = [s / 4, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s];
    } else if (m11 > m22) {
      const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
      q = [(m01 + m10) / s, s / 4, (m12 + m21) / s, (m02 - m20) / s];
    } else {
      const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
      q = [(m02 + m20) / s, (m12 + m21) / s, s / 4, (m10 - m01) / s];
    }
    return quat.norm(q);
  },
  /** Compass heading (deg, clockwise from north), pitch up (deg), roll right (deg). */
  hpr: (heading: number, pitch = 0, roll = 0): Quat =>
    quat.mul(
      quat.axisAngle([0, 1, 0], -heading * DEG),
      quat.mul(quat.axisAngle([1, 0, 0], pitch * DEG), quat.axisAngle([0, 0, 1], -roll * DEG)),
    ),
  integrate: (q: Quat, angVelWorld: V3, dt: number): Quat => {
    const a = v3.len(angVelWorld) * dt;
    if (a < 1e-9) return q;
    return quat.norm(quat.mul(quat.axisAngle(v3.norm(angVelWorld), a), q));
  },
};

/** Unit vector for a compass heading in degrees. */
export const headingDir = (deg: number): V3 => [Math.sin(deg * DEG), 0, -Math.cos(deg * DEG)];
export const headingOf = (v: V3) => (Math.atan2(v[0], -v[2]) / DEG + 360) % 360;

export const m4 = {
  identity: (): M4 => new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
  mul: (a: ArrayLike<number>, b: ArrayLike<number>): M4 => {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++)
      for (let r = 0; r < 4; r++)
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    return o;
  },
  /** translation * rotation * scale */
  trs: (t: V3, q: Quat, s: number | V3 = 1): M4 => {
    const [x, y, z, w] = q;
    const sx = typeof s === 'number' ? s : s[0], sy = typeof s === 'number' ? s : s[1], sz = typeof s === 'number' ? s : s[2];
    return new Float32Array([
      (1 - 2 * (y * y + z * z)) * sx, 2 * (x * y + z * w) * sx, 2 * (x * z - y * w) * sx, 0,
      2 * (x * y - z * w) * sy, (1 - 2 * (x * x + z * z)) * sy, 2 * (y * z + x * w) * sy, 0,
      2 * (x * z + y * w) * sz, 2 * (y * z - x * w) * sz, (1 - 2 * (x * x + y * y)) * sz, 0,
      t[0], t[1], t[2], 1,
    ]);
  },
  /** Rotation-only view matrix (inverse of the camera orientation). Camera-relative rendering keeps translation out. */
  viewRot: (q: Quat): M4 => m4.trs([0, 0, 0], quat.conj(q)),
  /** Reversed-Z, infinite far. depth = near / viewDistance. */
  perspective: (fovY: number, aspect: number, near: number): M4 => {
    const f = 1 / Math.tan(fovY / 2);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, 0, -1, 0, 0, near, 0]);
  },
  /** Orthographic, reversed-Z (near → 1, far → 0). Symmetric around the origin of light space. */
  orthoRZ: (halfW: number, halfH: number, near: number, far: number): M4 =>
    new Float32Array([1 / halfW, 0, 0, 0, 0, 1 / halfH, 0, 0, 0, 0, 1 / (far - near), 0, 0, 0, far / (far - near), 1]),
  invert: (m: ArrayLike<number>): M4 => {
    const a = Array.from(m) as number[];
    const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = a;
    const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11;
    const b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12, b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30;
    const b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    const d = 1 / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
    return new Float32Array([
      (a11 * b11 - a12 * b10 + a13 * b09) * d, (a02 * b10 - a01 * b11 - a03 * b09) * d,
      (a31 * b05 - a32 * b04 + a33 * b03) * d, (a22 * b04 - a21 * b05 - a23 * b03) * d,
      (a12 * b08 - a10 * b11 - a13 * b07) * d, (a00 * b11 - a02 * b08 + a03 * b07) * d,
      (a32 * b02 - a30 * b05 - a33 * b01) * d, (a20 * b05 - a22 * b02 + a23 * b01) * d,
      (a10 * b10 - a11 * b08 + a13 * b06) * d, (a01 * b08 - a00 * b10 - a03 * b06) * d,
      (a30 * b04 - a31 * b02 + a33 * b00) * d, (a21 * b02 - a20 * b04 - a23 * b00) * d,
      (a11 * b07 - a10 * b09 - a12 * b06) * d, (a00 * b09 - a01 * b07 + a02 * b06) * d,
      (a31 * b01 - a30 * b03 - a32 * b00) * d, (a20 * b03 - a21 * b01 + a22 * b00) * d,
    ]);
  },
  transform: (m: ArrayLike<number>, v: V3, w = 1): V3 => [
    m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * w,
    m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * w,
    m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * w,
  ],
};

/** Deterministic PRNG (mulberry32). */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Smooth 1D value noise in [-1, 1], C2-continuous. Handy for camera shake and body sway. */
export function noise1(x: number, seed = 0): number {
  const h = (n: number) => {
    let t = Math.imul((n | 0) ^ (seed * 374761393), 668265263);
    t = Math.imul(t ^ (t >>> 13), 1274126177);
    return (((t ^ (t >>> 16)) >>> 0) / 4294967295) * 2 - 1;
  };
  const i = Math.floor(x), f = x - i;
  return lerp(h(i), h(i + 1), f * f * f * (f * (f * 6 - 15) + 10));
}
export const fbm1 = (x: number, seed = 0, octaves = 3) => {
  let s = 0, a = 0.5;
  for (let i = 0; i < octaves; i++, x *= 2.03, a *= 0.5) s += a * noise1(x, seed + i * 17);
  return s;
};

/**
 * Sun position (NOAA). Returns the unit vector TOWARD the sun in world axes plus azimuth/elevation in degrees.
 */
export function sunPosition(dateUTC: Date, latDeg: number, lonDeg: number) {
  const jd = dateUTC.getTime() / 86400000 + 2440587.5;
  const T = (jd - 2451545) / 36525;
  const L0 = (280.46646 + T * (36000.76983 + T * 0.0003032)) % 360;
  const M = 357.52911 + T * (35999.05029 - 0.0001537 * T);
  const e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T);
  const C = Math.sin(M * DEG) * (1.914602 - T * (0.004817 + 0.000014 * T)) + Math.sin(2 * M * DEG) * (0.019993 - 0.000101 * T) + Math.sin(3 * M * DEG) * 0.000289;
  const omega = 125.04 - 1934.136 * T;
  const lambda = L0 + C - 0.00569 - 0.00478 * Math.sin(omega * DEG);
  const eps0 = 23 + (26 + (21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60) / 60;
  const eps = eps0 + 0.00256 * Math.cos(omega * DEG);
  const decl = Math.asin(Math.sin(eps * DEG) * Math.sin(lambda * DEG));
  const y = Math.tan((eps * DEG) / 2) ** 2;
  const eot = (4 / DEG) * (y * Math.sin(2 * L0 * DEG) - 2 * e * Math.sin(M * DEG) + 4 * e * y * Math.sin(M * DEG) * Math.cos(2 * L0 * DEG) - 0.5 * y * y * Math.sin(4 * L0 * DEG) - 1.25 * e * e * Math.sin(2 * M * DEG));
  const min = dateUTC.getUTCHours() * 60 + dateUTC.getUTCMinutes() + dateUTC.getUTCSeconds() / 60;
  const ha = ((min + eot + 4 * lonDeg) / 4 - 180) * DEG;
  const lat = latDeg * DEG;
  const sinEl = Math.sin(lat) * Math.sin(decl) + Math.cos(lat) * Math.cos(decl) * Math.cos(ha);
  const el = Math.asin(sinEl);
  const az = Math.atan2(-Math.sin(ha) * Math.cos(decl), Math.sin(decl) * Math.cos(lat) - Math.cos(decl) * Math.sin(lat) * Math.cos(ha));
  const azDeg = ((az / DEG) + 360) % 360;
  const elDeg = el / DEG;
  // refraction near the horizon
  const refr = elDeg > -0.6 && elDeg < 85 ? 1.02 / Math.tan((elDeg + 10.3 / (elDeg + 5.11)) * DEG) / 60 : 0;
  const e2 = (elDeg + refr) * DEG;
  const d = headingDir(azDeg);
  return { dir: [d[0] * Math.cos(e2), Math.sin(e2), d[2] * Math.cos(e2)] as V3, azimuth: azDeg, elevation: elDeg + refr };
}

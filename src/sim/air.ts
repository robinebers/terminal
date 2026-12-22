// The air: temperature-shifted ISA, the site's wind profile, turbulence.
import { DEG, clamp, noise1 } from '../engine/math.ts';
import type { V3 } from '../engine/math.ts';
import type { SiteDef } from '../sites/types.ts';
import { G0 } from './fast.ts';

const R_AIR = 287.053;
const LAPSE = 0.0065;
const ISA_T0 = 288.15;
const ISA_P0 = 101325;
const EXPO = G0 / (R_AIR * LAPSE);

export const isaPressure = (alt: number) => ISA_P0 * Math.pow(1 - (LAPSE * alt) / ISA_T0, EXPO);

export class Air {
  readonly lzAlt: number;
  private t0: number;
  private p0: number;
  private alt: Float64Array;
  private wx: Float64Array;
  private wz: Float64Array;
  private surfaceSpeed: number;

  constructor(site: SiteDef) {
    this.lzAlt = site.lzAlt;
    this.t0 = site.tempC + 273.15;
    this.p0 = isaPressure(site.lzAlt);
    const n = site.wind.length;
    this.alt = new Float64Array(n);
    this.wx = new Float64Array(n);
    this.wz = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const w = site.wind[i];
      this.alt[i] = w.alt;
      // "from" 0° (north) blows toward +Z (south)
      this.wx[i] = -Math.sin(w.from * DEG) * w.speed;
      this.wz[i] = Math.cos(w.from * DEG) * w.speed;
    }
    this.surfaceSpeed = site.wind[0]?.speed ?? 0;
  }

  /** Kelvin */
  temperature(altMSL: number): number {
    return Math.max(216.65, this.t0 - LAPSE * (altMSL - this.lzAlt));
  }

  /** kg/m³ */
  density(altMSL: number): number {
    const t = Math.max(200, this.t0 - LAPSE * (altMSL - this.lzAlt));
    return (this.p0 * Math.pow(t / this.t0, EXPO)) / (R_AIR * t);
  }

  /** Mean wind velocity (the way the air moves) at a height above the landing area. */
  mean(out: V3, h: number): V3 {
    const a = this.alt, n = a.length;
    out[1] = 0;
    if (n === 0) { out[0] = out[2] = 0; return out; }
    if (h <= a[0] || n === 1) { out[0] = this.wx[0]; out[2] = this.wz[0]; return out; }
    for (let i = 1; i < n; i++) {
      if (h <= a[i]) {
        const k = (h - a[i - 1]) / (a[i] - a[i - 1]);
        out[0] = this.wx[i - 1] + (this.wx[i] - this.wx[i - 1]) * k;
        out[2] = this.wz[i - 1] + (this.wz[i] - this.wz[i - 1]) * k;
        return out;
      }
    }
    out[0] = this.wx[n - 1]; out[2] = this.wz[n - 1];
    return out;
  }

  /**
   * Wind including turbulence. Gusts have two octaves (≈ 60 m and ≈ 18 m eddies), carried with the mean wind and strongest in the
   * lowest ~300 m above the local terrain; the free atmosphere keeps only a faint residual.
   */
  wind(out: V3, x: number, y: number, z: number, agl: number, t: number, gust = 1): V3 {
    this.mean(out, y - this.lzAlt);
    if (gust <= 0) return out;
    const near = Math.exp(-Math.max(0, agl) / 260);
    const speed = Math.sqrt(out[0] * out[0] + out[2] * out[2]);
    const sigma = gust * (0.12 + near * (0.18 + 0.2 * Math.max(speed, this.surfaceSpeed)));
    // position in the frame of the moving air, so eddies are flown through rather than flickering in place
    const s = (x - out[0] * t) * 0.71 + (z - out[2] * t) * 0.71 + y * 0.35;
    const a = s / 60 + t * 0.05, b = s / 18 + t * 0.11;
    out[0] += sigma * (noise1(a, 3) + 0.5 * noise1(b, 5));
    out[2] += sigma * (noise1(a + 31.7, 7) + 0.5 * noise1(b + 11.3, 9));
    // vertical gusts vanish at the ground
    out[1] += 0.7 * sigma * clamp(agl / 60) * (noise1(a + 77.1, 13) + 0.5 * noise1(b + 53.9, 15));
    return out;
  }
}

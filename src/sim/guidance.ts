// Canopy guidance shared by the autopilot and the companions: hold upwind of trouble, enter a final into the surface wind at the
// right height, track the line, flare is left to the caller.
import { DEG, clamp, smoothstep } from '../engine/math.ts';
import { angDiff } from './fast.ts';

export interface GuideOut {
  /** desired air heading, degrees */
  heading: number;
  /** 0 … 1 symmetric brakes for glide-slope control */
  brake: number;
  stage: 'hold' | 'approach' | 'final';
}

export class CanopyGuide {
  readonly out: GuideOut = { heading: 0, brake: 0, stage: 'hold' };
  /** compass heading of the final leg, into the surface wind */
  finalHeading = 0;
  private tx = 0;
  private tz = 0;
  private wx = 0;
  private wz = 0;
  private vh = 12.6;
  private vs = 5.1;
  private turnDir = 1;
  /** height at which the final starts */
  private hf = 95;

  /**
   * @param vh,vs trim horizontal and vertical speed of the wing in this air
   * @param wx,wz mean wind in the lowest few hundred metres
   */
  setup(tx: number, tz: number, wx: number, wz: number, approachHeading: number, vh: number, vs: number, turnDir = 1) {
    this.tx = tx; this.tz = tz; this.wx = wx; this.wz = wz; this.vh = vh; this.vs = vs; this.turnDir = turnDir;
    this.hf = 95 * Math.sqrt(vs / 5.1);
    const s = Math.hypot(wx, wz);
    this.finalHeading = s > 0.4 ? (Math.atan2(-wx, wz) / DEG + 360) % 360 : approachHeading;
    this.out.stage = 'hold';
  }

  update(x: number, z: number, agl: number): GuideOut {
    const o = this.out, thin = Math.max(1, (this.vs / 5.2) ** 1.5);
    const fx = Math.sin(this.finalHeading * DEG), fz = -Math.cos(this.finalHeading * DEG);
    const head = -(this.wx * fx + this.wz * fz); // headwind on final
    const gs = Math.max(2, this.vh - head);
    // allow for the flare: the last few metres float ~22 m
    const float = 14;
    const run = (gs * this.hf) / this.vs + float;
    const px = this.tx - fx * run, pz = this.tz - fz * run;
    const dx = px - x, dz = pz - z, d = Math.hypot(dx, dz);

    if (o.stage === 'hold' || o.stage === 'approach') {
      // time to the final-approach point through the moving air
      const ux = d > 1 ? dx / d : fx, uz = d > 1 ? dz / d : fz;
      const along = this.wx * ux + this.wz * uz, cross = this.wx * -uz + this.wz * ux;
      const v = Math.sqrt(Math.max(4, this.vh * this.vh - cross * cross)) + along;
      const turn = Math.abs(angDiff(Math.atan2(ux, -uz) / DEG, this.finalHeading));
      const need = this.hf + (d / Math.max(2, v)) * this.vs + (9 + turn * 0.2) * thin; // turning costs more height in thin air
      if (agl < need) o.stage = 'approach';
      if (o.stage === 'approach' && (d < 32 || agl < this.hf + 8)) o.stage = 'final';
      const direct = Math.atan2(ux, -uz) / DEG;
      const crab = Math.asin(clamp(-(cross) / this.vh, -0.8, 0.8)) / DEG;
      if (o.stage === 'hold' && d < 260) {
        // lazy circles around the final-approach point, ~95 m radius
        const R = 95;
        const inward = clamp((d - R) / 60, -1, 1) * 62;
        o.heading = direct + this.turnDir * (90 - inward);
      } else o.heading = direct + crab;
      o.brake = 0;
      return o;
    }

    // final: converge on the line through the target, trade excess height with brakes and shallow S-turns
    const rx = this.tx - x, rz = this.tz - z;
    const togo = rx * fx + rz * fz;
    const off = rx * -fz + rz * fx; // + = line is to the right
    const reach = (Math.max(0, agl - 3.5) / this.vs) * gs + float;
    const excess = reach - togo;
    const crossW = this.wx * -fz + this.wz * fx;
    let cut = clamp(off / 48, -1, 1) * 42 * clamp(agl / 30, 0.25, 1) - (Math.asin(clamp(crossW / this.vh, -0.8, 0.8)) / DEG);
    if (excess > 34 && agl > 38) cut += Math.sin(agl * 0.075) * clamp(excess / 1.7, 0, 72);
    if (togo < 0 && agl > 45) cut += this.turnDir * 150; // passed it with height to spare: come around
    o.heading = this.finalHeading + cut;
    // braked flight flattens nothing in still air but shortens the ground run into wind
    // hands go up well before the ground: the flare needs full flying speed, not a wing diving out of the brakes
    o.brake = clamp((excess - 6) / 46, 0, 0.55) * smoothstep(13 * thin, 30 * thin, agl);
    return o;
  }
}

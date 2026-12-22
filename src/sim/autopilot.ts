// A tidy jump flown through the same Input as a person: for demos, attract mode, captures and the tests.
import { DEG, clamp, damp, smoothstep } from '../engine/math.ts';
import type { V3 } from '../engine/math.ts';
import type { Sim } from './sim.ts';
import type { Input } from './types.ts';
import { STAND_H } from './geometry.ts';
import { CanopyGuide } from './guidance.ts';
import { angDiff } from './fast.ts';

/**
 * Where to aim so that the feet come down on the cross: metres beyond (+) or before (-) it along the final. How far a wing floats after the
 * flare depends on air density, slope and wind; these are solved over the real terrain by `node tools/landings.ts --aim`.
 */
const AIM: Record<string, number> = { palm: 20, alps: -4, canyon: -19, everest: -46, giza: 21 };

export interface AutopilotOptions {
  /** overrides AIM */
  aim?: number;
  /** 'show' = turns and a track in freefall; 'calm' = hands off until the pull */
  style?: 'show' | 'calm';
  /** where to land, world x,z (default the target) */
  target?: [number, number];
}

export interface Autopilot {
  readonly input: Input;
  /** call once per frame before sim.step */
  update(dt: number): Input;
  reset(): void;
}

export function createAutopilot(sim: Sim, opts: AutopilotOptions = {}): Autopilot {
  const show = (opts.style ?? 'show') === 'show';
  const target = opts.target ?? [0, 0];
  const guide = new CanopyGuide();
  const w: V3 = [0, 0, 0];
  let ready = false, flare = 0, flaring = false, clock = -Infinity, base = 0, lastAgl = 0, rise = 0, thin = 1;
  const input: Input = { x: 0, y: 0, toggleL: 0, toggleR: 0, boost: false, pull: false, lookYaw: 0, lookPitch: 0 };

  const ease = (x: number, a: number, b: number) => smoothstep(a, a + 0.8, x) * (1 - smoothstep(b - 0.8, b, x));

  function freefall(dt: number) {
    const s = sim.state, p = s.player;
    input.pull = Math.min(p.altAGL, p.altimeter) <= s.site.deployAGL;
    input.toggleL = input.toggleR = 0;
    // place the figures by the height still available, so short jumps get a shorter programme
    const floor = Math.max(1700, s.site.deployAGL + 500), room = (p.altimeter - floor) / 55; // seconds left before breakoff
    let x = 0, y = 0;
    input.boost = false;
    if (show && s.phase === 'freefall') {
      if (p.altimeter > floor && base === 0) base = s.t + room; // time at which breakoff height arrives
      const u = (s.t - 9) / Math.max(12, base - 9); // 0 … 1 over the working time
      if (u > 0) {
        x += 0.42 * ease(u * 24, 3, 6.6) - 0.42 * ease(u * 24, 7.4, 11);
        input.boost = u > 0.5 && u < 0.82;
        y += input.boost ? 0.25 : 0;
      }
    }
    input.x = damp(input.x, x, 6, dt);
    input.y = damp(input.y, y, 6, dt);
  }

  function canopy(dt: number) {
    const s = sim.state, p = s.player, agl = p.altAGL - STAND_H;
    input.pull = false;
    input.boost = false;
    input.y = 0;
    if (!ready) {
      ready = true;
      sim.air.mean(w, 120);
      const k = thin = Math.sqrt(1.15 / sim.air.density(s.site.lzAlt + 200)); // wings fly faster in thin air
      guide.setup(target[0], target[1], w[0], w[2], p.heading, 12.7 * k, 5.2 * k, 1);
      const far = opts.aim ?? (opts.target ? 0 : AIM[s.site.id] ?? 0), f = guide.finalHeading * DEG;
      if (far) guide.setup(target[0] + Math.sin(f) * far, target[1] - Math.cos(f) * far, w[0], w[2], p.heading, 12.7 * k, 5.2 * k, 1);
    }
    const o = guide.update(p.pos[0], p.pos[2], p.altimeter - STAND_H);
    // steer the wing's own heading, with its turn rate as damping (the wing answers a toggle about a second late)
    const q = sim.canopy.q, om = sim.canopy.om;
    const course = Math.atan2(-2 * (q[0] * q[2] + q[3] * q[1]), 1 - 2 * (q[0] * q[0] + q[1] * q[1])) / DEG;
    const err = angDiff(o.heading, course);
    const d = om[1] / DEG; // + = turning left
    // how fast the ground really comes up: the wing's own sink plus the slope it flies over
    if (dt > 0 && s.timeScale > 0 && lastAgl > 0) rise = damp(rise, clamp((lastAgl - agl) / (dt * s.timeScale) - p.fallRate, -2, 2.5), 6, dt);
    lastAgl = agl;
    const sinking = Math.max(1, s.canopy.sink + rise);
    if (!flaring && agl < sinking * 1.06 * Math.max(1, thin ** 2.4)) flaring = true; // more speed to get rid of: begin higher
    // pull as fast as the ground comes up, pause while floating: on a falling slope a flare by the clock would end in the air
    if (flaring) flare = Math.min(1, flare + (p.fallRate + rise > 0.5 + 0.95 * Math.max(0, agl) ? dt / 0.95 : dt / 5));
    let turn = clamp(err / 95 + d * 0.0085, -0.55, 0.55);
    if (agl < 30) turn = clamp(turn, -0.3, 0.3);
    if (flaring) turn *= 0.15;
    turn *= smoothstep(2.5, 5, s.phaseT);
    input.x = damp(input.x, turn, 5, dt);
    const both = Math.max(o.brake * (flaring ? 0 : 1), flare);
    input.toggleL = input.toggleR = damp(input.toggleL, both, flaring ? 14 : 2.5, dt);
  }

  return {
    input,
    reset() {
      ready = flaring = false;
      flare = base = rise = lastAgl = 0;
      guide.out.stage = 'hold';
      Object.assign(input, { x: 0, y: 0, toggleL: 0, toggleR: 0, boost: false, pull: false });
    },
    update(dt) {
      const s = sim.state;
      if (s.t < clock - 1) this.reset(); // a new jump
      clock = s.t;
      if (s.phase === 'exit' || s.phase === 'freefall') freefall(dt);
      else if (s.phase === 'canopy') canopy(dt);
      else {
        input.pull = input.boost = false;
        input.x = damp(input.x, 0, 4, dt); input.y = damp(input.y, 0, 4, dt);
        input.toggleL = damp(input.toggleL, 0, 2, dt); input.toggleR = damp(input.toggleR, 0, 2, dt);
      }
      return input;
    },
  };
}

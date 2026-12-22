// A quiet hand on the toggles: whoever lets go under the canopy is flown to the target, and has the wing back the moment they steer.
import { clamp } from '../engine/math.ts';
import { createAutopilot, type Autopilot } from '../sim/index.ts';
import type { Sim } from '../sim/sim.ts';
import type { Input } from '../sim/types.ts';

const WAIT = 4.5; // seconds without a touch before it takes over

export class Assist {
  /** 0 … 1: how much the wing flies itself right now */ amount = 0;
  private sim: Sim; private pilot: Autopilot; private idle = 0; private stale = true;
  constructor(sim: Sim) { this.sim = sim; this.pilot = createAutopilot(sim, { style: 'calm' }); }
  /** call every frame of a live jump; returns what the simulation should get */
  blend(dt: number, hand: Input, on: boolean): Input {
    const s = this.sim.state; if (!on || s.phase !== 'canopy') { this.amount = this.idle = 0; this.stale = true; return hand; }
    const busy = Math.abs(hand.x) > 0.04 || Math.abs(hand.y) > 0.04 || hand.toggleL > 0.04 || hand.toggleR > 0.04 || hand.boost;
    if (busy) { this.idle = 0; this.stale = true; this.amount = Math.max(0, this.amount - dt * 5); if (this.amount === 0) return hand; }
    else { this.idle += dt; if (this.idle < WAIT) return hand; if (this.stale) { this.stale = false; this.pilot.reset(); } this.amount = Math.min(1, this.amount + dt / 1.2); }
    const a = this.pilot.update(dt), k = this.amount; const add = (h: number, p: number) => clamp(h + p * k, -1, 1);
    return { ...hand, x: add(hand.x, a.x), toggleL: Math.max(hand.toggleL, a.toggleL * k), toggleR: Math.max(hand.toggleR, a.toggleR * k) };
  }
}

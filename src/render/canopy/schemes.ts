// Colourways. Linear-light albedos of dyed zero-porosity nylon; no maker's marks.
import type { V3 } from '../../engine/math.ts';

export interface Scheme {
  name: string;
  /** colours of the nine cells, left to right */ top: V3[]; bottom: V3[];
  rib: V3; tape: V3; stab: V3; slider: V3; chute: V3; riser: V3; toggle: V3; line: V3; bag: V3;
}

const c = {
  white: [0.7, 0.71, 0.72], ice: [0.55, 0.62, 0.68], black: [0.014, 0.014, 0.016], graphite: [0.055, 0.06, 0.068], navy: [0.012, 0.03, 0.115],
  royal: [0.016, 0.075, 0.42], teal: [0.01, 0.2, 0.24], orange: [0.74, 0.165, 0.012], coral: [0.72, 0.1, 0.05], red: [0.5, 0.016, 0.018],
  yellow: [0.76, 0.47, 0.018], lime: [0.42, 0.62, 0.03], sand: [0.6, 0.47, 0.3], plum: [0.14, 0.018, 0.12],
} satisfies Record<string, V3>;
const mirror = (a: V3, b: V3, d: V3, e: V3, f: V3): V3[] => [a, b, d, e, f, e, d, b, a];
const kit = { rib: c.white as V3, line: [0.62, 0.6, 0.55] as V3, bag: c.black as V3 };

export const SCHEMES: Scheme[] = [
  // player: warm, made to glow against a low sun
  { ...kit, name: 'Ember', top: mirror(c.navy, c.orange, c.white, c.orange, c.navy), bottom: mirror(c.navy, c.orange, c.white, c.orange, c.orange), tape: c.navy, stab: c.navy, slider: c.orange, chute: c.navy, riser: c.black, toggle: c.orange },
  { ...kit, name: 'Tide', top: mirror(c.white, c.teal, c.teal, c.white, c.teal), bottom: mirror(c.white, c.teal, c.teal, c.white, c.white), tape: c.graphite, stab: c.white, slider: c.teal, chute: c.white, riser: c.navy, toggle: c.white },
  { ...kit, name: 'Signal', top: mirror(c.yellow, c.graphite, c.yellow, c.graphite, c.black), bottom: mirror(c.yellow, c.graphite, c.yellow, c.yellow, c.graphite), tape: c.black, stab: c.black, slider: c.yellow, chute: c.black, riser: c.black, toggle: c.yellow },
  { ...kit, name: 'Alpenglow', top: mirror(c.red, c.red, c.coral, c.sand, c.white), bottom: mirror(c.red, c.red, c.coral, c.sand, c.white), tape: c.white, stab: c.red, slider: c.red, chute: c.red, riser: c.graphite, toggle: c.red },
];

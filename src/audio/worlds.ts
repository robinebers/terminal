// What makes each dive sound like itself: the air, the headgear, the machine, the line set, and the place in layers by height.
import type { SiteId } from '../sites/types.ts';
import type { V3 } from '../engine/math.ts';

export interface AudioSource { kind: string; pos: V3; gain: number }
export interface World {
  /** `body` scales the pitch of the roar; `rumble`, `hiss`, `flap` its parts; `cavity` = resonance of the helmet shell in Hz and its strength; `shell` = how much the headgear dulls the highs, 0 … 1 */
  wind: { body: number; rumble: number; hiss: number; flap: number; cavity: number; ring: number; shell: number; air: number; suit: number };
  /** blades per rotor, engines, pulse sharpness, gear whine ratio and level, exhaust rasp; loudness and near distance outside; cabin level */
  craft: { blades: number; engines: 1 | 2 | 4; edge: number; whine: number; whineGain: number; rasp: number; loud: number; near: number; cabin: number; ext: 'ext' | 'cab' };
  /** line diameter relative to 2.2 mm Spectra, how loudly they sing, cloth overhead */
  lines: { d: number; gain: number; cloth: number };
  /** distant hum: fades in from `from` metres to full at `full` */
  hum: { from: number; full: number; gain: number };
  /** near-ground bed and an optional second one that is always in the air */
  bed: number; second?: { loop: string; canopy: number; ground: number; cabin: number };
  /** continuous point sources: loop, metres to −6 dB, gain, playback rate */
  spots: Record<string, [string, number, number, number]>;
  /** occasional calls: sprite, mean gap in s, gain, reach in m, playback rate, height above which they are not heard */
  cries: Record<string, [string, number, number, number, number, number]>;
  /** used when the game supplies no source of that kind; y above the landing area */
  fixed: AudioSource[];
  breath: number;
}
export const WORLDS: Record<SiteId, World> = {
  // humid sea air, open-face helmet: round, close, the collar flapping
  palm: {
    wind: { body: 0.86, rumble: 1.1, hiss: 0.72, flap: 1.35, cavity: 0, ring: 0, shell: 0, air: 0.9, suit: 1 }, craft: { blades: 3, engines: 2, edge: 1, whine: 1, whineGain: 1, rasp: 0.6, loud: 0.5, near: 9, cabin: 1, ext: 'cab' }, lines: { d: 0.85, gain: 0.8, cloth: 0.9 },
    hum: { from: 2600, full: 500, gain: 0.30 }, bed: 0.9, spots: { crowd: ['crowd', 9, 0.34, 1], traffic: ['traffic', 260, 0.3, 1], club: ['club', 170, 0.34, 1], boat: ['boat', 26, 0.4, 1], jetski: ['jetski', 60, 0.42, 1], flags: ['flutter_slow', 6, 0.12, 1.2] }, cries: { gull: ['gull', 7, 0.3, 34, 1, 260] },
    fixed: [{ kind: 'crowd', pos: [14, 1.5, 9], gain: 0.5 }, { kind: 'traffic', pos: [1150, 10, 1250], gain: 1 }, { kind: 'club', pos: [-420, 4, 620], gain: 1 }, { kind: 'jetski', pos: [-650, 0, 240], gain: 0.7 }, { kind: 'gull', pos: [-60, 22, 70], gain: 0.6 }], breath: 1,
  },
  // cold, clean, full-face helmet: tight, a shell that hums
  alps: {
    wind: { body: 1.02, rumble: 0.8, hiss: 1.05, flap: 0.75, cavity: 245, ring: 0.9, shell: 0.16, air: 0.8, suit: 0.8 }, craft: { blades: 3, engines: 1, edge: 1, whine: 1, whineGain: 1, rasp: 0.5, loud: 0.62, near: 9, cabin: 1, ext: 'ext' }, lines: { d: 1, gain: 1, cloth: 1 },
    hum: { from: 2200, full: 300, gain: 0.26 }, bed: 1, spots: { waterfall: ['waterfall', 150, 0.6, 1], crowd: ['crowd', 7, 0.2, 1], flags: ['flutter_slow', 6, 0.12, 1.1] }, cries: { cow: ['cow', 2, 0.2, 60, 1, 520], moo: ['moo', 24, 0.22, 90, 1, 260], train: ['train', 75, 0.3, 900, 1, 1100], church: ['church', 80, 0.22, 1300, 1, 900], chough: ['cow', 60, 0, 1, 1, 0] },
    fixed: [{ kind: 'waterfall', pos: [-480, 60, -712], gain: 1 }, { kind: 'cow', pos: [70, 1, -60], gain: 0.5 }, { kind: 'moo', pos: [90, 1, -70], gain: 0.6 }, { kind: 'train', pos: [520, 260, -500], gain: 1 }, { kind: 'church', pos: [120, 20, -1250], gain: 1 }], breath: 1,
  },
  // hot, dry, thin; goggles that whistle, sand in the seams
  canyon: {
    wind: { body: 1.2, rumble: 0.7, hiss: 1.3, flap: 1.05, cavity: 2150, ring: 0.35, shell: 0, air: 1.15, suit: 1.15 }, craft: { blades: 3, engines: 1, edge: 1.35, whine: 1.18, whineGain: 1.6, rasp: 1.5, loud: 0.5, near: 9, cabin: 0.92, ext: 'cab' }, lines: { d: 1.15, gain: 1.25, cloth: 0.85 },
    hum: { from: 1900, full: 250, gain: 0.2 }, bed: 0.8, second: { loop: 'gusts', canopy: 0.10, ground: 0.2, cabin: 0 }, spots: { river: ['river', 320, 0.42, 1], crowd: ['crowd', 6, 0.14, 1], flags: ['flutter_slow', 6, 0.14, 1.3] }, cries: { raven: ['raven', 13, 0.36, 70, 1, 700] },
    fixed: [{ kind: 'river', pos: [250, -390, -900], gain: 1 }, { kind: 'raven', pos: [120, 60, 80], gain: 0.6 }], breath: 1,
  },
  // half an atmosphere: less weight, more edge; hood and mask, your own breath louder than the wind
  everest: {
    wind: { body: 1.42, rumble: 0.45, hiss: 1.12, flap: 0.5, cavity: 420, ring: 1.3, shell: 0.3, air: 0.75, suit: 1.35 }, craft: { blades: 3, engines: 1, edge: 1.5, whine: 1.22, whineGain: 2.2, rasp: 0.9, loud: 0.55, near: 8, cabin: 0.9, ext: 'ext' }, lines: { d: 1.3, gain: 1.5, cloth: 1.25 },
    hum: { from: 3200, full: 900, gain: 0.3 }, bed: 0.85, second: { loop: 'high', canopy: 0.09, ground: 0.13, cabin: 0.12 }, spots: { flags: ['flags', 7, 0.46, 1], crowd: ['crowd', 5, 0.12, 1] }, cries: { yak: ['yak', 3.4, 0.2, 40, 1, 420], horns: ['horns', 42, 0.32, 900, 1, 1100], dog: ['dog', 15, 0.2, 260, 1, 520], bowls: ['bowls', 36, 0.12, 300, 1, 380] },
    fixed: [{ kind: 'flags', pos: [12, 4, -8], gain: 0.7 }, { kind: 'yak', pos: [-60, 1, 45], gain: 0.5 }, { kind: 'horns', pos: [420, 90, -900], gain: 1 }, { kind: 'dog', pos: [500, 40, -760], gain: 1 }, { kind: 'bowls', pos: [-160, 20, 260], gain: 1 }], breath: 1.9,
  },
  // dust and mass: a heavy suit, a wide low roar, everything a size bigger
  giza: {
    wind: { body: 0.7, rumble: 1.5, hiss: 0.6, flap: 0.95, cavity: 160, ring: 0.8, shell: 0.1, air: 1.25, suit: 0.85 }, craft: { blades: 4, engines: 4, edge: 0.9, whine: 0.8, whineGain: 1.2, rasp: 1.1, loud: 0.85, near: 20, cabin: 1.35, ext: 'ext' }, lines: { d: 1.55, gain: 0.9, cloth: 1.5 },
    hum: { from: 3400, full: 700, gain: 0.42 }, bed: 0.8, spots: { city: ['city', 1500, 0.34, 1], vendors: ['vendors', 60, 0.3, 1], crowd: ['crowd', 7, 0.2, 1], horse: ['hooves', 11, 0.3, 1], camel: ['hooves', 6, 0.14, 0.8], flags: ['flutter_slow', 6, 0.12, 0.9] }, cries: { camel: ['camel', 13, 0.32, 60, 1, 300], horse: ['horse', 17, 0.32, 80, 1, 300] },
    fixed: [{ kind: 'city', pos: [2600, 20, -500], gain: 1 }, { kind: 'vendors', pos: [210, 3, -240], gain: 0.8 }, { kind: 'camel', pos: [46, 1.5, -38], gain: 0.7 }, { kind: 'horse', pos: [-52, 1.5, 30], gain: 0.7 }, { kind: 'crowd', pos: [12, 1.5, -14], gain: 0.4 }], breath: 1,
  },
};

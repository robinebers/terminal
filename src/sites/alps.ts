import type { SiteDef } from './types.ts';

/**
 * A ridge of high pressure after the first autumn snowfall. The valley atmosphere is still decoupled at mid-morning: cold air
 * and shreds of mist on the floor, a hint of up-valley breeze from Lake Brienz (N), and a steady WSW wind above the crests
 * (~3,000 m MSL = 2,200 m AGL). On jump run the nose points up the valley, at the Breithorn, with the
 * Jungfrau wall to the left.
 */
export const alps: SiteDef = {
  id: 'alps',
  name: 'The Valley',
  place: 'Lauterbrunnen, Bernese Oberland',
  country: 'Switzerland',
  tagline: 'Between seventy-two waterfalls and the wall of the Jungfrau.',
  lat: 46.5832,
  lon: 7.9114,
  lzAlt: 810,
  timeUTC: '2026-10-04T10:10:00Z', // sun az ~159°, el ~37°: the east wall's shadow has drawn back about 200 m from the target
  timeLabel: '12:10 CEST · 4 OCT',
  exitAGL: 3790,
  aircraft: 'as350',
  jumpRun: { heading: 160, airspeed: 21 }, // ground track; crabbed into the WSW wind the nose points at ~188°
  wind: [
    { alt: 0, from: 8, speed: 1.2 },
    { alt: 150, from: 6, speed: 2.0 },
    { alt: 700, from: 350, speed: 1.6 },
    { alt: 1400, from: 285, speed: 2.4 },
    { alt: 2200, from: 255, speed: 5.5 },
    { alt: 3000, from: 248, speed: 8 },
    { alt: 4000, from: 245, speed: 10.5 },
    { alt: 6000, from: 245, speed: 17 },
  ],
  tempC: 8,
  atmosphere: {
    mie: 13, // times the cleanest air there is (Bruneton): a very clear day, not a vacuum
    mieHeight: 1100,
    mieG: 0.76,
    mieTint: [0.98, 0.99, 1.0],
    ozone: 1.05,
    groundAlbedo: [0.17, 0.2, 0.16],
    mist: { base: 560, top: 960, density: 0.00035 },
  },
  clouds: [
    { kind: 'valleyfog', base: 985, top: 1215, coverage: 0.3, density: 0.013, scale: 900, seed: 21 },
    { kind: 'cumulus', base: 2650, top: 3150, coverage: 0.11, density: 0.045, scale: 850, seed: 22 },
    { kind: 'cirrus', base: 9000, top: 9800, coverage: 0.3, density: 0.0006, scale: 18000, seed: 23 },
  ],
  ev: 0,
  grade: { temp: 0.02, tint: 0, saturation: 0.94, contrast: 0.9 },
  snow: { line: 2300, fade: 260, amount: 0.9 },
  deployAGL: 1200,
  credits: ['Map data © OpenStreetMap contributors (ODbL)'],
};

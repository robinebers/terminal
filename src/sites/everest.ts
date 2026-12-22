import type { SiteDef } from './types.ts';

/**
 * Early-November morning after the monsoon has left: the subtropical jet sits over the summit (40+ m/s at 8,800 m, hence the
 * plume) while the Khumbu below 5,000 m is nearly calm. The last cold air of the night still drains off the slopes of Khumbila and down
 * the airstrip, so everybody lands uphill, into it. A sea of cloud fills the lower Dudh Koshi. On jump run the nose, and
 * then the jumper, faces Everest and Lhotse (bearing 47°).
 */
export const everest: SiteDef = {
  id: 'everest',
  name: 'The Roof',
  place: 'Syangboche, Khumbu Himalaya',
  country: 'Nepal',
  tagline: 'Step out at 23,000 feet, face to face with Everest.',
  lat: 27.8113,
  lon: 86.7127,
  lzAlt: 3760,
  timeUTC: '2026-11-04T02:00:00Z', // sun az 119.3°, el 18.3°
  timeLabel: '07:45 NPT · 4 NOV',
  exitAGL: 3250,
  aircraft: 'b3everest',
  jumpRun: { heading: 72, airspeed: 17 }, // ground track; crabbed into the westerly the nose points at 47°
  wind: [
    { alt: 0, from: 312, speed: 1.6 },
    { alt: 150, from: 312, speed: 2.0 },
    { alt: 700, from: 296, speed: 2.4 },
    { alt: 1400, from: 280, speed: 5 },
    { alt: 2300, from: 278, speed: 9 },
    { alt: 3250, from: 282, speed: 13.5 },
    { alt: 5000, from: 282, speed: 38 },
  ],
  tempC: -2,
  atmosphere: {
    mie: 22, // times the cleanest air there is (Bruneton): a very clear day, not a vacuum
    mieHeight: 1600,
    mieG: 0.75,
    mieTint: [1.0, 0.99, 0.97],
    ozone: 1.0,
    groundAlbedo: [0.3, 0.3, 0.3],
    mist: { base: 1800, top: 3050, density: 0.0002 },
  },
  clouds: [
    { kind: 'stratus', base: 2350, top: 2900, coverage: 0.74, density: 0.04, scale: 2400, seed: 41 },
    { kind: 'cumulus', base: 5150, top: 5650, coverage: 0.07, density: 0.045, scale: 800, seed: 42 },
    { kind: 'cirrus', base: 11500, top: 12300, coverage: 0.25, density: 0.0005, scale: 22000, seed: 43 },
  ],
  ev: 0,
  grade: { temp: 0.02, tint: 0, saturation: 0.95, contrast: 0.94 },
  snow: { line: 5250, fade: 350, amount: 0.75 },
  deployAGL: 1400,
  credits: ['Map data © OpenStreetMap contributors (ODbL)'],
};

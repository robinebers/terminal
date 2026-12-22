import type { SiteDef } from './types.ts';

/**
 * Late-August monsoon evening. South-westerly flow aloft around the Four Corners high, a deep dry-adiabatic mixed layer over the
 * plateau (cumulus bases near 4,000 m MSL, i.e. ~2,900 m above the Tonto), dying thermals, and a light up-canyon breeze on the
 * platform. Air is clean desert air with a little dust. The rims stand ~950 m above the landing area.
 */
export const canyon: SiteDef = {
  id: 'canyon',
  name: 'The Canyon',
  place: 'Tonto Platform, Grand Canyon',
  country: 'Arizona, USA',
  tagline: 'Fall through two billion years of burning stone.',
  lat: 36.0905,
  lon: -112.1225,
  lzAlt: 1150,
  timeUTC: '2026-08-22T00:52:00Z', // sun az ~272°, el ~13°: walls blazing, target still lit
  timeLabel: '17:52 MST · 21 AUG',
  exitAGL: 3750,
  aircraft: 'caravan',
  jumpRun: { heading: 238, airspeed: 49 },
  wind: [
    { alt: 0, from: 262, speed: 2.2 },
    { alt: 150, from: 258, speed: 3.2 },
    { alt: 900, from: 240, speed: 4.2 },
    { alt: 1400, from: 228, speed: 6.5 },
    { alt: 2500, from: 226, speed: 8 },
    { alt: 4000, from: 222, speed: 10 },
    { alt: 6000, from: 218, speed: 13 },
  ],
  tempC: 32,
  atmosphere: {
    mie: 7.5, // times the cleanest air there is (Bruneton): a very clear day, not a vacuum
    mieHeight: 2100,
    mieG: 0.77,
    mieTint: [1.0, 0.955, 0.9],
    ozone: 1.0,
    groundAlbedo: [0.3, 0.21, 0.15],
  },
  clouds: [
    { kind: 'cumulus', base: 3300, top: 4420, coverage: 0.14, density: 0.055, scale: 2100, seed: 31 },
    { kind: 'altocumulus', base: 6900, top: 7300, coverage: 0.14, density: 0.005, scale: 1500, seed: 32 },
    { kind: 'cirrus', base: 11000, top: 12000, coverage: 0.3, density: 0.0006, scale: 20000, seed: 33 },
  ],
  ev: 0,
  grade: { temp: 0.05, tint: 0.01, saturation: 0.92, contrast: 1.0 },
  deployAGL: 1200,
  credits: ['Map data © OpenStreetMap contributors (ODbL)'],
};

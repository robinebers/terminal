import type { SiteDef } from './types.ts';

/**
 * Late February on the desert edge of Cairo, an hour before sunset. The dust of the day hangs in a ~1.5 km mixed layer, warm and
 * strongly forward-scattering toward the low sun. A light northerly comes up from the delta near the ground and backs to the
 * north-west aloft. Dry air: small flat cumulus at the top of the mixed layer and a veil of jet-stream cirrus.
 *
 * The aircraft runs east, straight away from the low sun, so that the light falls through the open ramp all the way up the hold. The
 * jumpers leave over the empty desert, come about into the line of flight, and from then on the pyramids stand ahead of them in full
 * evening light, with twenty million people behind: through the freefall, the whole glide and the landing.
 */
export const giza: SiteDef = {
  id: 'giza',
  name: 'The Pyramids',
  place: 'Giza Plateau, Cairo',
  country: 'Egypt',
  tagline: 'Run off the ramp of a Hercules, above forty-five centuries.',
  lat: 29.9727, // bare gravel and sand 520 m west of Menkaure, falling 4 degrees to the south
  lon: 31.1229,
  lzAlt: 89,
  timeUTC: '2026-02-20T14:45:00Z', // sun az 249.8°, el 12.3°
  timeLabel: '16:45 EET · 20 FEB',
  exitAGL: 3960,
  aircraft: 'c130',
  jumpRun: { heading: 84, airspeed: 72 }, // 115 kt indicated
  overture: { over: [-250, -1400], at: -27.2, until: -24.4 }, // seen from above with the three pyramids underneath
  wind: [
    { alt: 0, from: 5, speed: 3.0 },
    { alt: 150, from: 2, speed: 4.0 },
    { alt: 600, from: 350, speed: 4.6 },
    { alt: 1200, from: 335, speed: 5.0 },
    { alt: 2200, from: 318, speed: 7 },
    { alt: 4000, from: 308, speed: 12 },
    { alt: 6000, from: 295, speed: 20 },
  ],
  tempC: 21,
  atmosphere: {
    mie: 17, // times the cleanest air there is (Bruneton): a very clear day, not a vacuum
    mieHeight: 1250,
    mieG: 0.79,
    mieTint: [1.0, 0.94, 0.85],
    ozone: 0.95,
    groundAlbedo: [0.36, 0.29, 0.2],
    mist: { base: 10, top: 260, density: 0.00005 },
  },
  clouds: [
    { kind: 'cumulus', base: 1900, top: 2350, coverage: 0.06, density: 0.045, scale: 900, seed: 51 },
    { kind: 'cirrus', base: 9400, top: 10200, coverage: 0.28, density: 0.0005, scale: 17000, seed: 52 },
  ],
  ev: 0,
  grade: { temp: 0.02, tint: 0, saturation: 0.86, contrast: 0.97 },
  deployAGL: 1450, // a long glide toward the pyramids
  credits: ['Map data © OpenStreetMap contributors (ODbL)'],
};

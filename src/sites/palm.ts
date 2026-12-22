import type { SiteDef } from './types.ts';

/**
 * Mid-January morning over the Palm: the Gulf anticyclone gives a stable, almost windless boundary layer. A weak land breeze
 * (SE) drains off the desert below ~600 m, the free atmosphere is a light west-north-westerly. Moist sea air under a weak
 * inversion near 900 m holds the salt/dust haze and carries a few shallow cumulus.
 */
export const palm: SiteDef = {
  id: 'palm',
  name: 'The Palm',
  place: 'Palm Jumeirah, Dubai',
  country: 'United Arab Emirates',
  tagline: 'Thirteen thousand feet above an island drawn by hand.',
  lat: 25.0897,
  lon: 55.1348,
  lzAlt: 3,
  timeUTC: '2026-01-15T04:10:00Z', // sun az 120.4°, el 12.1°
  timeLabel: '08:10 GST · 15 JAN',
  exitAGL: 3960,
  aircraft: 'twinotter',
  jumpRun: { heading: 292, airspeed: 50 },
  wind: [
    { alt: 0, from: 135, speed: 1.4 },
    { alt: 150, from: 140, speed: 2.4 },
    { alt: 500, from: 160, speed: 2.8 },
    { alt: 900, from: 220, speed: 2.2 },
    { alt: 1500, from: 275, speed: 3.8 },
    { alt: 2500, from: 288, speed: 6.5 },
    { alt: 4000, from: 295, speed: 10.5 },
    { alt: 6000, from: 290, speed: 17 },
  ],
  tempC: 17,
  atmosphere: {
    mie: 15, // times the cleanest air there is (Bruneton): a very clear day, not a vacuum
    mieHeight: 950,
    mieG: 0.78,
    mieTint: [1.0, 0.965, 0.92],
    ozone: 0.9,
    groundAlbedo: [0.22, 0.2, 0.16],
    mist: { base: 0, top: 140, density: 0.00005 },
  },
  clouds: [
    { kind: 'cumulus', base: 1650, top: 2260, coverage: 0.07, density: 0.05, scale: 950, seed: 11 },
    { kind: 'cirrus', base: 9200, top: 9900, coverage: 0.3, density: 0.0005, scale: 16000, seed: 12 },
  ],
  ev: 0.08,
  grade: { temp: 0.01, tint: 0, saturation: 0.91, contrast: 0.98 },
  deployAGL: 1200,
  credits: ['Map data © OpenStreetMap contributors (ODbL)'],
};

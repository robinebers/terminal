import type { V3 } from '../engine/math.ts';
import type { AircraftKind } from '../sim/types.ts';

export type SiteId = 'palm' | 'alps' | 'canyon' | 'everest' | 'giza';

export interface CloudLayerDef {
  kind: 'cumulus' | 'stratus' | 'altocumulus' | 'cirrus' | 'valleyfog';
  /** metres MSL */
  base: number;
  top: number;
  /** 0 … 1 sky fraction */
  coverage: number;
  /** extinction scale, 1/m at full density (cumulus ≈ 0.04-0.08) */
  density: number;
  /** horizontal feature size, metres */
  scale: number;
  seed: number;
}

export interface AtmosphereDef {
  /** 1 = clean continental air at sea level (β_scatter ≈ 3.996e-6 /m). Desert haze 3-8. */
  mie: number;
  /** aerosol scale height, metres */
  mieHeight: number;
  /** aerosol asymmetry 0.7 … 0.85 */
  mieG: number;
  /** aerosol single-scattering tint (dust is warm) */
  mieTint: V3;
  ozone: number;
  groundAlbedo: V3;
  /** optional dense, low haze / mist layer */
  mist?: { base: number; top: number; density: number };
}

export interface SiteDef {
  id: SiteId;
  name: string;
  place: string;
  country: string;
  /** one-line hook for the UI */
  tagline: string;
  /** landing target; the world origin */
  lat: number;
  lon: number;
  /** ground altitude at the target, metres MSL */
  lzAlt: number;
  /** jump moment in UTC, drives the real sun position */
  timeUTC: string;
  /** local time label, e.g. "08:10 GST · 15 JAN" */
  timeLabel: string;
  /** exit altitude above the landing area, metres */
  exitAGL: number;
  aircraft: AircraftKind;
  /** aircraft track over the ground on jump run (deg true) and airspeed (m/s) */
  jumpRun: { heading: number; airspeed: number };
  /** wind profile: altitude AGL (m), direction it blows FROM (deg), speed (m/s). Linear interpolation. */
  wind: { alt: number; from: number; speed: number }[];
  /** air temperature at the landing area in °C (lapse 6.5 K/km) */
  tempC: number;
  atmosphere: AtmosphereDef;
  clouds: CloudLayerDef[];
  /** exposure bias in EV for the look of this place */
  ev: number;
  /** colour grade: temperature shift (-1 cool … 1 warm), saturation, contrast */
  grade: { temp: number; tint: number; saturation: number; contrast: number };
  /** permanent snow line (MSL) and softness, if the shader should add snow on top of the imagery */
  snow?: { line: number; fade: number; amount: number };
  /** recommended deployment altitude AGL (m) */
  deployAGL: number;
  /** The opening shot may show the aircraft somewhere else on its way in: at time `at` it passes over the point `over` (x, z); the cut at `until` puts it on the real jump run. */
  overture?: { over: [number, number]; at: number; until: number };
  /** attribution lines shown in the credits for this site */
  credits: string[];
}

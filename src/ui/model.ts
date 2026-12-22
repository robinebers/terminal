// Units, settings, and the small physical model behind the briefing (temperature, wind, freefall time, exit spot).
import { clamp, sunPosition } from '../engine/math.ts';
import { createSim } from '../sim/sim.ts';
import type { SiteDef } from '../sites/types.ts';
import { load, reducedMotion, save } from './dom.ts';

export type Units = 'metric' | 'imperial';
export type Quality = 'auto' | 'low' | 'medium' | 'high' | 'ultra';
export type HudLevel = 'full' | 'minimal' | 'off';

export interface Settings {
  quality: Quality;
  /** 0.5 … 1 of the native resolution */
  renderScale: number;
  master: number;
  music: number;
  effects: number;
  voice: number;
  muted: boolean;
  units: Units;
  /** 0 … 1 */
  cameraShake: number;
  motionBlur: boolean;
  invertLook: boolean;
  /** under the canopy, whoever lets go is flown to the target */
  assist: boolean;
  subtitles: boolean;
  hud: HudLevel;
}

export const DEFAULTS: Settings = {
  quality: 'auto', renderScale: 1, master: 0.8, music: 0.6, effects: 1, voice: 0.9, muted: false,
  units: 'imperial', cameraShake: 1, motionBlur: true, invertLook: false, assist: true, subtitles: true, hud: 'full',
};

const KEY = 'terminal.settings.v1';
/** Someone who asked their system for less motion starts without camera shake and motion blur; their own choice wins from then on. */
export const loadSettings = (): Settings => load(KEY, reducedMotion() ? { ...DEFAULTS, cameraShake: 0, motionBlur: false } : DEFAULTS);
export const saveSettings = (s: Settings) => save(KEY, s);

// ---------------------------------------------------------------- units
export const M2FT = 3.28084;
export const alt = (m: number, u: Units) => (u === 'metric' ? m : m * M2FT);
export const speed = (ms: number, u: Units) => (u === 'metric' ? ms * 3.6 : ms * 2.236936);
export const altUnit = (u: Units) => (u === 'metric' ? 'm' : 'ft');
export const speedUnit = (u: Units) => (u === 'metric' ? 'km/h' : 'mph');

/** 12345 → "12,345" without Intl, cheap enough for the frame loop */
export function group(n: number): string {
  const neg = n < 0;
  let t = String(Math.abs(Math.round(n)));
  if (t.length > 3) t = t.slice(0, -3) + ',' + t.slice(-3);
  return neg ? '\u2212' + t : t;
}
export const signed = (n: number) => (Math.round(n) < 0 ? '\u2212' : '') + Math.abs(Math.round(n));
export const altText = (m: number, u: Units, step = 1) => `${group(Math.round(alt(m, u) / step) * step)} ${altUnit(u)}`;
/** short horizontal distances: metres / feet, switching to km / mi when long */
export function distText(m: number, u: Units): string {
  if (u === 'metric') return m >= 1000 ? `${(m / 1000).toFixed(1)} km` : `${Math.round(m)} m`;
  const f = m * M2FT;
  return f >= 5280 ? `${(f / 5280).toFixed(1)} mi` : `${group(f > 1000 ? Math.round(f / 50) * 50 : f > 150 ? Math.round(f / 10) * 10 : f)} ft`;
}

const PTS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];
export const point = (deg: number) => PTS[Math.round((((deg % 360) + 360) % 360) / 22.5) % 16]!;
export const deg3 = (deg: number) => String((Math.round(((deg % 360) + 360) % 360) || 360) % 360).padStart(3, '0') + '\u00b0';

export function coord(lat: number, lon: number): string {
  const f = (v: number, p: string, n: string) => {
    const a = Math.abs(v), d = Math.floor(a), m = (a - d) * 60;
    return `${d}\u00b0${m.toFixed(2).padStart(5, '0')}\u2032${v >= 0 ? p : n}`;
  };
  return `${f(lat, 'N', 'S')}  ${f(lon, 'E', 'W')}`;
}

// ---------------------------------------------------------------- atmosphere
export const tempAt = (s: SiteDef, agl: number) => s.tempC - 6.5 * (agl / 1000);

/** wind vector (direction the air MOVES, world x/z, m/s) at an altitude AGL */
export function windAt(s: SiteDef, agl: number, out: [number, number]): [number, number] {
  const w = s.wind;
  let i = 0;
  while (i < w.length - 1 && w[i + 1]!.alt < agl) i++;
  const a = w[i], b = w[Math.min(i + 1, w.length - 1)];
  if (!a || !b) { out[0] = out[1] = 0; return out; }
  const t = b.alt > a.alt ? clamp((agl - a.alt) / (b.alt - a.alt)) : 0;
  const R = Math.PI / 180;
  const ax = -Math.sin(a.from * R) * a.speed, az = Math.cos(a.from * R) * a.speed;
  const bx = -Math.sin(b.from * R) * b.speed, bz = Math.cos(b.from * R) * b.speed;
  out[0] = ax + (bx - ax) * t; out[1] = az + (bz - az) * t;
  return out;
}

export interface JumpEstimate {
  /** seconds from exit to deployment altitude, belly to earth */
  freefall: number;
  /** exit point relative to the target, world x/z */
  exit: [number, number];
  sunAz: number;
  sunEl: number;
}

const cache = new Map<SiteDef, JumpEstimate>();
/** The sim's own hands-off trajectory for this jump, so the briefing promises what the flight delivers. */
export function estimate(s: SiteDef): JumpEstimate {
  let e = cache.get(s);
  if (!e) {
    const n = createSim(s, { groundAlt: () => s.lzAlt, surface: () => 'grass' }).nominal, a = n[0]!;
    const open = n.find((q) => q.pos[1] - s.lzAlt < s.deployAGL) ?? n[n.length - 1]!;
    const sun = sunPosition(new Date(s.timeUTC), s.lat, s.lon);
    cache.set(s, (e = { freefall: open.t, exit: [a.pos[0], a.pos[2]], sunAz: sun.azimuth, sunEl: sun.elevation }));
  }
  return e;
}

export function cloudText(s: SiteDef, u: Units): string {
  if (!s.clouds.length) return 'Sky clear';
  const name = { cumulus: 'cumulus', stratus: 'stratus', altocumulus: 'altocumulus', cirrus: 'cirrus', valleyfog: 'valley mist' } as const;
  const parts = [...s.clouds].sort((a, b) => a.base - b.base).slice(0, 2).map((c) => {
    if (c.kind === 'cirrus') return 'high cirrus';
    const amt = c.coverage < 0.13 ? 'isolated' : c.coverage < 0.32 ? 'few' : c.coverage < 0.57 ? 'scattered' : c.coverage < 0.88 ? 'broken' : 'overcast';
    if (c.top <= s.lzAlt) return c.kind === 'valleyfog' || c.coverage < 0.5 ? 'mist lower down the valley' : 'a sea of cloud below the landing area';
    const at = Math.max(0, c.base - s.lzAlt);
    return c.kind === 'valleyfog' ? `mist to ${altText(Math.max(0, c.top - s.lzAlt), u, u === 'metric' ? 50 : 100)}` : `${amt} ${name[c.kind]} at ${altText(at, u, u === 'metric' ? 50 : 100)}`;
  });
  const t = parts.join(', ');
  return t[0]!.toUpperCase() + t.slice(1);
}

// ---------------------------------------------------------------- personal bests
export interface Best { distance?: number; speed?: number; freefall?: number; sink?: number; jumps?: number }
const BKEY = 'terminal.bests.v1';
export const loadBests = (): Record<string, Best> => load<Record<string, Best>>(BKEY, {});
export const saveBests = (b: Record<string, Best>) => save(BKEY, b);

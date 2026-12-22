// Shared simulation state. The sim (src/sim) WRITES this; cast, canopy, aircraft, director, audio and UI READ it.
// World axes: +X east, +Y up (metres above mean sea level), +Z south. Local axes: +X right, +Y up, -Z forward.
import type { Quat, V3 } from '../engine/math.ts';
import type { SiteDef } from '../sites/types.ts';
import type { LandingOutcome } from './landing.ts';

/**
 * menu     – title / site selection; sim idles on the aircraft
 * aircraft – jump run, t = -30 … 0. Player is inside the aircraft, choreographed.
 * exit     – first ~3-4 s after leaving the aircraft (sub-terminal "hill"); limited control
 * freefall – full body-flight control
 * deploy   – pilot chute thrown → canopy open (~3-5 s)
 * canopy   – canopy flight, toggles
 * landed   – touchdown, run-out, canopy collapse, results
 */
export type Phase = 'menu' | 'aircraft' | 'exit' | 'freefall' | 'deploy' | 'canopy' | 'landed';

export interface RigidState {
  pos: V3;
  vel: V3;
  quat: Quat;
  /** rad/s, world axes */
  angVel: V3;
}

export type AircraftKind = 'twinotter' | 'as350' | 'caravan' | 'b3everest' | 'c130';

export interface AircraftState extends RigidState {
  kind: AircraftKind;
  heading: number; // deg true
  airspeed: number; // m/s
  /** 0 closed … 1 fully open. C-130: 0 … 0.5 raises the upper cargo door, 0.5 … 1 lowers the ramp level with the floor. */
  door: number;
  jumpLight: 'off' | 'red' | 'amber' | 'green';
  /** 0 idle … 1 max continuous. Cut to ~0.35 on jump run. */
  power: number;
  /** Continuous propeller / main-rotor angle in radians, and its rate. */
  propAngle: number;
  propRate: number; // rad/s
}

/**
 * Skydiver root orientation convention: `quat` rotates the STANDING model (head = +Y, facing -Z, right = +X) into the
 * world. A neutral belly-to-earth freefall body heading north is therefore pitched forward 90° (head to the north,
 * chest toward the ground).
 */
export interface BodyPose {
  /** 0 flat … 1 deep arch */
  arch: number;
  /** 0 box … 1 full track (arms swept back, legs straight) */
  track: number;
  /** 0 belly … 1 head-down */
  dive: number;
  /** -1 left … +1 right */
  turn: number;
  /** -1 back-slide … +1 forward */
  drive: number;
  /** 0 … 1 right hand reaching to the pilot-chute handle, 1 = thrown */
  pull: number;
  /** 0 relaxed … 1 violent buffeting, for limb jitter and suit flutter */
  buffet: number;
  /** 0 … 1 seated in the cabin */
  sit: number;
  /** 0 … 1 crouched at the door / on the skid */
  crouch: number;
  /** 0 … 1 running: down the ramp of the C-130, or out of the landing */
  run: number;
}

export type CanopyStage = 'packed' | 'pilotchute' | 'linestretch' | 'inflating' | 'open' | 'landed';

export interface CanopyState {
  stage: CanopyStage;
  /** 0 … 1 progress inside the current stage */
  stageT: number;
  /** projected-area fraction 0 … 1 */
  inflation: number;
  /** 0 = slider at the canopy, 1 = slider down at the risers */
  slider: number;
  /** wing centre + orientation (local -Z is the wing's direction of flight, +Y is away from the pilot) */
  pos: V3;
  quat: Quat;
  /** 0 full flight … 1 full brakes */
  brakeL: number;
  brakeR: number;
  frontRiser: number;
  /** total line tension / weight, about 1 in steady flight, peaks at opening shock */
  load: number;
  airspeed: number;
  sink: number;
  glide: number;
  /** line twist, radians (0 = clean) */
  twist: number;
}

export interface PlayerState extends RigidState {
  altMSL: number;
  /** true height above whatever is directly below */
  altAGL: number;
  /** what a jumper's altimeter shows: height above the landing area it was zeroed at */
  altimeter: number;
  groundAlt: number;
  /** true airspeed, m/s, and its direction of the RELATIVE WIND hitting the body (unit, world) */
  airspeed: number;
  relWind: V3;
  /** positive down, m/s */
  fallRate: number;
  groundSpeed: number;
  /** felt acceleration in g (1 = standing still, 0 = weightless) */
  gLoad: number;
  heading: number;
  pose: BodyPose;
  /** beats/min, physiological model for audio + HUD */
  heartRate: number;
  /** seconds since this person touched down, 0 while still in the air */
  landT: number;
}

export interface JumpStats {
  exitAltAGL: number;
  freefallTime: number;
  maxFallRate: number;
  maxG: number;
  deployAltAGL: number;
  canopyTime: number;
  landingSpeed: number;
  landingSink: number;
  distanceToTarget: number;
  landedOn: 'target' | 'field' | 'sand' | 'water' | 'rough' | 'roof';
  rating: string;
  outcome: LandingOutcome;
}

export type SimEvent =
  | { type: 'phase'; phase: Phase }
  | { type: 'light'; light: AircraftState['jumpLight'] }
  | { type: 'door' } // door starts opening
  | { type: 'call'; id: CallId } // radio / jumpmaster line
  | { type: 'exit' }
  | { type: 'terminal' } // reached terminal velocity
  | { type: 'cloud'; inside: boolean }
  | { type: 'beep'; alt: 'breakoff' | 'pull' | 'hard' } // audible altimeter
  | { type: 'pull' }
  | { type: 'linestretch' }
  | { type: 'openingshock'; g: number }
  | { type: 'sliderdown' }
  | { type: 'open' }
  | { type: 'aad' } // automatic activation device fired
  | { type: 'flare' }
  | { type: 'touchdown'; stats: JumpStats };

export type CallId =
  | 'two_minutes' | 'thirty_seconds' | 'door' | 'spot_check' | 'clear' | 'climb_out' | 'ready' | 'set' | 'go'
  | 'radio_canopy_good' | 'radio_landing_pattern' | 'radio_flare' | 'radio_welcome';

export interface Input {
  /** -1 … 1. Freefall: pitch (forward dive +), roll/turn. Canopy: turn. */
  x: number;
  y: number;
  /** individual toggles 0 … 1 (canopy) */
  toggleL: number;
  toggleR: number;
  /** held: track (freefall) / front risers (canopy) */
  boost: boolean;
  /** edge-triggered: pull / flare is toggles both down */
  pull: boolean;
  /** free-look offsets, radians */
  lookYaw: number;
  lookPitch: number;
}

export interface SimState {
  site: SiteDef;
  phase: Phase;
  /** Mission clock in seconds. Exit = 0, so the pre-jump runs from -30 to 0. */
  t: number;
  /** seconds since the phase started */
  phaseT: number;
  /** simulation speed multiplier currently applied (cinematic slow motion) */
  timeScale: number;
  aircraft: AircraftState;
  player: PlayerState;
  canopy: CanopyState;
  /** other jumpers leaving with the player: 0 = videographer, 1.. = friends */
  buddies: PlayerState[];
  /** canopies of the companions, same order as buddies */
  buddyCanopies: CanopyState[];
  input: Input;
  stats: JumpStats;
  /** events emitted during the last step, in order */
  events: SimEvent[];
}

/** Wind and ground queries the sim needs from the world. */
export interface WorldQuery {
  /** terrain altitude MSL at world x,z (flat coordinates) */
  groundAlt(x: number, z: number): number;
  /** surface under a point */
  surface(x: number, z: number): 'grass' | 'sand' | 'water' | 'paved' | 'rock' | 'snow' | 'roof';
  /** highest obstacle (building roof) altitude MSL at x,z, or -Infinity */
  obstacleAlt?(x: number, z: number): number;
  /** cloud density 0..1 at a world point */
  cloudDensity?(p: V3): number;
}

// AIRCRAFT_GEOMETRY: where everybody is, inside and just outside each aircraft, during the jump run.
//
// AIRCRAFT-LOCAL AXES: +X right, +Y up, -Z forward, metres.
// AIRCRAFT ORIGIN (= AircraftState.pos): on the centreline, AT CABIN-FLOOR HEIGHT, at the longitudinal station of the wing quarter
// chord (Twin Otter, Caravan, C-130 at 25 % MAC) or of the main-rotor mast (AS350).
// JUMPER POSITIONS are the body root = centre of mass, 0.95 m above the soles of a standing person.
import { DEG, clamp, quat, smootherstep, smoothstep } from '../engine/math.ts';
import type { Quat, V3 } from '../engine/math.ts';
import type { AircraftKind, CallId } from './types.ts';

/** Height of the body root above the soles when standing. */
export const STAND_H = 0.95;

/** 'link' = standing shoulder to shoulder with the arms over the neighbours' shoulders; 'run' = sprinting off the ramp. */
export type CabinPosture = 'sit' | 'crouch' | 'stand' | 'hang' | 'link' | 'run';

export interface CabinKey {
  /** mission clock */
  t: number;
  pos: V3;
  /** degrees relative to the aircraft nose, clockwise (0 = facing forward, -90 = facing out of a left door) */
  yaw: number;
  /** degrees, negative = leaning forward */
  pitch: number;
  posture: CabinPosture;
}

export interface JumperTrack {
  /** mission clock at which this jumper lets go */
  exitAt: number;
  /** velocity relative to the aircraft at that instant, aircraft-local m/s */
  throwVel: V3;
  keys: CabinKey[];
  /** duration of the final move from the last hold to the release, seconds (default 0.7) */
  push?: number;
  /** pitch rate at the release, deg/s, negative = diving forward. The body tips over during the last DIVE_TIME seconds. */
  dive?: number;
}

/** What happens when on the jump run (mission clock). */
export interface JumpTiming {
  /** the door or ramp starts to move, and how long it takes */
  doorAt: number;
  doorTime: number;
  /** lights: red with the door, amber (if the aircraft has one), green */
  amberAt?: number;
  greenAt: number;
  /** pilot brings the power back */
  powerCut: number;
  calls: [number, CallId][];
}

export interface AircraftGeometry {
  /** centre of the exit opening, floor level. Aft exit: the middle of the edge of the lowered ramp. */
  door: V3;
  /** opening width (along Z, or along X for an aft exit) and height, metres */
  doorSize: [number, number];
  /** -1 = left side, +1 = right side, 0 = out of the back, over a ramp: "outside" is local +Z */
  doorSide: -1 | 0 | 1;
  /** clear interior: half width, height, and its extent along Z (for the C-130 without the ramp) */
  cabin: { half: number; height: number; z0: number; z1: number };
  /** aft exits only: where the ramp is hinged to the floor (local Z) and its length */
  ramp?: { hinge: number; length: number };
  timing: JumpTiming;
  /** player's seat, standing spot by the door, and the spot from which the body is released */
  seat: V3;
  stand: V3;
  exit: V3;
  /** wing tip to wing tip / rotor diameter, overall length (for camera clearance) */
  span: number;
  length: number;
  /** 0 = player, 1 = videographer (buddies[0]), 2 = friend A (exits just before), 3 = friend B (exits just after) */
  jumpers: [JumperTrack, JumperTrack, JumperTrack, JumperTrack];
}

const k = (t: number, x: number, y: number, z: number, yaw: number, pitch: number, posture: CabinPosture): CabinKey => ({ t, pos: [x, y, z], yaw, pitch, posture });

/** Doors on the side: light aircraft and helicopters share one countdown. */
const SIDE_TIMING: JumpTiming = {
  doorAt: -14.2, doorTime: 2.4, greenAt: -9, powerCut: -16,
  calls: [[-29.4, 'thirty_seconds'], [-15.1, 'door'], [-11.4, 'spot_check'], [-8.3, 'clear'], [-6.2, 'climb_out'], [-2.7, 'ready'], [-1.7, 'set'], [-0.55, 'go']],
};

/** Fixed-wing with a left rear door. Only the numbers differ between the Twin Otter and the Caravan. */
function sideDoor(dz: number, wall: number, height: number, span: number, length: number, width: number): AircraftGeometry {
  // crouch when the ceiling is below a standing helmet
  const st = Math.min(STAND_H, height - 0.86);
  const seatY = 0.5;
  const ex = -wall - 0.62;
  return {
    door: [-wall, 0, dz], doorSize: [width, height - 0.1], doorSide: -1, timing: SIDE_TIMING,
    cabin: { half: wall, height, z0: -2.6, z1: dz + 1.7 },
    seat: [0.28, seatY, dz - 2.1], stand: [-wall + 0.42, st, dz], exit: [ex, st, dz],
    span, length,
    jumpers: [
      {
        exitAt: 0, throwVel: [-1.7, 0.35, 0.1],
        keys: [
          k(-30, 0.28, seatY, dz - 2.1, -165, -6, 'sit'),
          k(-20.5, 0.28, seatY, dz - 2.1, -160, -8, 'sit'),
          k(-17.5, 0.12, st, dz - 1.9, -150, -14, 'crouch'),
          k(-14, 0.02, st, dz - 1.55, -130, -10, 'stand'),
          k(-12.6, 0.12, st, dz - 0.95, -110, -10, 'stand'),
          k(-10.6, -wall + 0.66, st, dz - 0.1, -95, -12, 'stand'),
          k(-8.5, -wall + 0.46, st, dz, -88, -24, 'crouch'), // looks down at the spot
          k(-5.2, -wall + 0.42, st, dz, -60, -10, 'stand'),
          k(-2.6, -wall + 0.34, st, dz + 0.02, -38, -9, 'crouch'),
          k(-1.0, -wall + 0.42, st - 0.06, dz + 0.04, -34, -4, 'crouch'), // rocks back in
          k(0, ex, st, dz, -14, -12, 'hang'),
        ],
      },
      {
        exitAt: -0.3, throwVel: [-1.3, 0.1, 1.6],
        keys: [
          k(-30, -0.32, seatY, dz - 1.35, -175, -4, 'sit'),
          k(-19, -0.32, seatY, dz - 1.35, -175, -4, 'sit'),
          k(-15.5, 0.0, st, dz + 0.5, -100, -8, 'stand'),
          k(-9, -wall + 0.35, st, dz + 0.56, -80, -14, 'stand'),
          k(-6, -wall - 0.42, st + 0.12, dz + 0.98, 8, -6, 'hang'), // out on the rear step, facing the player
          k(-0.3, -wall - 0.5, st + 0.12, dz + 1.05, 25, -8, 'hang'),
        ],
      },
      {
        exitAt: -1.25, throwVel: [-2.0, 0.2, 0.5],
        keys: [
          k(-30, -0.32, seatY, dz - 2.75, -178, -5, 'sit'),
          k(-18.5, -0.32, seatY, dz - 2.75, -178, -5, 'sit'),
          k(-16, -0.3, st, dz - 1.1, -120, -10, 'stand'),
          k(-13.5, -wall + 0.36, st, dz - 0.7, -95, -10, 'stand'),
          k(-9.5, -wall + 0.36, st, dz - 0.7, -90, -10, 'stand'),
          k(-6, -wall - 0.36, st, dz - 0.72, -20, -8, 'hang'), // front float
          k(-1.25, -wall - 0.55, st, dz - 0.7, -14, -10, 'hang'),
        ],
      },
      {
        exitAt: 1.15, throwVel: [-2.4, 0.3, 0.2],
        keys: [
          k(-30, 0.3, seatY, dz - 3.4, 178, -5, 'sit'),
          k(-17.5, 0.3, seatY, dz - 3.4, 178, -5, 'sit'),
          k(-14, 0.3, st, dz - 2.1, -160, -12, 'stand'),
          k(-7, 0.35, st, dz - 0.75, -110, -12, 'stand'),
          k(-1, 0.3, st, dz - 0.25, -95, -14, 'crouch'),
          k(0.3, -wall + 0.35, st, dz, -70, -14, 'crouch'),
          k(1.15, ex, st, dz, -16, -12, 'hang'),
        ],
      },
    ],
  };
}

/** AS350: rear bench, sliding doors latched open, skids as steps. Cabin floor is ~0.72 m above the skid tube. */
function squirrel(): AircraftGeometry {
  const skidX = 1.14, skidY = -0.66 + STAND_H, z = -0.95;
  return {
    door: [-0.88, 0, z], doorSize: [1.15, 1.2], doorSide: -1, timing: SIDE_TIMING,
    cabin: { half: 0.88, height: 1.3, z0: z - 1.9, z1: z + 1.2 },
    seat: [-0.52, 0.56, -0.62], stand: [-0.8, 0.52, z], exit: [-skidX - 0.42, skidY, z],
    span: 10.69, length: 10.93,
    jumpers: [
      {
        exitAt: 0, throwVel: [-1.5, 0.25, 0.0],
        keys: [
          k(-30, -0.52, 0.56, -0.62, 0, 2, 'sit'),
          k(-13, -0.52, 0.56, -0.62, -8, 0, 'sit'),
          k(-10.5, -0.72, 0.54, -0.85, -80, -14, 'sit'), // swings the legs out
          k(-8.2, -0.8, 0.52, z, -90, -24, 'sit'), // looks down between the boots
          k(-5.0, -skidX + 0.02, skidY - 0.12, z, -90, -10, 'crouch'),
          k(-3.2, -skidX, skidY, z, -62, -6, 'hang'),
          k(-1.0, -skidX + 0.08, skidY - 0.1, z, -48, -2, 'crouch'),
          k(0, -skidX - 0.42, skidY, z, -24, -14, 'hang'),
        ],
      },
      {
        exitAt: -0.3, throwVel: [-1.3, 0.1, -0.9],
        keys: [
          k(-30, -0.5, 0.56, -1.75, 0, 0, 'sit'), // left front seat
          k(-12, -0.5, 0.56, -1.75, -40, -4, 'sit'),
          k(-8, -0.78, 0.5, -1.85, -90, -12, 'sit'),
          k(-5.6, -skidX, skidY, -2.05, -160, -4, 'hang'), // front of the skid, facing back at the player
          k(-0.3, -skidX - 0.18, skidY, -2.1, -160, 2, 'hang'),
        ],
      },
      {
        exitAt: -1.25, throwVel: [1.7, 0.2, 0.0],
        keys: [
          k(-30, 0.55, 0.56, -0.62, 0, 2, 'sit'),
          k(-12, 0.55, 0.56, -0.62, 10, 0, 'sit'),
          k(-8, 0.8, 0.52, z, 90, -14, 'sit'),
          k(-5, skidX, skidY - 0.08, z, 80, -8, 'crouch'),
          k(-1.25, skidX + 0.36, skidY, z, 24, -12, 'hang'),
        ],
      },
      {
        exitAt: 1.15, throwVel: [1.9, 0.25, 0.0],
        keys: [
          k(-30, 0.02, 0.56, -0.6, 0, 2, 'sit'),
          k(-6, 0.05, 0.56, -0.6, 5, 0, 'sit'),
          k(-0.9, 0.5, 0.54, -0.75, 70, -10, 'sit'),
          k(0.1, 0.84, 0.52, z, 85, -12, 'crouch'),
          k(1.15, skidX + 0.36, skidY, z, 26, -12, 'hang'),
        ],
      },
    ],
  };
}

/**
 * C-130: net seats along both walls, ramp hinged at the end of the floor. The videographer goes first, backwards, off the corner of
 * the ramp (rear float); the other three run at the light together and dive, player in the middle.
 */
function hercules(): AircraftGeometry {
  const hinge = 5.3, length = 3.3, edge = hinge + length;
  const wall = 1.2, seatY = 0.56, st = STAND_H, line = edge - 4;
  // shoulder to shoulder, the whole line a little left of centre: that leaves the right corner to the videographer
  // (facing aft, friend A is on the player's left and friend B on the right, as in the freefall formation)
  const row = { a: 0.36, p: -0.26, b: -0.88 };
  /** From the line-up on, everybody does the same thing `d` seconds apart. */
  const stick = (x: number, d: number): CabinKey[] => [
    k(-8.4 + d, x, st, line, 180, -2, 'stand'),
    k(-5.6 + d, x, st, line, 180, -4, 'link'),
    k(-3.3 + d, x, st, line, 180, -4, 'link'),
    k(-2.3 + d, x, st - 0.03, line + 0.1, 180, -9, 'link'), // ready …
    k(-1.4 + d, x, st - 0.05, line - 0.06, 180, -3, 'link'), // … set, weight back …
    k(d, x, st - 0.05, edge + 0.42, 180, -15, 'run'), // … go
  ];
  const go = { throwVel: [0, 0.9, 4.7] as V3, push: 1.35, dive: -165 };
  return {
    door: [0, 0, edge], doorSize: [3.05, 2.74], doorSide: 0, ramp: { hinge, length },
    cabin: { half: 1.525, height: 2.74, z0: -6.9, z1: hinge },
    timing: {
      doorAt: -20, doorTime: 9, amberAt: -10.5, greenAt: -7, powerCut: -26,
      calls: [[-29.4, 'thirty_seconds'], [-20.8, 'door'], [-12.6, 'spot_check'], [-9.6, 'clear'], [-7.6, 'climb_out'], [-3.4, 'ready'], [-2.4, 'set'], [-1.45, 'go']],
    },
    seat: [-wall, seatY, 1.9], stand: [row.p, st, line], exit: [row.p, st - 0.05, edge + 0.42],
    span: 40.4, length: 29.8,
    jumpers: [
      {
        exitAt: 0, ...go,
        keys: [
          k(-30, -wall, seatY, 1.9, 90, 4, 'sit'),
          k(-22.4, -wall, seatY, 1.9, 92, 0, 'sit'),
          k(-20.6, -0.72, st, 2.0, 96, -6, 'stand'), // stand up, gear check with friend A across the aisle
          k(-17.6, -0.7, st, 2.05, 112, -5, 'stand'),
          k(-15.2, -0.55, st, 2.2, 176, -2, 'stand'), // turns to the light
          k(-12.4, -0.5, st, 2.45, 180, -2, 'stand'),
          ...stick(row.p, 0),
        ],
      },
      {
        exitAt: -0.42, throwVel: [0.35, 0.15, 2.3],
        keys: [
          k(-30, wall, seatY, 2.7, -90, 4, 'sit'),
          k(-23, wall, seatY, 2.7, -92, 0, 'sit'),
          k(-21.2, 0.85, st, 2.8, -110, -6, 'stand'),
          k(-16.5, 0.95, st, 3.0, 180, -3, 'stand'),
          k(-12.2, 1.0, st, 3.6, 180, -3, 'stand'),
          k(-9.6, 1.08, st, 6.1, 180, -8, 'stand'), // over the hinge as soon as the ramp has stopped
          k(-7.5, 1.12, st, 8.0, 186, -14, 'stand'), // a look over the edge
          k(-5.4, 1.12, st - 0.1, edge - 0.26, 340, -3, 'crouch'), // turned round, heels on the edge, filming the line-up
          k(-0.42, 1.2, st - 0.08, edge + 0.32, 344, 6, 'hang'),
        ],
      },
      {
        exitAt: -0.07, ...go,
        keys: [
          k(-30, wall, seatY, 1.9, -90, 4, 'sit'),
          k(-22.2, wall, seatY, 1.9, -92, 0, 'sit'),
          k(-20.4, 0.62, st, 1.95, -96, -6, 'stand'),
          k(-17.4, 0.6, st, 2.0, -112, -5, 'stand'),
          k(-14.8, 0.45, st, 1.9, -178, -2, 'stand'),
          k(-12.1, 0.4, st, 2.1, -180, -2, 'stand'),
          ...stick(row.a, -0.07).map((q) => ({ ...q, yaw: -180 })),
        ],
      },
      {
        exitAt: 0.09, ...go,
        keys: [
          k(-30, -wall, seatY, 1.2, 90, 4, 'sit'),
          k(-22, -wall, seatY, 1.2, 88, 0, 'sit'),
          k(-20.2, -0.8, st, 1.15, 84, -6, 'stand'),
          k(-17.2, -0.8, st, 1.2, 100, -5, 'stand'),
          k(-14.6, -0.95, st, 1.55, 178, -2, 'stand'),
          k(-12, -1.02, st, 1.9, 180, -2, 'stand'),
          ...stick(row.b, 0.09),
        ],
      },
    ],
  };
}

export const AIRCRAFT_GEOMETRY: Record<AircraftKind, AircraftGeometry> = {
  // DHC-6: cabin 1.61 m wide, 1.50 m high; rear cargo door 1.27 × 1.42 m. Span 19.8 m, length 15.8 m.
  twinotter: sideDoor(2.75, 0.82, 1.5, 19.8, 15.77, 1.42),
  // C208B: cabin 1.57 m wide, 1.30 m high; cargo door 1.24 × 1.27 m. Span 15.9 m, length 12.7 m.
  caravan: sideDoor(2.35, 0.8, 1.32, 15.88, 12.67, 1.24),
  as350: squirrel(),
  b3everest: squirrel(),
  // C-130H: span 40.4 m, length 29.8 m, cargo compartment 3.05 m wide, 2.74 m high.
  c130: hercules(),
};

/** Seconds over which a diver tips off the edge before letting go. */
export const DIVE_TIME = 0.34;

/** fraction of the slipstream felt at the very edge of an open ramp */
const WAKE = 0.35;

/** How far out in the airstream a point is: 0 inside the cabin, 1 fully outside. Aircraft-local metres. */
export function exposure(kind: AircraftKind, p: V3): number {
  const g = AIRCRAFT_GEOMETRY[kind];
  // the ramp is sheltered: turbulent, but the slipstream only starts beyond its edge
  if (g.doorSide === 0) return 0.18 * smoothstep(g.door[2] - 3, g.door[2] - 0.6, p[2]) + (WAKE - 0.18) * smoothstep(g.door[2] - 0.3, g.door[2] + 0.6, p[2]);
  return smoothstep(Math.abs(g.door[0]) - 0.25, Math.abs(g.door[0]) + 0.3, Math.abs(p[0]));
}

/**
 * Fraction of the free airstream that reaches a jumper `since` seconds after leaving. A ramp exit starts in the wake of the
 * fuselage and flies out of it within about half a second; a side door puts the jumper straight into the wind.
 */
export const freshAir = (kind: AircraftKind, since: number) => (AIRCRAFT_GEOMETRY[kind].doorSide === 0 ? WAKE + (1 - WAKE) * smoothstep(0, 0.75, since) : 1);

const hermite = (p0: number, p1: number, m0: number, m1: number, u: number) => {
  const u2 = u * u, u3 = u2 * u;
  return (2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * m0 + (3 * u2 - 2 * u3) * p1 + (u3 - u2) * m1;
};

/**
 * Aircraft-local position and orientation of jumper `index` at mission time t (clamped to the track). The last segment ends
 * with exactly `throwVel`, so the hand-over to free flight has no velocity jump.
 */
export function cabinPose(kind: AircraftKind, index: number, t: number, outPos: V3): Quat {
  const track = AIRCRAFT_GEOMETRY[kind].jumpers[index];
  const keys = track.keys;
  const n = keys.length;
  let i = 1;
  while (i < n - 1 && t > keys[i].t) i++;
  const a = keys[i - 1], b = keys[i];
  const last = i === n - 1;
  // the final push is short; before it the jumper waits in the last hold
  const h = last ? Math.min(b.t - a.t, track.push ?? 0.7) : b.t - a.t;
  const u = clamp((t - (b.t - h)) / h);
  const e = smootherstep(0, 1, u);
  for (let c = 0; c < 3; c++) {
    outPos[c] = last ? hermite(a.pos[c], b.pos[c], 0, track.throwVel[c] * h, u) : a.pos[c] + (b.pos[c] - a.pos[c]) * e;
  }
  let pitch = a.pitch + (b.pitch - a.pitch) * e;
  if (last && track.dive) {
    // lean into the run, four strides, then tip over the edge at a growing rate that free flight takes over
    pitch = a.pitch + (b.pitch - a.pitch) * smoothstep(0, 0.45, u);
    const s = Math.max(0, DIVE_TIME - (b.t - Math.min(t, b.t)));
    pitch += (track.dive * s * s) / (2 * DIVE_TIME);
    outPos[1] += 0.035 * Math.sin(Math.PI * 4 * u) ** 2;
  }
  return quat.hpr(a.yaw + (b.yaw - a.yaw) * e, pitch, 0);
}

export interface CabinPostureMix { sit: number; crouch: number; stand: number; hang: number; link?: number; run?: number }

/** Blend weights for the animation system. Weights sum to 1. */
export function cabinPosture(kind: AircraftKind, index: number, t: number, out: CabinPostureMix = { sit: 0, crouch: 0, stand: 0, hang: 0 }): CabinPostureMix {
  const track = AIRCRAFT_GEOMETRY[kind].jumpers[index], keys = track.keys;
  let i = 1;
  while (i < keys.length - 1 && t > keys[i].t) i++;
  const a = keys[i - 1], b = keys[i];
  const h = i === keys.length - 1 ? Math.min(b.t - a.t, track.push ?? 0.7) : b.t - a.t;
  const u = clamp((t - (b.t - h)) / h);
  // the first stride of a run comes at once
  const e = b.posture === 'run' ? smoothstep(0, 0.25, u) : smootherstep(0, 1, u);
  out.sit = out.crouch = out.stand = out.hang = out.link = out.run = 0;
  out[a.posture] = out[a.posture]! + 1 - e;
  out[b.posture] = out[b.posture]! + e;
  return out;
}

/** The same canopy for everybody: a 9-cell, 170 ft² elliptical-ish sport wing. Metres. */
export const CANOPY_GEOMETRY = {
  cells: 9,
  area: 15.8,
  span: 6.55,
  chord: 2.45,
  /** body root → wing centre (CanopyState.pos) in flight */
  lineLength: 4.9,
  /** shoulder (riser) attachment above the body root, and half the distance between the risers */
  shoulderUp: 0.42,
  shoulderHalf: 0.2,
} as const;

export const deg = DEG;

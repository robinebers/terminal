// createSim: the mission clock, phase machine and publisher around the physics modules.
//
// Physics always advances in fixed 1/120 s steps, so a jump depends only on the inputs per step, never on the frame rate. What is
// PUBLISHED in `state` is the last step carried forward by the unspent fraction of a step along its velocity (≤ 8 ms, error
// ≈ ½·a·dt² ≈ 1 mm): motion is smooth at any refresh rate and in slow motion without interpolation latency.
import { DEG, clamp, damp, headingDir, quat, rng, smoothstep } from '../engine/math.ts';
import type { Quat, V3 } from '../engine/math.ts';
import type { SiteDef } from '../sites/types.ts';
import { Air } from './air.ts';
import { Aircraft } from './aircraft.ts';
import { BODY_MASS, Body, NEUTRAL, neutralPose } from './body.ts';
import type { BodyControl } from './body.ts';
import { Canopy } from './canopy.ts';
import type { Rig } from './canopy.ts';
import { Buddy } from './companions.ts';
import type { FormationTarget } from './companions.ts';
import { AIRCRAFT_GEOMETRY, STAND_H, cabinPose, cabinPosture, exposure, freshAir } from './geometry.ts';
import { Landing, rate } from './landing.ts';
import { G0, angDiff, bodyHeading, copy3, copy4, rotVec, rotate, set3, spin } from './fast.ts';
import type { CabinPostureMix } from './geometry.ts';
import type { AircraftState, BodyPose, CallId, CanopyState, Input, JumpStats, Phase, PlayerState, SimEvent, SimState, WorldQuery } from './types.ts';

export const STEP = 1 / 120;
export const T_START = -30;
/** audible altimeter, metres AGL; breakoff moves up with a site's deployAGL above 1,200 m */
export const BREAKOFF_AGL = 1600;
export const HARD_DECK_AGL = 760;
export const AAD_AGL = 230;
export const AAD_SPEED = 35;
/** The exit point is placed so that a hands-off jump crosses the target this high: glide in hand for a landing pattern. */
export const PATTERN_AGL = 330;

export interface SimOptions {
  /** Seeds line twists. The same seed gives the same jump; pass a fresh one per jump for variety. */
  seed?: number;
  /** gentle pull toward the formation while the controls are released (default true) */
  magnet?: boolean;
  /** probability of mild line twists (default 0.1) */
  twistChance?: number;
  /** turbulence scale, 0 = dead air (default 1) */
  turbulence?: number;
  /** open automatically if the player is still in freefall this far below the site's deployAGL (default Infinity = only the AAD) */
  autoPullBelow?: number;
}

export interface NominalPoint { t: number; pos: V3; vel: V3; heading: number; phase: 'freefall' | 'canopy' }

export interface Sim {
  readonly state: SimState;
  /** one entry per state.buddies */
  readonly buddyCanopies: CanopyState[];
  readonly buddies: readonly Buddy[];
  readonly landing: Landing;
  readonly air: Air;
  /** player's canopy internals: twist, stall */
  readonly canopy: Canopy;
  /** the computed hands-off trajectory the spot is based on */
  readonly nominal: readonly NominalPoint[];
  step(dtReal: number, input?: Input): SimState;
  /** back to the menu state, aircraft on jump run at t = -30 with the clock stopped */
  reset(seed?: number): void;
  startJumpRun(): void;
  debugStart(phase: Phase, o?: { altAGL?: number; offset?: V3 }): void;
  /** simulation speed; `ramp` = seconds of real time to get there */
  setTimeScale(scale: number, ramp?: number): void;
}

export const neutralInput = (): Input => ({ x: 0, y: 0, toggleL: 0, toggleR: 0, boost: false, pull: false, lookYaw: 0, lookPitch: 0 });

const newStats = (): JumpStats => ({
  exitAltAGL: 0, freefallTime: 0, maxFallRate: 0, maxG: 0, deployAltAGL: 0, canopyTime: 0, landingSpeed: 0, landingSink: 0,
  distanceToTarget: 0, landedOn: 'field', rating: '', outcome: 'standup',
});

const newPlayer = (): PlayerState => ({
  pos: [0, 0, 0], vel: [0, 0, 0], quat: [0, 0, 0, 1], angVel: [0, 0, 0], altMSL: 0, altAGL: 0, altimeter: 0, groundAlt: 0, airspeed: 0,
  relWind: [0, 0, 1], fallRate: 0, groundSpeed: 0, gLoad: 1, heading: 0, pose: neutralPose(), heartRate: 95, landT: 0,
});

export function createSim(site: SiteDef, world: WorldQuery, opts: SimOptions = {}): Sim {
  const air = new Air(site);
  const craft = new Aircraft(site, air);
  const body = new Body();
  const canopy = new Canopy();
  const landing = new Landing();
  const buddies = [new Buddy(0), new Buddy(1), new Buddy(2)];
  const magnet = opts.magnet ?? true, twistChance = opts.twistChance ?? 0.1, gust = opts.turbulence ?? 1;
  const autoPull = site.deployAGL - (opts.autoPullBelow ?? Infinity);
  let seed = opts.seed ?? 1;
  let random = rng(seed);

  const state: SimState = {
    site, phase: 'menu', t: T_START, phaseT: 0, timeScale: 1, aircraft: craft.s, player: newPlayer(),
    canopy: {
      stage: 'packed', stageT: 0, inflation: 0, slider: 0, pos: [0, 0, 0], quat: [0, 0, 0, 1], brakeL: 0, brakeR: 0,
      frontRiser: 0, load: 0, airspeed: 0, sink: 0, glide: 0, twist: 0,
    },
    buddies: buddies.map(newPlayer), buddyCanopies: [], input: neutralInput(), stats: newStats(), events: [],
  };
  // the published aircraft is a separate object from the one being integrated
  const acPub = state.aircraft = { ...craft.s, pos: [0, 0, 0] as V3, vel: [0, 0, 0] as V3, quat: [0, 0, 0, 1] as Quat, angVel: [0, 0, 0] as V3 };
  const buddyCanopies: CanopyState[] = buddies.map(() => ({ ...state.canopy, pos: [0, 0, 0] as V3, quat: [0, 0, 0, 1] as Quat }));
  state.buddyCanopies = buddyCanopies;
  const mix: CabinPostureMix = { sit: 0, crouch: 0, stand: 0, hang: 0 };
  const timing = AIRCRAFT_GEOMETRY[site.aircraft].timing;
  /** cabin and landing-run channels, on top of the freefall pose */
  const posture = (p: BodyPose, index: number, run: number) => {
    if (phase === 'aircraft' || phase === 'menu') { cabinPosture(site.aircraft, index, phase === 'menu' ? T_START : t, mix); p.sit = mix.sit; p.crouch = mix.crouch; p.run = mix.run ?? 0; } else { p.sit = p.crouch = 0; p.run = run; }
  };

  // ---------- integration state ----------
  let t = T_START, phase: Phase = 'menu', phaseT = 0, acc = 0, idle = 0, lastIdle = 0;
  let ground = site.lzAlt, surfaceTop = site.lzAlt, felt = 1, heart = 95, stress = 0, formHeading = site.jumpRun.heading;
  let pullLatch = false, terminal = false, inCloud = false, flared = false, aad = false, openAt = 0, tick = 0;
  let beep = 0, patternCall = false, flareCall = false, goodCall = false, welcomeCall = false, twists = 0, bounce = 0;
  let rampTo = 1, rampRate = 0;
  /** events raised by startJumpRun/debugStart survive until the end of the next step, so an event loop around step() sees them */
  let carry = false;
  /** aircraft velocity at the exit: the air in its wake moves along with it */
  const slip: V3 = [0, 0, 0];
  let lamp: AircraftState['jumpLight'] = 'off';
  const w: V3 = [0, 0, 0], tmp: V3 = [0, 0, 0], extra: V3 = [0, 0, 0], cp: V3 = [0, 0, 0];
  const ctl: BodyControl = { x: 0, y: 0, slide: 0, boost: false };
  const rig: Rig = { toggleL: 0, toggleR: 0, riser: 0 };
  const form: FormationTarget = { body, heading: 0, altAGL: 0, flying: true, down: 0, lift: Math.max(0, site.deployAGL - 1200) };
  const stats = state.stats;
  const nominal: NominalPoint[] = [];
  const exitPos: V3 = [0, site.lzAlt + site.exitAGL, 0];

  const emit = (e: SimEvent) => { state.events.push(e); };
  const call = (id: CallId) => emit({ type: 'call', id });
  const setPhase = (p: Phase) => { phase = p; phaseT = 0; emit({ type: 'phase', phase: p }); };

  // ---------- coming about ----------
  const rampExit = AIRCRAFT_GEOMETRY[site.aircraft].doorSide === 0;
  /** the player has taken the turn into their own hands */
  let steered = false;
  /** Whoever leaves over a ramp faces where the aircraft came from. With hands off the body comes about into the line of flight. */
  function comeAbout(b: Body, time: number): number {
    if (!rampExit || time < 4.4 || time > 16) return 0; // first the dive has to run out
    return 0.46 * smoothstep(4.4, 6, time) * clamp(angDiff(site.jumpRun.heading, bodyHeading(b.quat)) / 38, -1, 1);
  }

  // ---------- the spot ----------
  /** Hands-off jump in still-structured air from a zero exit point; its horizontal displacement fixes the exit point. */
  function computeSpot() {
    const b = new Body(), c = new Canopy(), ac = craft;
    set3(exitPos, 0, site.lzAlt + site.exitAGL, 0);
    ac.reset(exitPos, 0);
    release(b);
    nominal.length = 0;
    const dt = STEP, none: Rig = { toggleL: 0, toggleR: 0, riser: 0 }, hands: BodyControl = { ...NEUTRAL };
    let time = 0, line = false, i = 0;
    const save = (p: 'freefall' | 'canopy') => nominal.push({ t: time, pos: [b.pos[0], b.pos[1], b.pos[2]], vel: [b.vel[0], b.vel[1], b.vel[2]], heading: bodyHeading(b.quat), phase: p });
    for (; time < 600; time += dt, i++) {
      const h = b.pos[1] - site.lzAlt;
      if (h < PATTERN_AGL) break;
      const r = air.density(b.pos[1]);
      air.mean(w, h);
      if (c.stage === 'packed' && h < site.deployAGL) c.pull(false, 0);
      if (!line) {
        inWake(time);
        hands.x = comeAbout(b, time);
        b.step(dt, time, r, w, hands, smoothstep(0.4, 4, time), 0, null);
        if (c.stage !== 'packed') line = c.stepBag(dt, b);
      } else {
        c.step(dt, time, b, r, w, none, 0);
        if (c.stage === 'inflating' && c.f >= 1) c.stage = 'open';
      }
      if (i % 30 === 0) save(c.stage === 'packed' ? 'freefall' : 'canopy');
    }
    exitPos[0] = -b.pos[0]; exitPos[2] = -b.pos[2];
    for (const p of nominal) { p.pos[0] += exitPos[0]; p.pos[2] += exitPos[2]; }
  }

  /** Just behind an open ramp the wind in `w` is partly the aircraft's own. */
  function inWake(since: number) {
    if (since > 1) return;
    const k = freshAir(site.aircraft, since);
    for (let i = 0; i < 3; i++) w[i] = slip[i] + (w[i] - slip[i]) * k;
  }

  /** Put a body at the exit spot at t = 0, moving with the aircraft plus the push. */
  function release(b: Body) {
    const g = AIRCRAFT_GEOMETRY[site.aircraft].jumpers[0], s = craft.s;
    const q = quat.mul(s.quat, cabinPose(site.aircraft, 0, 0, tmp));
    copy4(b.quat, q);
    rotate(cp, s.quat, tmp[0], tmp[1], tmp[2]);
    for (let i = 0; i < 3; i++) b.pos[i] = s.pos[i] + cp[i];
    rotate(cp, s.quat, g.throwVel[0], g.throwVel[1], g.throwVel[2]);
    for (let i = 0; i < 3; i++) b.vel[i] = s.vel[i] + cp[i];
    copy3(slip, s.vel);
    if (g.dive) rotate(b.ang, b.quat, g.dive * DEG, 0, 0); // already tipping over the edge
    b.resetPose();
  }

  // ---------- helpers ----------
  function sampleGround(x: number, z: number) {
    ground = world.groundAlt(x, z);
    const o = world.obstacleAlt ? world.obstacleAlt(x, z) : -Infinity;
    surfaceTop = o > ground ? o : ground;
  }

  function inCabin(dt: number) {
    const s = craft.s;
    const q = quat.mul(s.quat, cabinPose(site.aircraft, 0, t, tmp));
    const x = tmp[0], y = tmp[1], z = tmp[2];
    cabinPose(site.aircraft, 0, Math.min(t + 0.01, 0), tmp);
    const h = Math.max(1e-3, Math.min(0.01, -t));
    const k = t < -1e-3 ? 1 / h : 0;
    rotate(cp, s.quat, (tmp[0] - x) * k, (tmp[1] - y) * k, (tmp[2] - z) * k);
    for (let i = 0; i < 3; i++) body.vel[i] = s.vel[i] + cp[i];
    rotate(cp, s.quat, x, y, z);
    for (let i = 0; i < 3; i++) body.pos[i] = s.pos[i] + cp[i];
    if (dt > 0) { rotVec(cp, body.quat, q); for (let i = 0; i < 3; i++) body.ang[i] = clamp(cp[i] / dt, -4, 4); }
    copy4(body.quat, q);
    // out in the airstream for the last seconds
    const out = exposure(site.aircraft, set3(cp, x, y, z));
    air.mean(w, body.pos[1] - site.lzAlt);
    const ax = body.vel[0] - w[0], ay = body.vel[1] - w[1], az = body.vel[2] - w[2], V = Math.hypot(ax, ay, az) || 1;
    body.airspeed = V * (0.06 * s.door + (1 - 0.06 * s.door) * out);
    set3(body.airDir, ax / V, ay / V, az / V);
    set3(body.felt, 0, G0, 0);
    body.pose.buffet = damp(body.pose.buffet, 0.08 * s.door + 0.45 * out, 4, dt);
    body.pose.arch = damp(body.pose.arch, 0.1 + 0.5 * smoothstep(-0.6, 0, t), 6, dt);
  }

  function pull(reserve: boolean) {
    if (canopy.stage !== 'packed') return;
    const tw = !reserve && random() < twistChance ? (random() < 0.5 ? -1 : 1) * (1.7 + 0.7 * random()) : 0;
    twists = tw;
    canopy.pull(reserve, tw);
    stats.freefallTime = t;
    stats.deployAltAGL = body.pos[1] - site.lzAlt;
    emit({ type: 'pull' });
    setPhase('deploy');
  }

  function touchdown() {
    const vh = Math.hypot(body.vel[0], body.vel[2]);
    const x = body.pos[0], z = body.pos[2];
    const surface = surfaceTop > ground + 0.5 ? 'roof' : world.surface(x, z);
    const sx = (world.groundAlt(x + 1, z) - world.groundAlt(x - 1, z)) / 2, sz = (world.groundAlt(x, z + 1) - world.groundAlt(x, z - 1)) / 2;
    const slope = surface === 'roof' ? 0 : Math.hypot(sx, sz);
    stats.landingSpeed = vh;
    // sink against the surface: landing down a slope is softer than up it
    stats.landingSink = Math.max(0, -body.vel[1] + (surface === 'roof' ? 0 : body.vel[0] * sx + body.vel[2] * sz));
    stats.distanceToTarget = Math.hypot(x, z);
    stats.canopyTime = openAt > 0 ? t - openAt : 0;
    const flat = surface === 'grass' || surface === 'paved' || surface === 'snow';
    stats.landedOn = surface === 'roof' ? 'roof' : surface === 'water' ? 'water' : stats.distanceToTarget < 15 ? 'target'
      : surface === 'sand' ? 'sand' : flat && slope < 0.5 ? 'field' : 'rough';
    air.mean(w, 0);
    landing.touch(body, canopy, surface, slope, bodyHeading(body.quat), w);
    // the jolt, for camera and audio
    felt = clamp(1 + stats.landingSink * 0.75, 1, 6);
    stats.outcome = landing.outcome;
    stats.rating = rate(stats, landing.outcome, surface);
    emit({ type: 'touchdown', stats });
    setPhase('landed');
  }

  /** Feet met something: land on it, or bounce off it when it is a wall. */
  function contact() {
    const feet = body.pos[1] - STAND_H;
    if (feet > surfaceTop) return;
    const depth = surfaceTop - feet;
    if (depth > 1.4 && bounce <= 0) {
      // flew into a cliff or facade: the wing swings away from it. Turn back along the way we came and keep sinking.
      const vh = Math.hypot(body.vel[0], body.vel[2]) || 1;
      const nx = -body.vel[0] / vh, nz = -body.vel[2] / vh;
      for (let i = 0, d = 1; i < 6; i++, d *= 1.8) { // back out to clear air
        const x = body.pos[0] + nx * d, z = body.pos[2] + nz * d;
        const g = Math.max(world.groundAlt(x, z), world.obstacleAlt ? world.obstacleAlt(x, z) : -Infinity);
        if (feet > g || i === 5) { body.pos[0] = x; body.pos[2] = z; if (feet <= g) body.pos[1] = g + STAND_H + 0.05; break; }
      }
      body.vel[0] = nx * vh * 0.35; body.vel[2] = nz * vh * 0.35;
      const turn = quat.axisAngle([0, 1, 0], Math.PI);
      copy4(canopy.q, quat.mul(turn, canopy.q));
      copy4(body.quat, quat.mul(turn, body.quat));
      set3(canopy.om, 0, 0, 0);
      felt = 3;
      bounce = 1.5;
      sampleGround(body.pos[0], body.pos[2]);
      return;
    }
    body.pos[1] = surfaceTop + STAND_H;
    touchdown();
  }

  // ---------- one physics step ----------
  function substep(input: Input) {
    const dt = STEP, before = t;
    tick++;
    t += dt;
    phaseT += dt;
    craft.step(t, dt);

    // jump-run schedule
    if (before < 0) {
      for (const [at, id] of timing.calls) if (before < at && t >= at) call(id);
      if (before < timing.doorAt && t >= timing.doorAt) emit({ type: 'door' });
    }
    if (craft.s.jumpLight !== lamp) { lamp = craft.s.jumpLight; emit({ type: 'light', light: lamp }); }

    let released = false;
    if (phase === 'aircraft') {
      if (t >= 0) {
        released = true; // the body is placed at the end of this very step
        release(body);
        stats.exitAltAGL = body.pos[1] - site.lzAlt;
        emit({ type: 'exit' });
        setPhase('exit');
        phaseT = t;
      } else inCabin(dt);
    }

    sampleGround(body.pos[0], body.pos[2]);
    const agl = body.pos[1] - ground;
    // decisions use the altimeter, or the real clearance where a ridge stands higher than the landing area
    const dial = Math.min(agl, body.pos[1] - site.lzAlt);
    const rho = air.density(body.pos[1]);
    bounce -= dt;

    if (released) felt = 1;
    else if (phase === 'exit' || phase === 'freefall' || phase === 'deploy') freefallOrDeploy(dt, input, agl, dial, rho);
    else if (phase === 'canopy') underCanopy(dt, input, agl, dial, rho);
    else if (phase === 'landed') {
      landing.step(dt, body, canopy, surfaceTop);
      felt = damp(felt, Math.hypot(body.felt[0], body.felt[1], body.felt[2]) / G0, 10, dt);
      if (!welcomeCall && phaseT > 3) { welcomeCall = true; call('radio_welcome'); }
    }

    // --- companions ---
    const flying = phase === 'exit' || phase === 'freefall' || phase === 'aircraft';
    formHeading += angDiff(bodyHeading(body.quat), formHeading) * (1 - Math.exp(-0.9 * dt));
    form.heading = formHeading;
    form.altAGL = dial;
    form.flying = flying;
    form.down = phase === 'landed' ? phaseT : 0;
    for (let i = 0; i < buddies.length; i++) {
      const b = buddies[i];
      if (b.stage === 'cabin') { b.cabin(site.aircraft, craft.s, t, dt); continue; }
      b.step(dt, t, air, form, buddyGround(i));
    }

    // --- clouds, 20 Hz ---
    if (world.cloudDensity && tick % 6 === 0) {
      const d = world.cloudDensity(body.pos);
      if (!inCloud && d > 0.25) { inCloud = true; emit({ type: 'cloud', inside: true }); }
      else if (inCloud && d < 0.1) { inCloud = false; emit({ type: 'cloud', inside: false }); }
    }

    physiology(dt);
    if (phase !== 'menu' && phase !== 'aircraft' && phase !== 'landed') {
      stats.maxG = Math.max(stats.maxG, felt);
      stats.maxFallRate = Math.max(stats.maxFallRate, -body.vel[1]);
      if (phase !== 'canopy' && phase !== 'deploy') stats.freefallTime = t;
      if (openAt > 0) stats.canopyTime = t - openAt;
      stats.distanceToTarget = Math.hypot(body.pos[0], body.pos[2]);
    }
  }

  const bg = [site.lzAlt, site.lzAlt, site.lzAlt];
  function buddyGround(i: number) {
    // terrain under the companions: every step near the ground, 15 Hz (staggered) up high
    const b = buddies[i], near = b.pos[1] - bg[i] < 60;
    if (near || (tick + i * 3) % 8 === 0) {
      const g = world.groundAlt(b.pos[0], b.pos[2]), o = world.obstacleAlt ? world.obstacleAlt(b.pos[0], b.pos[2]) : -Infinity;
      bg[i] = o > g ? o : g;
    }
    return bg[i];
  }

  function freefallOrDeploy(dt: number, input: Input, agl: number, dial: number, rho: number) {
    air.wind(w, body.pos[0], body.pos[1], body.pos[2], agl, t, gust);
    inWake(t);
    const suspended = canopy.stage === 'inflating' || canopy.stage === 'open';
    if (!suspended) {
      const auth = smoothstep(0.4, 4, t), free = phase === 'deploy' ? 0 : 1;
      ctl.x = clamp(input.x, -1, 1) * free;
      ctl.y = clamp(input.y, -1, 1) * free;
      ctl.slide = clamp(input.toggleR - input.toggleL, -1, 1) * free;
      ctl.boost = input.boost && free === 1;
      set3(extra, 0, 0, 0);
      if (Math.abs(input.x) > 0.15) steered = true;
      if (!steered && free) ctl.x = comeAbout(body, t);
      const idleHands = 1 - clamp(Math.abs(ctl.x) + Math.abs(ctl.y) + Math.abs(ctl.slide) + (ctl.boost ? 1 : 0));
      if (magnet && idleHands > 0 && phase === 'freefall') {
        // drift gently toward the friends when hands are off
        let mx = 0, mz = 0, n = 0;
        for (let i = 1; i < buddies.length; i++) if (buddies[i].stage === 'freefall') { mx += buddies[i].pos[0]; mz += buddies[i].pos[2]; n++; }
        if (n > 0) {
          mx = mx / n - body.pos[0]; mz = mz / n - body.pos[2];
          const d = Math.hypot(mx, mz);
          if (d > 2.5 && d < 40) { const k = (0.45 * idleHands * smoothstep(2.5, 7, d)) / d; extra[0] = mx * k; extra[2] = mz * k; }
        }
      }
      body.step(dt, t, rho, w, ctl, auth, gust > 0 ? 1 : 0.3, extra);
      felt = Math.hypot(body.felt[0], body.felt[1], body.felt[2]) / G0;
      if (phase === 'deploy') {
        body.pose.pull = canopy.tau < 0.42 ? smoothstep(0, 0.36, canopy.tau) : damp(body.pose.pull, 0, 5, dt);
        body.pose.arch = damp(body.pose.arch, 0.8, 4, dt);
        if (canopy.stepBag(dt, body)) emit({ type: 'linestretch' });
      } else {
        if (phase === 'exit' && phaseT >= 4) setPhase('freefall');
        if (!terminal && t > 7 && body.airspeed > 0.985 * Math.sqrt((2 * BODY_MASS * G0) / (rho * body.cda))) { terminal = true; emit({ type: 'terminal' }); }
        if (beep < 1 && dial < BREAKOFF_AGL + form.lift) { beep = 1; emit({ type: 'beep', alt: 'breakoff' }); }
        if (beep < 2 && dial < site.deployAGL) { beep = 2; emit({ type: 'beep', alt: 'pull' }); }
        if (beep < 3 && dial < HARD_DECK_AGL) { beep = 3; emit({ type: 'beep', alt: 'hard' }); }
        if (pullLatch && t > 2) { pullLatch = false; pull(false); }
        else if (dial < AAD_AGL && -body.vel[1] > AAD_SPEED) { aad = true; emit({ type: 'aad' }); pull(true); }
        else if (dial < autoPull) pull(false);
      }
    } else {
      flyCanopy(dt, input, rho, false);
      if (!shocked && (canopy.f > 0.98 || (felt < peak * 0.86 && peak > 2.4 && canopy.f > 0.5))) { shocked = true; emit({ type: 'openingshock', g: peak }); }
      peak = Math.max(peak, felt);
      if (canopy.slider > 0.97 && !sliderDown) { sliderDown = true; emit({ type: 'sliderdown' }); }
      if (canopy.f >= 1) {
        canopy.stage = 'open';
        canopy.stageT = 1;
        openAt = t;
        emit({ type: 'open' });
        setPhase('canopy');
      }
    }
    contact();
  }
  let peak = 0, shocked = false, sliderDown = false;

  function flyCanopy(dt: number, input: Input, rho: number, live: boolean) {
    const k = gust > 0 ? 1 : 0;
    rig.toggleL = live ? clamp(input.toggleL + clamp(-input.x)) : 0;
    rig.toggleR = live ? clamp(input.toggleR + clamp(input.x)) : 0;
    rig.riser = live && input.boost ? 1 : 0;
    // wind is sampled at the wing: that is where the gusts are felt first
    canopy.step(dt, t, body, rho, w, rig, k);
    const g = Math.hypot(body.felt[0], body.felt[1], body.felt[2]) / G0;
    felt = damp(felt, g, 40, dt);
    const p = body.pose, open = canopy.f >= 1;
    p.pull = damp(p.pull, 0, 5, dt);
    p.track = damp(p.track, 0, 5, dt); p.dive = damp(p.dive, 0, 5, dt); p.drive = damp(p.drive, 0, 5, dt);
    p.arch = damp(p.arch, open ? 0.1 : 0.5, 2, dt);
    p.turn = damp(p.turn, canopy.brakeR - canopy.brakeL, 5, dt);
    p.buffet = damp(p.buffet, open ? 0.05 + 0.35 * canopy.stall + 0.02 * Math.max(0, canopy.airspeed - 13) : clamp(0.35 + 0.18 * (felt - 1)), 5, dt);
  }

  function underCanopy(dt: number, input: Input, agl: number, dial: number, rho: number) {
    air.wind(w, canopy.pos[0], canopy.pos[1], canopy.pos[2], agl + 5, t, gust);
    // ground cushion: the last wing-span of height adds a little lift, seen as a softer relative descent
    const feet = agl - STAND_H - (surfaceTop - ground);
    if (feet < 5) w[1] += 0.22 * (1 - Math.max(0, feet) / 5);
    flyCanopy(dt, input, rho, true);
    const both = Math.min(canopy.brakeL, canopy.brakeR);
    if (!flared && feet < 30 && both > 0.6) { flared = true; emit({ type: 'flare' }); }
    else if (flared && both < 0.25 && feet > 1) flared = false;
    if (!goodCall && phaseT > 4.5 && Math.abs(canopy.twist) < 1) { goodCall = true; call('radio_canopy_good'); }
    if (!patternCall && dial < 300 && phaseT > 6) { patternCall = true; call('radio_landing_pattern'); }
    if (!flareCall && feet < 1.0 + 1.15 * Math.max(0, canopy.sink) && feet < 12) { flareCall = true; call('radio_flare'); }
    contact();
  }

  function physiology(dt: number) {
    let goal = 95, up = 0.09;
    if (phase === 'aircraft') goal = 96 + 26 * smoothstep(-22, -13, t) + 18 * smoothstep(-9, -5, t) + 26 * smoothstep(-4, 0, t);
    else if (phase === 'exit') { goal = 168; up = 0.3; }
    else if (phase === 'freefall') goal = 142 + 16 * smoothstep(site.deployAGL + 500, site.deployAGL, body.pos[1] - site.lzAlt);
    else if (phase === 'deploy') { goal = 170; up = 0.35; }
    else if (phase === 'canopy') goal = 104 + 16 * clamp((felt - 1.2) / 0.8) + 18 * smoothstep(120, 20, body.pos[1] - ground);
    else if (phase === 'landed') goal = phaseT < 6 ? 128 : 98;
    if (aad) goal += 6;
    if (phase === 'aircraft') up = 0.35;
    stress = damp(stress, goal, goal > stress ? up : 0.035, dt);
    heart = clamp(stress, 60, 190);
  }

  // ---------- publishing ----------
  function publishPerson(p: PlayerState, pos: V3, vel: V3, q: Quat, ang: V3, dir: V3, speed: number, g: number, gAlt: number, r: number) {
    for (let i = 0; i < 3; i++) { p.pos[i] = pos[i] + vel[i] * r; p.vel[i] = vel[i]; p.angVel[i] = ang[i]; p.relWind[i] = -dir[i]; }
    copy4(p.quat, q);
    if (r > 0) spin(p.quat, ang[0], ang[1], ang[2], r);
    p.altMSL = p.pos[1];
    p.groundAlt = gAlt;
    p.altAGL = p.pos[1] - gAlt;
    p.altimeter = p.pos[1] - site.lzAlt;
    p.airspeed = speed;
    p.fallRate = -vel[1];
    p.groundSpeed = Math.sqrt(vel[0] * vel[0] + vel[2] * vel[2]);
    p.gLoad = g;
    p.heading = bodyHeading(p.quat);
  }

  function publishCanopy(o: CanopyState, r: number) {
    const c = canopy;
    o.stage = c.stage; o.stageT = c.stageT; o.inflation = c.f; o.slider = c.slider;
    for (let i = 0; i < 3; i++) o.pos[i] = c.pos[i] + body.vel[i] * r;
    if (c.stage === 'packed') { copy3(o.pos, state.player.pos); copy4(o.quat, state.player.quat); }
    else { copy4(o.quat, c.wing); if (r > 0) spin(o.quat, c.om[0], c.om[1], c.om[2], c.stage === 'landed' ? 0 : r); }
    o.brakeL = c.brakeL; o.brakeR = c.brakeR; o.frontRiser = c.riser; o.load = c.load;
    o.airspeed = c.airspeed; o.sink = c.sink; o.glide = c.glide; o.twist = c.twist;
  }

  function publish() {
    const r = acc;
    state.phase = phase;
    state.t = phase === 'menu' ? T_START : t + r;
    state.phaseT = phaseT + r;
    const s = craft.s, a = acPub;
    for (let i = 0; i < 3; i++) { a.pos[i] = s.pos[i] + s.vel[i] * r; a.vel[i] = s.vel[i]; a.angVel[i] = s.angVel[i]; }
    copy4(a.quat, s.quat);
    if (r > 0) spin(a.quat, s.angVel[0], s.angVel[1], s.angVel[2], r);
    a.heading = s.heading; a.airspeed = s.airspeed; a.door = s.door; a.jumpLight = s.jumpLight; a.power = s.power;
    a.propRate = s.propRate; a.propAngle = s.propAngle + s.propRate * r;
    publishPerson(state.player, body.pos, body.vel, body.quat, body.ang, body.airDir, body.airspeed, felt, ground, r);
    Object.assign(state.player.pose, body.pose);
    posture(state.player.pose, 0, phase === 'landed' ? landing.run : 0);
    state.player.heartRate = heart;
    state.player.landT = phase === 'landed' ? phaseT + r : 0;
    publishCanopy(state.canopy, r);
    for (let i = 0; i < buddies.length; i++) {
      const b = buddies[i], p = state.buddies[i];
      publishPerson(p, b.pos, b.vel, b.quat, b.ang, b.airDir, b.airspeed, b.felt, bg[i], r);
      Object.assign(p.pose, b.pose);
      posture(p.pose, i + 1, b.stage === 'landed' ? clamp(Math.hypot(b.vel[0], b.vel[2]) / 5) : 0);
      p.heartRate = b.heart;
      p.landT = b.stage === 'landed' ? b.onGround + r : 0;
      const o = buddyCanopies[i], c = b.canopy;
      o.stage = c.stage; o.stageT = c.stageT; o.inflation = c.inflation; o.slider = c.slider;
      o.brakeL = c.brakeL; o.brakeR = c.brakeR; o.frontRiser = c.frontRiser; o.load = c.load; o.airspeed = c.airspeed; o.sink = c.sink; o.glide = c.glide;
      if (c.stage === 'packed') { copy3(o.pos, p.pos); copy4(o.quat, p.quat); }
      else { for (let k = 0; k < 3; k++) o.pos[k] = c.pos[k] + b.vel[k] * r; copy4(o.quat, c.quat); }
    }
  }

  // ---------- lifecycle ----------
  function clear(at: number) {
    t = at; phaseT = 0; acc = 0; tick = 0; idle = 0; lastIdle = 0;
    steered = pullLatch = terminal = inCloud = flared = aad = patternCall = flareCall = goodCall = welcomeCall = shocked = sliderDown = false;
    beep = 0; openAt = 0; peak = 0; twists = 0; bounce = 0; felt = 1; heart = 95; stress = 95;
    random = rng(seed);
    Object.assign(stats, newStats());
    state.events.length = 0;
    carry = false;
    formHeading = site.jumpRun.heading;
    craft.reset(exitPos, at);
    lamp = craft.s.jumpLight;
    canopy.reset();
    body.resetPose();
    set3(body.ang, 0, 0, 0);
    for (const b of buddies) b.reset();
  }

  function board() {
    if (t < 0) inCabin(0);
    for (const b of buddies) b.cabin(site.aircraft, craft.s, t, 0);
    sampleGround(body.pos[0], body.pos[2]);
    for (let i = 0; i < bg.length; i++) bg[i] = ground;
  }

  /** Aircraft on its way home at mission time `to`. */
  function flyAway(to: number) {
    for (let a = 0; a < to; a += 1 / 30) craft.step(a + 1 / 30, 1 / 30);
  }

  function nominalAt(h: number, want: 'freefall' | 'canopy'): NominalPoint {
    let best = nominal[0], e = Infinity;
    for (const p of nominal) {
      const d = Math.abs(p.pos[1] - site.lzAlt - h) + (p.phase === want ? 0 : 1e5);
      if (d < e) { e = d; best = p; }
    }
    return best;
  }

  const sim: Sim = {
    state, buddyCanopies, buddies, landing, air, canopy, nominal,

    step(dtReal, input) {
      if (!carry) state.events.length = 0;
      carry = false;
      if (input) {
        Object.assign(state.input, input);
        if (input.pull) pullLatch = true;
      }
      const real = clamp(Number.isFinite(dtReal) ? dtReal : 0, 0, 0.25);
      if (rampRate > 0) {
        const d = rampRate * real, gap = rampTo - state.timeScale;
        if (Math.abs(gap) <= d) { state.timeScale = rampTo; rampRate = 0; } else state.timeScale += Math.sign(gap) * d;
      }
      if (phase === 'menu') {
        // hold the clock, keep the aircraft alive: it loiters on the jump run around its T-30 position
        idle += real;
        for (; lastIdle + STEP <= idle; lastIdle += STEP) craft.s.propAngle = (craft.s.propAngle + craft.s.propRate * STEP) % (Math.PI * 200);
        publish();
        // the scene stands still while the menu is up; velocities say so (airspeed and propeller keep running)
        set3(acPub.vel, 0, 0, 0); set3(state.player.vel, 0, 0, 0);
        for (const b of state.buddies) set3(b.vel, 0, 0, 0);
        return state;
      }
      if (phase !== 'exit' && phase !== 'freefall') pullLatch = false;
      acc += real * Math.max(0, state.timeScale);
      let n = 0;
      while (acc >= STEP - 1e-9) {
        acc -= STEP;
        substep(state.input);
        if (++n > 480) { acc = 0; break; }
      }
      if (acc < 0) acc = 0;
      publish();
      return state;
    },

    reset(s) {
      if (s !== undefined) seed = s;
      clear(T_START);
      phase = 'menu';
      rampRate = 0;
      state.timeScale = 1;
      board();
      publish();
    },

    startJumpRun() {
      clear(T_START);
      board();
      setPhase('aircraft');
      carry = true;
      publish();
    },

    setTimeScale(scale, ramp = 0) {
      if (ramp <= 0) { state.timeScale = scale; rampRate = 0; return; }
      rampTo = scale;
      rampRate = Math.abs(scale - state.timeScale) / ramp;
    },

    debugStart(p, o = {}) {
      if (p === 'menu') { sim.reset(); return; }
      if (p === 'aircraft') { sim.startJumpRun(); return; }
      const off = o.offset ?? [0, 0, 0];
      if (p === 'exit') {
        clear(0);
        flyAway(0);
        release(body);
        for (let i = 0; i < 3; i++) body.pos[i] += off[i];
        for (const b of buddies) b.cabin(site.aircraft, craft.s, 0, 0);
        sampleGround(body.pos[0], body.pos[2]);
        stats.exitAltAGL = body.pos[1] - site.lzAlt;
        heart = stress = 158;
        emit({ type: 'exit' });
        setPhase('exit');
        carry = true;
        publish();
        return;
      }
      const chute = p === 'canopy' || p === 'landed';
      const h = o.altAGL ?? (p === 'freefall' ? site.deployAGL + 1100 : p === 'deploy' ? site.deployAGL : p === 'canopy' ? site.deployAGL - 320 : 2.4);
      const n = nominalAt(h, chute ? 'canopy' : 'freefall');
      clear(n.t);
      flyAway(n.t);
      let heading = n.heading;
      const fin = air.mean(tmp, 60), s = Math.hypot(fin[0], fin[2]);
      if (chute && h < PATTERN_AGL) {
        // on final, into the wind, gliding at the target
        heading = s > 0.4 ? Math.atan2(-fin[0], fin[2]) / DEG : site.jumpRun.heading;
        const d = headingDir(heading), run = (h / 5.1) * Math.max(3, 12.6 - s) + (p === 'landed' ? 0 : 14);
        set3(body.pos, -d[0] * run, 0, -d[2] * run);
      } else set3(body.pos, n.pos[0], 0, n.pos[2]);
      body.pos[0] += off[0]; body.pos[2] += off[2];
      sampleGround(body.pos[0], body.pos[2]);
      body.pos[1] = surfaceTop + h + off[1];
      stats.exitAltAGL = site.exitAGL;
      stats.freefallTime = n.t;
      formHeading = heading;
      if (chute) {
        air.mean(w, body.pos[1] - site.lzAlt);
        canopy.initFlying(body, heading, w, air.density(body.pos[1]));
        openAt = n.t - 20 > 0 ? n.t - 20 : 0.001;
        stats.deployAltAGL = site.deployAGL;
        goodCall = true; patternCall = h < 300;
        heart = stress = 122;
        for (let i = 0; i < buddies.length; i++) {
          const a = (heading + 70 + i * 95) * DEG, r = 55 + 30 * i;
          const x = body.pos[0] + Math.sin(a) * r, z = body.pos[2] - Math.cos(a) * r;
          bg[i] = world.groundAlt(x, z);
          buddies[i].placeCanopy(x, Math.max(bg[i] + 25, body.pos[1] - 30 + 28 * i), z, heading + 25 * (i - 1));
        }
        if (p === 'landed') {
          const e = headingDir(heading);
          set3(body.vel, e[0] * 3.2 + w[0], -1.1, e[2] * 3.2 + w[2]);
          body.pos[1] = surfaceTop + STAND_H;
          state.events.length = 0;
          touchdown();
        } else setPhase('canopy');
      } else {
        copy3(body.vel, n.vel);
        const q = quat.hpr(heading, -90);
        copy4(body.quat, q);
        const V = Math.hypot(n.vel[0], n.vel[1], n.vel[2]) || 1;
        set3(body.airDir, n.vel[0] / V, n.vel[1] / V, n.vel[2] / V);
        body.airspeed = V;
        terminal = n.t > 13;
        beep = h < HARD_DECK_AGL ? 3 : h < site.deployAGL - 1 ? 2 : h < BREAKOFF_AGL + form.lift ? 1 : 0;
        heart = stress = 145;
        form.heading = heading;
        for (let i = 0; i < buddies.length; i++) { buddies[i].placeFreefall(form, n.t); bg[i] = ground; }
        setPhase('freefall');
        if (p === 'deploy') { state.events.length = 0; pull(false); }
      }
      carry = true;
      publish();
    },
  };

  computeSpot();
  sim.reset();
  return sim;
}

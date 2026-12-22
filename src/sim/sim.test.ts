// node src/sim/sim.test.ts            all checks, one summary table per site
// ONLY=palm,alps | canyon,everest | giza,ramp | scenarios   runs one independent part, so the parts can run side by side
// TRACE=/tmp/x node src/sim/sim.test.ts   also writes <site>.csv traces for src/sim/plot.py
import { quat, v3 } from '../engine/math.ts';
import type { Quat, V3 } from '../engine/math.ts';
import { SITES } from '../sites/index.ts';
import type { SiteDef } from '../sites/types.ts';
import { createAutopilot } from './autopilot.ts';
import { AIRCRAFT_GEOMETRY } from './geometry.ts';
import { AAD_AGL, PATTERN_AGL, createSim, neutralInput } from './sim.ts';
import type { Sim, SimOptions } from './sim.ts';
import type { Input, Phase, SimEvent, WorldQuery } from './types.ts';

declare const process: { env: Record<string, string | undefined>; exitCode?: number };
const FPS = 60;
let failed = 0, passed = 0;
function ok(cond: boolean, what: string) {
  if (cond) passed++;
  else { failed++; console.log(`  FAIL ${what}`); }
}
const within = (x: number, a: number, b: number, what: string) => ok(x >= a && x <= b, `${what}: ${x.toFixed(2)} not in [${a}, ${b}]`);

const flat = (site: SiteDef, surface: ReturnType<WorldQuery['surface']> = 'grass'): WorldQuery => ({ groundAlt: () => site.lzAlt, surface: () => surface });

/** degrees the head is above the horizon: 0 belly-to-earth, 90 upright, -90 head-down */
const headUp = (q: number[]) => Math.asin(Math.max(-1, Math.min(1, 1 - 2 * (q[0] * q[0] + q[2] * q[2])))) * 57.29578;

interface Mark { t: number; alt: number; v: number; h: number; g: number }
interface Flight {
  events: { t: number; e: SimEvent }[]; marks: Partial<Record<Phase, Mark>>; rows: string[]; csv: string[]; nan: boolean; hash: string;
  maxJump: number; maxSpin: number; maxG: number; peakFall: number; fall1500: number; trackH: number; trackFall: number; energyUp: number;
  buddyNear: number; heart: { start: number; exit: number; end: number; max: number }; ms: number; frames: number;
}

function fly(sim: Sim, pilot: (dt: number) => Input, o: { until?: number; fps?: number; start?: boolean } = {}): Flight {
  const s = sim.state, p = s.player, dt = 1 / (o.fps ?? FPS);
  if (o.start !== false) sim.startJumpRun();
  const f: Flight = {
    events: [], marks: {}, rows: [], csv: ['t,phase,agl,fall,horiz,g,head,x,z,hr,canopy_sink,load,infl,brakeL,brakeR,b0,b1,b2,yaw'], nan: false, hash: '',
    maxJump: 0, maxSpin: 0, maxG: 0, peakFall: 0, fall1500: 0, trackH: 0, trackFall: 99, energyUp: 0, buddyNear: 99,
    heart: { start: p.heartRate, exit: 0, end: 0, max: 0 }, ms: 0, frames: 0,
  };
  let last = v3.copy(p.pos), lastE = NaN, nextRow = -30, landedAt = Infinity;
  for (let i = 0; i < 900 / dt; i++) {
    const input = pilot(dt);
    const t0 = performance.now();
    sim.step(dt, input);
    f.ms += performance.now() - t0; f.frames++;
    for (const e of s.events) {
      f.events.push({ t: s.t, e });
      if (e.type === 'phase') f.marks[e.phase] = { t: s.t, alt: p.altAGL, v: p.fallRate, h: p.groundSpeed, g: p.gLoad };
    }
    const sum = p.pos[0] + p.pos[1] + p.pos[2] + p.vel[0] + p.vel[1] + p.quat[0] + p.quat[3] + p.gLoad + p.heartRate + s.canopy.pos[0] + s.canopy.quat[1] + s.aircraft.pos[0] + s.aircraft.quat[2]
      + s.buddies[0].pos[0] + s.buddies[1].pos[1] + s.buddies[2].quat[1] + sim.buddyCanopies[1].pos[2] + sim.buddyCanopies[2].quat[0];
    if (!Number.isFinite(sum)) { f.nan = true; break; }
    // the published path must be what the published velocity says (no teleports)
    const cut = s.site.overture?.until ?? NaN; // the one intended jump: from the opening shot to the real jump run
    if (!(s.t >= cut && s.t - dt * s.timeScale < cut + 1e-6)) f.maxJump = Math.max(f.maxJump, v3.dist(p.pos, v3.mad(last, p.vel, dt * s.timeScale)));
    last = v3.copy(p.pos);
    if (s.phase !== 'aircraft') f.maxSpin = Math.max(f.maxSpin, v3.len(p.angVel) * 57.3);
    f.maxG = Math.max(f.maxG, p.gLoad);
    f.heart.max = Math.max(f.heart.max, p.heartRate);
    if (s.t > 0 && f.heart.exit === 0) f.heart.exit = p.heartRate;
    if (s.phase === 'freefall') {
      f.peakFall = Math.max(f.peakFall, p.fallRate);
      if (p.altAGL > 1450) f.fall1500 = p.fallRate;
      if (p.pose.track > 0.8 && p.groundSpeed > f.trackH) { f.trackH = p.groundSpeed; f.trackFall = p.fallRate; }
      if (s.t > 20 && s.t < 24) f.buddyNear = Math.min(f.buddyNear, v3.dist(p.pos, s.buddies[1].pos));
    }
    // still air cannot add energy: total energy relative to the air never rises by more than the wind can explain
    const e = 9.80665 * p.pos[1] + 0.5 * p.airspeed ** 2;
    if (s.phase === 'freefall' && Number.isFinite(lastE)) f.energyUp = Math.max(f.energyUp, e - lastE);
    lastE = s.phase === 'freefall' ? e : NaN;
    if (i % 6 === 0) {
      f.csv.push([s.t.toFixed(2), s.phase, p.altAGL.toFixed(1), p.fallRate.toFixed(2), p.groundSpeed.toFixed(2), p.gLoad.toFixed(3), headUp(p.quat).toFixed(1), p.pos[0].toFixed(1), p.pos[2].toFixed(1),
        p.heartRate.toFixed(0), s.canopy.sink.toFixed(2), s.canopy.load.toFixed(2), s.canopy.inflation.toFixed(3), s.canopy.brakeL.toFixed(2), s.canopy.brakeR.toFixed(2),
        ...s.buddies.map((b) => v3.dist(b.pos, p.pos).toFixed(1)), p.heading.toFixed(0)].join(','));
    }
    if (s.t >= nextRow) {
      f.rows.push([s.t.toFixed(0).padStart(4), s.phase.padEnd(8), p.altAGL.toFixed(0).padStart(5), p.fallRate.toFixed(1).padStart(6), p.groundSpeed.toFixed(1).padStart(6), p.gLoad.toFixed(2).padStart(5), headUp(p.quat).toFixed(0).padStart(4)].join(' '));
      nextRow = s.t < 0 ? 0 : s.t < 12 ? s.t + 3 : s.phase === 'canopy' ? s.t + 40 : s.phase === 'deploy' ? s.t + 1 : s.t + 8;
    }
    if (s.phase === 'landed' && landedAt === Infinity) landedAt = s.t;
    if (s.t > (o.until ?? Infinity) || s.t > landedAt + 7) break;
  }
  f.heart.end = p.heartRate;
  f.hash = [...p.pos, ...p.quat, ...s.buddies[1].pos, ...s.buddies[2].vel, ...s.aircraft.pos].join('|');
  return f;
}
const when = (f: Flight, type: SimEvent['type'], match: (e: any) => boolean = () => true) => f.events.find((x) => x.e.type === type && match(x.e))?.t ?? NaN;
const auto = (sim: Sim, style: 'show' | 'calm' = 'show') => { const a = createAutopilot(sim, { style }); return (dt: number) => a.update(dt); };
const mk = (site: SiteDef, o: SimOptions = {}, w = flat(site)) => createSim(site, w, { twistChance: 0, ...o });

function fullJump(site: SiteDef) {
  const sim = mk(site), st = sim.state;
  const f = fly(sim, auto(sim));
  const high = site.lzAlt > 3000, k = Math.sqrt(1.058 / sim.air.density(site.lzAlt + 1500));
  console.log(`\n${site.id.toUpperCase()}   t  phase      agl   fall  horiz     g head`);
  for (const r of f.rows) console.log('      ' + r);
  ok(!f.nan, `${site.id} no NaN`);
  // schedule
  const g = AIRCRAFT_GEOMETRY[site.aircraft], tm = g.timing, high1 = site.deployAGL - 1200;
  within(when(f, 'door'), tm.doorAt - 0.02, tm.doorAt + 0.05, 'door time');
  within(when(f, 'light', (e) => e.light === 'green'), tm.greenAt - 0.02, tm.greenAt + 0.05, 'green light');
  within(when(f, 'light', (e) => e.light === 'red'), tm.doorAt - 0.02, tm.doorAt + 0.05, 'red light with the door');
  within(when(f, 'exit'), -0.01, 0.03, 'exit time');
  const ids = f.events.filter((x) => x.e.type === 'call').map((x) => (x.e as { id: string }).id).join(' ');
  ok(ids.startsWith('thirty_seconds door spot_check clear climb_out ready set go'), `call order: ${ids}`);
  ok(ids.endsWith('radio_canopy_good radio_landing_pattern radio_flare radio_welcome'), `radio order: ${ids}`);
  // freefall
  within(st.stats.exitAltAGL, site.exitAGL - 5, site.exitAGL + 5, 'exit altitude');
  within(st.stats.freefallTime, high ? 28 : 40, high ? 40 : 62, 'freefall time');
  within(f.fall1500 / k, 49, 58, 'fall rate near 1,500 m, density-corrected');
  within(when(f, 'terminal'), 8, 20, 'terminal reached');
  within(f.trackH, 14, 40, 'track horizontal speed');
  ok(f.trackFall < f.peakFall, 'a track falls slower than the arch');
  ok(f.energyUp < 6, `energy only leaves the body: +${f.energyUp.toFixed(2)} J/kg in a frame`);
  within(f.buddyNear, 1.4, 14, 'friend distance at 20-24 s');
  // deployment
  within(st.stats.deployAltAGL, site.deployAGL - 5, site.deployAGL + 2, 'deployment altitude');
  within(when(f, 'linestretch') - when(f, 'pull'), 0.9, 1.5, 'line stretch delay');
  within(when(f, 'open') - when(f, 'linestretch'), 2.2, 4.2, 'inflation time');
  within(st.stats.maxG, 3, 4.5, 'opening shock');
  const used = st.stats.deployAltAGL - (f.marks.canopy?.alt ?? 0);
  within(used, 150, 300, 'height used to open');
  // canopy and landing
  within(st.stats.canopyTime, 100, 260 + high1 / 5, 'canopy time');
  within(st.stats.distanceToTarget, 0, 60, 'landing distance');
  within(st.stats.landingSink, 0, 2.2, 'touchdown sink');
  within(st.stats.landingSpeed, 0, 9, 'touchdown speed');
  ok(when(f, 'flare') < when(f, 'touchdown'), 'flare before touchdown');
  ok(f.maxJump < 0.12, `continuous path: ${f.maxJump.toFixed(3)} m`);
  ok(f.maxSpin < 420, `no violent spin: ${f.maxSpin.toFixed(0)} °/s`);
  within(f.heart.start, 90, 100, 'heart at -30');
  within(f.heart.max, 155, 178, 'heart peak');
  ok(f.heart.end < 135, `heart settles: ${f.heart.end.toFixed(0)}`);
  sim.buddies.forEach((b, i) => {
    ok(b.stage === 'canopy' || b.stage === 'landed', `buddy ${i} got a canopy (${b.stage})`);
    if (b.stage === 'landed') within(Math.hypot(b.pos[0], b.pos[2]), 0, site.lzAlt > 3000 ? 170 : 140, `buddy ${i} landing distance`); // faster wings, wider pattern up there; over the real terrain it is 25-105 m (tools/landings.ts)
  });
  const ms = f.ms / f.frames;
  ok(ms < 0.3, `step cost ${ms.toFixed(3)} ms`);
  const s = st.stats;
  console.log(`  ff ${s.freefallTime.toFixed(1)} s  max ${s.maxFallRate.toFixed(1)} m/s  @1500 ${f.fall1500.toFixed(1)}  track ${f.trackH.toFixed(0)}/${f.trackFall.toFixed(0)}  open ${s.maxG.toFixed(2)} g over ${used.toFixed(0)} m  canopy ${s.canopyTime.toFixed(0)} s` +
    `  land ${s.landingSpeed.toFixed(1)}/${s.landingSink.toFixed(1)} m/s at ${s.distanceToTarget.toFixed(0)} m  hr ${f.heart.start.toFixed(0)}→${f.heart.max.toFixed(0)}→${f.heart.end.toFixed(0)}  jump ${(f.maxJump * 1000).toFixed(0)} mm  ${ms.toFixed(4)} ms/frame`);
  console.log(`  "${s.rating}" (${sim.landing.outcome})  buddies ${sim.buddies.map((b) => `${b.stage}@${Math.hypot(b.pos[0], b.pos[2]).toFixed(0)}m`).join(' ')}`);
  return f;
}

function handsOff(site: SiteDef) {
  // nobody touches anything after the pull: the wing should come over the target at pattern height
  const sim = mk(site, { magnet: false });
  let over = Infinity, alt = 0;
  fly(sim, () => {
    const p = sim.state.player, d = Math.hypot(p.pos[0], p.pos[2]);
    if (sim.state.phase === 'canopy' && d < over) { over = d; alt = p.altAGL; }
    return { ...neutralInput(), pull: p.altAGL < site.deployAGL };
  });
  within(over, 0, 260, `${site.id} hands-off miss distance`);
  within(alt, PATTERN_AGL - 170, PATTERN_AGL + 170, `${site.id} hands-off crossing height`);
  ok(sim.state.phase === 'landed', `${site.id} hands-off lands`);
  console.log(`${site.id} hands-off: crosses the target ${over.toFixed(0)} m wide at ${alt.toFixed(0)} m AGL, ${sim.landing.outcome} at sink ${sim.state.stats.landingSink.toFixed(1)}`);
}

function scenarios(site: SiteDef) {
  const n = neutralInput();
  // the AAD saves someone who does nothing at all
  {
    const sim = mk(site), f = fly(sim, () => n);
    within(sim.state.stats.deployAltAGL, AAD_AGL - 3, AAD_AGL, 'AAD altitude');
    ok(Number.isFinite(when(f, 'aad')) && Number.isFinite(when(f, 'open')), 'AAD opens a canopy');
    ok(when(f, 'open') < when(f, 'touchdown'), 'open before touchdown');
    ok(sim.state.stats.landingSink < 8, `AAD landing sink ${sim.state.stats.landingSink.toFixed(1)}`);
  }
  // recovery: 3 s of wild input, then hands off → stable arch within 4 s
  for (const wild of [{ x: 1, y: 1 }, { x: -1, y: -1, toggleR: 1 }, { x: 1, y: 1, boost: true }]) {
    const sim = mk(site);
    sim.debugStart('freefall', { altAGL: 3000 });
    const t0 = sim.state.t;
    fly(sim, () => (sim.state.t < t0 + 3 ? { ...n, ...wild } : n), { start: false, until: t0 + 7.5 });
    const p = sim.state.player;
    ok(Math.abs(headUp(p.quat)) < 22 && v3.len(p.angVel) < 0.7, `recovers from ${JSON.stringify(wild)}: head ${headUp(p.quat).toFixed(0)}°, ${(v3.len(p.angVel) * 57).toFixed(0)}°/s`);
  }
  // head-down
  {
    const sim = mk(site);
    sim.debugStart('freefall', { altAGL: 3700 });
    const t0 = sim.state.t;
    fly(sim, () => ({ ...n, y: 1 }), { start: false, until: t0 + 14 });
    within(sim.state.player.fallRate, 74, 96, 'head-down speed');
    ok(headUp(sim.state.player.quat) < -65, 'head-down attitude');
  }
  // flare timing: a sweep of flare heights must have one clear optimum
  {
    const res: [number, number, number][] = [];
    for (const h of [0.6, 1.5, 2.5, 3.5, 4.5, 6, 9, 14]) {
      const sim = mk(site, { turbulence: 0 });
      sim.debugStart('canopy', { altAGL: 90 });
      let on = false;
      fly(sim, () => { const a = sim.state.player.altAGL - 0.95; on = on || a < h; return { ...n, toggleL: on ? 1 : 0, toggleR: on ? 1 : 0 }; }, { start: false });
      res.push([h, sim.state.stats.landingSink, sim.state.stats.landingSpeed]);
    }
    console.log('flare height → sink / speed: ' + res.map((r) => `${r[0]}m ${r[1].toFixed(1)}/${r[2].toFixed(1)}`).join('  '));
    const best = res.reduce((a, b) => (b[1] < a[1] ? b : a));
    ok(best[1] < 1.3, `best flare sink ${best[1].toFixed(2)}`);
    ok(res[0][1] > 3 && res[7][1] > best[1] + 1.5, 'late thumps, early drops');
    within(best[0], 2, 7, 'best flare height');
  }
  // twists unwind
  {
    const sim = mk(site, { twistChance: 1 });
    sim.debugStart('deploy');
    let start = 0, done = NaN;
    const t0 = sim.state.t;
    fly(sim, () => { const a = Math.abs(sim.canopy.twist); start = Math.max(start, a); if (start > 8 && a < 0.6 && !Number.isFinite(done)) done = sim.state.t - t0; return n; }, { start: false, until: t0 + 25 });
    within(start / 6.283, 1.5, 2.8, 'twist turns');
    within(done, 4.5, 16, 'twists gone after');
  }
  // surfaces and obstacles
  for (const [surface, want] of [['water', ['water']], ['sand', ['target', 'sand']], ['rock', ['target', 'rough']]] as const) {
    const sim = mk(site, {}, flat(site, surface));
    fly(sim, auto(sim, 'calm'));
    ok((want as readonly string[]).includes(sim.state.stats.landedOn), `${surface} → ${sim.state.stats.landedOn}`);
    ok((surface === 'water') === (sim.landing.outcome === 'splash'), `${surface} outcome ${sim.landing.outcome}`);
  }
  {
    // a 40 m building right over the target, and a cliff beyond it
    const g = site.lzAlt;
    const world: WorldQuery = { groundAlt: (_x, z) => (z > 900 ? g + 400 : g), surface: () => 'grass', obstacleAlt: (x, z) => (Math.abs(x) < 40 && Math.abs(z) < 40 ? g + 40 : -Infinity) };
    const sim = mk(site, {}, world), f = fly(sim, auto(sim, 'calm'));
    ok(!f.nan && sim.state.phase === 'landed', 'lands with obstacles around');
    const wall = mk(site, {}, { groundAlt: (x) => (x > 60 ? g + 300 : g), surface: () => 'rock' });
    wall.debugStart('canopy', { altAGL: 200 });
    const p = wall.state.player;
    let inside = 0;
    fly(wall, () => { if (p.pos[0] > 60 && p.altAGL < -2) inside++; return { ...n, x: 0.2 }; }, { start: false });
    ok(inside === 0 && wall.state.phase === 'landed', `cliff is solid (${inside} frames inside)`);
  }
  // after touchdown: the jumper turns round to the falling wing on the spot, companions turn to the player, the videographer walks up
  for (const [surface, brake] of [['grass', 3.5], ['grass', 0.6], ['water', 3.5]] as const) {
    const sim = mk(site, {}, flat(site, surface)), s = sim.state;
    sim.debugStart('canopy', { altAGL: 90 });
    let on = false, spin = 0, last = NaN, slide = 0, drift = 0, stop: V3 | null = null;
    fly(sim, () => { on = on || s.player.altAGL - 0.95 < brake; return { ...n, toggleL: on ? 1 : 0, toggleR: on ? 1 : 0 }; }, { start: false });
    const w0 = v3.dist(s.buddies[0].pos, s.player.pos);
    for (let i = 0; i < 60 * 40; i++) {
      sim.step(1 / 60, n); const p = s.player;
      if (Number.isFinite(last)) spin = Math.max(spin, Math.abs(((p.heading - last + 540) % 360) - 180) * 60);
      last = p.heading;
      if (p.landT > 9) { stop ??= v3.copy(p.pos); drift = Math.max(drift, Math.hypot(p.pos[0] - stop[0], p.pos[2] - stop[2])); }
      if (s.buddies[0].landT > 0) slide = Math.max(slide, Math.hypot(s.buddies[0].vel[0], s.buddies[0].vel[2]) * (s.buddies[0].landT > 5 ? 1 : 0));
    }
    const p = s.player, to = (Math.atan2(s.canopy.pos[0] - p.pos[0], -(s.canopy.pos[2] - p.pos[2])) * 180) / Math.PI, off = Math.abs(((p.heading - to + 540) % 360) - 180);
    ok(off < 25, `${sim.landing.outcome}: faces the wing (${off.toFixed(0)}° off)`);
    ok(spin < 260 && drift < 0.05, `${sim.landing.outcome}: turns like a person (${spin.toFixed(0)}°/s, drift ${drift.toFixed(3)} m)`);
    ok(p.landT > 39 && s.buddies.every((b) => b.landT >= 0), 'touchdown clocks run');
    if (s.buddies[0].landT > 14 && w0 < 90) ok(slide > 1 && slide < 1.7 && v3.dist(s.buddies[0].pos, p.pos) > 3.5, `videographer walks up at ${slide.toFixed(2)} m/s`);
  }
  // debugStart: every phase is sane and flyable
  for (const ph of ['aircraft', 'exit', 'freefall', 'deploy', 'canopy', 'landed'] as Phase[]) {
    const sim = mk(site);
    sim.debugStart(ph);
    ok(sim.state.phase === ph, `debugStart ${ph} → ${sim.state.phase}`);
    const f = fly(sim, () => n, { start: false, until: sim.state.t + 3 });
    ok(!f.nan && f.maxG < 5 && f.maxJump < 0.12, `debugStart ${ph}: g ${f.maxG.toFixed(1)}, jump ${f.maxJump.toFixed(3)}`);
    ok(f.events.some((e) => e.e.type === 'phase' && e.e.phase === ph), `debugStart ${ph} raises its phase event`);
  }
}

/** Cabin: nobody inside anybody, everyone leaves in order, nobody walks at a sprint. */
function cabin(site: SiteDef) {
  const n = neutralInput();
  {
    const g = AIRCRAFT_GEOMETRY[site.aircraft], at = g.jumpers.map((j) => j.exitAt), aft = g.doorSide === 0;
    ok((aft ? at[1] < at[2] : at[2] < at[1] && at[1] < 0) && at[2] < 0 && at[0] === 0 && at[3] > 0, `${site.id} exit order`);
    const sim = mk(site);
    let near = 9;
    fly(sim, () => { const s = sim.state; if (s.phase === 'aircraft') { const all = [s.player, ...s.buddies]; for (let i = 0; i < 4; i++) for (let j = 0; j < i; j++) near = Math.min(near, v3.dist(all[i].pos, all[j].pos)); } return n; }, { until: 0.5 });
    ok(near > 0.42, `${site.id} cabin spacing ${near.toFixed(2)} m`);
  }
}

/** Off the ramp of the C-130: a hard run, over the edge, belly to the wind head-down, through the hill, stable. */
function ramp(site: SiteDef) {
  const n = neutralInput(), g = AIRCRAFT_GEOMETRY[site.aircraft], edge = g.door[2];
  for (const turbulence of [0, 1, 3]) {
    const sim = mk(site, { turbulence }), s = sim.state, p = s.player;
    const local = (q: V3) => quat.rotate(quat.conj(s.aircraft.quat), v3.sub(q, s.aircraft.pos));
    const off = (b: { quat: Quat; relWind: V3 }) => Math.acos(Math.max(-1, Math.min(1, v3.dot(quat.rotate(b.quat, [0, 0, 1]), b.relWind)))) * 57.3; // belly against the relative wind
    let run = 0, crossed = NaN, low = 90, lowAt = 0, twist = 0, spin = 0, worst8 = 0, rate8 = 0, clear = 9, gMax = 0, together = 0, buddyLow = 90, far = 0, rebound = 0, lastUp = 90;
    fly(sim, () => {
      const l = local(p.pos), side = Math.abs(quat.rotate(p.quat, [1, 0, 0])[1]) * 57.3;
      if (s.t < 0) run = Math.max(run, v3.len(v3.sub(p.vel, s.aircraft.vel)));
      if (l[2] > edge && !Number.isFinite(crossed)) crossed = s.t;
      if (s.t > 0 && s.t < 16) {
        const u = headUp(p.quat);
        if (u < low) { low = u; lowAt = s.t; }
        if (s.t > 2.5 && s.t < 4.4) rebound = Math.max(rebound, lastUp - u); // coming up through the hill it never dips again by more than sway
        lastUp = Math.max(s.t > 2.5 ? lastUp : -90, u);
        if (s.t < 4.4) twist = Math.max(twist, side);
        spin = Math.max(spin, v3.len(p.angVel) * 57.3);
        gMax = Math.max(gMax, p.gLoad);
        // legs swing up behind: head and feet stay clear of ramp and tail
        if (s.t < 1.2) for (const e of [-0.95, 0.85]) { const q = local(v3.add(p.pos, quat.rotate(p.quat, [0, e, 0]))); if (q[2] < edge) clear = Math.min(clear, q[1] > 0 ? q[1] : -1); }
        if (s.t < 1) together = Math.max(together, v3.dist(p.pos, s.buddies[1].pos), v3.dist(p.pos, s.buddies[2].pos));
        if (s.t < 3) buddyLow = Math.min(buddyLow, headUp(s.buddies[1].quat));
        if (s.t < 3) far = Math.max(far, v3.dist(p.pos, s.buddies[0].pos));
        if (s.t > 12) { worst8 = Math.max(worst8, off(p)); rate8 = Math.max(rate8, v3.len(p.angVel) * 57.3); }
      }
      return n;
    }, { until: 16 });
    const about = Math.abs(((p.heading - site.jumpRun.heading + 540) % 360) - 180);
    ok(about < 8, `has come about into the line of flight: ${about.toFixed(0)}° off`);
    within(crossed, -0.25, 0.25, 'leaves the ramp at');
    within(run, 3.5, 6, 'running speed');
    within(low, -90, -60, 'dive over the edge, head');
    within(lowAt, 1, 3, 'deepest at');
    within(buddyLow, -90, -55, 'friend dives too, head');
    ok(twist < 25, `goes over straight: ${twist.toFixed(0)}° of roll`);
    ok(spin < 200, `controlled: ${spin.toFixed(0)} °/s`);
    ok(rebound < 8, `one clean swing through the hill: ${rebound.toFixed(1)}° back`);
    ok(clear > 0.05, `clear of the ramp: ${clear.toFixed(2)} m`);
    ok(gMax < 1.6, `exit g ${gMax.toFixed(2)}`);
    ok(together < 2.2, `the stick stays together: ${together.toFixed(1)} m after 1 s`);
    ok(far < 22, `videographer in range: ${far.toFixed(0)} m`);
    ok(worst8 < 14 && rate8 < 25, `belly-stable from 12 s: ${worst8.toFixed(0)}° off the wind, ${rate8.toFixed(0)} °/s`);
    console.log(`ramp, turbulence ${turbulence}: off at ${crossed.toFixed(2)} s, ${run.toFixed(1)} m/s, head ${low.toFixed(0)}° at ${lowAt.toFixed(1)} s, max ${spin.toFixed(0)} °/s, roll ${twist.toFixed(0)}°, ${gMax.toFixed(2)} g, from 12 s ${worst8.toFixed(0)}° off the wind`);
  }
  // the pyramids: under the aircraft in the opening shot, then ahead of the jumper from the opening of the canopy to the target
  const sim = mk(site), a = sim.state.aircraft, m = Math.cos(site.lat / 57.29578) * 111320;
  sim.startJumpRun();
  const start = [a.pos[0], a.pos[2]];
  for (const [name, lat, lon] of [['Khufu', 29.9792, 31.1342], ['Khafre', 29.9761, 31.1308], ['Menkaure', 29.9725, 31.1283]] as const) {
    const x = (lon - site.lon) * m, z = -(lat - site.lat) * 110860;
    const off = Math.hypot(x - start[0], z - start[1]);
    let near = Infinity, wide = 0;
    for (const p of sim.nominal) if (p.phase === 'canopy') { const d = Math.hypot(p.pos[0] - x, p.pos[2] - z), b = Math.atan2(x - p.pos[0], -(z - p.pos[2])) * 57.29578; near = Math.min(near, d); wide = Math.max(wide, Math.abs(((b - p.heading + 540) % 360) - 180)); }
    ok(off < 2100, `${name} under the aircraft as the film begins: ${off.toFixed(0)} m to the side`);
    ok(near > 250, `${name} cleared: ${near.toFixed(0)} m away`);
    ok(wide < 42, `${name} in view all the way down: at most ${wide.toFixed(0)}° off the nose`);
    console.log(`${name}: ${off.toFixed(0)} m from the aircraft at -30 s; under canopy never nearer than ${near.toFixed(0)} m, at most ${wide.toFixed(0)}° off the nose`);
  }
}

function determinism(site: SiteDef) {
  const run = (fps: number) => { const sim = mk(site, { seed: 7, twistChance: 0.5 }); return fly(sim, () => ({ ...neutralInput(), pull: sim.state.player.altAGL < site.deployAGL }), { fps, until: 60 }); };
  const a = run(60), b = run(60);
  ok(a.hash === b.hash, 'same seed, same inputs → bit-identical');
  // frame rate must not change the physics (constant input)
  const at = (fps: number) => { const sim = mk(site); sim.startJumpRun(); for (let i = 0; i < 50 * fps; i++) sim.step(1 / fps, neutralInput()); return v3.copy(sim.state.player.pos); };
  const d = v3.dist(at(60), at(144));
  ok(d < 0.02, `60 vs 144 fps: ${(d * 1000).toFixed(2)} mm apart after 50 s`);
  // slow motion is smooth: per-frame displacement matches the velocity
  const slow = mk(site);
  slow.debugStart('freefall');
  slow.setTimeScale(0.13);
  const f = fly(slow, () => neutralInput(), { start: false, until: slow.state.t + 1.5 });
  ok(f.maxJump < 0.004, `slow-motion judder ${(f.maxJump * 1000).toFixed(2)} mm`);
}

const only = process.env.ONLY, trace = process.env.TRACE;
for (const site of Object.values(SITES)) {
  if (only && !only.split(',').includes(site.id)) continue;
  const f = fullJump(site);
  if (trace) {
    // @ts-ignore node types are not part of the project
    const fs = await import('node:fs');
    fs.writeFileSync(`${trace}/${site.id}.csv`, f.csv.join('\n'));
  }
  handsOff(site);
  cabin(site);
}
if (!only || only.includes('ramp')) { console.log(''); ramp(SITES.giza); }
if (!only || only.includes('scenarios')) { console.log(''); scenarios(SITES.palm); determinism(SITES.palm); }
console.log(`\n${passed} passed, ${failed} failed`);
if (failed) process.exitCode = 1;

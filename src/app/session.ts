// One jump site, live: engine + world + simulation + camera direction, stepped by a single frame() call.
import { Engine } from '../engine/engine.ts';
import type { GPU } from '../engine/gpu.ts';
import { damp, quat, smoothstep, v3, type V3 } from '../engine/math.ts';
import type { AudioSource, Listener } from '../audio/index.ts';
import { SitePack } from '../engine/sitepack.ts';
import { Director } from '../cine/director.ts';
import { Recorder, type Playback } from '../cine/replay.ts';
import { AIRCRAFT_GEOMETRY, createSim, neutralInput, type Sim } from '../sim/index.ts';
import type { Input, SimState } from '../sim/types.ts';
import type { SiteDef } from '../sites/types.ts';
import { AircraftModule } from '../render/aircraft/index.ts';
import { CanopyModule } from '../render/canopy/index.ts';
import { Cast } from '../render/cast/cast.ts';
import { CityModule } from '../render/city/index.ts';
import { CloudModule } from '../render/clouds/index.ts';
import { FallsModule } from '../render/falls/index.ts';
import { LifeModule } from '../render/life/index.ts';
import { TerrainModule } from '../render/terrain/index.ts';
import { VegetationModule } from '../render/vegetation/index.ts';
import { SIGHTS } from '../cine/storyboard.ts';
import { createWorld, type WorldExtras } from './world.ts';

export interface SessionOptions { perf?: boolean; renderScale?: number; tier?: 0 | 1 | 2 | 3; seed?: number; /** chance of twisted lines, default 0.1 */ twistChance?: number }

export class Session {
  engine!: Engine; sim!: Sim; director!: Director; readonly recorder = new Recorder(); /** set while a replay runs */ playback: Playback | null = null; /** places the camera instead of the director (photos) */ shoot: ((s: SimState) => void) | null = null; readonly extras: WorldExtras = {}; private lookYaw = 0; private lookPitch = 0; /** 0 … 1 camera inside cloud */ fog = 0; ship!: AircraftModule; cast!: Cast; canopies!: CanopyModule; city: CityModule | null = null; clouds!: CloudModule; plants!: VegetationModule; life!: LifeModule;
  private constructor(readonly gpu: GPU, readonly site: SiteDef) {}
  get state(): SimState { return this.playback?.state ?? this.sim.state; }

  static async create(gpu: GPU, site: SiteDef, o: SessionOptions = {}, progress: (f: number, label: string) => void = () => {}): Promise<Session> {
    const s = new Session(gpu, site); const e = (s.engine = new Engine(gpu, site, null, { perf: o.perf })); if (o.renderScale) e.quality.renderScale = o.renderScale; const q = o.tier ?? 2; e.quality.clouds = q; e.quality.vegetation = q; e.quality.ao = q > 0;
    await e.tex.init(); e.pack = await SitePack.load(gpu, e.tex, `data/${site.id}`, (f, l) => progress(f * 0.72, l));
    const world = createWorld(site, e.pack, s.extras); s.sim = createSim(site, world, { seed: o.seed ?? 1, twistChance: o.twistChance }); s.director = new Director(e, site, world.groundAlt);
    const st = () => s.state; // live sim or replay, whichever is running
    s.ship = new AircraftModule(site.aircraft); s.cast = new Cast(st); s.canopies = new CanopyModule(st); s.plants = new VegetationModule(); s.life = new LifeModule(); s.city = new CityModule();
    // one cumulus stands exactly where the hands-off jump will fall: three seconds of white, then the ground
    const path = s.sim.nominal.filter((n) => n.phase === 'freefall').map((n) => ({ t: n.t, pos: n.pos })); const n0 = s.sim.nominal[0]; const O = site.overture; const ship = (t: number): V3 => (O ? [O.over[0] + n0.vel[0] * (t - O.at), n0.pos[1] + 60, O.over[1] + n0.vel[2] * (t - O.at)] : [n0.pos[0] + n0.vel[0] * t, n0.pos[1] + 60, n0.pos[2] + n0.vel[2] * t]); // the opening looks past the aircraft at the place itself
    const clear = path.length > 4 ? [-29.5, -27, -24.6].flatMap((t) => SIGHTS[site.id].map((b) => ({ t, a: ship(t), b }))) : [];
    // … and no cloud shadow may lie on it, then or under the canopy
    if (clear.length) for (const t of [-27, 90, 170]) for (const b of SIGHTS[site.id]) { const k = 3400 / Math.max(e.sunDir[1], 0.1); clear.push({ t, a: [b[0] + e.sunDir[0] * k, b[1] + e.sunDir[1] * k, b[2] + e.sunDir[2] * k], b }); }
    if (clear.length) {
      // over the sill: the ground they look down on in the last seconds (out of the left door; the ramp looks at the horizon)
      const v = v3.norm([n0.vel[0], 0, n0.vel[2]]); if (site.aircraft !== 'c130') for (const t of [-6, -4.4]) { const a = ship(t), r = (a[1] - site.lzAlt) * 0.54; clear.push({ t, a, b: [a[0] + v[2] * r, site.lzAlt, a[2] - v[0] * r] }); }
      // and sun on the landing area, from the last turn to the walk back
      const T = s.sim.nominal[s.sim.nominal.length - 1].t; for (const t of [T - 10, T + 2, T + 14]) { const k = 3400 / Math.max(e.sunDir[1], 0.1); clear.push({ t, a: [e.sunDir[0] * k, site.lzAlt + e.sunDir[1] * k, e.sunDir[2] * k], b: [0, site.lzAlt, 0] }); }
    }
    s.clouds = new CloudModule(path.length > 4 ? { pass: { path, clear } } : {});
    e.add(new TerrainModule()); if (s.city) e.add(s.city); e.add(s.plants).add(new FallsModule()).add(s.life).add(s.ship).add(s.cast).add(s.canopies).add(s.clouds);
    s.director.eyes = (i) => (s.cast.people.length ? s.cast.getAttach('eyes', i) : s.state.player.pos);
    s.extras.cloudDensity = (p) => s.clouds.density(p); s.extras.roofAt = (x, z) => Math.max(s.city ? s.city.roofAt(x, z) : -Infinity, s.life.obstacleAt(x, z));
    await e.init((f, l) => progress(0.72 + f * 0.26, l)); s.sim.reset(); progress(1, 'Ready'); return s;
  }

  /** Play the last jump back with edited camera work. Returns false if there is nothing to show. */
  startReplay(): boolean {
    const r = this.recorder; if (r.empty) return false; const p = (this.playback = r.player(this.sim.state)); const d = this.director; d.reset(); const td = r.touchdown(); d.cinema = { on: true, land: td ? [td.pos[0], td.pos[1], td.pos[2]] : null, landT: td?.t ?? 1e9 }; p.seek(Math.max(r.start, -7.4)); this.engine.cutTo(); return true;
  }
  endReplay() { this.playback = null; this.director.cinema.on = false; this.director.reset(); this.engine.cutTo(); }
  startJump(seed?: number) { this.playback = null; this.director.cinema.on = false; this.recorder.clear(); this.sim.reset(seed); this.sim.startJumpRun(); this.director.reset(); this.engine.cutTo(); }

  /** Advance simulation, cameras and render. dt in real seconds. `paused` keeps rendering the frozen world. */
  frame(dt: number, input: Input = neutralInput(), paused = false, output?: GPUTextureView) {
    const { engine: e, sim, director: d, playback: pb } = this; if (!paused) { if (pb) { pb.state.timeScale = d.timeScale(pb.state); pb.step(dt); } else { sim.setTimeScale(d.timeScale(sim.state)); sim.step(dt, input); this.recorder.push(sim.state); } }
    const s = this.state; this.lookYaw = damp(this.lookYaw, input.lookYaw, 14, dt); this.lookPitch = damp(this.lookPitch, input.lookPitch, 14, dt);
    const wdt = paused ? 0 : dt * s.timeScale; this.handshake(s, wdt);
    if (this.shoot) this.shoot(s); else { if (!paused) d.update(s, dt, { yaw: this.lookYaw, pitch: this.lookPitch }); e.look.letterbox = d.letterbox; }
    this.cast.firstPerson = !this.shoot && d.hideHead;
    this.fog = damp(this.fog, this.clouds.insideness(e.camera.pos), 6, dt); if (!paused) e.camera.ev += 2.7 * smoothstep(0.3, 0.7, this.fog);
    this.life.setState(s); this.clouds.sync(s.t); this.ship.state = s.aircraft; this.ship.timeScale = s.timeScale;
    // the shadow cascades follow the story: the aircraft on the jump run, then the jumper
    const plane = s.phase === 'aircraft' || s.phase === 'menu' || (s.phase === 'exit' && d.scripted); e.shadowFocus = plane ? s.aircraft.pos : s.player.pos; e.dynRadius = plane ? (this.site.aircraft === 'c130' ? [13, 80] : [11, 60]) : s.phase === 'canopy' || s.phase === 'deploy' || s.phase === 'landed' ? [7.5, 42] : [4, 26];
    const K = AIRCRAFT_GEOMETRY[this.site.aircraft].cabin; // whoever stands inside this box is lit by the cabin, not by the sky
    e.cabin = plane ? { center: v3.add(s.aircraft.pos, quat.rotate(s.aircraft.quat, [0, K.height / 2, (K.z0 + K.z1) / 2])), quat: s.aircraft.quat, half: [K.half, K.height / 2 + 0.06, (K.z1 - K.z0) / 2] } : null; e.render(paused ? 1e-4 : dt * s.timeScale, output);
  }
  /** People first (their hands and risers place the parachutes), then the wings, whose toggles the hands follow next frame. */
  private handshake(s: SimState, dt: number) {
    const c = this.cast, w = this.canopies; if (!c.people.length) return; c.animate(dt); const n = 1 + s.buddies.length;
    for (let i = 0; i < n; i++) w.setAnchors(i, { riserL: c.getAttach('riserL', i), riserR: c.getAttach('riserR', i), handL: c.getAttach('handL', i), handR: c.getAttach('handR', i) });
    for (let i = 0; i < n; i++) c.setToggles(i, w.getAttach('toggleL', i), w.getAttach('toggleR', i));
  }
  /** Every session owns its GPU device, so one call returns all of its video memory. */
  private ear: { pos: V3; vel: V3 } = { pos: [0, 0, 0], vel: [0, 0, 0] }; private srcT = 0; private sources: AudioSource[] = [];
  /** What the audio engine hears this frame. The velocity ignores camera cuts, so nothing dopplers through a cut. */
  listener(dt: number): Listener {
    const c = this.engine.camera.pos, e = this.ear, v: V3 = [(c[0] - e.pos[0]) / dt, (c[1] - e.pos[1]) / dt, (c[2] - e.pos[2]) / dt]; if (v3.len(v) < 140) e.vel = v3.damp(e.vel, v, 12, dt); e.pos = [c[0], c[1], c[2]];
    this.srcT -= dt; if (this.srcT <= 0) { this.srcT = 0.25; this.sources = this.life.soundSources(); }
    return { pos: e.pos, quat: this.engine.camera.quat, vel: e.vel, firstPerson: this.director.firstPerson, insideAircraft: this.director.insideAircraft, inCloud: this.fog, sources: this.sources };
  }
  dispose() { const e = this.engine; for (const m of e.modules) m.destroy?.(); e.modules.length = 0; this.recorder.clear(); e.pack?.destroy(); this.gpu.close(); e.pack = null; }
}

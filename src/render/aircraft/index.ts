// The jump ship: loads the aircraft of the current site and applies `state.aircraft` every frame.
//
//   const ship = new AircraftModule(site.aircraft); e.add(ship);
//   per frame, before e.render():  ship.state = sim.aircraft; ship.timeScale = sim.timeScale;
//   ship.anchor('a_exit')  → world position (doubles);  ship.view('cam_wing') → { pos, quat, fovY } for the director
import type { Engine, FrameInfo } from '../../engine/engine.ts';
import { DEG, clamp, quat, smoothstep, v3, type Quat, type V3 } from '../../engine/math.ts';
import { ModelAsset, ModelInstance, ModelRenderer, type Material } from '../../engine/model.ts';
import type { AircraftKind, AircraftState } from '../../sim/types.ts';

interface Spin { /** blades */ node: string; /** spinner or rotor head, always visible */ hub: string; blur: string; axis: V3; sign: number; gear: number }
interface RollDoor { type: 'roll'; nodes: string[]; s0: number[]; travel: number; z: number; /** arc length, x, y, roll */ path: number[][] }
interface SlideDoor { type: 'slide'; nodes: string[]; /** door value, outward, up, aft */ keys: number[][] }
/** Upper cargo door and ramp turn about local +X; two hydraulic rams follow the ramp. */
interface RampDoor { type: 'ramp'; nodes: string[]; door: { node: string; open: number }; ramp: { node: string; closed: number; hinge: V3 }; actuators: { cyl: string; rod: string; base: V3; tip: V3; hinge: V3 }[] }
export interface AircraftInfo {
  kind: AircraftKind; ground_y: number; anchors: Record<string, V3>; cameras: Record<string, { pos: V3; look: V3; fov: number }>; spin: Spin[]; door: RollDoor | SlideDoor | RampDoor;
  doorOpening: { x: number; y: [number, number]; z: [number, number] }; controls: { node: string; pivot: V3; axis: V3 }[]; lights: Record<string, V3>; triangles: number;
}
interface Loaded { asset: ModelAsset; lod: ModelAsset; body: ModelInstance; blades: ModelInstance; far: ModelInstance; info: AircraftInfo; mats: Map<string, Material>; lit: Map<string, number> }

const BASE = 'assets/aircraft/';
/** Emission in engine units (sun about 20, sky 1-3). The G-buffer holds at most 64. */
const NAV = 14, STROBE = 62, BEACON = 34, JUMP = 26, CABIN = 5, SPILL = 0.8;
const COLOR: Record<string, V3> = {
  light_nav_red: [1, 0.03, 0.02], light_nav_green: [0.03, 1, 0.25], light_nav_white: [1, 0.95, 0.85], light_strobe: [0.9, 0.95, 1], light_beacon: [1, 0.04, 0.02], light_landing: [1, 0.96, 0.88],
  light_cabin: [1, 0.93, 0.8], light_red: [1, 0.035, 0.015], light_form: [0.62, 1, 0.3], light_jump_red: [1, 0.03, 0.02], light_jump_amber: [1, 0.45, 0.03], light_jump_green: [0.05, 1, 0.18],
};

/** shortest rotation taking unit vector a to b */
const fromTo = (a: V3, b: V3): Quat => { const c = v3.cross(a, b); return quat.norm([c[0], c[1], c[2], 1 + v3.dot(a, b)]); };

let infoP: Promise<Record<AircraftKind, AircraftInfo>> | undefined;
export const aircraftInfo = (): Promise<Record<AircraftKind, AircraftInfo>> => (infoP ??= fetch(BASE + 'anchors.json').then((r) => { if (!r.ok) throw new Error('aircraft anchors: HTTP ' + r.status); return r.json(); }));

export class AircraftModule extends ModelRenderer {
  /** set every frame; null hides the aircraft */ state: AircraftState | null = null;
  /** simulation speed multiplier: in slow motion the blades come out of the blur disc again */ timeScale = 1;
  /** landing lights on (approach, title shots) */ landingLights = false;
  /** 0 … 1, flap setting (30° at 1). NaN = follow the jump run (10° with the power back) */ flaps = NaN;
  private eng!: Engine; private readonly loaded = new Map<AircraftKind, Loaded>(); private cur: Loaded | null = null; private pending: AircraftKind | null = null; private far = false; private lastPos: V3 | null = null; private flapNow = 0; private spill: AircraftState['jumpLight'] | null = null;

  constructor(private kind: AircraftKind) { super('aircraft'); }

  override async init(e: Engine) { this.eng = e; await super.init(e); await this.load(this.kind); }

  /** Loads (once) and activates an aircraft. */
  async load(kind: AircraftKind): Promise<void> {
    this.pending = kind; let L = this.loaded.get(kind);
    if (!L) {
      const mats = new Map<string, Material>();
      const tweak = (m: Material) => {
        if (m.name.startsWith('light_')) { mats.set(m.name, m); m.emissive = [0, 0, 0]; m.custom = [0.6, 0.5, 0]; if (m.name.startsWith('light_jump')) m.base = [m.base[0] * 0.16, m.base[1] * 0.16, m.base[2] * 0.16, 1]; }
        else if (m.name.startsWith('blur_')) { mats.set(m.name, m); m.roughness = 0.4; m.metallic = 0; m.custom = [0.07, 0, 0]; } // blended; the thin film of blades catches a faint sun glint
        else if (m.name.startsWith('spill_')) { mats.set(m.name, m); m.roughness = 1; m.metallic = 0; m.custom = [0, 0, 0]; m.emissive = [0, 0, 0]; }
        else if (m.name === 'int_decal') m.emissive = [1.7, 1.7, 1.7]; // avionics screens
        else if (m.name.startsWith('glass_')) m.custom = [0.5, 0, 0];
        else if (m.name === 'ext_paint') m.custom = [0.5, 0.35, 0]; // thin clear coat over the livery
      };
      const [infos, asset, lod] = await Promise.all([aircraftInfo(), ModelAsset.load(this.eng, `${BASE}${kind}.glb`, tweak), ModelAsset.load(this.eng, `${BASE}${kind}_lod1.glb`, (m) => { if (m.name.startsWith('blur_')) { m.roughness = 0.4; m.custom = [0.07, 0, 0]; } if (m.name.startsWith('light_')) m.emissive = [0, 0, 0]; })]);
      const info = infos[kind]; const body = new ModelInstance(asset), blades = new ModelInstance(asset), far = new ModelInstance(lod); const spinNodes = new Set(info.spin.map((s) => s.node));
      asset.nodes.forEach((n) => { if (n.mesh < 0) return; if (spinNodes.has(n.name)) body.hide(n.name); else blades.hide(n.name); });
      L = { asset, lod, body, blades, far, info, mats, lit: new Map() }; this.loaded.set(kind, L);
    }
    if (this.pending !== kind) return; // another aircraft was asked for meanwhile
    this.instances.length = 0; this.spill = null; this.cur = L; this.kind = kind; for (const i of [L.body, L.blades, L.far]) { i.visible = false; i.teleport(); this.add(i); }
  }

  get info(): AircraftInfo | null { return this.cur?.info ?? null; }

  /** World position of an anchor (`a_exit`, `a_step`, `cam_wing` …) or of an aircraft-local point. */
  anchor(name: string | V3): V3 | null {
    const s = this.state, I = this.cur?.info; if (!s || !I) return null; const p = typeof name === 'string' ? I.anchors[name] ?? I.cameras[name]?.pos : name; return p ? v3.add(s.pos, quat.rotate(s.quat, p)) : null;
  }
  /** World camera of a `cam_*` spot, rigidly attached to the aircraft. */
  view(name: string): { pos: V3; quat: Quat; fovY: number } | null {
    const s = this.state, c = this.cur?.info.cameras[name]; if (!s || !c) return null; const d = v3.sub(c.look, c.pos); const h = Math.atan2(d[0], -d[2]) / DEG, p = Math.atan2(d[1], Math.hypot(d[0], d[2])) / DEG;
    return { pos: v3.add(s.pos, quat.rotate(s.quat, c.pos)), quat: quat.mul(s.quat, quat.hpr(h, p, 0)), fovY: c.fov * DEG };
  }

  private light(L: Loaded, name: string, power: number) {
    const m = L.mats.get(name); if (!m || L.lit.get(name) === power) return; L.lit.set(name, power); const c = COLOR[name]; m.emissive = [c[0] * power, c[1] * power, c[2] * power]; this.touch(m);
  }

  private door(L: Loaded, d: number) {
    const D = L.info.door;
    if (D.type === 'ramp') {
      const up = clamp(d * 2), down = clamp(d * 2 - 1), a = D.ramp.closed * (1 - down); L.body.setNode(D.door.node, { r: quat.axisAngle([1, 0, 0], D.door.open * up) }); const R = quat.axisAngle([1, 0, 0], a); L.body.setNode(D.ramp.node, { r: R });
      for (const c of D.actuators) { // rest pose = ramp down; turn cylinder and rod from the rest direction to the present one
        const tip = v3.add(c.hinge, quat.rotate(R, v3.sub(c.tip, c.hinge))), r = fromTo(v3.norm(v3.sub(c.tip, c.base)), v3.norm(v3.sub(tip, c.base))); L.body.setNode(c.cyl, { r }); L.body.setNode(c.rod, { t: tip, r });
      }
      return;
    }
    if (D.type === 'roll') {
      const P = D.path; let i = 1;
      D.nodes.forEach((n, k) => {
        const s = D.s0[k] + d * D.travel; while (i < P.length - 1 && P[i][0] < s) i++; const a = P[i - 1], b = P[i], t = clamp((s - a[0]) / (b[0] - a[0]));
        L.body.setNode(n, { t: [a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, D.z], r: quat.axisAngle([0, 0, 1], -(a[3] + (b[3] - a[3]) * t)) });
      });
    } else {
      const K = D.keys; let i = 1; while (i < K.length - 1 && K[i][0] < d) i++; const a = K[i - 1], b = K[i], t = clamp((d - a[0]) / (b[0] - a[0])); const o = [1, 2, 3].map((q) => a[q] + (b[q] - a[q]) * t);
      for (const n of D.nodes) { const r = L.asset.nodes[L.asset.node(n)].t; L.body.setNode(n, { t: [r[0] + Math.sign(r[0]) * o[0], r[1] + o[1], r[2] + o[2]] }); }
    }
  }

  override update(e: Engine, f: FrameInfo) {
    const s = this.state; if (s && s.kind !== this.kind && this.pending !== s.kind) void this.load(s.kind);
    const L = this.cur; if (!L || !s || s.kind !== L.info.kind) { for (const i of this.instances) i.visible = false; e.interior.amount = 0; super.update(e, f); return; }
    const dist = v3.dist(s.pos, e.camera.pos); // size on screen decides the level of detail, with hysteresis
    const px = (L.asset.radius * 2 / Math.max(1, dist)) / (2 * Math.tan(e.camera.fovY / 2)); this.far = this.far ? px < 0.075 : px < 0.055;
    if (this.lastPos && v3.dist(this.lastPos, s.pos) > 60 + v3.len(s.vel) * Math.max(f.dt, 0.02) * 4) { L.body.teleport(); L.blades.teleport(); L.far.teleport(); } this.lastPos = v3.copy(s.pos);

    // ---- propellers and rotors: solid blades below ~4 rev/s of screen time, a translucent disc above
    const rotor = L.info.kind === 'as350' || L.info.kind === 'b3everest'; const rate = Math.abs(s.propRate) * this.timeScale; const blur = rotor ? smoothstep(5, 26, rate) : smoothstep(18, 75, rate); const solid = 1 - blur;
    for (const q of L.info.spin) for (const i of [L.blades, L.body, L.far]) { i.spin(q.node, q.axis, s.propAngle * q.gear * q.sign); i.spin(q.blur, q.axis, s.propAngle * q.gear * q.sign); }
    for (const q of L.info.spin) if (rotor || blur < 0.5) L.body.spin(q.hub, q.axis, s.propAngle * q.gear * q.sign);
    L.blades.fade = solid; for (const n of ['blur_prop', 'blur_tail']) { const m = L.mats.get(n); if (m && Math.abs(m.base[3] - blur) > 0.004) { m.base = [m.base[0], m.base[1], m.base[2], blur]; m.custom = [0.07 * blur, 0, 0]; this.touch(m); } }
    for (const q of L.info.spin) { L.body.hide(q.blur, blur < 0.01); L.far.hide(q.node, blur > 0.5); L.far.hide(q.blur, blur <= 0.5); }

    // ---- control surfaces: flaps 10° on jump run, small corrections from the turn rate
    const ramp = L.info.door.type === 'ramp'; const flap = Number.isNaN(this.flaps) ? ramp ? 0.6 : (s.power < 0.45 && s.power > 0.2 ? 1 / 3 : 0) : this.flaps; this.flapNow += (flap - this.flapNow) * Math.min(1, f.dt * 0.7); const w = quat.rotate([-s.quat[0], -s.quat[1], -s.quat[2], s.quat[3]], s.angVel);
    for (const c of L.info.controls) {
      const right = c.node.endsWith('_R') ? 1 : -1; let a = 0;
      if (c.node.startsWith('flap')) a = right * this.flapNow * 30; else if (c.node.startsWith('aileron')) a = right * this.flapNow * 9 + clamp(w[2] * 40, -14, 14); else if (c.node.startsWith('elevator')) a = right * clamp(-1.5 - w[0] * 60, -12, 12); else a = clamp(w[1] * 50, -14, 14);
      L.body.setNode(c.node, { r: quat.axisAngle(c.axis, a * DEG) });
    }
    this.door(L, clamp(s.door));

    // ---- lights: double-flash strobes, 1 Hz beacon, jump light
    const t = f.time; const st = t % 1.35; this.light(L, 'light_strobe', st < 0.045 || (st > 0.14 && st < 0.185) ? STROBE : 0); this.light(L, 'light_beacon', (t + 0.4) % 1.0 < 0.11 ? BEACON : 0.4);
    for (const n of ['light_nav_red', 'light_nav_green', 'light_nav_white']) this.light(L, n, NAV); this.light(L, 'light_landing', this.landingLights ? STROBE : 0); this.light(L, 'light_cabin', CABIN); this.light(L, 'light_red', 9); this.light(L, 'light_form', 0.04);
    for (const c of ['red', 'amber', 'green'] as const) this.light(L, 'light_jump_' + c, s.jumpLight === c ? JUMP : 0);

    const sp = L.mats.get('spill_jump'), on = s.jumpLight !== 'off'; if (sp && this.spill !== s.jumpLight) { this.spill = s.jumpLight; const c = on ? COLOR['light_jump_' + s.jumpLight] : [0, 0, 0]; sp.emissive = [c[0] * SPILL, c[1] * SPILL, c[2] * SPILL]; sp.base = [0, 0, 0, on ? 0.24 : 0]; this.touch(sp); }

    // ---- cabin probe: daylight through the windows, much more once the door is open, plus dome lights and the jump light
    const day = clamp(0.25 + Math.max(0, e.sunDir[1]) * 1.6, 0.05, 1.25); const open = smoothstep(0, 1, s.door); const k = day * (rotor ? 0.95 + 0.5 * open : 0.46 + 0.68 * open); const jl = s.jumpLight === 'off' ? null : COLOR['light_jump_' + s.jumpLight];
    e.interior.color = [k * 0.94 + 0.10 + (jl ? jl[0] * 0.05 : 0), k * 0.97 + 0.085 + (jl ? jl[1] * 0.05 : 0), k * 1.04 + 0.06 + (jl ? jl[2] * 0.05 : 0)]; e.interior.amount = 1;
    if (ramp) { // the hold: dim red until the cargo door lifts, then daylight from behind; the baked sky visibility keeps the front dark
      const lit = day * (0.16 * smoothstep(0.02, 0.5, s.door) + 0.52 * smoothstep(0.45, 1, s.door)); const j = jl ?? [0, 0, 0]; e.interior.color = [0.115 + lit * 1.02 + j[0] * 0.03, 0.017 + lit * 0.96 + j[1] * 0.03, 0.013 + lit * 0.88 + j[2] * 0.02];
      const sc = L.mats.get('spill_cabin'), al = 0.15 - 0.11 * smoothstep(0.1, 1, s.door); if (sc && Math.abs(sc.base[3] - al) > 0.002) { sc.base = [0, 0, 0, al]; sc.emissive = [0.9, 0.03, 0.012]; this.touch(sc); }
    }

    for (const i of [L.body, L.blades, L.far]) { i.pos = s.pos; i.quat = s.quat; i.airspeed = s.airspeed; }
    L.body.visible = !this.far; L.blades.visible = !this.far && solid > 0.03; L.far.visible = this.far; super.update(e, f);
  }
}

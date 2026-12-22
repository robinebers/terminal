// Parachute test bench, driven by the real sim.
//   ?mode=deploy|canopy|landed&view=pov|side|front|rear|above|under|chase|air|land&at=<seconds to run first>&slow=0.25&agl=600&tw=<line twist, rad>
//   __dev.go('deploy', 2.5) restart and run; __dev.view('pov'); __dev.scrub('inflating', 0.4) freezes a synthetic state; __dev.brakes(l, r)
import type { Engine, EngineModule } from '../engine/engine.ts';
import { buffer, group, layout } from '../engine/gpu.ts';
import { DEG, quat, v3, type V3 } from '../engine/math.ts';
import { CanopyModule } from '../render/canopy/index.ts';
import { createAutopilot, createSim, type CanopyStage, type Phase, type Sim } from '../sim/index.ts';
import { devPage } from './harness.ts';

const CODE = /* wgsl */ `
struct I { m: mat4x4f, prev: mat4x4f, c: vec4f };
@group(2) @binding(0) var<storage, read> inst: array<I>;
struct V { @builtin(position) pos: vec4f, @location(0) n: vec3f, @location(1) rel: vec3f, @location(2) cur: vec4f, @location(3) prv: vec4f, @location(4) @interpolate(flat) id: u32 };
fn ball(vi: u32) -> vec3f { let q = vi / 6u; let c = array<vec2u, 6>(vec2u(0u, 0u), vec2u(1u, 1u), vec2u(1u, 0u), vec2u(0u, 0u), vec2u(0u, 1u), vec2u(1u, 1u))[vi % 6u]; let g = vec2f(vec2u(q % 16u, q / 16u) + c) / 16.0; let th = g.y * PI; let ph = -g.x * TAU; return vec3f(sin(th) * cos(ph), cos(th), sin(th) * sin(ph)); }
fn ground(vi: u32) -> vec3f { let q = vi / 6u; let c = array<vec2u, 6>(vec2u(0u, 0u), vec2u(1u, 1u), vec2u(1u, 0u), vec2u(0u, 0u), vec2u(0u, 1u), vec2u(1u, 1u))[vi % 6u]; let g = vec2f(vec2u(q % 16u, q / 16u) + c) / 8.0 - 1.0; return vec3f(g.x * abs(g.x * g.x * g.x), 0.0, g.y * abs(g.y * g.y * g.y)); }
`;
const MAIN = CODE + /* wgsl */ `
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) id: u32) -> V { let k = inst[id]; let g = k.c.w > 0.5; let l = select(ball(vi), ground(vi), g); let rel = (k.m * vec4f(l, 1.0)).xyz; var o: V; o.pos = relToClip(rel); o.cur = relToClipNJ(rel); o.prv = prevRelToClip((k.prev * vec4f(l, 1.0)).xyz); o.rel = curve(rel); let s = vec3f(dot(k.m[0].xyz, k.m[0].xyz), dot(k.m[1].xyz, k.m[1].xyz), dot(k.m[2].xyz, k.m[2].xyz)); o.n = select((k.m * vec4f(l / s, 0.0)).xyz, vec3f(0.0, 1.0, 0.0), g); o.id = id; return o; }
@fragment fn fs(i: V) -> GBufOut { var s = surfaceDefault(); s.albedo = inst[i.id].c.rgb; s.normal = normalize(i.n); s.roughness = 0.85; s.velocity = velocityUV(i.cur, i.prv); if (inst[i.id].c.w > 0.5) { let w = (F.camPos + uncurve(i.rel)).xz; let k = fbm2(w * 0.9, 4); s.albedo = mix(vec3f(0.13, 0.17, 0.06), vec3f(0.3, 0.3, 0.15), clamp(k * 0.9 + 0.5 + vnoise(w * 23.0) * 0.25, 0.0, 1.0)); s.roughness = 0.95; s.custom.x = 0.2; } return packGBuffer(s); }`;
const SHADOW = CODE + /* wgsl */ `@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) id: u32) -> @builtin(position) vec4f { return relToShadow((inst[id].m * vec4f(ball(vi), 1.0)).xyz); }`;

/** Stand-in people (ellipsoids) and a lawn. */
class Dummies implements EngineModule {
  name = 'dummies'; private pipe!: GPURenderPipeline; private sh!: GPURenderPipeline; private buf!: GPUBuffer; private g!: GPUBindGroup; private n = 0; private prev: number[][] = []; private cam: V3 = [0, 0, 0];
  constructor(private sim: () => Sim, private mod: () => CanopyModule) {}
  async init(e: Engine) { const L = layout(e.gpu, 'dummies', [{ storage: 'vf' }]); this.buf = buffer(e.gpu, 'dummies', 64 * 144, GPUBufferUsage.STORAGE); this.g = group(e.gpu, 'dummies', L, [this.buf]); this.pipe = await e.gbufferPipeline({ label: 'dummies', code: MAIN, layouts: [L], cull: 'none' }); this.sh = await e.shadowPipeline({ label: 'dummies', code: SHADOW, layouts: [L], cull: 'none' }); }
  update(e: Engine) {
    const cam = e.camera.pos, out: number[][] = [], s = this.sim().state; const add = (c: V3, x: V3, y: V3, z: V3, col: number[]) => out.push([...x, 0, ...y, 0, ...z, 0, ...c, 1, ...col]);
    add([cam[0], e.site.lzAlt, cam[2]], [4000, 0, 0], [0, 1, 0], [0, 0, 4000], [0.1, 0.12, 0.05, 1]);
    [s.player, ...s.buddies].forEach((p, w) => {
      const at = (v: V3) => v3.add(p.pos, quat.rotate(p.quat, v)); const limb = (a: V3, b: V3, r: number, col: number[]) => { const d = v3.sub(b, a), l = v3.len(d) || 1, y = v3.scale(d, 0.5 + r * 0.6 / l), n = v3.norm(d), x = v3.norm(v3.cross(n, Math.abs(n[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0])); add(v3.scale(v3.add(a, b), 0.5), v3.scale(x, r), y, v3.scale(v3.cross(x, n), r), col); };
      const suit = [0.05, 0.07, 0.12, 0], skin = [0.02, 0.02, 0.022, 0]; limb(at([0, -0.05, 0]), at([0, 0.45, 0]), 0.17, suit); if (w || view !== 'pov') limb(at([0, 0.62, -0.03]), at([0, 0.78, -0.03]), 0.115, w ? [0.6, 0.6, 0.6, 0] : [0.5, 0.5, 0.5, 0]); limb(at([0, 0.02, 0.18]), at([0, 0.42, 0.18]), 0.13, [0.02, 0.02, 0.022, 0]);
      for (const k of [-1, 1]) { limb(at([k * 0.1, -0.1, 0]), at([k * 0.12, -0.5, -0.06]), 0.085, suit); limb(at([k * 0.12, -0.5, -0.06]), at([k * 0.12, -0.92, 0]), 0.06, suit); const sh = at([k * 0.2, 0.42, 0]), h = this.mod().getAttach(k < 0 ? 'toggleL' : 'toggleR', w) ?? at([k * 0.55, 0.6, -0.1]); const d = v3.sub(h, sh), l = v3.len(d), hand = l > 0.62 ? v3.mad(sh, d, 0.62 / l) : h, el = v3.add(v3.scale(v3.add(sh, hand), 0.5), v3.scale(quat.rotate(p.quat, [k * 0.8, -0.4, 0.2]), Math.sqrt(Math.max(0, 0.1 - Math.min(l, 0.62) ** 2 / 4)))); limb(sh, el, 0.05, suit); limb(el, hand, 0.042, suit); limb(hand, v3.mad(hand, v3.sub(hand, el), 0.18), 0.04, skin); }
    });
    const d = new Float32Array(out.length * 36), old = e.cut || this.prev.length !== out.length ? out : this.prev, pc = e.cut ? cam : this.cam; out.forEach((m, i) => { const a = m.slice(0, 16), b = old[i].slice(0, 16); for (let k = 0; k < 3; k++) { a[12 + k] -= cam[k]; b[12 + k] -= pc[k]; } d.set(a, i * 36); d.set(b, i * 36 + 16); d.set(m.slice(16), i * 36 + 32); }); this.n = out.length; this.prev = out; this.cam = v3.copy(cam); e.gpu.queue.writeBuffer(this.buf, 0, d);
  }
  gbuffer(_: Engine, p: GPURenderPassEncoder) { p.setPipeline(this.pipe); p.setBindGroup(2, this.g); p.draw(1536, this.n); }
  shadow(_: Engine, p: GPURenderPassEncoder, v: { kind: string }) { if (v.kind !== 'dynamic') return; p.setPipeline(this.sh); p.setBindGroup(2, this.g); p.draw(1536, this.n - 1, 0, 1); }
}

let sim!: Sim, mod!: CanopyModule, view = 'side', frozen = false, manual: [number, number] | null = null, slow = 1; let pilot!: ReturnType<typeof createAutopilot>; let anchor: V3 | null = null, yaw = 0, who = 0;
const place = (e: Engine) => {
  const s = sim.state, c = who ? s.buddyCanopies[who - 1] : s.canopy, p = who ? s.buddies[who - 1] : s.player, cam = e.camera; e.shadowFocus = v3.copy(p.pos); const hd = Math.atan2(-2 * (c.quat[0] * c.quat[2] + c.quat[3] * c.quat[1]), 1 - 2 * (c.quat[0] ** 2 + c.quat[1] ** 2)), H = c.stage === 'packed' || c.stage === 'pilotchute' || c.stage === 'linestretch' ? p.heading * DEG : hd;
  const mid = v3.lerp(p.pos, c.pos, 0.62), dir = (a: number, up: number, d: number): V3 => { const h = H + a * DEG; return [Math.sin(h) * Math.cos(up * DEG) * d, Math.sin(up * DEG) * d, -Math.cos(h) * Math.cos(up * DEG) * d]; }, look = (from: V3, to: V3, fov = 50) => { cam.pos = from; cam.quat = quat.look(v3.sub(to, from)); cam.fovY = fov * DEG; };
  const at = (a: number, up: number, d: number, fov?: number, t = mid) => { const q = v3.add(t, dir(a, up, d)); q[1] = Math.max(q[1], e.groundAt(q[0], q[2]) + 0.4); look(q, t, fov); };
  switch (view) {
    case 'pov': { const eye = v3.add(p.pos, quat.rotate(p.quat, [0, 0.74, -0.12])); cam.pos = eye; const fw = quat.rotate(p.quat, [0, 0, -1]), u = v3.norm(v3.sub(c.pos, eye)); cam.quat = quat.look(v3.norm(v3.add(v3.scale(u, 1), v3.scale(fw, 0.08))), v3.scale(fw, -1)); cam.fovY = 88 * DEG; break; }
    case 'front': at(8, -4, 9.5); break; case 'rear': at(188, 6, 9.5); break; case 'side': at(82, 2, 10); break; case 'above': at(150, 48, 9, 50, c.pos); break; case 'under': at(35, -52, 9, 55); break; case 'nose': at(12, -8, 3.6, 60, c.pos); break; case 'tip': at(70, -20, 5, 60, c.pos); break; case 'rig': at(150, 8, 1.5, 55, v3.add(p.pos, [0, 0.8, 0])); break; case 'crown': at(200, 25, 4, 60, c.pos); break; case 'bundle': at(60, -12, 4.2, 55, c.pos); break; case 'te': at(185, 14, 2.6, 40, v3.add(c.pos, quat.rotate(c.quat, [0.6, 0.1, 1.3]))); break; case 'mouth': at(20, -4, 2.2, 45, v3.add(c.pos, quat.rotate(c.quat, [0.7, 0.2, -1.1]))); break; case 'seam': at(150, -50, 1.8, 45, v3.add(c.pos, quat.rotate(c.quat, [0.8, 0, -0.4]))); break;
    case 'air': at(60, -8, 11, 48); break; case 'sun': { const t = v3.lerp(p.pos, c.pos, 0.75); look(v3.mad(t, v3.norm([e.sunDir[0], -0.12, e.sunDir[2]]), -9.5), t, 55); break; }
    case 'drape': { const t = v3.copy(c.pos), a = v3.add(t, dir(200 + yaw, 24, 7.5)); look(a, t, 50); break; } case 'land': { anchor ??= v3.add(p.pos, dir(75 + yaw, 0, 13)); anchor[1] = e.groundAt(anchor[0], anchor[2]) + 1.8; look(v3.copy(anchor), v3.lerp(p.pos, c.pos, 0.5), 50); break; }
    default: at(+view || 40, 0, 10);
  }
};
devPage((e, q) => {
  sim = createSim(e.site, { groundAlt: (x, z) => e.groundAt(x, z), surface: () => 'grass' }, { twistChance: 0, seed: 3 }); pilot = createAutopilot(sim, { style: 'calm' }); mod = new CanopyModule(() => sim.state); e.add(new Dummies(() => sim, () => mod)); if (!q.get('none')) e.add(mod); view = q.get('view') ?? 'side'; slow = +(q.get('slow') ?? 1);
  const D = window.__dev;
  const go = (phase: string, secs = 0, agl?: number) => { frozen = false; manual = null; anchor = null; pilot.reset(); sim.debugStart(phase as Phase, agl ? { altAGL: agl } : {}); if (q.get('tw')) sim.canopy.twistTurns = +q.get('tw')! / 6.283; for (let i = 0; i < secs * 60; i++) { sim.step(1 / 60, pilot.update(1 / 60)); mod.solve(); } e.cutTo(); return { t: sim.state.t, stage: sim.state.canopy.stage, f: sim.state.canopy.inflation }; };
  D.go = go; D.view = (v: string) => { view = v; anchor = null; e.cutTo(); }; D.slow = (x: number) => { slow = x; }; D.brakes = (l: number, r: number) => { manual = [l, r]; }; D.yaw = (x: number) => { yaw = x; anchor = null; }; D.cpu = () => [mod.cpuMs, mod.solveMs];
  D.who = (i: number) => { who = i; e.cutTo(); }; D.twist = (r: number) => { sim.canopy.pull(false, r / 6.283); };
  /** synthetic, hand-placed states: every stage must look right without history */
  D.scrub = (stage: CanopyStage, k: number, o: Record<string, number> = {}) => { if (!frozen) go('deploy', 1.2); frozen = true; const c = sim.state.canopy, p = sim.state.player, up: V3 = [0, 1, 0]; c.stage = stage; c.stageT = k; c.inflation = stage === 'inflating' ? k : stage === 'open' || stage === 'landed' ? 1 : 0; c.slider = c.inflation > 0.5 ? (c.inflation - 0.5) * 2 : 0; const L = stage === 'pilotchute' ? 0.35 + 1.2 * k * k : stage === 'linestretch' ? 1.54 + 3.36 * k : 4.9; c.pos = v3.mad(p.pos, up, L); c.quat = quat.hpr(p.heading, -8); if (stage !== 'pilotchute' && stage !== 'linestretch') p.quat = quat.hpr(p.heading, 0); Object.assign(c, { load: 1, twist: 0, brakeL: 0, brakeR: 0 }, o); e.cutTo(); };
  go(q.get('mode') ?? 'canopy', +(q.get('at') ?? 0), q.get('agl') ? +q.get('agl')! : undefined);
}, (e, dt) => {
  if (frozen) sim.state.t += dt * slow; else { const i = pilot.update(dt); if (manual) { i.toggleL = manual[0]; i.toggleR = manual[1]; i.x = 0; } if (sim.state.timeScale !== slow) sim.setTimeScale(slow); sim.step(dt, i); }
  mod.solve(); place(e);
});

// Cloud test page. mode=fall (55 m/s through a cumulus), mode=pan (slow pan + drift). ground=1 draws the terrain or a chequer plane.
// cloud=<minR> places the camera relative to the nearest cumulus: cx, cz (offset in cloud radii), cy (0 base … 1 top), look=1 aims at it.
import type { Engine, EngineModule } from '../engine/engine.ts';
import { buffer, computePipeline, group, layout, STORAGE_TEX, texture } from '../engine/gpu.ts';
import { DEG, quat, rng, v3, type V3 } from '../engine/math.ts';
import { FRAME_WGSL, LIGHT_WGSL } from '../engine/wgsl.ts';
import { NOISE, NOISE_WGSL } from '../render/clouds/bake.ts';
import { CLOUD_FIELD, KIND_ANY } from '../render/clouds/shaders.ts';
import { CloudModule, TIERS } from '../render/clouds/index.ts';
import { devPage } from './harness.ts';

const GROUND = /* wgsl */ `
override MIRROR: f32 = 0.0;
struct V { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) cur: vec4f, @location(2) prev: vec4f, @location(3) @interpolate(flat) ring: u32 };
const N = 160u;
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ring: u32) -> V {
  let q = vi / 6u; let c = array<vec2u, 6>(vec2u(0u, 0u), vec2u(0u, 1u), vec2u(1u, 0u), vec2u(1u, 0u), vec2u(0u, 1u), vec2u(1u, 1u))[vi % 6u]; let g = vec2f(vec2u(q % N, q / N) + c) / f32(N) * 2.0 - 1.0;
  let half = 1200.0 * exp2(f32(ring)); let cell = half * 2.0 / f32(N); let xz = floor(F.camPos.xz / (cell * 2.0)) * cell * 2.0 + g * half; var h = F.lzAlt; if (F.terrainInfo.x > 1.0) { h = terrainHeight(xz, max(f32(ring) - 1.0, 0.0)); } h -= f32(ring) * 0.02;
  let rel = vec3f(xz.x, h, xz.y) - F.camPos; var o: V; o.pos = relToClip(rel); o.cur = relToClipNJ(rel); o.prev = prevRelToClip(rel + F.camDelta); o.rel = curve(rel); o.ring = ring; return o;
}
@fragment fn fs(i: V) -> GBufOut {
  let w = (F.camPos + uncurve(i.rel)).xz; if (i.ring > 0u) { let half = 1200.0 * exp2(f32(i.ring) - 1.0); let d = abs(w - F.camPos.xz); if (max(d.x, d.y) < half * 0.93) { discard; } }
  var s = surfaceDefault(); s.velocity = velocityUV(i.cur, i.prev); s.roughness = 0.9; s.custom = vec3f(0.2, 0.0, 0.0);
  if (F.terrainInfo.x > 1.0) { let l = terrainLevel(w); s.normal = terrainNormal(w, 0.0); s.albedo = textureSampleLevel(colorTex, sLinear, levelUV(w, l), i32(l), clamp(log2(length(i.rel) * 0.0012 / (2.0 * F.terrainInfo.y * exp2(l) / F.terrainInfo.w)), 0.0, 8.0)).rgb; }
  else { let n = fbm2(w / 900.0, 4); s.albedo = mix(vec3f(0.05, 0.09, 0.1), vec3f(0.3, 0.25, 0.18), smoothstep(-0.05, 0.05, n)); s.normal = vec3f(0.0, 1.0, 0.0); }
  if (MIRROR > 0.5) { s.albedo = vec3f(0.95); s.metallic = 1.0; s.roughness = 0.02; s.normal = vec3f(0.0, 1.0, 0.0); }
  return packGBuffer(s);
}`;
class Ground implements EngineModule { name = 'ground'; constructor(private mirror: boolean) {} private p!: GPURenderPipeline; async init(e: Engine) { this.p = await e.gbufferPipeline({ label: 'dev ground', code: GROUND, cull: 'none', constants: { MIRROR: this.mirror ? 1 : 0 } }); } gbuffer(_: Engine, p: GPURenderPassEncoder) { p.setPipeline(this.p); p.draw(160 * 160 * 6, 8); } }

/** Struts, a ball and a slab riding with the camera: foreground silhouettes for the depth-aware upsampling */
const PROPS = /* wgsl */ `
struct V { @builtin(position) pos: vec4f, @location(0) n: vec3f, @location(1) rel: vec3f, @location(2) cur: vec4f, @location(3) prev: vec4f };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> V {
  let f = vi / 6u; let c = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0))[vi % 6u]; let s = select(-1.0, 1.0, (f & 1u) == 0u); var p: vec3f; var n: vec3f;
  switch (f / 2u) { case 0u: { p = vec3f(c.x * s, c.y, s); n = vec3f(0.0, 0.0, s); } case 1u: { p = vec3f(s, c.y, -c.x * s); n = vec3f(s, 0.0, 0.0); } default: { p = vec3f(c.x, s, -c.y * s); n = vec3f(0.0, s, 0.0); } }
  let i = f32(ii); let size = select(vec3f(0.02 + 0.015 * i, 3.0, 0.02 + 0.015 * i), vec3f(1.6, 0.12, 0.5), ii > 6u); let at = select(vec3f(-3.0 + i * 1.0, 0.0, -4.0 - i * 1.5), vec3f(0.0, 0.9 - (i - 7.0) * 2.2, -7.0), ii > 6u);
  let l = p * size + at; let rel = F.camRight * l.x + F.camUp * l.y - F.camFwd * l.z; var o: V; o.pos = relToClip(rel); o.cur = relToClipNJ(rel); o.prev = o.cur; o.n = F.camRight * n.x + F.camUp * n.y - F.camFwd * n.z; o.rel = curve(rel); return o;
}
@fragment fn fs(i: V) -> GBufOut { var s = surfaceDefault(); s.albedo = vec3f(0.5, 0.08, 0.05); s.normal = i.n; s.velocity = vec2f(0.0); return packGBuffer(s); }`;
class Props implements EngineModule { name = 'props'; private p!: GPURenderPipeline; async init(e: Engine) { this.p = await e.gbufferPipeline({ label: 'dev props', code: PROPS, cull: 'none' }); } gbuffer(_: Engine, p: GPURenderPassEncoder) { p.setPipeline(this.p); p.draw(36, 9); } }

let clouds: CloudModule; let mode = ''; let checked = false; let t = 0; let start: V3 | null = null;
interface Shot { r?: number; cx?: number; cz?: number; cy?: number; dy?: number; h?: number; p?: number; fov?: number; look?: number; nx?: number; nz?: number }
devPage((e, q) => {
  if (q.get('lz')) e.site.lzAlt = +q.get('lz')!; // flat test ground at another altitude (nopack)
  clouds = new CloudModule(); mode = q.get('mode') ?? ''; if (q.get('quality')) e.quality.clouds = +q.get('quality')! as 0 | 1 | 2 | 3; if (q.get('ground') !== '0') e.add(new Ground(!!q.get('mirror'))); if (q.get('props')) e.add(new Props()); e.add(clouds);
  const over = q.get('layers'); if (over) e.site.clouds = JSON.parse(over); window.__dev.clouds = clouds; const priv = clouds as unknown as { bakeAll(): Promise<void> }; const bakeAll = priv.bakeAll.bind(clouds); priv.bakeAll = async () => { const a = performance.now(); await bakeAll(); window.__dev.bakeMs = Math.round(performance.now() - a); }; const init = clouds.init.bind(clouds); clouds.init = async (x) => { const a = performance.now(); await init(x); await x.gpu.queue.onSubmittedWorkDone(); window.__dev.initMs = Math.round(performance.now() - a); }; window.__dev.TIERS = TIERS;
  /** camera relative to a real cumulus: offsets in radii along the direction toward (cz > 0) / across the sun */
  window.__dev.at = (o: Shot) => {
    const c = clouds.nearest(o.nx ?? 0, o.nz ?? 0, o.r ?? 200); if (!c) return 'no cumulus'; const s = e.sunDir, l = Math.hypot(s[0], s[2]); const fx = s[0] / l, fz = s[2] / l; const a = (o.cz ?? 0) * c.r, b = (o.cx ?? 0) * c.r;
    const pos: V3 = [c.x + fx * a - fz * b, c.base + (c.top - c.base) * (o.cy ?? 0.5) + (o.dy ?? 0), c.z + fz * a + fx * b]; const mid: V3 = [c.x, c.base + (c.top - c.base) * 0.45, c.z]; e.camera.pos = pos;
    e.camera.quat = o.look ? quat.look(v3.sub(mid, pos)) : quat.hpr(o.h ?? 0, o.p ?? 0); if (o.fov) e.camera.fovY = o.fov * DEG; e.cutTo(); start = null; t = 0; return { c, pos, d: clouds.density(pos), agl: pos[1] - e.groundAt(pos[0], pos[2]) };
  };
  /** interleaved A/B cost of the tiers: whole-frame GPU time in ms, low percentile, robust on a busy machine */
  window.__dev.bench = async (rounds = 10, tiers = [0, 1, 2, 3]) => {
    const T: Record<number, number[]> = {}; const keep = e.quality.clouds; const shot = async () => { const a = performance.now(); for (let i = 0; i < 4; i++) e.render(1 / 60); await e.gpu.queue.onSubmittedWorkDone(); return (performance.now() - a) / 4; }; // four back-to-back frames keep the GPU clocked up
    for (let r = 0; r < rounds; r++) for (const q of tiers) { e.quality.clouds = q as 0 | 1 | 2 | 3; await shot(); for (let i = 0; i < 3; i++) (T[q] ??= []).push(await shot()); }
    e.quality.clouds = keep; const lo = (v: number[]) => v.sort((x, y) => x - y)[Math.floor(v.length * 0.1)]; const base = T[tiers[0]] ? lo(T[tiers[0]]) : 0; return Object.fromEntries(tiers.map((q) => [q, `${lo(T[q]).toFixed(2)} (+${(lo(T[q]) - base).toFixed(2)})`]));
  };
  /** A/B of parameter variants of tier 2: { name: [index, value, index, value …] } */
  window.__dev.ablate = async (v: Record<string, number[]>, rounds = 6) => {
    const T: Record<string, number[]> = {}; const keep = [...TIERS[2]]; e.quality.clouds = 2; const shot = async () => { const a = performance.now(); for (let i = 0; i < 4; i++) e.render(1 / 60); await e.gpu.queue.onSubmittedWorkDone(); return (performance.now() - a) / 4; };
    for (let r = 0; r < rounds; r++) for (const k in v) { TIERS[2].splice(0, 7, ...keep); for (let i = 0; i < v[k].length; i += 2) TIERS[2][v[k][i]] = v[k][i + 1]; clouds.skip = k.startsWith('-') ? k.slice(1) : ''; const tu = k.match(/^@(.*)$/); clouds.tune = tu ? (tu[1].split(',').map(Number) as [number, number, number, number]) : [0.8, 0.3, 0, 0]; e.quality.clouds = k === 'off' ? 0 : 2; if (k !== 'off') clouds.resize(e); await shot(); for (let i = 0; i < 3; i++) (T[k] ??= []).push(await shot()); }
    TIERS[2].splice(0, 7, ...keep); clouds.skip = ''; clouds.tune = [0.8, 0.3, 0, 0]; clouds.resize(e); return Object.fromEntries(Object.entries(T).map(([k, x]) => [k, +x.sort((a, b) => a - b)[Math.floor(x.length * 0.1)].toFixed(2)]));
  };
  /** mean and 90th percentile of skip / shading iterations per march pixel in the current view */
  window.__dev.counts = async () => {
    const keep = TIERS[2][4]; TIERS[2][4] = 9; e.render(1 / 60); e.render(1 / 60); const t = (clouds as unknown as { curC: GPUTexture }).curC; const bpr = Math.ceil((t.width * 8) / 256) * 256; const b = e.gpu.device.createBuffer({ size: bpr * t.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = e.gpu.device.createCommandEncoder(); enc.copyTextureToBuffer({ texture: t }, { buffer: b, bytesPerRow: bpr }, [t.width, t.height]); e.gpu.queue.submit([enc.finish()]); await b.mapAsync(GPUMapMode.READ); const h = new Float16Array(b.getMappedRange()); const x: number[] = [], y: number[] = [];
    for (let j = 0; j < t.height; j++) for (let i = 0; i < t.width; i++) { const o = (j * bpr) / 2 + i * 4; x.push(h[o] * 20); y.push(h[o + 1] * 20); } b.destroy(); TIERS[2][4] = keep;
    { const c = document.createElement('canvas'); c.width = t.width; c.height = t.height; const g = c.getContext('2d')!, im = g.createImageData(t.width, t.height); for (let i = 0; i < x.length; i++) { im.data[i * 4] = x[i] * 4; im.data[i * 4 + 1] = y[i] * 8; im.data[i * 4 + 3] = 255; } g.putImageData(im, 0, 0); window.__dev.heat = c; } const st = (v: number[]) => { const m = v.reduce((p, q) => p + q, 0) / v.length; v.sort((p, q) => p - q); return `${m.toFixed(1)} p90 ${v[Math.floor(v.length * 0.9)].toFixed(0)}`; }; return `skip ${st(x)} | shade ${st(y)}`;
  };
  /** CPU density() against the GPU at random points in and around the cumulus layer */
  window.__dev.match = async (n = 4096) => {
    e.render(1 / 60); const c = clouds as unknown as { layers: { base: number; top: number; kind: number }[]; g: Record<string, GPUBindGroup>; L: Record<string, GPUBindGroupLayout> }; const R = rng(5); const pts: V3[] = []; const li = Math.max(0, c.layers.findIndex((l) => l.kind === 0)); const L = c.layers[li];
    while (pts.length < n) { const k = clouds.nearest((R() - 0.5) * 24000, (R() - 0.5) * 24000, 0); if (!k) break; pts.push([k.x + (R() - 0.5) * 2.4 * k.r, L.base - 30 + R() * (L.top - L.base + 60), k.z + (R() - 0.5) * 2.4 * k.r]); }
    const { gpu } = e; const l = layout(gpu, 'match', [{ storage: 'c' }, { rwstorage: 'c' }]); const code = FRAME_WGSL + LIGHT_WGSL + CLOUD_FIELD + KIND_ANY + `@group(3) @binding(0) var<storage, read> P: array<vec4f>; @group(3) @binding(1) var<storage, read_write> O: array<f32>;
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { let p = P[id.x].xyz; let L = getLayer(${li}); var b = body(L, p, 0.0); let c = cullAt(L, p.xz, b.y); body0_ = c * L.cullDist; b.x += c * L.cullDist; b.y = min(1.0, b.y + c); if (b.x > hull(L)) { O[id.x] = 0.0; return; } setDrift(L, p); O[id.x] = min(density(L, p, b, 0.0, 350.0), 1.0); }`;
    const pipe = await computePipeline(gpu, 'match', [e.layouts.frame, e.layouts.light, c.L.cloud, l], code); const pb = buffer(gpu, 'p', Float32Array.from(pts.flatMap((p) => [...p, 0])), GPUBufferUsage.STORAGE), ob = gpu.device.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }), rb = gpu.device.createBuffer({ size: n * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = gpu.device.createCommandEncoder(), q = enc.beginComputePass(); q.setPipeline(pipe); q.setBindGroup(0, e.groups.frame); q.setBindGroup(1, e.groups.light); q.setBindGroup(2, c.g.cloud); q.setBindGroup(3, group(gpu, 'm', l, [pb, ob])); q.dispatchWorkgroups(Math.ceil(n / 64)); q.end(); enc.copyBufferToBuffer(ob, 0, rb, 0, n * 4); gpu.queue.submit([enc.finish()]); await rb.mapAsync(GPUMapMode.READ); const g = new Float32Array(rb.getMappedRange().slice(0));
    const t0 = performance.now(); const cpu = pts.map((p) => Math.min(1, clouds.density(p))); const us = ((performance.now() - t0) * 1000) / n; let err = 0, dis = 0, inside = 0; const errs: number[] = []; g.forEach((v, i) => { const d = Math.abs(v - cpu[i]); err += d; errs.push(d); if (v > 0.05) inside++; if (v > 0.05 !== cpu[i] > 0.05) dis++; }); errs.sort((a, b) => a - b);
    const bad = pts.findIndex((_, i) => !Number.isFinite(g[i]) || !Number.isFinite(cpu[i])); return { nanGPU: g.filter((v) => v !== v).length, nanCPU: cpu.filter((v) => v !== v).length, sum: [err, g.reduce((a, b) => a + b, 0), cpu.reduce((a, b) => a + b, 0), g.length, pts.length], bad: bad < 0 ? null : { g: String(g[bad]), c: String(cpu[bad]), p: pts[bad], b: (clouds as unknown as { field: { body(l: number, L: unknown, p: V3): number[] } }).field.body(li, L, pts[bad]) }, points: n, insideCloud: inside, meanAbsError: +(err / n).toFixed(4), p99: +errs[Math.floor(n * 0.99)].toFixed(3), inOutDisagree: `${((dis / n) * 100).toFixed(2)} %`, cpuMicrosPerCall: +us.toFixed(2) };
  };
  /** GPU time of the 3D noise bake alone, ms (best of n) */
  window.__dev.noiseMs = async (n = 4) => {
    const { gpu } = e, l = layout(gpu, 'n', [{ stex: 'c', format: 'rgba8unorm', dim: '3d' }]), p = await computePipeline(gpu, 'n', [l], NOISE_WGSL), t = texture(gpu, 'n', NOISE, NOISE, 'rgba8unorm', { usage: STORAGE_TEX, dim: '3d', layers: NOISE }); let best = 1e9;
    for (let i = 0; i < n; i++) { await gpu.queue.onSubmittedWorkDone(); const a = performance.now(), enc = gpu.device.createCommandEncoder(), c = enc.beginComputePass(); c.setPipeline(p); c.setBindGroup(0, group(gpu, 'n', l, [t])); c.dispatchWorkgroups(NOISE / 8, NOISE / 8, NOISE / 4); c.end(); gpu.queue.submit([enc.finish()]); await gpu.queue.onSubmittedWorkDone(); best = Math.min(best, performance.now() - a); }
    t.destroy(); return Math.round(best);
  };
  /** Isolated cost of the cloud passes: recorded 12 times into one submission, minimum over rounds, ms per execution. Keys as in ablate(). */
  window.__dev.iso = async (v: Record<string, number[]>, rounds = 7) => {
    const eng = (window.__dev.e ?? e) as Engine, mod = (eng.modules.find((m) => m.name === 'clouds') ?? clouds) as CloudModule; const out: Record<string, number> = {}; const keep = [...TIERS[2]]; const f = { time: eng.time, dt: 1 / 60, frame: eng.frame, camera: eng.camera, cut: false };
    const set = (k: string) => { TIERS[2].splice(0, 7, ...keep); for (let i = 0; i < (v[k]?.length ?? 0); i += 2) TIERS[2][v[k][i]] = v[k][i + 1]; mod.skip = k.startsWith('-') ? k.slice(1) : ''; const t = k.match(/^@(.*)$/); mod.tune = t ? (t[1].split(',').map(Number) as [number, number, number, number]) : [0.8, 0.3, 0, 0]; mod.resize(eng); eng.render(1 / 60); eng.render(1 / 60); };
    const time = async (n: number) => { const enc = eng.gpu.device.createCommandEncoder(); for (let i = 0; i < n; i++) mod.volumetric(eng, enc); await eng.gpu.queue.onSubmittedWorkDone(); const a = performance.now(); eng.gpu.queue.submit([enc.finish()]); await eng.gpu.queue.onSubmittedWorkDone(); return performance.now() - a; };
    for (let r = 0; r < rounds; r++) for (const k in v) { set(k); await time(2); const a = await time(2), b = await time(14); out[k] = Math.min(out[k] ?? 1e9, (b - a) / 12); }
    set(''); void f; return Object.fromEntries(Object.entries(out).map(([k, x]) => [k, +x.toFixed(2)]));
  };
  /** show the last counts() as an overlay: red = skips × 4, green = shaded samples × 8 */
  window.__dev.showHeat = () => { const c = window.__dev.heat as HTMLCanvasElement; c.style.cssText = 'position:fixed;inset:0;width:100%;height:100%;image-rendering:pixelated'; document.body.append(c); };
  /**
   * The reflection cube feeds the ambient light of the whole scene, so clouds must not change its energy much. Solid-angle mean luminance with and
   * without clouds, plus non-finite and outlier texels. Runs by itself once per page load and reports an error (exit code 1) when it fails.
   */
  window.__dev.envCheck = async () => {
    const eng = (window.__dev.e ?? e) as Engine, { gpu } = eng, t = eng.atmosphere.envSrc, N = t.width, row = Math.ceil((N * 8) / 256) * 256; const q = eng.quality.clouds;
    const read = async (c: 0 | 1 | 2 | 3) => { eng.quality.clouds = c; for (let i = 0; i < 2; i++) { eng.cutTo(); eng.render(1 / 60); } const b = gpu.device.createBuffer({ size: row * N * 6, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), enc = gpu.device.createCommandEncoder(); enc.copyTextureToBuffer({ texture: t }, { buffer: b, bytesPerRow: row, rowsPerImage: N }, [N, N, 6]); gpu.queue.submit([enc.finish()]); await b.mapAsync(GPUMapMode.READ);
      const h = new Float16Array(b.getMappedRange()); let s = 0, w = 0, bad = 0, max = 0; for (let f = 0; f < 6; f++) for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const o = (f * N + y) * (row / 2) + x * 4, l = 0.2126 * h[o] + 0.7152 * h[o + 1] + 0.0722 * h[o + 2]; if (!Number.isFinite(l) || l < 0) { bad++; continue; } const u = ((x + 0.5) / N) * 2 - 1, v = ((y + 0.5) / N) * 2 - 1, k = (1 + u * u + v * v) ** -1.5; s += l * k; w += k; max = Math.max(max, l); } b.destroy(); return { mean: s / w, bad, max }; };
    const on = await read(q || 2), off = await read(0); eng.quality.clouds = q; eng.cutTo(); const ratio = on.mean / off.mean, ok = !on.bad && ratio > 0.75 && ratio < 1.25; const r = { ok, ratio: +ratio.toFixed(3), with: +on.mean.toFixed(3), without: +off.mean.toFixed(3), max: +on.max.toFixed(1), badTexels: on.bad };
    if (on.bad || ratio < 0.55 || ratio > 1.6) console.error('reflection cube energy is wrong with clouds', JSON.stringify(r)); else if (!ok) console.warn('reflection cube outside ±25 % with clouds', JSON.stringify(r)); return r;
  };
  /** cloud pass timings (needs perf=1): minimum over a few short windows */
  window.__dev.passes = async (n = 4) => { const best: Record<string, number> = {}; for (let k = 0; k < n; k++) { for (const x in e.timer.ms) delete e.timer.ms[x]; await window.__dev.step(14, 1 / 60); await new Promise((r) => setTimeout(r, 20)); for (const [x, v] of Object.entries(e.timer.ms)) best[x] = Math.min(best[x] ?? 1e9, v); } let sum = 0; const out: Record<string, number> = {}; for (const x in best) if (x.startsWith('cloud')) { out[x.slice(6)] = +best[x].toFixed(2); sum += best[x]; } out.sum = +sum.toFixed(2); out.taa = +best.taa?.toFixed(2); return out; };
  window.__dev.mode = (m: string) => { mode = m; t = 0; start = null; };
}, (e, dt) => {
  if (!checked && e.frame > 5) { checked = true; void (window.__dev.envCheck as () => Promise<unknown>)(); }
  if (!mode) return; start ??= v3.copy(e.camera.pos); t += dt; const c = e.camera;
  if (mode === 'fall') { c.pos = [start[0] + 4 * t, start[1] - 55 * t, start[2]]; }
  if (mode === 'pan') { c.pos = [start[0] + 22 * t, start[1], start[2]]; c.quat = quat.mul(quat.axisAngle([0, 1, 0], -dt * 4 * DEG), c.quat); }
});

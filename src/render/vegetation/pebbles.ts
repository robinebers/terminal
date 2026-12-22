// Loose stones around the camera: three size classes on world-anchored jittered grids, placed by compute, drawn as small faceted chips.
// Most are buried by a third to two thirds; those from 3 cm up drag a small tail of sand downwind. Larger stones come from the baked placement in rocks.ts.
import type { Engine } from '../../engine/engine.ts';
import { buffer, computePipeline, group, layout, Struct } from '../../engine/gpu.ts';
import { FRAME_WGSL } from '../../engine/wgsl.ts';
import { CLEAR } from './assets.ts';
import { sandTone, TONE } from './shaders.ts';

const TILE = 16, MAX_TILES = 900, CAPS = [14000, 14000, 14000];
interface PebbleLook { /** grid cell, reach and size range per class, m */ cell: number[]; reach: number[]; lo: number[]; hi: number[]; /** share of grid cells that carry a stone in a dense patch, per class */ cover: number[]; /** shares of grey and of rust-brown stones */ grey: number; rust: number }
const LOOK: Record<string, PebbleLook> = { giza: { cell: [0.046, 0.105, 0.46], reach: [6.5, 17, 56], lo: [0.014, 0.034, 0.085], hi: [0.042, 0.115, 0.30], cover: [0.95, 0.85, 0.50], grey: 0.12, rust: 0.1 } };
const U = new Struct('PebU', { cell: 'vec4f', reach: 'vec4f', lo: 'vec4f', hi: 'vec4f', stone: 'vec4f', k: 'vec4f', sand: 'vec4f', clear: 'array<vec4f,4>' }); // stone: cover per class; k: grey, rust, pxPerM, -

const STONE = U.wgsl + /* wgsl */ `
struct Stone { p: vec3f, size: f32, col: u32, ground: u32, nrm: u32, seed: u32 };
`;
const PLACE = STONE + TONE + /* wgsl */ `
@group(1) @binding(0) var<uniform> G: PebU;
@group(1) @binding(1) var<storage, read> tiles: array<vec4i>;
@group(1) @binding(2) var<storage, read_write> outS: array<Stone>;
@group(1) @binding(3) var<storage, read_write> args: array<atomic<u32>>;
const CAP = ${CAPS[0]}u;
@compute @workgroup_size(${TILE}, ${TILE}) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) li: vec3u) {
  let T = tiles[wg.x]; let c = u32(T.z); let cell = G.cell[c]; let id = T.xy * ${TILE} + vec2i(li.xy); let h = pcg3(vec3u(bitcast<vec2u>(id), c * 131u + 17u)); let r = vec3f(h & vec3u(0xffffu)) / 65535.0; let r2 = vec3f(h >> vec3u(16u)) / 65535.0;
  let w = (vec2f(id) + r.xy) * cell; let d2 = w - F.camPos.xz; let reach = G.reach[c]; if (dot(d2, d2) > reach * reach) { return; }
  let y = terrainHeight(w, 0.0); let rel = vec3f(d2.x, y - F.camPos.y, d2.y); let d = length(rel); var size = G.lo[c] * pow(G.hi[c] / G.lo[c], pow(r.z, 2.2)); size *= 1.0 - smoothstep(0.62, 1.0, d / reach); if (size * G.k.z / max(d, 0.1) < 1.3) { return; }
  let q = F.viewProjNJ * vec4f(curve(rel), 1.0); if (q.w < -size || abs(q.x) > q.w + size * 3.0 || abs(q.y) > q.w + size * 3.0) { return; }
  let patchy = smoothstep(-0.16, 0.26, vnoise(w * 0.17) * 0.62 + vnoise(w * 0.63 + 31.0) * 0.38); if (r2.x > G.stone[c] * (0.05 + 0.95 * patchy)) { return; }
  for (var i = 0; i < 4; i++) { let a = G.clear[i]; if (c > 1u && a.z > 0.0 && distance(w, a.xy) < a.z) { return; } }
  let L = terrainLevel(w); let li2 = i32(L); let uv = levelUV(w, L); let aux = textureSampleLevel(auxTex, sLinear, uv, li2, 0.0); if (aux.r > 0.47 || aux.g > 0.28 || aux.b > 0.2) { return; }
  let texel = 2.0 * F.terrainInfo.y * exp2(L) / F.terrainInfo.w; let img = groundTone(textureSampleLevel(colorTex, sLinear, uv, li2, max(log2(2.0 / texel), 0.0)).rgb, G.sand);
  var col = img; if (r2.y < G.k.x) { col = vec3f(0.96, 0.95, 0.92) * luma(img) * 0.82; } else if (r2.y < G.k.x + G.k.y) { col = img * vec3f(0.84, 0.60, 0.46); }
  let n = terrainNormal(w, 0.0); let slot = atomicAdd(&args[c * 5u + 1u], 1u); if (slot >= CAP) { return; } outS[c * CAP + slot] = Stone(rel + F.camPos, size, pack4x8unorm(vec4f(sqrt(clamp(col, vec3f(0.0), vec3f(1.0))), r2.z)), pack4x8unorm(vec4f(sqrt(clamp(img, vec3f(0.0), vec3f(1.0))), 1.0)), pack2x16snorm(n.xz), h.x ^ h.z);
}`;
const CLAMP = /* wgsl */ `
@group(1) @binding(3) var<storage, read_write> args: array<u32>;
@compute @workgroup_size(1) fn main() { for (var i = 0u; i < 3u; i++) { args[i * 5u + 1u] = min(args[i * 5u + 1u], ${CAPS[0]}u); } }`;
const DRAW = STONE + /* wgsl */ `
@group(2) @binding(0) var<storage, read> stones: array<Stone>;
struct V { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) up: vec2f, @location(2) @interpolate(flat) col: u32, @location(3) @interpolate(flat) ground: u32 }; // up: height over the ground / size, 1 = sand tail
fn rnd(s: u32, k: u32) -> vec3f { return vec3f(pcg3(vec3u(s, k, 37u)) >> vec3u(8u)) / 16777215.0; }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> V {
  let S = stones[ii]; let g = rnd(S.seed, 40u); let g2 = rnd(S.seed, 41u); let show = mix(0.34, 0.67, g2.z) * mix(0.42, 0.85, g.x * g.x); let hs = S.size * 0.5; var l: vec3f; var tail = 0.0; // show: height above the sand / size
  if (vi < 10u) {
    let top = f32(vi / 5u); let k = f32(vi % 5u); let r = rnd(S.seed, vi); let a = (k + 0.45 * top + (r.x - 0.5) * 0.95) * TAU / 5.0; let rad = mix(0.78 + 0.34 * r.y, 0.30 + 0.62 * r.y, top); let t = g.z * TAU;
    let q = vec2f(cos(a), sin(a) * (0.48 + 0.5 * g.y)) * rad; l = vec3f(q.x * cos(t) - q.y * sin(t), mix(-0.12, 2.0 * show * (0.55 + 0.62 * r.z), top), q.x * sin(t) + q.y * cos(t)); l.y += dot(l.xz, g2.xy - 0.5) * 0.55 * top;
  } else {
    let wd = normalize(F.wind.xz + vec2f(1e-5, 0.0)); let sd = vec2f(-wd.y, wd.x); let len = 1.6 + 1.1 * g2.x; tail = 1.0; let q = array<vec2f, 4>(sd * 0.95 + wd * 0.1, -sd * 0.95 + wd * 0.1, wd * 0.4, wd * len)[vi - 10u]; l = vec3f(q.x, select(-0.03, show * 0.62, vi == 12u), q.y);
  }
  let n = unpack2x16snorm(S.nrm); let ny = sqrt(max(1.0 - dot(n, n), 0.1)); let rel = S.p - F.camPos + vec3f(l.x * hs, l.y * hs - dot(n, l.xz * hs) / ny, l.z * hs); var o: V; o.pos = relToClip(rel); o.rel = rel; o.up = vec2f(l.y, tail); o.col = S.col; o.ground = S.ground; return o;
}
@fragment fn fs(i: V) -> GBufOut {
  let f = normalize(cross(dpdy(i.rel), dpdx(i.rel))); let face = select(f, -f, dot(f, i.rel) > 0.0); let c = unpack4x8unorm(i.col); let g = unpack4x8unorm(i.ground).rgb; let sand = i.up.y > 0.5; let up = vec3f(0.0, 1.0, 0.0);
  var col = c.rgb * c.rgb * (0.90 + 0.34 * c.a); col = mix(col, g * g, smoothstep(0.6, 0.98, face.y) * 0.4); var s = surfaceDefault(); s.normal = normalize(mix(face, up, select(0.18, 0.78, sand))); s.roughness = 0.94; s.custom = vec3f(0.15, 0.0, 0.0); s.velocity = velocityUV(relToClipNJ(i.rel), prevRelToClip(i.rel + F.camDelta));
  if (sand) { s.albedo = g * g; s.ao = 1.0; return packGBuffer(s); }
  s.albedo = clamp(col * mix(0.72, 1.0, smoothstep(-0.05, 0.16, i.up.x)), vec3f(0.02), vec3f(0.75)); s.ao = mix(0.5, 1.0, smoothstep(-0.05, 0.25, i.up.x)); return packGBuffer(s);
}`;

export class Pebbles {
  /** dev: skip all work */ hidden = false; tiles = 0; private L: PebbleLook | null = null; private ready = false; private u!: GPUBuffer; private tb!: GPUBuffer; private out!: GPUBuffer; private args!: GPUBuffer; private ib!: GPUBuffer; private place!: GPUComputePipeline; private clamp!: GPUComputePipeline; private pipe!: GPURenderPipeline; private gP!: GPUBindGroup; private gD: GPUBindGroup[] = []; private td = new Int32Array(MAX_TILES * 4); private init5 = new Uint32Array(15); private tris = 0;
  async init(e: Engine) {
    const L = LOOK[e.site.id]; if (!L || !e.pack) return; this.L = L; const { gpu } = e, ST = GPUBufferUsage.STORAGE; const ix: number[] = []; for (let k = 0; k < 5; k++) { const n = (k + 1) % 5; ix.push(k, n, k + 5, n, n + 5, k + 5); } ix.push(5, 7, 6, 5, 8, 7, 5, 9, 8); ix.push(10, 13, 12, 11, 12, 13); this.tris = ix.length; ix.push(0);
    this.u = buffer(gpu, 'pebble u', U.size, GPUBufferUsage.UNIFORM); this.tb = buffer(gpu, 'pebble tiles', this.td.byteLength, ST); this.out = buffer(gpu, 'pebbles', CAPS[0] * 3 * 32, ST); this.args = buffer(gpu, 'pebble args', 60, ST | GPUBufferUsage.INDIRECT); this.ib = buffer(gpu, 'pebble idx', new Uint16Array(ix), GPUBufferUsage.INDEX); for (let c = 0; c < 3; c++) this.init5[c * 5] = c ? this.tris : 39;
    const PL = layout(gpu, 'pebble place', [{ uniform: 'c' }, { storage: 'c' }, { rwstorage: 'c' }, { rwstorage: 'c' }]), DL = layout(gpu, 'pebble draw', [{ storage: 'v' }]); this.gP = group(gpu, 'pebble place', PL, [this.u, this.tb, this.out, this.args]); for (let c = 0; c < 3; c++) this.gD.push(group(gpu, 'pebble draw', DL, [{ buffer: this.out, offset: c * CAPS[0] * 32, size: CAPS[0] * 32 }]));
    [this.place, this.clamp, this.pipe] = await Promise.all([computePipeline(gpu, 'pebble place', [e.layouts.frame, PL], FRAME_WGSL + PLACE), computePipeline(gpu, 'pebble clamp', [e.layouts.frame, PL], CLAMP), e.gbufferPipeline({ label: 'pebbles', code: DRAW, layouts: [DL], cull: 'none' })]); this.ready = true;
  }
  update(e: Engine, P: Float64Array) {
    this.tiles = 0; const L = this.L; if (!L || !this.ready || this.hidden || e.quality.vegetation === 0) return; const c = e.camera.pos, agl = c[1] - e.groundAt(c[0], c[2]); if (agl > 62) return; const q = [0, 0.7, 1, 1.2][e.quality.vegetation], clr = CLEAR[e.site.id] ?? [];
    U.set('cell', [...L.cell, 1]).set('reach', [...L.reach.map((v) => v * q), 0]).set('lo', [...L.lo, 0]).set('hi', [...L.hi, 0]).set('stone', [...L.cover, 0]).set('sand', sandTone(e)).set('k', [L.grey, L.rust, (e.renderH * 0.5) / Math.tan(e.camera.fovY / 2), 0]).set('clear', Array.from({ length: 4 }, (_, i) => (clr[i] ? [...clr[i], 0] : [0, 0, 0, 0])).flat());
    for (let k = 0; k < 3; k++) {
      const s = L.cell[k] * TILE, r = L.reach[k] * q; if (agl > r) continue; const n = Math.ceil(r / s), cx = Math.floor(c[0] / s), cz = Math.floor(c[2] / s), B = s * 0.75 + 0.3;
      for (let j = -n; j <= n; j++) for (let i = -n; i <= n; i++) { const x = (cx + i + 0.5) * s - c[0], z = (cz + j + 0.5) * s - c[2]; if (Math.hypot(x, z) - B > r || this.tiles >= MAX_TILES) continue; const y = e.groundAt(x + c[0], z + c[2]) - c[1]; let ok = true; for (let p = 0; p < 20 && ok; p += 4) ok = P[p] * x + P[p + 1] * y + P[p + 2] * z > -B - s * 0.2; if (ok) this.td.set([cx + i, cz + j, k, 0], this.tiles++ * 4); }
    }
    if (!this.tiles) return; const w = e.gpu.queue; w.writeBuffer(this.u, 0, U.data); w.writeBuffer(this.tb, 0, this.td, 0, this.tiles * 4); w.writeBuffer(this.args, 0, this.init5);
  }
  compute(e: Engine, p: GPUComputePassEncoder) { if (!this.tiles) return; p.setPipeline(this.place); p.setBindGroup(0, e.groups.frame); p.setBindGroup(1, this.gP); p.dispatchWorkgroups(this.tiles); p.setPipeline(this.clamp); p.dispatchWorkgroups(1); }
  gbuffer(p: GPURenderPassEncoder) { if (!this.tiles) return; p.setPipeline(this.pipe); p.setIndexBuffer(this.ib, 'uint16'); for (let c = 0; c < 3; c++) { p.setBindGroup(2, this.gD[c]); p.drawIndexedIndirect(this.args, c * 20); } }
  destroy() { for (const b of [this.u, this.tb, this.out, this.args, this.ib]) b?.destroy(); }
}

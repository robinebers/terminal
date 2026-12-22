// Camera-centred grass: clumps of real blades placed by compute on world-anchored jittered grids (three rings), plus flower and seed-head cards.
import type { Engine } from '../../engine/engine.ts';
import { buffer, computePipeline, group, layout, Struct } from '../../engine/gpu.ts';
import { FRAME_WGSL } from '../../engine/wgsl.ts';

const TILE = 16; const MAX_TILES = 1200; const CAPS = [12000, 20000, 20000, 5008] /* multiples of 16: 48-byte clumps on 256-byte offsets */; const RINGS = 4;
export interface GrassLook {
  /** blade height and variation, m */ h: number; hVar: number; /** blade width, m */ w: number; /** clump cell per ring, m */ cell: [number, number, number, number]; blades: [number, number, number]; /** ring radii, m */ r: [number, number, number, number];
  /** share of the ground that carries grass */ cover: number; patch: number; /** needs this much green in the imagery, 0 = any soil */ green: number; dry: number; lean: number; flowers: number; gain: number; slope: number;
}
export const GRASS: Record<string, GrassLook> = {
  palm: { h: 0.030, hVar: 0.4, w: 0.0046, cell: [0.06, 0.13, 0.34, 0.5], blades: [10, 10, 10], r: [4.2, 12, 38, 0], cover: 1, patch: 0.12, green: 0.3, dry: 0.07, lean: 0.7, flowers: 0, gain: 1.05, slope: 0.7 },
  alps: { h: 0.34, hVar: 0.5, w: 0.0056, cell: [0.125, 0.30, 0.74, 0.5], blades: [9, 7, 8], r: [6.5, 19, 58, 28], cover: 1, patch: 0.45, green: 0.18, dry: 0.22, lean: 0.75, flowers: 0.5, gain: 1.05, slope: 1.1 },
  canyon: { h: 0.13, hVar: 0.6, w: 0.0036, cell: [0.2, 0.42, 1, 0.5], blades: [8, 6, 6], r: [6.5, 18, 46, 0], cover: 0.24, patch: 1.3, green: 0, dry: 0.92, lean: 0.8, flowers: 0, gain: 1.15, slope: 0.8 },
  everest: { h: 0.05, hVar: 0.75, w: 0.0026, cell: [0.085, 0.19, 0.48, 0.5], blades: [9, 7, 7], r: [4.5, 12, 38, 16], cover: 0.95, patch: 0.7, green: 0, dry: 0.7, lean: 1.25, flowers: 0.015, gain: 1.1, slope: 0.95 },
};
/** trodden line from the farm road past the camp and the target to the barn (x, z) */
const PATH: Record<string, [number, number][]> = { alps: [[-60, -41], [-39, -27], [-22, -7], [-3, 2.4], [23, 19], [43, 41]] };
const U = new Struct('GrassU', { cell: 'vec4f', rad: 'vec4f', a: 'vec4f', b: 'vec4f', c: 'vec4f', hitN: 'u32', p0: 'f32', p1: 'f32', p2: 'f32', hits: 'array<vec4f,24>', path: 'array<vec4f,6>' }); // p0: worked meadow on/off, p1: path segments; a: h, hVar, w, lean; b: cover, patch, green, dry; c: flowers, gain, slope, pxPerM

const TYPES = U.wgsl + /* wgsl */ `
struct Clump { p: vec3f, yh: u32, col: u32, nrm: u32, seed: u32, k: f32, g: vec2f, gp: vec2f }; // yh: yaw, height; k: fade 0-1
/** gusts travel downwind as waves over the field */
fn gust(w: vec2f, t: f32) -> vec2f {
  let sp = length(F.wind.xz); let wd = normalize(F.wind.xz + vec2f(1e-4, 0.0)); let a = dot(w, wd); let c = dot(w, vec2f(-wd.y, wd.x)); let v = 1.2 + sp;
  let g = 0.5 + 0.5 * sin(a * 0.42 - t * v * 0.42 + 1.7 * sin(c * 0.13 + t * 0.11) + 0.9 * sin(a * 0.09)); let f = sin(a * 1.9 - t * v * 1.3 + c * 0.7); return wd * (0.05 + 0.055 * sp) * (0.35 + 1.1 * g * g + 0.18 * f) + vec2f(-wd.y, wd.x) * 0.03 * sp * sin(t * 2.1 + c * 1.1 + a * 0.6);
}
fn unlin(c: vec3f) -> vec3f { return c * c; }
`;
const PLACE = TYPES + /* wgsl */ `
@group(1) @binding(0) var<uniform> G: GrassU;
@group(1) @binding(1) var<storage, read> tiles: array<vec4i>;
@group(1) @binding(2) var<storage, read_write> outC: array<Clump>;
@group(1) @binding(3) var<storage, read_write> args: array<atomic<u32>>;
const BASE = array<u32, 4>(0u, ${CAPS[0]}u, ${CAPS[0] + CAPS[1]}u, ${CAPS[0] + CAPS[1] + CAPS[2]}u);
const CAP = array<u32, 4>(${CAPS.map((c) => c + 'u').join(', ')});
struct Meadow { h: f32, trod: f32, graze: f32, tone: vec3f };
/** a farmed meadow: cropped short where cows were (and denser there: extra clumps), a trodden line, slow drifts of height and hue */
fn meadow(w: vec2f) -> Meadow {
  let graze = smoothstep(-0.02, 0.34, vnoise(w * 0.034 + 5.0) + 0.25 * vnoise(w * 0.13)); let tuft = smoothstep(0.25, 0.7, vnoise(w * 0.62 + 11.0)); let away = smoothstep(9.0, 26.0, length(w)); var h = mix(1.0, mix(0.46, 0.76, tuft), graze * mix(0.35, 1.0, away)) * (1.0 + 0.20 * vnoise(w * 0.085));
  var tone = (vec3f(1.0) + vec3f(0.16, 0.04, -0.10) * vnoise(w * 0.052 + 3.0)) * (1.0 + 0.09 * vnoise(w * 0.23)); tone *= mix(vec3f(1.0), mix(vec3f(1.06, 1.05, 0.90), vec3f(0.92, 0.97, 0.88), tuft), graze);
  var d = 1e4; for (var i = 0u; i < u32(G.p1); i++) { let s = G.path[i]; let e = s.zw - s.xy; d = min(d, distance(w, s.xy + e * clamp(dot(w - s.xy, e) / dot(e, e), 0.0, 1.0))); }
  let trod = 1.0 - smoothstep(0.15, 0.95, d + 0.30 * vnoise(w * 0.31) + 0.12 * vnoise(w * 1.6)); h = mix(h, min(h, 0.40), trod); tone *= mix(vec3f(1.0), vec3f(1.16, 1.05, 0.86), trod); let cloth = 1.0 - smoothstep(3.0, 4.4, length(w)); return Meadow(h * mix(1.0, 0.16, cloth), trod, graze, tone);
}
@compute @workgroup_size(${TILE}, ${TILE}) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) li: vec3u) {
  let T = tiles[wg.x]; let ring = u32(T.z); let cell = G.cell[ring]; let id = T.xy * ${TILE} + vec2i(li.xy); let h = pcg3(vec3u(bitcast<vec2u>(id), ring * 77u + 5u)); let r = vec3f(h & vec3u(0xffffu)) / 65535.0; let r2 = vec3f(h >> vec3u(16u)) / 65535.0;
  let w = (vec2f(id) + r.xy) * cell; let d2 = w - F.camPos.xz; let y = terrainHeight(w, 0.0); let c = vec3f(d2.x, y - F.camPos.y, d2.y); let d = length(c); let R1 = G.rad[ring]; var R0 = 0.0; if (ring == 1u || ring == 2u) { R0 = G.rad[ring - 1u]; }
  if (d > R1 * (0.94 + 0.06 * r2.x) || d < R0 * (0.94 + 0.06 * r2.x)) { return; }
  let q = F.viewProjNJ * vec4f(curve(c + vec3f(0.0, G.a.x * 0.5, 0.0)), 1.0); let m = (cell + G.a.x * 1.4) * 1.8; if (q.w < -m || abs(q.x) > q.w + m * 2.0 || abs(q.y) > q.w + m * 2.6) { return; }
  let L = terrainLevel(w); let li2 = i32(L); let uv = levelUV(w, L); let aux = textureSampleLevel(auxTex, sLinear, uv, li2, 0.0); if (aux.r > 0.47 || aux.g > 0.30 + 0.2 * r2.y) { return; }
  let texel = 2.0 * F.terrainInfo.y * exp2(L) / F.terrainInfo.w; let img = textureSampleLevel(colorTex, sLinear, uv, li2, max(log2(0.35 / texel), 0.0)).rgb; let mx = max(img.r, max(img.g, img.b)); let green = clamp((img.g - max(img.r * 0.96, img.b)) / max(mx, 0.01) * 5.0 + 0.35, 0.0, 1.0);
  if (G.b.z > 0.0 && green < G.b.z * (0.7 + 0.6 * r.z)) { return; } if (luma(img) > select(0.46, 0.30, G.b.z > 0.0) || (G.b.z > 0.0 && img.g < img.r * 0.94)) { return; }
  let n = terrainNormal(w, 0.0); let sl = length(n.xz) / max(n.y, 0.05); if (sl > G.c.z * (0.8 + 0.4 * r2.z)) { return; }
  if (F.snow.z > 0.0 && y > F.snow.x - F.snow.y * r.x) { return; }
  let pn = vnoise(w * 0.35) * 0.6 + vnoise(w * 1.7) * 0.4; if (G.p0 < 0.5 && r2.y > clamp(G.b.x + pn * G.b.y * G.b.x * 1.6, 0.0, 1.0)) { return; } // a farmed meadow has no gaps, only shorter grass

  var ht = G.a.x * (1.0 + G.a.y * (pn * 0.9 + (r.z - 0.5) * 0.8)) * mix(1.0, 0.45, smoothstep(0.35, 0.75, aux.b)); var seed = h.x ^ h.y; var fade = 1.0; var tone = vec3f(1.0); var extra = 0u;
  if (G.p0 > 0.5) { let m = meadow(w); if (ring == 3u && (m.trod > 0.25 || r2.z < m.graze * 0.7)) { return; } ht *= m.h; tone = m.tone; if (ring < 2u) { extra = u32(clamp((0.95 - m.h) * 3.6, 0.0, 2.0) + r2.x); } }
  if (ring == 2u) { fade = 1.0 - smoothstep(0.55, 1.0, d / R1); ht *= 0.35 + 0.65 * fade; }
  if (ring == 3u) { if (r2.x > G.c.x * (0.35 + 0.9 * smoothstep(-0.2, 0.7, vnoise(w * 0.11)))) { return; } fade = 1.0 - smoothstep(0.7, 1.0, d / R1); }
  var push = vec2f(0.0); for (var k = 0u; k < G.hitN; k++) { let a = G.hits[k * 2u]; let v = w - a.xy; let l = length(v); if (l < a.z) { let s = G.hits[k * 2u + 1u].x * smoothstep(a.z, a.z * 0.35, l); push += v / max(l, 0.02) * s; ht *= 1.0 - 0.6 * s; } }
  let col = sqrt(clamp(img * tone * G.c.y, vec3f(0.0), vec3f(1.0))); let g0 = gust(w, F.time); let g1 = gust(w, F.time - F.dt);
  for (var e = 0u; e <= extra; e++) { // short turf gets up to three clumps per cell
    let slot = atomicAdd(&args[ring * 5u + 1u], 1u); if (slot >= CAP[ring]) { return; } var o = vec2f(0.0); if (e > 0u) { let a = r.x * TAU + f32(e) * 2.4; o = vec2f(cos(a), sin(a)) * cell * 0.55; }
    outC[BASE[ring] + slot] = Clump(c + F.camPos + vec3f(o.x, -(n.x * o.x + n.z * o.y) / max(n.y, 0.2), o.y), pack2x16unorm(vec2f(fract(r.x + f32(e) * 0.37), ht * 0.5)), pack4x8unorm(vec4f(col, clamp(green, 0.0, 1.0))), pack4x8snorm(vec4f(n.x, n.z, clamp(push, vec2f(-1.0), vec2f(1.0)))), seed + e * 7919u, fade, g0, g1);
  }
}`;
const CLAMP = /* wgsl */ `
@group(1) @binding(3) var<storage, read_write> args: array<u32>;
@compute @workgroup_size(1) fn main() { let cap = array<u32, 4>(${CAPS.map((c) => c + 'u').join(', ')}); for (var i = 0u; i < 4u; i++) { args[i * 5u + 1u] = min(args[i * 5u + 1u], cap[i]); } }`;

const DRAW = TYPES + /* wgsl */ `
@group(2) @binding(0) var<uniform> G: GrassU;
@group(2) @binding(1) var<storage, read> clumps: array<Clump>;
@group(2) @binding(2) var atlasA: texture_2d_array<f32>;
@group(2) @binding(3) var atlasN: texture_2d_array<f32>;
override SEG: u32 = 3u; override CELL: u32 = 0u;
fn rnd(s: u32, k: u32) -> vec3f { return vec3f(pcg3(vec3u(s, k, 91u)) >> vec3u(8u)) / 16777215.0; }
struct V { @builtin(position) pos: vec4f, @location(0) n: vec3f, @location(1) col: vec4f, @location(2) vel: vec2f, @location(3) uv: vec2f };
fn vv(c: vec4f, p: vec4f) -> vec2f { return (c.xy / max(c.w, 0.05) - p.xy / max(p.w, 0.05)) * vec2f(0.5, -0.5); }
struct B { p: vec3f, tan: vec3f };
fn blade(base: vec3f, up: vec3f, dir: vec2f, h: f32, bend: f32, g: vec2f, t: f32) -> B {
  let q = dir * bend + g; let l = min(length(q), 1.5); let d = q / max(length(q), 1e-4); let s = sin(l * 0.62); let c = cos(l * 0.62); let k = t * t; // bends over without changing length much
  return B(base + up * h * (t * mix(1.0, c, t)) + vec3f(d.x, 0.0, d.y) * h * s * k, normalize(up * mix(1.0, c - s * 0.4, t) + vec3f(d.x, 0.0, d.y) * s * 2.0 * t));
}
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> V {
  let C = clumps[ii]; let VPB = SEG * 2u + 1u; let bi = vi / VPB; let j = vi % VPB; let r = rnd(C.seed, bi); let r2 = rnd(C.seed ^ 0x5bd1u, bi + 40u); let yh = unpack2x16unorm(C.yh); let nn = unpack4x8snorm(C.nrm); let up = vec3f(nn.x, sqrt(max(1.0 - dot(nn.xy, nn.xy), 0.05)), nn.y);
  let cell = G.cell[CELL]; let short_ = 1.0 - smoothstep(0.06, 0.30, yh.y * 2.0); let a = r.x * TAU; let off = vec2f(cos(a), sin(a)) * sqrt(r.y) * cell * 0.82; let base = C.p - F.camPos + vec3f(off.x, -(up.x * off.x + up.z * off.y) / up.y, off.y); let h = yh.y * 2.0 * (0.55 + 0.6 * r.z);
  let ca = yh.x * TAU + (r2.x - 0.5) * 3.6; let dir = vec2f(cos(ca), sin(ca)); let bend = G.a.w * (0.25 + 1.0 * r2.y); let t = f32(j / 2u) / f32(SEG); let grow = normalize(up * 0.4 + vec3f(0.0, 0.6, 0.0)); let push = nn.zw * 1.6; let flex = min(1.0, 0.25 + G.a.x * 2.2);
  let P = blade(base, grow, dir, h, bend, C.g * flex + push, t); let Q = blade(base, grow, dir, h, bend, C.gp * flex + push, t); let dist = length(P.p); let V0 = -P.p / dist;
  let face = normalize(cross(vec3f(dir.x, 0.0, dir.y), up)); let scr = normalize(cross(P.tan, V0)); let side = normalize(mix(face * sign(dot(face, scr) + 1e-4), scr, 0.45)); let wd = max(G.a.z * (1.0 + 1.4 * f32(CELL * CELL) * short_) * (0.7 + 0.6 * r2.z), 0.85 * dist / G.c.w) * (1.0 - pow(t, 2.4)) * mix(0.75, 1.0, min(t * 3.0, 1.0));
  let sg = select(-1.0, 1.0, (j & 1u) == 1u) * select(1.0, 0.0, j == VPB - 1u); let o = side * sg * wd * 0.5; let rel = P.p + o; var v: V; v.pos = relToClip(rel); v.vel = vv(relToClipNJ(rel), prevRelToClip(Q.p + o + F.camDelta));
  var n = normalize(cross(side, P.tan)); n = select(n, -n, dot(n, V0) < 0.0); let far = smoothstep(2.0, 30.0, dist); let sh0 = short_; v.n = normalize(mix(n + side * sg * 0.5, up, mix(mix(0.45, 0.72, sh0), 0.88, far)));
  let cc = unpack4x8unorm(C.col); let base0 = unlin(cc.rgb); let lum = luma(base0);  let straw = mix(vec3f(1.45, 1.12, 0.62), vec3f(1.2, 1.04, 0.68), short_) * lum * mix(1.25, 1.05, short_); let dry = step(1.0 - G.b.w * (0.5 + 0.8 * fract(yh.x * 7.0)), r2.x); let fresh = base0 * mix(vec3f(1.0), vec3f(0.97, 1.05, 0.84), 0.6 * cc.a); let tone = mix(mix(fresh, straw, dry * 0.85), base0, far * 0.6);
  let grad = mix(mix(mix(0.42, 1.38, pow(t, 0.8)), mix(0.86, 1.14, t), short_), 1.0, far * 0.7); v.col = vec4f(tone * grad * (0.82 + 0.36 * r.z), mix(mix(mix(0.30, 0.55, short_), 1.0, pow(t, 0.7)), 0.95, far * 0.6)); v.uv = vec2f(smoothstep(6.0, 28.0, dist), mix(1.0, 0.65, short_) * (1.0 - 0.4 * far)); return v;
}
@fragment fn fs(i: V) -> GBufOut { var s = surfaceDefault(); s.albedo = clamp(i.col.rgb, vec3f(0.0), vec3f(0.8)); s.normal = i.n; s.ao = i.col.w; s.model = SM_FOLIAGE; s.roughness = mix(0.62, 0.97, smoothstep(0.7, 1.0, i.col.w) * i.uv.x); s.custom = clamp(i.col.rgb * vec3f(1.0, 1.1, 0.42) * i.col.w * i.uv.y, vec3f(0.0), vec3f(1.0)); s.velocity = i.vel; return packGBuffer(s); }

// flower and seed-head cards
fn rect(k: u32) -> vec4f { return array<vec4f, 11>(vec4f(0.5, 0.0, 0.625, 0.5), vec4f(0.625, 0.0, 0.75, 0.5), vec4f(0.75, 0.0, 0.875, 0.5), vec4f(0.875, 0.0, 1.0, 0.5), vec4f(0.0, 0.5, 0.25, 0.75), vec4f(0.25, 0.5, 0.5, 0.75), vec4f(0.5, 0.5, 0.75, 0.75), vec4f(0.75, 0.5, 1.0, 0.75), vec4f(0.0, 0.75, 0.25, 1.0), vec4f(0.0, 0.0, 0.25, 0.5), vec4f(0.25, 0.0, 0.5, 0.5))[k]; }
@vertex fn vsCard(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> V {
  let C = clumps[ii]; let r = rnd(C.seed, 3u); let r2 = rnd(C.seed, 9u); let yh = unpack2x16unorm(C.yh); let q = vi / 12u; let hv = array<vec2u, 6>(vec2u(0u, 0u), vec2u(1u, 0u), vec2u(1u, 1u), vec2u(0u, 0u), vec2u(1u, 1u), vec2u(0u, 1u))[vi % 6u]; let seg = (vi % 12u) / 6u; let t = f32(hv.y + seg) * 0.5; let x = f32(hv.x) * 2.0 - 1.0;
  let patchy = vnoise(C.p.xz * 0.07); var k = u32(r.x * 3.99); var h = G.a.x * (1.15 + 0.5 * r.y); var w = h * 0.055; if (r.z > 0.52) { if (patchy > 0.15) { k = 4u + u32(r.x * 1.99); h = 0.10 + 0.07 * r.y; w = h * 0.5; } else { k = 6u + u32(r.x * 2.99); h = 0.13 + 0.10 * r.y; w = h * 0.5; } h = max(h, G.a.x * 0.42); w = max(w, h * 0.32); if (k >= 4u) { h = min(h, 0.24); w = h * 0.5; } } else if (r.z > 0.3) { k = 9u + u32(r.x * 1.99); h = G.a.x * (1.1 + 0.5 * r.y); w = h * 0.25; }
  let a = yh.x * TAU + f32(q) * 1.5708; let sd = vec3f(cos(a), 0.0, sin(a)); let nn = unpack4x8snorm(C.nrm); let up = vec3f(0.0, 1.0, 0.0); let flex = min(1.0, 0.25 + G.a.x * 2.2); let dir = vec2f(cos(r2.x * TAU), sin(r2.x * TAU)); let b0 = C.p - F.camPos - vec3f(0.0, 0.01, 0.0);
  let P = blade(b0, up, dir, h, 0.35 * r2.y, C.g * flex * 1.2 + nn.zw * 1.6, t); let Q = blade(b0, up, dir, h, 0.35 * r2.y, C.gp * flex * 1.2 + nn.zw * 1.6, t); let o = sd * x * w; let rel = P.p + o; var v: V; v.pos = relToClip(rel); v.vel = vv(relToClipNJ(rel), prevRelToClip(Q.p + o + F.camDelta));
  let R = rect(k); v.uv = vec2f(mix(R.x, R.z, f32(hv.x)), mix(R.w, R.y, t)); let ear = k < 4u; /* a seed head without its stem, which is thinner than a pixel beyond a few metres, seems to hover */ v.n = normalize(vec3f(nn.x, 1.0, nn.y) + cross(sd, up) * 0.35) * max(C.k * smoothstep(4.5, 7.0, length(C.p.xz)) /* nothing tall around the landing cloth */ * select(1.0, smoothstep(11.0, 4.0, length(b0)), ear), 0.01); v.col = vec4f(vec3f(0.8 + 0.35 * r2.z) * select(vec3f(1.0), vec3f(0.60, 0.66, 0.58), ear), mix(0.4, 1.0, t)); // the length of n carries the fade
   return v;
}
@fragment fn fsCard(i: V) -> GBufOut { let c = textureSampleBias(atlasA, sLinear, i.uv, 0, -0.7); let q = fwidth(i.uv) * 1024.0; let l = max(0.0, 0.5 * log2(max(dot(q, q) * 0.5, 1e-6))); if (c.a * (1.0 + 0.4 * l) < 0.4 || ign(i.pos.xy) > length(i.n)) { discard; } let n = textureSample(atlasN, sLinear, i.uv, 0); var s = surfaceDefault(); s.albedo = c.rgb * i.col.rgb; s.normal = normalize(i.n); s.ao = i.col.w * n.a; s.model = SM_FOLIAGE; s.roughness = 0.6; s.custom = c.rgb * vec3f(0.8, 0.8, 0.6) * n.b; s.velocity = i.vel; return packGBuffer(s); }
`;

export class Grass {
  look!: GrassLook; enabled = false; tiles = 0; private u!: GPUBuffer; private tileBuf!: GPUBuffer; private out!: GPUBuffer; private args!: GPUBuffer; private tileData = new Int32Array(MAX_TILES * 4); private place!: GPUComputePipeline; private clamp!: GPUComputePipeline; private gP!: GPUBindGroup; private draws: GPURenderPipeline[] = []; private card!: GPURenderPipeline; private gD: GPUBindGroup[] = []; private ibs: GPUBuffer[] = []; private argInit = new Uint32Array(20); private hits: { x: number; z: number; r: number; s: number; t: number }[] = [];
  async init(e: Engine) {
    const look = GRASS[e.site.id]; if (!look || !e.pack) return; this.look = look; const { gpu } = e; const ST = GPUBufferUsage.STORAGE; this.u = buffer(gpu, 'grass u', U.size, GPUBufferUsage.UNIFORM); this.tileBuf = buffer(gpu, 'grass tiles', this.tileData.byteLength, ST); const total = CAPS.reduce((a, b) => a + b); this.out = buffer(gpu, 'grass clumps', total * 48, ST); this.args = buffer(gpu, 'grass args', 80, ST | GPUBufferUsage.INDIRECT);
    const [a, n] = await Promise.all([e.tex.loadArray(['assets/vegetation/meadow_a.webp'], { srgb: true }), e.tex.loadArray(['assets/vegetation/meadow_n.webp'])]); const arr = { dimension: '2d-array' as const };
    const PL = layout(gpu, 'grass place', [{ uniform: 'c' }, { storage: 'c' }, { rwstorage: 'c' }, { rwstorage: 'c' }]); this.gP = group(gpu, 'grass place', PL, [this.u, this.tileBuf, this.out, this.args]); const DL = layout(gpu, 'grass draw', [{ uniform: 'vf' }, { storage: 'v' }, { tex: 'f', dim: '2d-array' }, { tex: 'f', dim: '2d-array' }]);
    let off = 0; for (let i = 0; i < RINGS; i++) { this.gD.push(group(gpu, 'grass ' + i, DL, [this.u, { buffer: this.out, offset: off * 48, size: CAPS[i] * 48 }, a.createView(arr), n.createView(arr)])); off += CAPS[i]; }
    const seg = [3, 2, 1]; seg.forEach((s, i) => { const v = s * 2 + 1, idx: number[] = []; for (let b = 0; b < look.blades[i]; b++) { const o = b * v; for (let j = 0; j < s - 1; j++) { const q = o + j * 2; idx.push(q, q + 1, q + 2, q + 2, q + 1, q + 3); } const q = o + (s - 1) * 2; idx.push(q, q + 1, q + 2); } if (idx.length & 1) idx.push(0); this.argInit[i * 5] = look.blades[i] * (s * 6 - 3); this.ibs.push(buffer(gpu, 'grass idx', new Uint16Array(idx), GPUBufferUsage.INDEX)); }); this.argInit[15] = 24;
    const cp = (l: string, c: string) => computePipeline(gpu, l, [e.layouts.frame, PL], FRAME_WGSL + c); const gp = (o: object) => e.gbufferPipeline({ label: 'grass', code: DRAW, layouts: [DL], cull: 'none', ...o });
    [this.place, this.clamp, this.card, ...this.draws] = (await Promise.all([cp('grass place', PLACE), cp('grass clamp', CLAMP), gp({ vs: 'vsCard', fs: 'fsCard' }), ...seg.map((s, i) => gp({ constants: { SEG: s, CELL: i } }))])) as [GPUComputePipeline, GPUComputePipeline, GPURenderPipeline, ...GPURenderPipeline[]]; this.enabled = true;
  }
  /** push grass outward around a point: footsteps (r 0.3 m), a landing canopy (r 4 m, strength 0.6). Springs back over `secs`. */
  disturb(x: number, z: number, r: number, strength = 1, secs = 6) { this.hits.push({ x, z, r, s: strength, t: secs }); if (this.hits.length > 12) this.hits.shift(); }

  update(e: Engine, planes: Float64Array, dt: number) {
    this.tiles = 0; if (!this.enabled || e.quality.vegetation === 0) return; const L = this.look, c = e.camera.pos, q = [0, 0.6, 1, 1.25][e.quality.vegetation]; const R = L.r.map((v, i) => v * (i < 2 ? Math.sqrt(q) : q)); const g = e.groundAt(c[0], c[2]), agl = c[1] - g;
    this.hits = this.hits.filter((h) => (h.t -= dt) > 0); U.f32.fill(0, U.offset('hits')); this.hits.forEach((h, i) => U.f32.set([h.x, h.z, h.r, 0, h.s * Math.min(1, h.t / 2), 0, 0, 0], U.offset('hits') + i * 8)); const zoom = Math.tan((30 * Math.PI) / 180) / Math.tan(e.camera.fovY / 2);
    U.set('cell', L.cell.map((v) => v / Math.sqrt(q))).set('rad', R).set('a', [L.h, L.hVar, L.w, L.lean]).set('b', [L.cover, L.patch, L.green, L.dry]).set('c', [L.flowers, L.gain, L.slope, (e.renderH * 0.5) / Math.tan(e.camera.fovY / 2)]).set('hitN', this.hits.length); { const p = PATH[e.site.id] ?? []; U.set('p0', p.length ? 1 : 0).set('p1', Math.max(0, p.length - 1)); p.slice(1).forEach((q, i) => U.f32.set([...p[i], ...q], U.offset('path') + i * 4)); } void zoom;
    for (let ring = 0; ring < RINGS; ring++) {
      const r = R[ring]; if (r <= 0 || agl > r + 40) continue; const s = (L.cell[ring] / Math.sqrt(q)) * TILE; const r0 = ring === 1 || ring === 2 ? R[ring - 1] * 0.9 : 0; const n = Math.ceil(r / s); const cx = Math.floor(c[0] / s), cz = Math.floor(c[2] / s); const B = s * 0.71 + L.h * 1.5;
      for (let j = -n; j <= n; j++) for (let i = -n; i <= n; i++) {
        const x = (cx + i + 0.5) * s - c[0], z = (cz + j + 0.5) * s - c[2]; const d = Math.hypot(x, z); if (d - B > r || this.tiles >= MAX_TILES) continue; const y = e.groundAt(x + c[0], z + c[2]) - c[1]; const d3 = Math.hypot(d, y); const pad = B + s * 0.7; if (d3 - pad > r || d3 + pad < r0) continue;
        let ok = true; for (let k = 0; k < 5 && ok; k++) ok = planes[k * 4] * x + planes[k * 4 + 1] * y + planes[k * 4 + 2] * z > -pad; if (!ok) continue; this.tileData.set([cx + i, cz + j, ring, 0], this.tiles++ * 4);
      }
    }
    if (!this.tiles) return; const w = e.gpu.queue; w.writeBuffer(this.u, 0, U.data); w.writeBuffer(this.tileBuf, 0, this.tileData, 0, this.tiles * 4); w.writeBuffer(this.args, 0, this.argInit);
  }
  compute(e: Engine, p: GPUComputePassEncoder) { if (!this.tiles) return; p.setPipeline(this.place); p.setBindGroup(0, e.groups.frame); p.setBindGroup(1, this.gP); p.dispatchWorkgroups(this.tiles); p.setPipeline(this.clamp); p.dispatchWorkgroups(1); }
  gbuffer(p: GPURenderPassEncoder) {
    if (!this.tiles) return; for (let i = 0; i < 3; i++) { p.setPipeline(this.draws[i]); p.setBindGroup(2, this.gD[i]); p.setIndexBuffer(this.ibs[i], 'uint16'); p.drawIndexedIndirect(this.args, i * 20); }
    if (this.look.flowers > 0) { p.setPipeline(this.card); p.setBindGroup(2, this.gD[3]); p.drawIndirect(this.args, 60); }
  }
  destroy() { for (const b of [this.u, this.tileBuf, this.out, this.args, ...this.ibs]) b?.destroy(); }
}

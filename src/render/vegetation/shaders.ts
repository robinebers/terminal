// WGSL for trees and shrubs: culling, meshes, impostors, shadow proxies, impostor baking.

/** same evening-out of sandy photo tones as the terrain shader; sand = TerrainLook.sand / its luminance, w = sandMix */
export const TONE = /* wgsl */ `
fn groundTone(c: vec3f, sand: vec4f) -> vec3f { return mix(c, luma(c) * sand.rgb, sand.w * smoothstep(0.97, 1.12, c.r / max(c.g, 0.001))); }
`;
/** the terrain module's sand colour (normalised) and strength */
export function sandTone(e: { modules: { name: string }[] }): [number, number, number, number] {
  const L = (e.modules.find((m) => m.name === 'terrain') as { look?: { sand?: number[]; sandMix?: number } } | undefined)?.look; if (!L?.sand || !L.sandMix) return [1, 1, 1, 0]; const y = 0.2126 * L.sand[0] + 0.7152 * L.sand[1] + 0.0722 * L.sand[2]; return [L.sand[0] / y, L.sand[1] / y, L.sand[2] / y, L.sandMix];
}
export const FRAMES = 8; // hemi-octahedral views per side
export const CHUNK = 64;

/** instance + species records and the shared maths */
export const COMMON = /* wgsl */ `
struct Tree { p: vec3f, yaw: f32, sy: f32, sx: f32, v: u32, rnd: f32 };
struct Var { tint: vec4f, trans: vec4f, dim: vec4f, lod: vec4f, prof: array<vec4f, 3> }; // tint rgb, snow; trans rgb, wind; dim h, r, season kind, layer + 1 in the 2048 impostor atlas (crowns of small cards); lod hero, mid, end, small-shrub range factor (0 = tree)
const FN = ${FRAMES}.0;
fn rotY(v: vec3f, a: f32) -> vec3f { let c = cos(a); let s = sin(a); return vec3f(c * v.x + s * v.z, v.y, c * v.z - s * v.x); }
fn hemiEnc(d: vec3f) -> vec2f { let q = d / (abs(d.x) + abs(d.y) + abs(d.z)); return vec2f(q.x + q.z, q.x - q.z); }
fn hemiDec(e: vec2f) -> vec3f { let t = vec2f(e.x + e.y, e.x - e.y) * 0.5; return normalize(vec3f(t.x, 1.0 - abs(t.x) - abs(t.y), t.y)); }
/** share of the plants still drawn when one is px pixels tall; survivors grow to keep the cover */
fn thin(px: f32, k: f32) -> f32 { return clamp((px - 2.0) / k, 0.06, 1.0); }
/** shrubs of about 1 m: all of them out to .x metres, none beyond .y; the terrain draws them from there on */
fn shrubKeep(d: f32, f: f32, range: vec2f) -> f32 { return 1.0 - smoothstep(range.x, range.y, d / f); }
fn viewRight(d: vec3f) -> vec3f { return normalize(vec3f(d.z, 0.0, -d.x) + vec3f(1e-5, 0.0, 0.0)); }
fn halfSize(d: vec3f, h: f32, r: f32) -> vec2f { let s = clamp(d.y, 0.0, 1.0); return vec2f(r, 0.5 * h * sqrt(1.0 - s * s) + r * s) * 1.03; }
`;

/** Shadow casters of one static cascade: clip test with the cascade matrix, size test in texels, thinning of crowns that only cover a few texels. */
export const CULL_SHADOW = /* wgsl */ `
struct SU { cam: vec3f, index: u32, texel: f32, radius: f32, count: u32, chunks: u32, base: u32, near: f32, pad0: f32, pad1: f32 };
@group(1) @binding(0) var<uniform> C: SU;
@group(1) @binding(1) var<storage, read> trees: array<Tree>;
@group(1) @binding(2) var<storage, read> vars: array<Var>;
@group(1) @binding(3) var<storage, read> chunkIds: array<u32>;
@group(1) @binding(4) var<storage, read> buckets: array<vec2u>; // offset, capacity: card list per cascade 0-2, then hero and mid per variant (cascade 0)
@group(1) @binding(5) var<storage, read_write> vis: array<u32>;
@group(1) @binding(6) var<storage, read_write> args: array<atomic<u32>>;
fn push(b: u32, i: u32) { let q = buckets[b]; let n = atomicAdd(&args[b * 5u + 1u], 1u); if (n < q.y) { vis[q.x + n] = i; } else { atomicSub(&args[b * 5u + 1u], 1u); } }
@compute @workgroup_size(${CHUNK}) fn main(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) k: u32) {
  let c = w.x + w.y * 256u; if (c >= C.chunks) { return; } let i = chunkIds[C.base + c] * ${CHUNK}u + k; if (i >= C.count) { return; }
  let t = trees[i]; let V = vars[t.v]; let h = V.dim.x * t.sy; let r = V.dim.y * t.sx; let size = min(max(h, 2.0 * r), 2.6 * r + 0.35 * h); if (size < select(2.0, 2.6, C.index == 2u) * C.texel) { return; }
  let o = t.p - F.camPos + vec3f(0.0, 0.5 * h, 0.0); let p = (F.staticShadow[C.index] * vec4f(o, 1.0)).xyz; let m = 1.0 + (0.5 * h + r) / C.radius; if (abs(p.x) > m || abs(p.y) > m || p.z < 0.0 || p.z > 1.0) { return; }
  if (C.index > 0u) { let px = 2.0 * r / C.texel; if (t.rnd > clamp(px / select(13.0, 38.0, C.index == 1u), 0.15, 1.0)) { return; } push(C.index, i); return; }
  let d = length(o); if (d > 60.0 + 90.0 * h) { return; } if (d < C.near + 1.2 * h) { push(3u + t.v * 2u, i); } else if (d < 22.0 + 2.4 * h) { push(4u + t.v * 2u, i); } else { push(0u, i); }
}`;

const BIND = /* wgsl */ `
struct VU { lodScale: f32, end: f32, thinK: f32, pxPerM: f32, shrub: vec2f, pad: vec2f };
@group(2) @binding(0) var<storage, read> trees: array<Tree>;
@group(2) @binding(1) var<storage, read> vars: array<Var>;
@group(2) @binding(2) var leafA: texture_2d_array<f32>;
@group(2) @binding(3) var leafN: texture_2d_array<f32>;
@group(2) @binding(4) var impA: texture_2d_array<f32>;
@group(2) @binding(5) var impN: texture_2d_array<f32>;
@group(2) @binding(6) var<uniform> VUn: VU;
@group(2) @binding(7) var impHA: texture_2d_array<f32>;
@group(2) @binding(8) var impHN: texture_2d_array<f32>;
fn sampleA(uv: vec2f, v: u32, hi: f32, lod: f32) -> vec4f { if (hi > 0.5) { return textureSampleLevel(impHA, sLinear, uv, u32(hi) - 1u, lod); } return textureSampleLevel(impA, sLinear, uv, v, lod); }
fn sampleN(uv: vec2f, v: u32, hi: f32, lod: f32) -> vec4f { if (hi > 0.5) { return textureSampleLevel(impHN, sLinear, uv, u32(hi) - 1u, lod); } return textureSampleLevel(impN, sLinear, uv, v, lod); }
@group(3) @binding(0) var<storage, read> vis: array<u32>;
struct VIn { @builtin(instance_index) ii: u32, @location(0) p: vec4f, @location(1) n: vec4f, @location(2) uv: vec2f, @location(3) m: vec4f, @location(4) layer: u32 };
/** wind: whole-plant sway plus branch and leaf flutter. Returns a world-space offset. */
fn sway(base: vec3f, lp: vec3f, H: f32, flex: f32, phase: f32, leaf: f32, amt: f32, t: f32) -> vec3f {
  let sp = length(F.wind.xz) + 0.4; let wd = normalize(F.wind.xz + vec2f(1e-4, 0.0)); let ph = dot(base.xz, vec2f(0.071, 0.053)); let g = 0.6 + 0.4 * sin(t * 0.37 + ph * 0.6) + 0.25 * sin(t * 0.91 + ph * 2.3);
  let y = clamp(lp.y / H, 0.0, 1.2); let a = H * 0.0022 * sp * amt * y * y * (g + 0.6 * sin(t * (5.2 / sqrt(H + 1.0)) + ph * 9.0)); let b = min(H, 9.0) * 0.0036 * sp * amt * flex * leaf;
  let f1 = sin(t * 2.3 + phase * 17.0 + ph * 5.0); let f2 = sin(t * 5.9 + phase * 41.0 + lp.x * 3.0); return vec3f(wd.x * a, 0.0, wd.y * a) + vec3f(f1 * 0.6 + f2 * 0.2, f1 * 0.5 + f2 * 0.45, f2 * 0.4 - f1 * 0.4) * b * g;
}
`;

export const MESH = BIND + /* wgsl */ `
override LOD: u32 = 0u;
struct V { @builtin(position) pos: vec4f, @location(0) n: vec3f, @location(1) uv: vec2f, @location(2) rel: vec3f, @location(3) vel: vec2f, @location(4) m: vec4f, @location(5) @interpolate(flat) id: vec3u, @location(6) @interpolate(flat) fade: vec3f, @location(7) @interpolate(flat) sea: vec3f };
fn place(i: VIn, t: Tree, W: Var, tm: f32) -> vec3f { let s = vec3f(t.sx, t.sy, t.sx); let lp = i.p.xyz * s; let H = W.dim.x * t.sy; return rotY(lp, t.yaw) + sway(t.p, lp, H, i.m.y, i.p.w, max(i.n.w, 0.0), W.trans.w, tm); }
@vertex fn vs(i: VIn) -> V {
  let id = vis[i.ii]; let t = trees[id]; let W = vars[t.v]; let o0 = t.p - F.camPos; let a = place(i, t, W, F.time); let rel = o0 + a; var o: V; o.pos = relToClip(rel); o.vel = vertexVelocity(relToClipNJ(rel), prevRelToClip(o0 + place(i, t, W, F.time - F.dt) + F.camDelta)); o.rel = curve(rel);
  o.n = rotY(i.n.xyz / vec3f(t.sx, t.sy, t.sx), t.yaw); o.sea = season(W.dim.z, t.p, t.rnd, crownDrift(i.p.xyz, t.rnd) + (i.m.w - 0.5) * 0.12); o.uv = i.uv; o.m = i.m; o.id = vec3u(t.v, i.layer, select(0u, 1u, i.n.w > 0.0)); let H = W.dim.x * t.sy; let d = length(o0 + vec3f(0.0, H * 0.5, 0.0)); let e = select(W.lod.x, W.lod.y, LOD == 1u) * VUn.lodScale * t.sy; let s = W.lod.x * VUn.lodScale * t.sy;
  o.fade = vec3f(smoothstep(0.86 * e, 0.99 * e, d), select(1.0, smoothstep(0.86 * s, 0.99 * s, d), LOD == 1u), t.rnd); return o;
}
/** xyz colour, w alpha minus threshold. Small cards keep their real coverage: once leaves are below a pixel the threshold is noise that TAA resolves */
fn coverage(uv: vec2f, layer: u32, hi: bool, noise: f32) -> vec4f { let c = textureSampleBias(leafA, sRepeat, uv, layer, select(-0.4, -1.1, hi)); let q = fwidth(uv) * 1024.0; let l = max(0.0, 0.5 * log2(max(dot(q, q) * 0.5, 1e-6))); if (hi) { return vec4f(c.rgb, c.a - mix(0.42, 0.06 + 0.80 * noise, smoothstep(0.8, 2.6, l))); } return vec4f(c.rgb, c.a * (1.0 + l * 0.14) - 0.42); }
@fragment fn fs(i: V) -> GBufOut {
  let W = vars[i.id.x]; let leaf = i.id.z == 1u; let hi = W.dim.w > 0.5; let nz = ign(i.pos.xy); let c = coverage(i.uv, i.id.y, hi, blueNoise(i.pos.xy + 37.0).y); if ((leaf && c.a < 0.0) || nz < i.fade.x || nz > i.fade.y + 0.001) { discard; }
  if (leaf && i.m.z > 0.25) { let g = cross(dpdx(i.rel), dpdy(i.rel)); let face = abs(dot(g, i.rel)) / max(length(g) * length(i.rel), 1e-9); if (face < 0.06 + 0.24 * nz) { discard; } } // cards seen edge-on would show as streaks
  let nt = textureSample(leafN, sRepeat, i.uv, i.id.y); let xy = (nt.xy * 2.0 - 1.0) * select(1.0, 0.75, leaf); let n0 = normalize(i.n); let n = perturbNormal(n0, i.rel, i.uv, normalize(vec3f(xy.x, -xy.y, 0.9)));
  var s = surfaceDefault(); var ao = i.m.x * nt.a; if (hi && leaf) { ao = mix(0.46, 1.0, ao); } let v = (i.m.w - 0.5) * 0.55 + (i.fade.z - 0.5) * 0.34; let hh = (fract(i.fade.z * 7.31) - 0.5) + select(0.0, (fract(i.m.w * 9.7) - 0.5) * 1.1, hi); let hue = vec3f(1.0 + hh * 0.22, 1.0, 1.0 - hh * 0.16);
  s.normal = n; s.ao = ao; s.velocity = i.vel;
  if (leaf) { let a = min(c.rgb * mix(vec3f(1.0), W.tint.rgb * i.sea, smoothstep(0.1, 0.5, nt.b)) * hue * (1.0 + v), vec3f(0.7)); s.albedo = a * mix(0.66, 1.0, ao); s.model = SM_FOLIAGE; s.roughness = 0.8; s.custom = mix(W.trans.rgb * min(luma(a) * 2.7, 0.6), a * vec3f(1.15, 1.25, 0.45), max(min(W.dim.z, 1.0), select(0.0, 0.35, hi))) * nt.b * i.m.z * mix(0.35, 1.0, ao); } else { s.albedo = c.rgb * mix(0.6, 1.0, ao); s.roughness = 0.9; }
  snowOn(&s, i.rel, W.tint.a * select(0.4, 1.0, leaf)); return packGBuffer(s);
}
`;

export const SNOW = /* wgsl */ `
/** Early October: colour factor on the fresh-green leaf. kind 1 = valley broadleaf (mostly green, some gold, few orange), 2 = larch (turns from 1,400 m up). */
fn crownDrift(l: vec3f, rnd: f32) -> f32 { return 0.13 * sin(l.x * 0.9 + rnd * 40.0) * sin(l.y * 0.75 + rnd * 23.0) + 0.07 * sin(l.z * 1.7 + l.y * 1.1 + rnd * 11.0); }
fn season(kind: f32, p: vec3f, rnd: f32, drift: f32) -> vec3f {
  if (kind < 0.5) { return vec3f(1.0); }
  let a = fract(rnd * 13.17); let b = fract(rnd * 5.93); let grove = vnoise(p.xz * 0.013) * 0.10; let tone = 0.80 + 0.42 * b; var c = vec3f(1.0);
  if (kind < 1.5) {
    let s = a + grove + drift + clamp((p.y - 850.0) / 700.0, 0.0, 1.0) * 0.17;
    c = mix(vec3f(0.74, 0.84, 0.82), vec3f(1.12, 1.06, 0.85), smoothstep(0.0, 0.42, s)); c = mix(c, vec3f(1.80, 1.36, 0.85), smoothstep(0.46, 0.82, s)); c = mix(c, vec3f(3.0, 1.62, 0.85), smoothstep(0.85, 0.97, s)); c = mix(c, vec3f(2.7, 1.0, 0.75), smoothstep(1.0, 1.06, s));
  } else {
    let s = a * 0.75 + grove + drift * 0.5 + smoothstep(1350.0, 2000.0, p.y) * 0.62; c = mix(vec3f(0.95, 0.98, 0.9), vec3f(1.9, 1.45, 0.8), smoothstep(0.55, 0.85, s)); c = mix(c, vec3f(4.2, 1.95, 0.7), smoothstep(0.92, 1.18, s));
  }
  return c * tone;
}
/** screen velocity per vertex: small triangles do not need the exact per-pixel divide */
fn vertexVelocity(c: vec4f, p: vec4f) -> vec2f { return (c.xy / max(c.w, 0.05) - p.xy / max(p.w, 0.05)) * vec2f(0.5, -0.5); }
fn snowOn(s: ptr<function, Surface>, crel: vec3f, k: f32) {
  if (F.snow.z <= 0.0 || k <= 0.0) { return; } let w = F.camPos + uncurve(crel); let l = smoothstep(-1.0, 1.0, (w.y - F.snow.x + vnoise(w.xz * 0.011) * F.snow.y * 0.6) / F.snow.y); if (l <= 0.0) { return; }
  let up = smoothstep(0.20, 0.95, (*s).normal.y + 0.25 * vnoise(w.xz * 2.3 + w.y * 1.7)); let c = clamp(l * F.snow.z * k * up * (0.15 + 0.75 * (*s).ao * (*s).ao), 0.0, 0.55);
  (*s).albedo = mix((*s).albedo, vec3f(0.84, 0.87, 0.91), c); (*s).custom = mix((*s).custom, vec3f(0.3), c * 0.6); // a dusting: the needles still show
}
`;

/** (impostor translucency is damped: cards do not shadow themselves, and a whole crown passes less light than one leaf) picks one of the four nearest baked views per pixel (temporal AA blends them) and corrects it with the baked depth */
const IMP_FN = /* wgsl */ `
struct Hit { uv: vec2f, ok: bool };
fn frameHit(P: vec3f, dir: vec3f, cell: vec2f, layer: u32, hi: f32, h: f32, r: f32, lod: f32) -> Hit {
  let fd = hemiDec(cell / (FN - 1.0) * 2.0 - 1.0); let fr = viewRight(fd); let fu = cross(fd, fr); let hs = halfSize(fd, h, r); let dn = max(dot(dir, fd), 0.3); let R = 0.5 * h + r; var q = P - dir * (dot(P, fd) / dn);
  let a0 = clamp(vec2f(dot(q, fr), -dot(q, fu)) / hs * 0.5 + 0.5, vec2f(0.02), vec2f(0.98)); var z = 0.0; if (lod < 1.6) { z = (sampleN((cell + a0) / FN, layer, hi, lod).a * 2.0 - 1.0) * R; } q = P + dir * ((z - dot(P, fd)) / dn);
  let a = vec2f(dot(q, fr), -dot(q, fu)) / hs * 0.5 + 0.5; let pad = 0.6 * exp2(lod) / select(128.0, 256.0, hi > 0.5); return Hit((cell + clamp(a, vec2f(pad), vec2f(1.0 - pad))) / FN, all(a > vec2f(-0.01)) && all(a < vec2f(1.01)));
}
fn quad(vi: u32) -> vec2f { return array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0))[vi]; }
`;

export const IMPOSTOR = BIND + IMP_FN + /* wgsl */ `
struct V { @builtin(position) pos: vec4f, @location(0) P: vec3f, @location(1) rel: vec3f, @location(2) @interpolate(flat) k: vec3u }; // k: tree, view direction, fades + random + lod
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> V {
  let id = vis[ii]; let t = trees[id]; let W = vars[t.v]; let s = vec3f(t.sx, t.sy, t.sx); let H = W.dim.x; let ctr = t.p - F.camPos + vec3f(0.0, 0.5 * H * t.sy, 0.0); let dist = length(ctr);
  var d = normalize(rotY(-ctr, -t.yaw) / s); d = normalize(vec3f(d.x, max(d.y, 0.0), d.z)); let r = viewRight(d); let u = cross(d, r); let hs = halfSize(d, H, W.dim.y); let c = vec2f(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0; let P = r * c.x * hs.x + u * c.y * hs.y;
  let px = max(H * t.sy, W.dim.y * t.sx * 2.0) * VUn.pxPerM / dist; let small = W.lod.w > 0.0; let keep = select(thin(px, VUn.thinK), shrubKeep(dist, max(W.lod.w, 0.01), VUn.shrub), small); let grow = select(1.0 / sqrt(max(keep, 0.45)), 1.0, small); let far = select(min(W.lod.z, VUn.end), VUn.shrub.y * W.lod.w * 1.5, small);
  var w = ctr + rotY(P * s, t.yaw) * grow; w *= 1.0 - min(W.dim.y * t.sx * 0.6 / dist, 0.3); var o: V; o.pos = relToClip(w); o.rel = w; o.P = P; if (t.rnd > keep || dist > far || dist < 0.86 * W.lod.y * VUn.lodScale * t.sy) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); }
  let m = W.lod.y * VUn.lodScale * t.sy; let end = far; o.k = vec3u(id, pack2x16snorm(octEncode(d.xzy)), pack4x8unorm(vec4f(smoothstep(0.86 * m, 0.99 * m, dist), smoothstep(0.68 * end, 0.99 * end, dist) + smoothstep(keep * 0.8, keep, t.rnd) * step(keep, 0.999), t.rnd, clamp(log2(select(128.0, 256.0, W.dim.w > 0.5) / max(2.0 * hs.y * t.sy * VUn.pxPerM / dist, 1.0)) - 0.35, 0.0, 4.0) * 0.25))); return o;
}
struct ImpOut { @location(0) a: vec4f, @location(1) b: vec4f, @location(2) c: vec4f, @location(3) v: vec2f, @builtin(frag_depth) z: f32 };
@fragment fn fs(i: V) -> ImpOut {
  var f = unpack4x8unorm(i.k.z); let nz = ign(i.pos.xy); if (nz > f.x + 0.001 || nz < f.y) { discard; } f.w *= 4.0; let dir = octDecode(unpack2x16snorm(i.k.y)).xzy; let bn = blueNoise(i.pos.xy);
  let t = trees[i.k.x]; let W = vars[t.v]; let cell = clamp(floor((hemiEnc(dir) * 0.5 + 0.5) * (FN - 1.0) + bn.xy), vec2f(0.0), vec2f(FN - 1.0)); let h = frameHit(i.P, dir, cell, t.v, W.dim.w, W.dim.x, W.dim.y, f.w); let a = sampleA(h.uv, t.v, W.dim.w, f.w); let hi = W.dim.w > 0.5; let th = select(mix(0.5, 0.12 + 0.62 * bn.z, clamp(f.w * 0.5, 0.0, 1.0)), 0.10 + 0.72 * bn.z, hi); if (!h.ok || a.a < th) { discard; }
  let q = sampleN(h.uv, t.v, W.dim.w, f.w); var s = surfaceDefault(); let hue = fract(f.z * 7.31) - 0.5; let c = a.rgb * vec3f(1.0 + hue * 0.22, 1.0, 1.0 - hue * 0.16) * (1.0 + (f.z - 0.5) * 0.34) * mix(vec3f(1.0), season(W.dim.z, t.p, t.rnd, crownDrift(i.P, t.rnd)), smoothstep(0.44, 0.52, q.b)); let leaf = smoothstep(0.44, 0.52, q.b); var ao = mix(q.b / 0.45, clamp(q.b * 2.0 - 1.0, 0.0, 1.0), leaf); if (hi) { ao = mix(0.46, 1.0, ao); }
  s.normal = rotY(octDecode(q.xy * 2.0 - 1.0).xzy, t.yaw); s.ao = ao; s.albedo = min(c, vec3f(0.7)) * mix(0.66, 1.0, ao); s.model = SM_FOLIAGE; s.roughness = 0.85; s.custom = mix(W.trans.rgb * min(luma(a.rgb) * 2.5, 0.6) * 0.38, min(c, vec3f(0.7)) * select(vec3f(0.62, 0.68, 0.24), vec3f(0.95, 1.0, 0.36), hi), max(min(W.dim.z, 1.0), select(0.0, 0.35, hi))) * leaf * mix(0.35, 1.0, ao); s.velocity = velocityUV(relToClipNJ(i.rel), prevRelToClip(i.rel + F.camDelta)); snowOn(&s, curve(i.rel), W.tint.a);
  let R = 0.5 * W.dim.x * t.sy + W.dim.y * t.sx; let vd = F.near / i.pos.z; let off = (q.a * 2.0 - 1.0) * R - W.dim.y * t.sx * 0.6; let g = packGBuffer(s); return ImpOut(g.a, g.b, g.c, g.v, F.near / max(vd - off * 0.9, vd * 0.6));
}
`;

/** the same without depth output, for everything farther away */
export const IMPOSTOR_FAR = IMPOSTOR.replace('@fragment fn fs(i: V) -> ImpOut {', '@fragment fn fs(i: V) -> GBufOut {').replace(/  let R = 0\.5 \* W\.dim\.x \* t\.sy \+[^\n]*\n/, '  return packGBuffer(s);\n');

export const SHADOW_MESH = BIND + /* wgsl */ `
struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) l: vec2u };
@vertex fn vs(i: VIn) -> V { let t = trees[vis[i.ii]]; return V(relToShadow(t.p - F.camPos + rotY(i.p.xyz * vec3f(t.sx, t.sy, t.sx), t.yaw)), i.uv, vec2u(i.layer, select(0u, 1u, i.n.w > 0.0))); }
@fragment fn fs(i: V) { if (i.l.y == 1u && textureSample(leafA, sRepeat, i.uv, i.l.x).a < 0.32) { discard; } }
`;
/** one card per plant, facing the sun, cut out by the baked view nearest to the sun direction */
export const SHADOW_CARD = BIND + IMP_FN + /* wgsl */ `
struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) l: vec2f };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> V {
  let t = trees[vis[ii]]; let W = vars[t.v]; let s = vec3f(t.sx, t.sy, t.sx); let d0 = normalize(rotY(F.sunDir, -t.yaw)); let cell = floor((hemiEnc(d0) * 0.5 + 0.5) * (FN - 1.0) + 0.5); let fd = hemiDec(cell / (FN - 1.0) * 2.0 - 1.0);
  let r = viewRight(d0); let u = cross(d0, r); let hs = halfSize(d0, W.dim.x, W.dim.y); let c = vec2f(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0; let grow = 1.0 / sqrt(clamp(2.0 * W.dim.y * t.sx / S.info.x / select(13.0, 38.0, S.info.x < 1.0), 0.15, 1.0)); let rel = t.p - F.camPos + vec3f(0.0, 0.5 * W.dim.x * t.sy, 0.0) + rotY((r * c.x * hs.x * select(1.0, grow, S.info.x > 0.3) + u * c.y * hs.y) * s, t.yaw) - F.sunDir * W.dim.y * t.sx * 0.55;
  return V(relToShadow(rel), (cell + vec2f(c.x, -c.y) * 0.49 + 0.5) / FN, vec2f(f32(t.v), clamp(log2(S.info.x * select(128.0, 256.0, W.dim.w > 0.5) / (2.0 * hs.y * t.sy)), 0.0, 4.0)));
}
@fragment fn fs(i: V) { if (sampleA(i.uv, u32(i.l.x + 0.5), vars[u32(i.l.x + 0.5)].dim.w, i.l.y).a < 0.34) { discard; } }
`;

/** Distant casters: an opaque strip with the outline of the species (radius at 12 heights), turned to the sun. No alpha test, so no fragment work. */
export const SHADOW_SOLID = BIND + /* wgsl */ `
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let id = vis[ii]; let t = trees[id]; let W = vars[t.v]; var i = vi >> 1u; if (S.info.x > 1.0) { i = (i * 11u + 1u) / 3u; } else if (S.info.x > 0.3) { i = (i * 11u + 2u) / 5u; } let sd = f32(vi & 1u) * 2.0 - 1.0; let f = f32(i) / 11.0; let L = F.sunDir; let r = normalize(vec3f(L.z, 0.0, -L.x) + vec3f(1e-5, 0.0, 0.0)); let u = cross(L, r);
  let rad = W.prof[i >> 2u][i & 3u] * t.sx; let rag = 0.86 + 0.34 * fract(sin(f32(id % 4096u) * 12.9898 + f32(vi) * 78.233) * 43758.5453); let thinned = clamp(2.0 * W.dim.y * t.sx / S.info.x / select(13.0, 38.0, S.info.x < 1.0), 0.15, 1.0); let grow = select(1.0 / sqrt(thinned), 1.0, S.info.x < 0.3);
  let h = W.dim.x * t.sy; let p = vec3f(0.0, f * h, 0.0) + r * sd * rad * rag * grow + u * rad * L.y * (f * 2.0 - 1.0) * 0.8 - L * W.dim.y * t.sx * 0.35; return relToShadow(t.p - F.camPos + p);
}`;

export const BAKE = /* wgsl */ `
override HI: bool = false;
struct Fr { r: vec4f, u: vec4f, d: vec4f, tint: vec4f }; // r.w hx, u.w hy, d.w R, tint.w cy
@group(0) @binding(0) var<storage, read> fr: array<Fr>;
@group(0) @binding(1) var leafA: texture_2d_array<f32>;
@group(0) @binding(2) var leafN: texture_2d_array<f32>;
@group(0) @binding(3) var samp: sampler;
struct VIn { @builtin(instance_index) ii: u32, @location(0) p: vec4f, @location(1) n: vec4f, @location(2) uv: vec2f, @location(3) m: vec4f, @location(4) layer: u32 };
struct V { @builtin(position) pos: vec4f, @location(0) n: vec3f, @location(1) uv: vec2f, @location(2) z: f32, @location(3) m: vec4f, @location(4) @interpolate(flat) l: vec3u };
@vertex fn vs(i: VIn) -> V { let f = fr[i.ii]; let p = i.p.xyz - vec3f(0.0, f.tint.w, 0.0); let z = dot(p, f.d.xyz) / f.d.w; return V(vec4f(dot(p, f.r.xyz) / f.r.w, dot(p, f.u.xyz) / f.u.w, 0.5 + z * 0.49, 1.0), i.n.xyz, i.uv, z, i.m, vec3u(i.layer, select(0u, 1u, i.n.w > 0.0), i.ii)); }
fn oct(nIn: vec3f) -> vec2f { let n = nIn / (abs(nIn.x) + abs(nIn.y) + abs(nIn.z)); return select((1.0 - abs(n.yx)) * select(vec2f(-1.0), vec2f(1.0), n.xy >= vec2f(0.0)), n.xy, n.z >= 0.0); }
struct O { @location(0) a: vec4f, @location(1) n: vec4f };
@fragment fn fs(i: V) -> O {
  let c = textureSample(leafA, samp, i.uv, i.l.x); let q = textureSample(leafN, samp, i.uv, i.l.x); let leaf = i.l.y == 1u; let g = fwidth(i.uv) * 1024.0; let l = max(0.0, 0.5 * log2(max(dot(g, g) * 0.5, 1e-6))); let nz = fract(52.9829189 * fract(dot(floor(i.pos.xy) + f32(i.l.z % 7u) * 5.6, vec2f(0.06711056, 0.00583715)))); if (leaf && select(c.a * (1.0 + 0.14 * l) < 0.42, c.a < mix(0.42, 0.06 + 0.80 * nz, smoothstep(0.8, 2.6, l)), HI)) { discard; }
  let k = select(vec3f(1.0), mix(vec3f(1.0), fr[i.l.z].tint.rgb, smoothstep(0.1, 0.5, q.b)) * (1.0 + (i.m.w - 0.5) * 0.55) * select(vec3f(1.0), vec3f(1.0 + (fract(i.m.w * 9.7) - 0.5) * 0.24, 1.0, 1.0 - (fract(i.m.w * 9.7) - 0.5) * 0.18), HI), leaf); let xy = q.xy * 2.0 - 1.0; let F0 = fr[i.l.z]; let n = normalize(normalize(i.n) + (F0.r.xyz * xy.x + F0.u.xyz * xy.y) * 0.45);
  return O(vec4f(clamp(c.rgb * k, vec3f(0.0), vec3f(1.0)), 1.0), vec4f(oct(n.xzy) * 0.5 + 0.5, select(0.45 * i.m.x * q.a, 0.5 + 0.5 * i.m.x * q.a, leaf), i.z * 0.5 + 0.5));
}`;
/** 2x2 coverage-weighted reduction; empty texels take the colour of the nearest covered one */
export const REDUCE = /* wgsl */ `
@group(0) @binding(0) var ta: texture_2d<f32>;
@group(0) @binding(1) var tn: texture_2d<f32>;
struct O { @location(0) a: vec4f, @location(1) n: vec4f };
fn box(p: vec2i) -> array<vec4f, 2> { var a = vec4f(0.0); var n = vec4f(0.0); for (var k = 0; k < 4; k++) { let q = p + vec2i(k & 1, k >> 1); let c = textureLoad(ta, q, 0); a += vec4f(c.rgb * c.a, c.a); n += textureLoad(tn, q, 0) * c.a; } return array<vec4f, 2>(a, n); }
@fragment fn fs(i: FsOut) -> O {
  let p = vec2i(i.pos.xy) * 2; let b = box(p); if (b[0].a > 0.0) { return O(vec4f(b[0].rgb / b[0].a, b[0].a * 0.25), b[1] / b[0].a); }
  let cw = vec2i(textureDimensions(ta)) / 8; let cell = p / cw; for (var r = 1; r < 24; r = r + 1 + r / 3) { var a = vec4f(0.0); var n = vec4f(0.0); for (var k = 0; k < 8; k++) { let g = f32(k) * 0.7854; let q = p + vec2i(round(vec2f(cos(g), sin(g)) * f32(r) * 2.0)); if (any(q < cell * cw) || any(q > cell * cw + cw - 2)) { continue; } let c = box(q); a += c[0]; n += c[1]; } if (a.a > 0.0) { return O(vec4f(a.rgb / a.a, 0.0), n / a.a); } }
  return O(vec4f(0.10, 0.12, 0.06, 0.0), vec4f(0.5, 0.5, 0.7, 0.5));
}`;

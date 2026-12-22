// The people: player + companions. Skinned, dressed, animated from SimState alone.
//   const cast = new Cast(() => sim.state); e.add(cast);
//   cast.firstPerson = true;                       hides the player's head and headgear, uses the high-detail gloves
//   cast.getAttach('riserL')                       world position of a socket: riserL/R ringL/R hipL/R handL/R pcHandle packTop packMain cutaway reserve altimeter eyes mouth camLens soleL/R
//   cast.animators[0].hints.altiCheck = 1          art direction, see AnimHints
import type { Engine, EngineModule, FrameInfo, ShadowView } from '../../engine/engine.ts';
import { buffer, group, layout, texture } from '../../engine/gpu.ts';
import { quat, v3 } from '../../engine/math.ts';
import type { Quat, V3 } from '../../engine/math.ts';
import { loadJSON } from '../../engine/textures.ts';
import type { PlayerState, SimState } from '../../sim/types.ts';
import { CastAnimator } from './anim.ts';
import { exposure } from '../../sim/geometry.ts';
import { holds, layoutOf } from './contact.ts';
import type { Anchors, Holds } from './contact.ts';
import { Dial } from './dial.ts';
import { Skeleton } from './skeleton.ts';
import type { CastJson } from './skeleton.ts';
import MAT from './materials.json';

export type Colorway = keyof typeof MAT.colorways;
export interface Loadout { build: 'm' | 'f'; helmet: 'full' | 'open'; camera?: boolean; oxygen?: boolean; scarf?: boolean; colorway: Colorway }
export const DEFAULT_CAST: Loadout[] = [
  { build: 'm', helmet: 'full', colorway: 'ember' },
  { build: 'm', helmet: 'open', camera: true, colorway: 'fjord' },
  { build: 'f', helmet: 'open', colorway: 'glacier' },
  { build: 'm', helmet: 'full', colorway: 'juniper' },
];

/** Late light on sand: two of the four dress for it. */
export const DESERT_CAST: Loadout[] = [DEFAULT_CAST[0], DEFAULT_CAST[1], { build: 'f', helmet: 'open', colorway: 'dune', scarf: true }, { build: 'm', helmet: 'full', colorway: 'khamsin', scarf: true }];
const ALIAS: Record<string, string> = { riser_l: 'riserL', riser_r: 'riserR', hand_l: 'handL', hand_r: 'handR', pilotchute_handle: 'pcHandle', container: 'packTop' };
const DIR = 'assets/cast/'; const J_MAX = 72, PEOPLE = 4;
const PSZ = 200; // floats per person record
const COMMON = /* wgsl */ `
struct Bone { r0: vec4f, r1: vec4f, r2: vec4f };                       // rows of a camera-relative 3x4
struct Mat { color: vec4f, a: vec4f, b: vec4f, c: vec4f };            // color rgb + palette slot (-1 = rgb) | detail layer, tile m, bump, roughness | metallic, sheen, coat, map id | alpha, sss, 0, 0
// Person: face holds the 8 morph weights. flex: elbow right and left, knee right and left. flex2: hip right and left, waist, first morph record.
// fold: rest position and axis of elbow, knee, hip and waist on the right side.
struct Person { pal: array<vec4f, 32>, wind: vec4f, misc: vec4f, pwind: vec4f, face: array<vec4f, 2>, flex: vec4f, flex2: vec4f, pad: vec4f, fold: array<vec4f, 8>, lampA: vec4f, lampB: vec4f }; // lamps: direction to the two nearest red lamps, strength
@group(2) @binding(0) var<storage, read> bones: array<Bone>;         // [person][cur, prev][joint]
@group(2) @binding(1) var<storage, read> people: array<Person>;
@group(2) @binding(2) var<storage, read> mats: array<Mat>;
@group(2) @binding(3) var<storage, read> morphs: array<vec2u>;          // [record][8] snorm16x4: delta, mask
struct VIn { @location(0) p: vec3f, @location(1) n: vec4f, @location(2) t: vec4f, @location(3) uv: vec2f, @location(4) j: vec4u, @location(5) w: vec4f, @location(6) c: vec4f, @builtin(instance_index) who: u32 };
fn skinM(who: u32, prev: u32, j: vec4u, w: vec4f) -> mat3x4f {
  let o = (who * 2u + prev) * ${J_MAX}u; let a = bones[o + j.x]; let b = bones[o + j.y]; let c = bones[o + j.z]; let d = bones[o + j.w];
  return mat3x4f(a.r0 * w.x + b.r0 * w.y + c.r0 * w.z + d.r0 * w.w, a.r1 * w.x + b.r1 * w.y + c.r1 * w.z + d.r1 * w.w, a.r2 * w.x + b.r2 * w.y + c.r2 * w.z + d.r2 * w.w);
}
// ripples that run downstream over loose cloth; returns displacement along the normal and its gradient in rest space
fn ripple(p: vec3f, t: f32, k: f32, seed: f32) -> vec4f {
  let k1 = vec3f(38.0, 61.0, 29.0); let k2 = vec3f(-57.0, 88.0, 41.0); let k3 = vec3f(23.0, -34.0, 71.0); let gust = 0.72 + 0.28 * sin(t * 5.3 + p.y * 7.0 + seed);
  let a1 = dot(p, k1) + t * 58.0 + seed; let a2 = dot(p, k2) + t * 83.0 + 1.7; let a3 = dot(p, k3) - t * 41.0 + 4.1; let s = k * gust;
  return vec4f((k1 * cos(a1) * 0.5 + k2 * cos(a2) * 0.28 + k3 * cos(a3) * 0.42) * s, (sin(a1) * 0.5 + sin(a2) * 0.28 + sin(a3) * 0.42) * s);
}
struct Skinned { rel: vec3f, n: vec3f, t: vec3f };
fn deform(i: VIn, prev: u32) -> Skinned {
  let P = people[i.who]; let m = skinM(i.who, prev, i.j, i.w); var p = i.p; var n = normalize(i.n.xyz); let wd = select(P.wind, P.pwind, prev == 1u); let id = u32(i.c.b * 255.0 + 0.5); var loose = i.c.g;
  if (id == 28u || id == 30u) {
    loose = 0.0; let k = u32(i.c.g * 255.0 + 0.5) + u32(i.c.a * 255.0 + 0.5) * 256u;
    if (k > 0u) { let o = (u32(P.flex2.w) + k) * 8u; var d = vec3f(0.0); for (var m = 0u; m < 8u; m++) { let w = P.face[m / 4u][m % 4u]; if (abs(w) > 0.004) { let r = morphs[o + m]; d += w * vec3f(unpack2x16snorm(r.x), unpack2x16snorm(r.y).x); } }
      p += d * 1.63835; let ck = unpack2x16snorm(morphs[o].y).y; let vq = clamp(wd.w / 55.0, 0.0, 1.3); if (ck > 0.01 && vq > 0.3) { let tt = select(P.misc.x, P.misc.y, prev == 1u); p += n * ck * vq * vq * 0.0021 * (sin(tt * 71.0 + p.y * 160.0) + 0.7 * sin(tt * 47.0 - p.z * 120.0) - 0.4); } }
  }
  let nw = normalize(vec3f(dot(m[0].xyz, n), dot(m[1].xyz, n), dot(m[2].xyz, n)));
  let q = clamp(wd.w / 55.0, 0.0, 1.5); let q2 = q * q; let lee = clamp(0.55 + 0.75 * dot(nw, wd.xyz), 0.12, 1.0); let amp = loose * lee * (q2 * 0.0105 + q * 0.0010);
  if (amp > 0.00002) { let r = ripple(p, select(P.misc.x, P.misc.y, prev == 1u), amp, P.misc.z); let g = r.xyz - n * dot(r.xyz, n); p += n * (r.w + loose * q2 * (0.0095 + 0.0045 * sin(P.misc.x * 17.0 + p.y * 9.0 + P.misc.z)) * dot(nw, wd.xyz)); n = normalize(n - g); }
  let h = vec4f(p, 1.0); let t = i.t.xyz * 1.0; return Skinned(vec3f(dot(m[0], h), dot(m[1], h), dot(m[2], h)), normalize(vec3f(dot(m[0].xyz, n), dot(m[1].xyz, n), dot(m[2].xyz, n))), vec3f(dot(m[0].xyz, t), dot(m[1].xyz, t), dot(m[2].xyz, t)));
}`;
const VS = /* wgsl */ `
struct V { @builtin(position) pos: vec4f, @location(0) n: vec3f, @location(1) t: vec4f, @location(2) uv: vec2f, @location(3) rel: vec3f, @location(4) cur: vec4f, @location(5) prev: vec4f, @location(6) ao: f32, @location(7) @interpolate(flat) id: vec2u, @location(8) rp: vec3f };
@vertex fn vs(i: VIn) -> V { let a = deform(i, 0u); let b = deform(i, 1u); var o: V; o.pos = relToClip(a.rel); o.cur = relToClipNJ(a.rel); o.prev = prevRelToClip(b.rel); o.rel = curve(a.rel); o.n = a.n; o.t = vec4f(a.t, sign(i.t.w)); o.uv = i.uv; o.ao = i.c.r; o.id = vec2u(i.who, u32(i.c.b * 255.0 + 0.5)); o.rp = i.p; return o; }`;
const TEX = /* wgsl */ `
@group(3) @binding(0) var suitN: texture_2d<f32>; @group(3) @binding(1) var suitM: texture_2d<f32>; @group(3) @binding(2) var gloveN: texture_2d<f32>; @group(3) @binding(3) var gloveM: texture_2d<f32>;
@group(3) @binding(4) var packN: texture_2d<f32>; @group(3) @binding(5) var packM: texture_2d<f32>; @group(3) @binding(6) var helmM: texture_2d<f32>; @group(3) @binding(7) var detail: texture_2d_array<f32>;
@group(3) @binding(8) var shoeM: texture_2d<f32>; @group(3) @binding(14) var shoeN: texture_2d<f32>; @group(3) @binding(9) var skinT: texture_2d<f32>; @group(3) @binding(10) var eyeT: texture_2d<f32>; @group(3) @binding(11) var cardT: texture_2d<f32>; @group(3) @binding(12) var hairT: texture_2d<f32>; @group(3) @binding(13) var dialT: texture_2d<f32>;`;
const SURF = /* wgsl */ `
fn pal(who: u32, k: u32) -> vec3f { return people[who].pal[k].rgb; }
fn zones(who: u32, base: u32, m: vec3f) -> vec3f { let r = clamp(1.0 - m.r - m.g - m.b, 0.0, 1.0); return (pal(who, base) * r + pal(who, base + 1u) * m.r + pal(who, base + 2u) * m.g + pal(who, base + 3u) * m.b) / max(r + m.r + m.g + m.b, 0.01); }
fn unpackN(t: vec4f) -> vec3f { let xy = t.xy * 2.0 - 1.0; return vec3f(xy, sqrt(max(1.0 - dot(xy, xy), 0.04))); }
// folds that a bent joint squeezes into the cloth: rings across the limb, deepest on the inside of the bend. Metres.
fn wob(p: vec3f) -> f32 { return sin(p.x * 1.7 + p.y + 1.9 * sin(p.z * 1.3 + p.x * 0.6)) * sin(p.y * 1.4 - p.z * 0.8 + 1.6 * sin(p.x * 1.1)); } // cheap smooth noise, -1..1
fn foldAt(p: vec3f, j: vec3f, a: vec3f, inner: vec3f, r: f32, len: f32) -> f32 {
  let q = p - j; let t = dot(q, a); if (abs(t) > len * 2.0) { return 0.0; } let e = exp(-(t * t) / (len * len)) * smoothstep(r * 2.6, r * 1.2, length(q - a * t)); if (e < 0.02) { return 0.0; }
  let side = normalize(q - a * t + vec3f(1e-5)); let s = 0.35 + 0.65 * smoothstep(-0.5, 0.8, dot(side, inner)); let w = wob(q * 20.0); let w2 = wob(q.zxy * 31.0 + 4.0);
  let a1 = 0.5 + 0.5 * sin(t * 118.0 + w * 3.4 + dot(side, inner) * 1.3); let a2 = 0.5 + 0.5 * sin(t * 205.0 - w2 * 3.0 + dot(side, cross(a, inner)) * 2.2); // two families of soft rolls that cross and die out
  return e * s * (a1 * a1 * smoothstep(-0.55, 0.35, w2) + 0.38 * a2 * a2 * smoothstep(-0.2, 0.6, w));
}
fn folds(who: u32, rp: vec3f) -> f32 {
  let P = people[who]; let k = select(1u, 0u, rp.x > 0.0); let p = vec3f(abs(rp.x), rp.yz); var h = 0.0; let e = P.flex[k]; let n = P.flex[2u + k]; let g = P.flex2[k]; let w = P.flex2.z;
  if (e > 0.03) { h += e * 0.0042 * foldAt(p, P.fold[0].xyz, P.fold[1].xyz, vec3f(0.35, 0.2, -0.9), P.fold[0].w, 0.062); }
  if (n > 0.03) { h += n * 0.0052 * foldAt(p, P.fold[2].xyz, P.fold[3].xyz, vec3f(0.0, 0.1, 1.0), P.fold[2].w, 0.075); }
  if (g > 0.03) { h += g * 0.0055 * foldAt(p, P.fold[4].xyz, P.fold[5].xyz, vec3f(0.0, 0.2, -1.0), P.fold[4].w, 0.070); }
  if (w > 0.03) { h += w * 0.0050 * foldAt(p, P.fold[6].xyz, P.fold[7].xyz, vec3f(0.0, 0.0, -1.0), P.fold[6].w, 0.085); }
  return h;
}
fn dent(n: vec3f, rel: vec3f, h: f32) -> vec3f { let px = dpdx(rel); let py = dpdy(rel); let r1 = cross(py, n); let r2 = cross(n, px); let det = dot(px, r1); let g = sign(det) * (dpdx(h) * r1 + dpdy(h) * r2); return normalize(max(abs(det), 1e-12) * n - g); }
fn surf(i: V, face: bool) -> Surface {
  let M = mats[i.id.y]; let who = i.id.x; var s = surfaceDefault(); let slot = i32(M.color.w); var alb = M.color.rgb; if (slot >= 0) { alb = pal(who, u32(slot)); }
  var tn = vec3f(0.0, 0.0, 1.0); var cav = 1.0; var wear = 0.0; let uv = i.uv; var metres = uv; let map = u32(M.b.w); var rough = M.a.w; var bump = M.a.z; let dist = length(i.rel);
  switch (map) {
    case 1u: { let n = textureSample(suitN, sRepeat, uv); let m = textureSample(suitM, sRepeat, uv); tn = unpackN(n); cav = n.b; alb = zones(who, 0u, m.rgb); wear = m.a; metres = uv * 1.62; }
    case 2u: { let n = textureSample(gloveN, sRepeat, uv); let m = textureSample(gloveM, sRepeat, uv); tn = unpackN(n); cav = n.b; alb = zones(who, 12u, m.rgb); wear = m.a * 0.7; metres = uv * vec2f(0.72, 0.36); rough -= 0.12 * m.r; }
    case 3u: { let n = textureSample(packN, sRepeat, uv); let m = textureSample(packM, sRepeat, uv); tn = unpackN(n); cav = n.b; alb = zones(who, 4u, m.rgb); wear = m.a * 0.7; metres = uv * vec2f(0.52, 0.96); }
    case 4u: { let m = textureSample(helmM, sRepeat, uv); alb = zones(who, 8u, m.rgb); wear = m.a * 0.35; metres = uv * vec2f(0.8, 0.4); rough += m.a * 0.22; }
    case 5u: { let n = textureSample(shoeN, sRepeat, uv); let m = textureSample(shoeM, sRepeat, uv); tn = unpackN(n); cav = n.b; let foam = clamp(min(m.r, m.g) * 2.0, 0.0, 1.0); alb = mix(zones(who, 25u, m.rgb), pal(who, 29u), foam); wear = m.a * 0.95; metres = uv * vec2f(0.78, 0.27); rough = mix(rough, 0.62, foam); }
    case 6u: { alb = srgbToLinear(textureSample(skinT, sRepeat, uv).rgb) ; metres = uv * 1.6; let v = wob(i.rp * 140.0) * 0.5 + wob(i.rp.zxy * 350.0) * 0.5; alb *= vec3f(1.0 + 0.022 * v, 1.0 - 0.012 * v, 1.0 - 0.016 * v); let red = clamp((alb.r / max(alb.g, 0.01) - 1.75) * 1.6, 0.0, 1.0); rough = mix(rough + 0.05 * v, 0.33, red); }
    case 7u: { alb = srgbToLinear(textureSample(eyeT, sRepeat, uv).rgb) * select(vec3f(0.62, 0.60, 0.60), vec3f(1.0), uv.y > 0.5); }
    case 8u: { alb = srgbToLinear(textureSample(cardT, sRepeat, uv).rgb) * 0.6; }
    case 9u: { alb = srgbToLinear(textureSample(hairT, sRepeat, uv).rgb) * 0.7; }
    case 10u: { alb = srgbToLinear(textureSample(dialT, sRepeat, vec2f(uv.x, uv.y)).rgb) * 0.82; }
    default: {}
  }
  if (M.a.y > 0.0) {
    let tile = M.a.y; var duv = metres / tile; if (M.a.x == 2.0) { duv.x += 0.5; } let d = textureSample(detail, sRepeat, duv, i32(M.a.x)); let fade = clamp(1.0 - dist / 14.0, 0.0, 1.0); let dn = (d.xy * 2.0 - 1.0) * bump * fade; tn = normalize(vec3f(tn.xy / max(tn.z, 0.2) + dn, 1.0));
    let weave = mix(1.0, 0.62 + 0.55 * d.b, clamp(bump, 0.0, 1.0) * fade); if (map != 10u) { cav *= weave; } rough = clamp(rough + (d.a - 0.5) * 0.22, 0.05, 1.0);
  }
  if (map == 1u) { // sun-bleached, slightly uneven dye
    let b = wob(i.rp * 13.0) * 0.5 + wob(i.rp.yzx * 44.0) * 0.3; alb *= 1.0 + 0.09 * b;
  }
  var fh = 0.0; if (map == 1u && dist < 9.0) { fh = folds(who, i.rp) * smoothstep(9.0, 6.0, dist); }
  let dust = vec3f(0.33, 0.29, 0.23); let up = wear * wear * 0.55; alb = mix(alb, mix(alb * 1.15, dust, 0.6), clamp(up, 0.0, 0.6)); rough = mix(rough, 0.92, clamp(up, 0.0, 0.7) * (1.0 - M.b.x));
  var n = normalize(i.n); if (!face) { n = -n; } if (fh > 0.0) { n = dent(n, i.rel, fh); cav *= 1.0 - 0.30 * smoothstep(0.0022, 0.0, fh) * smoothstep(0.0, 0.00025, fh); }
  if (i.id.y == 1u) { let L = abs(uv.x); let c = 0.5 + 0.5 * cos(uv.y * 224.0); n = dent(n, i.rel, 0.0011 * sqrt(c + 0.02) * smoothstep(0.036, 0.026, L)); let st = step(0.3, fract(uv.y * 290.0)) * smoothstep(0.0011, 0.0004, abs(L - 0.0245)); cav *= 0.72 + 0.28 * sqrt(c); alb = mix(alb * 0.82, alb * 1.5 + vec3f(0.03), st); cav *= mix(1.0, 0.62, smoothstep(0.026, 0.036, L)); } let t = normalize(i.t.xyz - n * dot(i.t.xyz, n)); let bt = cross(n, t) * i.t.w; let N = normalize(t * tn.x + bt * tn.y + n * tn.z);
  let V = -i.rel / max(dist, 1e-4); s.normal = select(N, normalize(N + V * (0.02 - dot(N, V))), dot(N, V) < 0.02); s.albedo = alb * mix(1.0, cav, 0.55); s.ao = clamp(i.ao * mix(1.0, cav, 0.75), 0.0, 1.0); s.metallic = M.b.x; s.roughness = specularAA(N, rough);
  if (M.b.y > 0.0) { s.model = SM_CLOTH; s.custom = vec3f(M.b.y, 0.0, 0.0); } else if (M.c.y > 0.0) { s.model = SM_SKIN; s.custom = vec3f(0.85 * M.c.y, 0.0, 0.0); } else { s.model = SM_STANDARD; s.custom = vec3f(0.5, M.b.z * (1.0 - wear * 0.6), 0.0); }
  if (map == 7u && uv.y > 0.5) { s.ao = 1.0; s.roughness = 0.24; s.custom = vec3f(0.5, 0.25, 0.008); } // teeth: screen-space occlusion alone is enough behind the lips
  let La = people[who].lampA; let Lb = people[who].lampB; let sky = people[who].pad;
  if (sky.w > 0.01) { // inside the hold the sky exists only through the ramp: backs fall into silhouette, paint and visors mirror the opening and nothing else
    let len = length(sky.xyz); let A = sky.xyz / len; let ct = len - 1.0; let open = 1.0 - clamp(La.w + Lb.w, 0.0, 1.0); let wd = clamp((dot(s.normal, A) + 0.5) / 1.5, 0.0, 1.0);
    s.ao *= mix(1.0, 0.13 + 0.87 * wd * wd, sky.w * open); if (s.model == SM_STANDARD) { s.custom.y *= mix(1.0, open * smoothstep(ct - 0.16, ct + 0.04, dot(reflect(-V, s.normal), A)), sky.w); }
  }
  if (La.w > 0.004) { // red light: the cabin probe is flat, so give it the shape of the lamps overhead and let them glint in paint and visors
    let hold = clamp(La.w + Lb.w, 0.0, 1.0); let N1 = s.normal; let k = 0.16 + 1.25 * (La.w * pow(clamp((dot(N1, La.xyz) + 0.28) / 1.28, 0.0, 1.0), 1.4) + Lb.w * pow(clamp((dot(N1, Lb.xyz) + 0.28) / 1.28, 0.0, 1.0), 1.4)); s.ao *= mix(1.0, clamp(k, 0.0, 1.0), hold);
    if (hold > 0.45) { if (s.model != SM_STANDARD) { s.custom = vec3f(0.5, 0.0, 0.0); } s.model = SM_INTERIOR; }
    if (M.b.z > 0.0 && map != 7u) { let R1 = reflect(-V, N1); let g = hold * (smoothstep(0.975, 0.997, dot(R1, La.xyz)) + smoothstep(0.975, 0.997, dot(R1, Lb.xyz)) + 0.10 * smoothstep(0.80, 0.99, max(dot(R1, La.xyz), dot(R1, Lb.xyz)))); if (g > 0.004) { s.albedo = mix(s.albedo, vec3f(1.0, 0.055, 0.035), clamp(g * 1.6, 0.0, 1.0)); s.metallic *= 1.0 - clamp(g, 0.0, 1.0); s.custom.z = clamp(g, 0.0, 1.0) * 0.022; } }
  }
  s.velocity = velocityUV(i.cur, i.prev); return s;
}`;
const FS = SURF + /* wgsl */ `
@fragment fn fs(i: V, @builtin(front_facing) f: bool) -> GBufOut { return packGBuffer(surf(i, f)); }
@fragment fn fsCut(i: V, @builtin(front_facing) f: bool) -> GBufOut { let hair = u32(mats[i.id.y].b.w) == 9u; let a = select(textureSample(cardT, sRepeat, i.uv).a, textureSample(hairT, sRepeat, i.uv).a, hair); if (a < 0.12 + 0.6 * ign(i.pos.xy)) { discard; } return packGBuffer(surf(i, f)); }`;
const FWD = SURF + /* wgsl */ `
@fragment fn fs(i: V, @builtin(front_facing) f: bool) -> @location(0) vec4f {
  let M = mats[i.id.y]; var s = surf(i, f); let V0 = -normalize(i.rel); let nv = clamp(dot(s.normal, V0), 0.0, 1.0); let fr = 0.04 + 0.96 * pow(1.0 - nv, 5.0); let tint = s.albedo; s.model = SM_STANDARD; s.albedo = vec3f(0.0); s.ao = max(s.ao, 0.6);
  let refl = shadeSurface(s, i.rel, ign(i.pos.xy) * TAU, 1.0, 1.0); let body = tint * shIrradiance(s.normal) * M.c.x * 0.5; let a = clamp(M.c.x + fr, 0.0, 1.0); let ap = aerial(i.pos.xy * F.invRenderSize, length(i.rel)); return vec4f((refl + body) * ap.trans + ap.scatter * a, a);
}`;
const SVS = COMMON + /* wgsl */ `@vertex fn vs(i: VIn) -> @builtin(position) vec4f { let s = deform(i, 0u); return relToShadow(s.rel - s.n * select(0.0012, 0.0065, i.c.b * 255.0 < 0.5)); } // casters shrink a little: no terminator stair-steps on coarse cloth`;

interface Prim { mat: string; vb: GPUBuffer[]; ib: GPUBuffer; fmt: GPUIndexFormat; n: number }
interface Model { morph: Uint8Array; /** first record in the shared morph buffer */ base: number; sk: CastJson; nodes: Map<string, Prim[]>; g3: GPUBindGroup }
interface Person { load: Loadout; model: Model; anim: CastAnimator; m0: Float32Array; m1: Float32Array; seen: boolean; dist: number; pos: V3; quat: Quat; wind: number[]; pwind: number[]; time: number; ptime: number }
const FMT: [string, GPUVertexFormat, number][] = [['POSITION', 'float32x3', 12], ['NORMAL', 'snorm8x4', 4], ['TANGENT', 'snorm8x4', 4], ['TEXCOORD_0', 'float32x2', 8], ['JOINTS_0', 'uint8x4', 4], ['WEIGHTS_0', 'unorm8x4', 4], ['COLOR_0', 'unorm8x4', 4]];
const VBL: GPUVertexBufferLayout[] = FMT.map(([, format, arrayStride], shaderLocation) => ({ arrayStride, attributes: [{ format, offset: 0, shaderLocation }] }));
const SLOT: Record<string, number> = { suit: 0, pack: 4, pack0: 4, helmet: 8, glove: 12, grip: 16, accent: 17, webbing: 18, binding: 19, pad: 20, shoe: 25, visor: 23, lens: 24, lace: 30, scarf: 31 };
const MAPID: Record<string, number> = { suit: 1, glove: 2, pack: 3, helmet: 4, shoe: 5, skin: 6, eyes: 7, cards: 8, hair: 9, dial: 10 };
const lin = (h: string) => [1, 3, 5].map((i) => { const c = parseInt(h.slice(i, i + 2), 16) / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; });
type MatDef = { detail: number; tile: number; bump: number; rough: number; metal: number; sheen: number; coat?: number; alpha?: number; sss?: number; color: string | number[]; map?: string };

export class Cast implements EngineModule {
  name = 'cast'; firstPerson = false; /** people drawn; set false to hide one */ visible = [true, true, true, true]; people: Person[] = []; /** 0 = auto, 1 = force LOD0, 2 = force LOD1, 3 = force the middle one */ lod = 0; stats = { draws: 0, tris: 0 };
  private pipes!: { g: GPURenderPipeline; cut: GPURenderPipeline; f: GPURenderPipeline; s: GPURenderPipeline }; private boneB!: GPUBuffer; private peopleB!: GPUBuffer; private matB!: GPUBuffer; private morphB!: GPUBuffer; private g2!: GPUBindGroup; private dial = new Dial(); private dialT!: GPUTexture; private dialAt = -1; private lastPhase = ''; private lastT = 0;
  constructor(private state: () => SimState, public loadouts?: Loadout[], /** down suits, heavy gloves, oxygen; default: automatic for everest */ public cold?: boolean) {}
  get animators() { return this.people.map((p) => p.anim); }

  private eng: Engine | null = null;
  async init(e: Engine) {
    this.eng = e;
    const gpu = e.gpu; const cold = this.cold ?? e.site.id === 'everest'; const L2 = layout(gpu, 'cast2', [{ storage: 'v' + 'f' as 'vf' }, { storage: 'vf' }, { storage: 'vf' }, { storage: 'v' }]); const L3 = layout(gpu, 'cast3', Array.from({ length: 15 }, (_, i) => ({ tex: 'f' as const, dim: i === 7 ? ('2d-array' as const) : ('2d' as const) })));
    this.boneB = buffer(gpu, 'cast bones', PEOPLE * 2 * J_MAX * 48, GPUBufferUsage.STORAGE); this.peopleB = buffer(gpu, 'cast people', PEOPLE * PSZ * 4, GPUBufferUsage.STORAGE); this.dialT = texture(gpu, 'cast dial', 512, 512, 'rgba8unorm', { mips: 8 }); this.uploadDial(e, 0);
    this.anchors = await loadJSON<Anchors>('assets/aircraft/anchors.json').catch(() => null); if (!this.anchors?.[e.site.aircraft]) { const one = await loadJSON<Anchors[string]>(`assets/aircraft/${e.site.aircraft}.anchors.json`).catch(() => null); if (one) this.anchors = { ...this.anchors, [e.site.aircraft]: one }; } const T = DIR + 'tex/'; const t = (n: string, opaque = true) => e.tex.load(`${T}${n}.webp`, { opaque });
    const [gn, gm, pn, pm, hm, det, shoe, eyes, cards, shn] = await Promise.all([t('glove_n'), t('glove_m', false), t('pack_n'), t('pack_m', false), t('helmet_m', false), e.tex.loadArray(Array.from({ length: 8 }, (_, i) => `${T}detail_${i}.webp`)), t('shoe_m', false), t('eyes'), t('cards', false), t('shoe_n')]);
    const models = new Map<string, Promise<Model>>(); const need = (b: 'm' | 'f') => { if (!models.has(b)) models.set(b, (async () => { const base = DIR + `cast_${b}${cold ? '_cold' : ''}`; const [morph, sk, nodes, sn, sm, skin, hair] = await Promise.all([fetch(base + '.morph.bin').then((r) => r.arrayBuffer()), loadJSON<CastJson>(base + '.json'), loadGLB(e, base + '.glb'), t(`suit_${cold ? 'puffy_' : ''}${b}_n`), t(`suit_${b}_m`, false), t(`skin_${b}`), t(`hair_${b}`, false)]); return { morph: new Uint8Array(morph), base: 0, sk, nodes, g3: group(gpu, 'cast3', L3, [sn, sm, gn, gm, pn, pm, hm, det.createView({ dimension: '2d-array' }), shoe, skin, eyes, cards, hair, this.dialT, shn]) }; })()); return models.get(b)!; };
    const wear = (this.loadouts ??= e.site.id === 'giza' ? DESERT_CAST : DEFAULT_CAST); for (let i = 0; i < wear.length; i++) { const load = { ...wear[i] }; if (cold) load.scarf = false; if (cold) { load.oxygen = true; load.helmet = 'open'; } const model = await need(load.build); this.people.push({ load, model, anim: Object.assign(new CastAnimator(new Skeleton(model.sk), i), { masked: !!load.oxygen, helmet: load.helmet }), m0: new Float32Array(J_MAX * 12), m1: new Float32Array(J_MAX * 12), seen: false, dist: 0, pos: [0, 0, 0], quat: [0, 0, 0, 1], wind: [0, 0, 1, 0], pwind: [0, 0, 1, 0], time: 0, ptime: 0 }); }
    const ml = [...new Set(this.people.map((p) => p.model))]; let mo = 0; for (const m of ml) { m.base = mo / 64; mo += m.morph.byteLength; } this.morphB = buffer(gpu, 'cast morphs', mo, GPUBufferUsage.STORAGE); for (const m of ml) gpu.queue.writeBuffer(this.morphB, m.base * 64, m.morph as Uint8Array<ArrayBuffer>);
    const names = this.people.map((q) => q.model.sk.materials).reduce((a, b) => (b.length > a.length ? b : a)); const M = new Float32Array(names.length * 16); names.forEach((n, i) => { const d = (MAT.materials as Record<string, MatDef>)[n]; const c = d.color; M.set([...(typeof c === 'string' ? [1, 1, 1, SLOT[c]] : [...c, -1]), d.detail, d.tile, d.bump, d.rough, d.metal, d.sheen, d.coat ?? 0, d.map ? MAPID[d.map] : 0, d.alpha ?? 1, d.sss ?? 0, 0, 0], i * 16); }); this.matB = buffer(gpu, 'cast mats', M, GPUBufferUsage.STORAGE); this.g2 = group(gpu, 'cast2', L2, [this.boneB, this.peopleB, this.matB, this.morphB]);
    const base = { layouts: [L2, L3], buffers: VBL }; const [g, cut, f, s] = await Promise.all([e.gbufferPipeline({ ...base, label: 'cast', code: COMMON + VS + TEX + FS, cull: 'none' }), e.gbufferPipeline({ ...base, label: 'cast cutout', code: COMMON + VS + TEX + FS, cull: 'none', fs: 'fsCut' }), e.forwardPipeline({ ...base, label: 'cast glass', code: COMMON + VS + TEX + FWD, cull: 'back' }), e.shadowPipeline({ label: 'cast shadow', code: SVS, layouts: [L2], buffers: VBL, cull: 'none' })]); this.pipes = { g, cut, f, s };
  }

  private uploadDial(e: Engine, m: number) { if (!this.dial.draw(m)) return; e.gpu.queue.writeTexture({ texture: this.dialT }, this.dial.pixels(), { bytesPerRow: 2048 }, [512, 512]); e.tex.genMips(this.dialT); }
  private stateOf(i: number): PlayerState { const s = this.state(); return i === 0 ? s.player : s.buddies[i - 1]; }

  /** Advance the animation; called by the engine, or earlier in the frame by the director when a camera must ride on a socket. */
  animate(dt: number) { const s = this.state(); if (this.holdsFor !== s.aircraft.kind) { this.holdsFor = s.aircraft.kind; this.grab = holds(s.aircraft.kind, this.anchors); } const crew = this.people.map((q, k) => ({ anim: q.anim, p: this.stateOf(k), canopy: k === 0 ? s.canopy : s.buddyCanopies[k - 1] })).filter((q) => q.p); this.people.forEach((p, i) => { const b = this.stateOf(i); if (!b) return; p.anim.update({ s, index: i, person: b, canopy: i === 0 ? s.canopy : s.buddyCanopies[i - 1], crew, holds: this.grab, lens: this.firstPerson ? null : this.eng?.camera.pos ?? null }, dt); }); this.animated = true; } private animated = false; private anchors: Anchors | null = null; private grab: Holds | null = null; private holdsFor = '';
  /** Drop motion history, e.g. after jumping to another phase. */
  reset() { for (const p of this.people) { p.anim.reset(); p.seen = false; } }
  /** World position of a socket or joint. Also takes the parachute module's names: riser_l/r, hand_l/r, pilotchute_handle, container. */
  getAttach(name: string, person = 0): V3 { if (name === 'handL' || name === 'handR') { const a = this.people[person].anim, b = this.stateOf(person); return v3.add(b.pos, quat.rotate(b.quat, v3.sub(a.toggleAt(name === 'handL' ? 1 : 0), a.root))); } return this.people[person].anim.world(this.stateOf(person), ALIAS[name] ?? name); }
  /** Where the canopy's toggles really are (world), so the hands close on them. Pass null to go back to the built-in path. */
  setToggles(person: number, l: V3 | null, r: V3 | null) { const p = this.people[person]; if (p) p.anim.toggles = [r, l]; }
  /** World orientation of a joint relative to the rest pose (model axes). */
  getAttachRot(joint: string, person = 0): Quat { const a = this.people[person].anim; return quat.mul(this.stateOf(person).quat, a.sk.rot[a.sk.ix[joint]]); }

  update(e: Engine, f: FrameInfo) {
    const s = this.state(); const back = s.t < this.lastT - 0.5; this.lastT = s.t; if (back) this.reset(); if (!this.animated) this.animate(f.dt * (s.timeScale ?? 1)); this.animated = false; const cp = e.camera.pos; const rec = new Float32Array(PEOPLE * PSZ);
    this.people.forEach((p, i) => {
      const b = this.stateOf(i); if (!b) { p.seen = false; return; } const a = p.anim, sk = a.sk; const rel = v3.sub(b.pos, cp); p.dist = v3.len(rel); p.pos = v3.copy(b.pos); p.quat = b.quat; const o = p.m0; p.m1.set(o);
      for (let j = 0; j < sk.n; j++) { const q = quat.mul(b.quat, sk.rot[j]); const h = sk.head[j]; const t = v3.add(rel, v3.sub(quat.rotate(b.quat, v3.sub(sk.pos[j], a.root)), quat.rotate(q, h))); const [x, y, z, w] = q; const k = j * 12;
        o[k] = 1 - 2 * (y * y + z * z); o[k + 1] = 2 * (x * y - z * w); o[k + 2] = 2 * (x * z + y * w); o[k + 3] = t[0]; o[k + 4] = 2 * (x * y + z * w); o[k + 5] = 1 - 2 * (x * x + z * z); o[k + 6] = 2 * (y * z - x * w); o[k + 7] = t[1]; o[k + 8] = 2 * (x * z - y * w); o[k + 9] = 2 * (y * z + x * w); o[k + 10] = 1 - 2 * (x * x + y * y); o[k + 11] = t[2]; }
      if (!p.seen || f.cut) p.m1.set(o); const lee = s.phase === 'aircraft' || s.phase === 'menu' ? exposure(s.aircraft.kind, quat.rotate(quat.conj(s.aircraft.quat), v3.sub(b.pos, s.aircraft.pos))) : 1; /* how much of the slipstream gets here */ p.pwind = p.wind; p.ptime = p.time; p.time += f.dt * (s.timeScale ?? 1); p.wind = [...b.relWind, 3 + (b.airspeed - 3) * lee]; if (!p.seen) { p.pwind = p.wind; p.ptime = p.time; } p.seen = true;
      e.gpu.queue.writeBuffer(this.boneB, i * 2 * J_MAX * 48, o); e.gpu.queue.writeBuffer(this.boneB, (i * 2 + 1) * J_MAX * 48, p.m1);
      const c = MAT.colorways[p.load.colorway]; const P = (slot: number, h: string) => rec.set(lin(h), i * PSZ + slot * 4); c.suit.forEach((h, k) => P(k, h)); c.pack.forEach((h, k) => P(4 + k, h)); c.helmet.forEach((h, k) => P(8 + k, h)); c.glove.forEach((h, k) => P(12 + k, h)); P(16, c.grip); P(17, c.accent); P(18, c.webbing); P(19, c.binding); P(20, c.pad); c.shoe.forEach((h, k) => P(25 + k, h)); P(23, c.visor); P(24, c.lens); P(31, (c as { scarf?: string }).scarf ?? '#8a7a5c'); rec.set([...p.wind, p.time, p.ptime, i * 2.3, 0, ...p.pwind, ...a.face, ...a.flex, p.model.base, ...this.daylight(s, b.pos), ...a.foldRest, ...this.lamps(s, b.pos)], i * PSZ + 128);
    });
    e.gpu.queue.writeBuffer(this.peopleB, 0, rec); if (e.time - this.dialAt > 1 / 15 || e.time < this.dialAt) { this.dialAt = e.time; this.uploadDial(e, s.player.altimeter); }
  }

  /** Where the open ramp is as seen from a person: direction x (1 + cosine of its half angle), and how deep inside they stand (0 = outside). */
  private daylight(s: SimState, p: V3): number[] {
    if (layoutOf(s.aircraft.kind) !== 'ramp' || !(s.phase === 'aircraft' || s.phase === 'menu')) return [0, 0, 1, 0];
    const l = quat.rotate(quat.conj(s.aircraft.quat), v3.sub(p, s.aircraft.pos)), deep = Math.min(1, Math.max(0, (8.4 - l[2]) / 2.4)); const v: V3 = [-l[0] * 0.8, 1.5 - (l[1] + 0.5), Math.max(0.5, 7.4 - l[2])], d = v3.len(v);
    return [...v3.scale(quat.rotate(s.aircraft.quat, v3.norm(v)), 1 + d / Math.hypot(d, 1.7)), deep * deep * (3 - 2 * deep)];
  }

  /** The two nearest red lamps of the transport's ceiling, as directions from a person's head, and how much they still matter against the daylight from the ramp. */
  private lamps(s: SimState, p: V3): number[] {
    const none = [0, 1, 0, 0, 0, 1, 0, 0]; if (layoutOf(s.aircraft.kind) !== 'ramp' || !(s.phase === 'aircraft' || s.phase === 'menu')) return none; const d = s.aircraft.door, on = 1 - Math.min(1, Math.max(0, (d - 0.04) / 0.36)); if (on <= 0) return none;
    const l = quat.rotate(quat.conj(s.aircraft.quat), v3.sub(p, s.aircraft.pos)); const head: V3 = [l[0], l[1] + 0.6, l[2]]; const c: { d: V3; q: number }[] = []; for (const x of [-0.98, 0.98]) for (const z of [-5.7, -3.1, -0.2, 2.7, 5.6]) { const v = v3.sub([x, z > -1.3 && z < 3.7 ? 2.86 : 3.02, z], head); c.push({ d: v, q: v3.dot(v, v) }); }
    c.sort((a, b) => a.q - b.q); const w = c.slice(0, 2).map((q) => 1 / (q.q + 0.6)), sum = w[0] + w[1]; return c.slice(0, 2).flatMap((q, i) => [...quat.rotate(s.aircraft.quat, v3.norm(q.d)), (on * w[i]) / sum]);
  }

  /** node names a person shows at a level of detail */
  private parts(p: Person, i: number, lod1: boolean, head: boolean, mid = false): string[] {
    const has = p.model.nodes, l = p.load; const o: string[] = []; const add = (n: string) => { const m = n + '_mid'; o.push(lod1 ? n + '_lod1' : mid && has.has(m) ? m : n); };
    add('suit'); add('gear'); if (!lod1 && !mid && (p.dist < 1.6 || (this.firstPerson && i === 0))) o.push('gloves_hi'); else add('gloves'); if (l.scarf) add('scarf');
    if (!head) o.push('fp_neck'); else { const bare = l.helmet === 'open' || p.anim.lift > 0.02; add('helm_' + l.helmet); if (bare) add('head'); else o.push('head_lod1'); if (l.helmet === 'open' && !lod1 && l.build === 'f') o.push('hair'); if (l.camera) add('cam'); if (l.oxygen) add('o2'); } return o;
  }
  private run(e: Engine, pass: GPURenderPassEncoder, kind: 'g' | 'cut' | 'f', set: (mat: string) => boolean) {
    pass.setPipeline(this.pipes[kind]); pass.setBindGroup(2, this.g2); const px = e.outH / (2 * Math.tan(e.camera.fovY / 2)); this.people.forEach((p, i) => {
      if (!p.seen || !this.visible[i]) return; const size = (1.8 * px) / Math.max(p.dist, 0.1); if (size < 2) return; const lod1 = this.lod ? this.lod === 2 : size < 360, mid = this.lod ? this.lod === 3 : size < 720; if (kind === 'cut' && lod1) return; pass.setBindGroup(3, p.model.g3);
      for (const n of this.parts(p, i, lod1, !(this.firstPerson && i === 0), mid)) for (const r of p.model.nodes.get(n) ?? []) if (set(r.mat)) { r.vb.forEach((b, k) => pass.setVertexBuffer(k, b)); pass.setIndexBuffer(r.ib, r.fmt); pass.drawIndexed(r.n, 1, 0, 0, i); this.stats.draws++; this.stats.tris += r.n / 3; }
    });
  }
  gbuffer(e: Engine, pass: GPURenderPassEncoder) { this.stats.draws = this.stats.tris = 0; this.run(e, pass, 'g', (m) => m !== 'card' && m !== 'hair' && m !== 'lens' && m !== 'glass'); this.run(e, pass, 'cut', (m) => m === 'card' || m === 'hair'); }
  forward(e: Engine, pass: GPURenderPassEncoder) { this.run(e, pass, 'f', (m) => m === 'lens' || m === 'glass'); }
  shadow(_: Engine, pass: GPURenderPassEncoder, view: ShadowView) {
    if (view.kind !== 'dynamic') return; pass.setPipeline(this.pipes.s); pass.setBindGroup(2, this.g2); this.people.forEach((p, i) => { if (!p.seen || !this.visible[i] || v3.dist(p.pos, view.center) > view.radius * 1.5 + 2) return; const lod1 = view.texel > 0.0045;
      for (const n of this.parts(p, i, lod1, true, true)) for (const r of p.model.nodes.get(n === 'gloves_hi' ? 'gloves' : n) ?? []) { if (r.mat === 'lens' || r.mat === 'glass' || r.mat === 'card' || r.mat === 'altimeter_face') continue; r.vb.forEach((b, k) => pass.setVertexBuffer(k, b)); pass.setIndexBuffer(r.ib, r.fmt); pass.drawIndexed(r.n, 1, 0, 0, i); } });
  }
}


async function loadGLB(e: Engine, url: string): Promise<Map<string, Prim[]>> {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); const b = await r.arrayBuffer(); const dv = new DataView(b); const jl = dv.getUint32(12, true); const j = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 20, jl))); const off = 28 + jl;
  const view = (i: number) => { const a = j.accessors[i], v = j.bufferViews[a.bufferView]; return { a, d: new Uint8Array(b, off + (v.byteOffset ?? 0), v.byteLength) }; }; const out = new Map<string, Prim[]>();
  for (const n of j.nodes) { if (n.mesh === undefined) continue; out.set(n.name, j.meshes[n.mesh].primitives.map((p: { attributes: Record<string, number>; indices: number; material: number }): Prim => { const ix = view(p.indices); return { mat: j.materials[p.material].name, vb: FMT.map(([k]) => buffer(e.gpu, `${n.name} ${k}`, view(p.attributes[k]).d, GPUBufferUsage.VERTEX)), ib: buffer(e.gpu, n.name + ' ix', ix.d, GPUBufferUsage.INDEX), fmt: ix.a.componentType === 5125 ? 'uint32' : 'uint16', n: ix.a.count }; })); } return out;
}

// Temporal upscaling, motion blur, depth of field, bloom, auto exposure and the filmic output transform.
import { buffer, computePipeline, fullscreenPipeline, group, layout, STORAGE_TEX, Struct, texture } from './gpu.ts';
import { FRAME_WGSL } from './wgsl.ts';
import type { Engine } from './engine.ts';

const TAA = /* wgsl */ `
@group(1) @binding(0) var cur: texture_2d<f32>;
@group(1) @binding(1) var hist: texture_2d<f32>;
@group(1) @binding(2) var vel: texture_2d<f32>;
@group(1) @binding(3) var depthT: texture_depth_2d;
@group(1) @binding(4) var volVel: texture_2d<f32>;  // rg velocity of volumetrics, b their opacity, a reactive mask
struct T { reset: u32, responsive: f32, p0: f32, p1: f32 };
@group(1) @binding(5) var<uniform> U: T;
fn tm(c: vec3f) -> vec3f { return c / (1.0 + max(c.r, max(c.g, c.b))); }
fn itm(c: vec3f) -> vec3f { return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-3); }
fn ycc(c: vec3f) -> vec3f { return vec3f(dot(c, vec3f(0.25, 0.5, 0.25)), dot(c, vec3f(0.5, 0.0, -0.5)), dot(c, vec3f(-0.25, 0.5, -0.25))); }
fn rgb(c: vec3f) -> vec3f { let t = c.x - c.z; return vec3f(t + c.y, c.x + c.z, t - c.y); }
fn histCR(uv: vec2f) -> vec4f { // 5-tap Catmull-Rom
  let s = F.outputSize; let p = uv * s; let c = floor(p - 0.5) + 0.5; let f = p - c;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f)); let w1 = 1.0 + f * f * (-2.5 + 1.5 * f); let w2 = f * (0.5 + f * (2.0 - 1.5 * f)); let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2; let t0 = (c - 1.0) / s; let t3 = (c + 2.0) / s; let t12 = (c + w2 / w12) / s; var r = vec4f(0.0); var w = 0.0;
  var k = w12.x * w0.y; r += textureSampleLevel(hist, sLinear, vec2f(t12.x, t0.y), 0.0) * k; w += k; k = w0.x * w12.y; r += textureSampleLevel(hist, sLinear, vec2f(t0.x, t12.y), 0.0) * k; w += k;
  k = w12.x * w12.y; r += textureSampleLevel(hist, sLinear, t12, 0.0) * k; w += k; k = w3.x * w12.y; r += textureSampleLevel(hist, sLinear, vec2f(t3.x, t12.y), 0.0) * k; w += k;
  k = w12.x * w3.y; r += textureSampleLevel(hist, sLinear, vec2f(t12.x, t3.y), 0.0) * k; w += k; return max(r / w, vec4f(0.0));
}
fn velAt(q: vec2i, z: f32) -> vec2f { // the sky has no geometry: its motion follows from the camera
  if (z > 0.0) { return textureLoad(vel, q, 0).xy; } let d = viewDir((vec2f(q) + 0.5) * F.invRenderSize); let a = F.viewProjNJ * vec4f(d, 0.0); let b = F.prevViewProj * vec4f(d, 0.0); return (a.xy / a.w - b.xy / b.w) * vec2f(0.5, -0.5);
}
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  let uv = i.uv; let dim = vec2i(F.renderSize) - 1; let ip = uv * F.renderSize; let jp = F.jitter * vec2f(0.5, -0.5) * F.renderSize; // jitter in render pixels
  let bp = vec2i(floor(ip)); let ratio = F.outputSize.y / F.renderSize.y;
  var m1 = vec3f(0.0); var m2 = vec3f(0.0); var lo = vec3f(1e9); var hi = vec3f(-1e9); var sum = vec3f(0.0); var ws = 0.0; var best = -1.0; var bq = bp; var back = 2.0; var fq = bp; var wMax = 0.0; var us = 0.0; var ov = 0.12; var oq = vec2i(-1);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let q = clamp(bp + vec2i(x, y), vec2i(0), dim); let t4 = textureLoad(cur, q, 0); if (t4.a > ov) { ov = t4.a; oq = q; } let c = ycc(tm(t4.rgb)); lo = min(lo, c); hi = max(hi, c);
    let d = vec2f(q) + 0.5 + jp * -1.0 - ip; let u = exp(-1.15 * dot(d, d)); m1 += c * u; m2 += c * c * u; us += u; /* limits centred on the output pixel: with plain 3 x 3 limits every edge in motion shows teeth one render pixel wide */ let w = exp(-2.29 * dot(d, d) * min(ratio * ratio, 2.6)); sum += c * w; ws += w; wMax = max(wMax, w);
    if (((x + y) & 1) == 0) { let z = textureLoad(depthT, q, 0); if (z > best) { best = z; bq = q; } if (z < back) { back = z; fq = q; } } // centre and corners
  } }
  var c = sum / max(ws, 1e-4); m1 /= us; m2 /= us; var v = velAt(bq, best);
  let slide = select(0.0, length((v - velAt(fq, back)) * F.outputSize), best > back * 1.15); // an edge moving against what lies behind it
  if (oq.x >= 0) { v = textureLoad(vel, oq, 0).xy; } // blended surfaces carry their own motion
  let vv = textureSampleLevel(volVel, sLinear, uv, 0.0); v = mix(v, vv.xy, smoothstep(0.35, 0.75, vv.z));
  let p = uv - v; if (U.reset == 1u || any(p < vec2f(0.0)) || any(p > vec2f(1.0))) { return vec4f(itm(rgb(m1)), 1.0); }
  let h4 = histCR(p); var h = ycc(tm(h4.rgb)); let sd = sqrt(max(m2 - m1 * m1, vec3f(0.0))); let speed = length(v * F.outputSize);
  let g = mix(1.85, 1.2, clamp(speed / 12.0, 0.0, 1.0)); let mn = max(m1 - sd * g, lo - 0.02) ; let mx = min(m1 + sd * g, hi + 0.02);
  let cen = 0.5 * (mn + mx); let ext = 0.5 * (mx - mn) + 1e-4; let dv = (h - cen) / ext; let k = max(max(abs(dv.x), abs(dv.y)), abs(dv.z)); if (k > 1.0) { h = cen + (h - cen) / k; }
  // where the past cannot smooth an edge (nothing usable there, a limb fluttering before the ground, cloud that has just come into view) the new sample has to be smooth by itself
  c = mix(c, m1, max(max(smoothstep(1.0, 2.6, k), smoothstep(0.4, 1.6, slide)), clamp(vv.w * 1.4, 0.0, 1.0)));
  var n = min(h4.a + wMax, 24.0); if (k > 2.5) { n = min(n, 6.0); } // accumulated sample weight
  var alpha = clamp(wMax / max(n, 1e-3), 0.035, 1.0); alpha = max(alpha, vv.w * 0.5); alpha = mix(alpha, 0.16, clamp(speed / 40.0, 0.0, 1.0) * 0.6);
  return vec4f(itm(rgb(mix(h, c, alpha))), n);
}`;

const MOTION_TILE = /* wgsl */ `
@group(1) @binding(0) var vel: texture_2d<f32>;
struct M { shutter: f32, maxPx: f32, tile: f32, p: f32 };
@group(1) @binding(1) var<uniform> U: M;
@group(1) @binding(2) var depthT: texture_depth_2d;
@group(1) @binding(3) var vol: texture_2d<f32>;
@fragment fn fs(i: FsOut) -> @location(0) vec4f { // tile max; sky uses camera rotation
  let b = vec2i(i.pos.xy) * i32(U.tile); var best = vec2f(0.0); var l = 0.0; let dim = vec2i(F.renderSize) - 1; let st = i32(U.tile) / 5;
  for (var y = 0; y < 5; y++) { for (var x = 0; x < 5; x++) { let q = min(b + vec2i(x, y) * st + st / 2, dim); var v = textureLoad(vel, q, 0).xy;
    if (textureLoad(depthT, q, 0) <= 0.0) { let d = viewDir((vec2f(q) + 0.5) * F.invRenderSize); let a = F.viewProjNJ * vec4f(d, 0.0); let c = F.prevViewProj * vec4f(d, 0.0); v = (a.xy / a.w - c.xy / c.w) * vec2f(0.5, -0.5); }
    let o = textureLoad(vol, q / 2, 0); v = mix(v, o.xy, smoothstep(0.4, 0.85, o.z)); v *= F.outputSize * U.shutter; let k = dot(v, v); if (k > l) { l = k; best = v; } } }
  let m = sqrt(l); if (m > U.maxPx) { best *= U.maxPx / m; } return vec4f(best, 0.0, 1.0);
}`;
const MOTION_NEIGH = /* wgsl */ `
@group(1) @binding(0) var t: texture_2d<f32>;
@fragment fn fs(i: FsOut) -> @location(0) vec4f { let p = vec2i(i.pos.xy); let m = vec2i(textureDimensions(t)) - 1; var b = vec2f(0.0); var l = -1.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let v = textureLoad(t, clamp(p + vec2i(x, y), vec2i(0), m), 0).xy; let k = dot(v, v); if (k > l) { l = k; b = v; } } } return vec4f(b, 0.0, 1.0); }`;
const MOTION = /* wgsl */ `
@group(1) @binding(0) var col: texture_2d<f32>;
@group(1) @binding(1) var neigh: texture_2d<f32>;
@group(1) @binding(2) var vel: texture_2d<f32>;
@group(1) @binding(3) var depthT: texture_depth_2d;
struct M { shutter: f32, maxPx: f32, tile: f32, p: f32 };
@group(1) @binding(4) var<uniform> U: M;
@group(1) @binding(5) var vol: texture_2d<f32>;
fn vz(uv: vec2f) -> vec3f { let q = clamp(vec2i(uv * F.renderSize), vec2i(0), vec2i(F.renderSize) - 1); let z = textureLoad(depthT, q, 0); var v = textureLoad(vel, q, 0).xy;
  if (z <= 0.0) { let d = viewDir(uv); let a = F.viewProjNJ * vec4f(d, 0.0); let c = F.prevViewProj * vec4f(d, 0.0); v = (a.xy / a.w - c.xy / c.w) * vec2f(0.5, -0.5); }
  let o = textureLoad(vol, q / 2, 0); v = mix(v, o.xy, smoothstep(0.4, 0.85, o.z)); var p = v * F.outputSize * U.shutter; let l = length(p); if (l > U.maxPx) { p *= U.maxPx / l; } return vec3f(p, linearDepth(max(z, 1e-7))); }
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  let c = textureSampleLevel(col, sLinear, i.uv, 0.0); let jit = (blueNoise(i.pos.xy).xy - 0.5) * 0.9; let n = textureSampleLevel(neigh, sLinear, i.uv + jit * U.tile * F.invRenderSize, 0.0).xy; let ln = length(n);
  if (ln < 1.5) { return c; }
  let me = vz(i.uv); let lm = max(length(me.xy), 0.5); let N = i32(clamp(ln * 0.7, 4.0, 14.0)); let bn = ign(i.pos.xy) - 0.5; /* one tap per pixel and a half of travel is enough */ var s = c.rgb / lm; var w = 1.0 / lm;
  for (var k = 0; k < N; k++) { let t = mix(-0.5, 0.5, (f32(k) + 0.5 + bn) / f32(N)); let dir = select(n, me.xy, (k & 1) == 1 && lm > 1.5); let uv = i.uv + dir * t * F.invOutputSize;
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { continue; }
    let o = vz(uv); let d = abs(t) * length(dir); let lo = max(length(o.xy), 0.5); let zc = clamp((me.z - o.z) / (0.02 * min(me.z, o.z) + 0.05), -1.0, 1.0); let fg = clamp(zc * 0.5 + 0.5, 0.0, 1.0);
    let a = fg * clamp(1.0 - d / lo, 0.0, 1.0) + (1.0 - fg) * clamp(1.0 - d / lm, 0.0, 1.0) + 2.0 * (1.0 - smoothstep(0.95 * lo, 1.05 * lo, d)) * (1.0 - smoothstep(0.95 * lm, 1.05 * lm, d));
    s += textureSampleLevel(col, sLinear, uv, 0.0).rgb * a; w += a; }
  return vec4f(s / w, 1.0);
}`;

/** Half-resolution colour with the signed blur radius (output pixels) in alpha, so the gather needs one local fetch per tap. */
const DOF_PRE = /* wgsl */ `
@group(1) @binding(0) var col: texture_2d<f32>;
@group(1) @binding(1) var depthT: texture_depth_2d;
struct D { focus: f32, aperture: f32, maxPx: f32, focal: f32 };
@group(1) @binding(2) var<uniform> U: D;
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  let z = linearDepth(max(textureLoad(depthT, clamp(vec2i(i.uv * F.renderSize), vec2i(0), vec2i(F.renderSize) - 1), 0), 1e-7));
  return vec4f(textureSampleLevel(col, sLinear, i.uv, 0.0).rgb, clamp(U.aperture * (z - U.focus) / max(z, 0.01), -U.maxPx, U.maxPx));
}`;
const DOF = /* wgsl */ `
@group(1) @binding(0) var src: texture_2d<f32>;
struct D { focus: f32, aperture: f32, maxPx: f32, focal: f32 };
@group(1) @binding(1) var<uniform> U: D;
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  let m0 = textureSampleLevel(src, sNearest, i.uv, 0.0); let c0 = m0.a; var s = m0.rgb; var w = 1.0; var fg = 0.0; const N = 28; let rot = ign(i.pos.xy) * TAU; let R = U.maxPx;
  for (var k = 1; k < N; k++) { let r = sqrt(f32(k) / f32(N)) * R; let a = f32(k) * 2.39996323 + rot; let t = textureSampleLevel(src, sNearest, i.uv + vec2f(cos(a), sin(a)) * r * F.invOutputSize, 0.0); let c = t.a;
    var cs = abs(c); if (c > 0.0) { cs = min(cs, abs(c0) * 2.0 + 0.5); } let m = smoothstep(r - 1.5, r + 1.5, cs); let bk = m * (1.0 + min(luma(t.rgb), 40.0) * 0.12); s += t.rgb * bk; w += bk; if (c < 0.0) { fg += m; } }
  return vec4f(s / w, clamp(fg / f32(N) * 2.2, 0.0, 1.0)); // alpha: how much defocused foreground spills over this pixel
}`;
/** The gather runs at half resolution; sharp pixels come straight from the full-resolution image. */
const DOF_MIX = /* wgsl */ `
@group(1) @binding(0) var col: texture_2d<f32>;
@group(1) @binding(1) var depthT: texture_depth_2d;
struct D { focus: f32, aperture: f32, maxPx: f32, focal: f32 };
@group(1) @binding(2) var<uniform> U: D;
@group(1) @binding(3) var blur: texture_2d<f32>;
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  let z = linearDepth(max(textureLoad(depthT, clamp(vec2i(i.uv * F.renderSize), vec2i(0), vec2i(F.renderSize) - 1), 0), 1e-7)); let c = abs(clamp(U.aperture * (z - U.focus) / max(z, 0.01), -U.maxPx, U.maxPx));
  let p = F.invOutputSize; let b = 0.25 * (textureSampleLevel(blur, sLinear, i.uv + p * vec2f(1.0, 0.5), 0.0) + textureSampleLevel(blur, sLinear, i.uv + p * vec2f(-0.5, 1.0), 0.0) + textureSampleLevel(blur, sLinear, i.uv + p * vec2f(-1.0, -0.5), 0.0) + textureSampleLevel(blur, sLinear, i.uv + p * vec2f(0.5, -1.0), 0.0));
  return vec4f(mix(textureSampleLevel(col, sLinear, i.uv, 0.0).rgb, b.rgb, max(smoothstep(0.7, 2.4, c), b.a)), 1.0);
}`;

const DOWN = /* wgsl */ `
@group(1) @binding(0) var t: texture_2d<f32>;
override FIRST: f32 = 0.0;
fn S(uv: vec2f) -> vec3f { return textureSampleLevel(t, sLinear, uv, 0.0).rgb; }
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  let p = 1.0 / vec2f(textureDimensions(t)); let u = i.uv; let a = S(u + p * vec2f(-2.0, -2.0)); let b = S(u + p * vec2f(0.0, -2.0)); let c = S(u + p * vec2f(2.0, -2.0)); let d = S(u + p * vec2f(-2.0, 0.0)); let e = S(u);
  let f = S(u + p * vec2f(2.0, 0.0)); let g = S(u + p * vec2f(-2.0, 2.0)); let h = S(u + p * vec2f(0.0, 2.0)); let j = S(u + p * vec2f(2.0, 2.0)); let k = S(u + p * vec2f(-1.0, -1.0)); let l = S(u + p * vec2f(1.0, -1.0)); let m = S(u + p * vec2f(-1.0, 1.0)); let n = S(u + p * vec2f(1.0, 1.0));
  if (FIRST > 0.5) { // Karis average: no fireflies
    var q = array<vec3f, 5>((k + l + m + n) * 0.25, (a + b + d + e) * 0.25, (b + c + e + f) * 0.25, (d + e + g + h) * 0.25, (e + f + h + j) * 0.25); let wt = array<f32, 5>(0.5, 0.125, 0.125, 0.125, 0.125); var s = vec3f(0.0); var w = 0.0;
    for (var x = 0; x < 5; x++) { let y = wt[x] / (1.0 + luma(q[x]) * 0.25); s += q[x] * y; w += y; } return vec4f(min(s / w, vec3f(3000.0)), 1.0);
  }
  return vec4f(e * 0.125 + (a + c + g + j) * 0.03125 + (b + d + f + h) * 0.0625 + (k + l + m + n) * 0.125, 1.0);
}`;
const UP = /* wgsl */ `
@group(1) @binding(0) var t: texture_2d<f32>;
fn S(uv: vec2f) -> vec3f { return textureSampleLevel(t, sLinear, uv, 0.0).rgb; }
@fragment fn fs(i: FsOut) -> @location(0) vec4f { let p = 1.0 / vec2f(textureDimensions(t)); let u = i.uv; var c = S(u) * 4.0;
  c += (S(u + p * vec2f(-1.0, 0.0)) + S(u + p * vec2f(1.0, 0.0)) + S(u + p * vec2f(0.0, -1.0)) + S(u + p * vec2f(0.0, 1.0))) * 2.0 + S(u + p * vec2f(-1.0, -1.0)) + S(u + p * vec2f(1.0, -1.0)) + S(u + p * vec2f(-1.0, 1.0)) + S(u + p); return vec4f(c / 16.0, 1.0); }`;

const EXPOSURE = /* wgsl */ `
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> ex: array<f32, 4>;  // exposure, average log2 luminance, visible part of the sun, mean brightness of the finished picture
struct E { ev: f32, speedUp: f32, speedDown: f32, reset: f32, minEV: f32, maxEV: f32, fixedExp: f32, dt: f32, sun: vec2f, asp: f32, p: f32 };
@group(0) @binding(2) var<uniform> U: E;
@group(0) @binding(3) var depthT: texture_depth_2d;
@group(0) @binding(4) var vol: texture_2d<f32>;
var<workgroup> bins: array<atomic<u32>, 64>; var<workgroup> tone: atomic<u32>;
@compute @workgroup_size(16, 16) fn main(@builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let d = vec2f(textureDimensions(t)); let uv = (vec2f(l.xy) + 0.5) / 16.0; let c = textureLoad(t, vec2i(uv * d), 0).rgb; let lum = dot(c, vec3f(0.2126, 0.7152, 0.0722));
  let r = uv * 2.0 - 1.0; let w = u32(16.0 * exp(-1.1 * dot(r, r)) + 1.0); atomicAdd(&bins[u32(clamp((log2(max(lum, 1e-5)) + 12.0) * 2.6, 0.0, 63.0))], w); atomicAdd(&tone, u32(255.0 / (1.0 + 1.174 * pow(0.18 / max(lum * ex[0], 1e-6), 1.26)))); storageBarrier(); workgroupBarrier();
  if (li != 0u) { return; }
  var tot = 0u; for (var i = 0; i < 64; i++) { tot += atomicLoad(&bins[i]); }
  let a = f32(tot) * 0.35; let b = f32(tot) * 0.92; var acc = 0.0; var s = 0.0; var wS = 0.0;
  for (var i = 0; i < 64; i++) { let n = f32(atomicLoad(&bins[i])); let k = max(min(acc + n, b) - max(acc, a), 0.0); s += k * ((f32(i) + 0.5) / 2.6 - 12.0); wS += k; acc += n; }
  let avg = s / max(wS, 1.0); let target_ = clamp(-2.35 - avg + U.ev, U.minEV, U.maxEV); var e = log2(max(ex[0], 1e-6));
  if (U.reset > 0.5) { e = target_; } else { let sp = select(U.speedDown, U.speedUp, target_ > e); e += (target_ - e) * (1.0 - exp(-U.dt * sp)); }
  ex[0] = select(exp2(e), U.fixedExp, U.fixedExp > 0.0); ex[1] = avg; ex[3] = f32(atomicLoad(&tone)) / 65280.0;
  // how much of the solar disc (plus a small halo) is unobstructed
  var vis = 0.0; let ds = vec2f(textureDimensions(depthT)); let vs = vec2f(textureDimensions(vol));
  for (var i = 0; i < 24; i++) { let r = sqrt((f32(i) + 0.5) / 24.0) * 0.011; let a = f32(i) * 2.39996; let q = U.sun + vec2f(cos(a), sin(a) * U.asp) * r;
    if (all(q > vec2f(0.0)) && all(q < vec2f(1.0))) { vis += select(0.0, 1.0 - clamp(textureLoad(vol, vec2i(q * vs), 0).z, 0.0, 1.0), textureLoad(depthT, vec2i(q * ds), 0) <= 0.0); } else { vis += 0.6; } }
  ex[2] = select(mix(ex[2], vis / 24.0, 1.0 - exp(-U.dt * 14.0)), vis / 24.0, U.reset > 0.5);
}`;

export const GradeUniforms = new Struct('Grade', {
  bloom: 'f32', vignette: 'f32', grain: 'f32', ca: 'f32', saturation: 'f32', contrast: 'f32', temp: 'f32', tint: 'f32',
  fade: 'f32', letterbox: 'f32', sharpen: 'f32', wet: 'f32', sunUV: 'vec2f', sunVis: 'f32', flare: 'f32', lift: 'vec3f', local: 'f32', wide: 'f32',
});
const FINAL = /* wgsl */ `
${GradeUniforms.wgsl}
@group(1) @binding(0) var col: texture_2d<f32>;
@group(1) @binding(1) var bloomT: texture_2d<f32>;
@group(1) @binding(2) var<storage, read> ex: array<f32, 4>;
@group(1) @binding(3) var<uniform> G: Grade;
@group(1) @binding(4) var wideT: texture_2d<f32>; // heavily blurred scene
/** Film response: AgX primaries (no hue skews, clean highlight desaturation) with a log-logistic curve, i.e. a real toe and shoulder.
    slope = mid-tone contrast; 1 reproduces the scene, 1.4-1.7 is what cameras deliver. */
fn film(cIn: vec3f, slope: f32) -> vec3f {
  let inM = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  let c = max(inM * max(cIn, vec3f(0.0)), vec3f(1e-6)); return 1.0 / (1.0 + 1.174 * pow(vec3f(0.18) / c, vec3f(0.843 * slope)));
}
fn agxOut(c: vec3f) -> vec3f { return mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116) * c; }
fn at(uv: vec2f) -> vec3f { return textureSampleLevel(col, sLinear, uv, 0.0).rgb; }
fn ghost(uv: vec2f) -> vec3f { // restrained lens ghosts + veil when the sun is in frame
  let c = uv - 0.5; let s = G.sunUV - 0.5; let asp = vec2f(F.aspect, 1.0); var r = vec3f(0.0);
  let g = array<vec4f, 5>(vec4f(-0.35, 0.045, 0.5, 0.0), vec4f(-0.8, 0.09, 0.32, 0.3), vec4f(0.45, 0.03, 0.55, 0.7), vec4f(-1.4, 0.16, 0.16, 0.5), vec4f(1.7, 0.22, 0.1, 0.1));
  for (var i = 0; i < 5; i++) { let d = length((c - s * g[i].x) * asp); let k = smoothstep(g[i].y, g[i].y * 0.82, d) * (0.35 + 0.65 * smoothstep(0.0, g[i].y, d)); r += k * g[i].z * mix(vec3f(1.0, 0.72, 0.45), vec3f(0.5, 0.8, 1.0), g[i].w); }
  let d = length((uv - G.sunUV) * asp); return (r * 0.006 + vec3f(1.0, 0.95, 0.88) * (2.8 * exp(-d * 72.0) + 0.42 * exp(-d * 30.0)) + vec3f(1.0, 0.86, 0.68) * (0.17 * exp(-d * 14.0) + 0.055 * exp(-d * 4.5) + 0.02 * exp(-d * 1.6))) * G.sunVis * G.flare * ex[2];
}
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  var uv = i.uv; let ctr = uv - 0.5; let r2 = dot(ctr, ctr); let px = F.invOutputSize; let off = ctr * r2 * G.ca;
  var c = at(uv); if (G.ca > 0.0) { c = vec3f(at(uv + off).r, c.g, at(uv - off).b); }
  c = mix(c, textureSampleLevel(bloomT, sLinear, uv, 0.0).rgb, G.bloom); c += ghost(uv) * 12.0 / max(ex[0], 1e-3) * 0.35; c *= ex[0];
  c *= vec3f(1.0 + 0.16 * G.temp, 1.0 + 0.05 * G.tint, 1.0 - 0.18 * G.temp);
  c *= mix(1.0, pow(max(1.0 - r2 * 1.55, 0.0), 1.6), G.vignette);
  // local exposure: open the shade and hold the highlights a little, the way a camera's processing (or an eye) does
  let near = log2(max(luma(textureSampleLevel(wideT, sLinear, uv, 0.0).rgb) * G.wide * ex[0], 1e-4) / 0.18); let own = log2(max(luma(c), 1e-4) / 0.18); let zone = mix(near, own, 0.35);
  c *= exp2(G.local * (clamp(-zone, 0.0, 3.5) * 0.30 - clamp(zone, 0.0, 4.0) * 0.13));
  var d = film(c, G.contrast); d = max(d + G.lift * 0.02 * (1.0 - d), vec3f(0.0)); let l = luma(d); d = l + (d - l) * G.saturation; d = clamp(agxOut(d), vec3f(0.0), vec3f(1.0));
  return vec4f(d + (blueNoise(i.pos.xy).zzz - 0.5) / 255.0, luma(d));
}`;
/** Last pass, on display-referred colour: edge anti-aliasing for whatever temporal filtering left behind, sharpening, grain. */
const FINISH = /* wgsl */ `
${GradeUniforms.wgsl}
@group(1) @binding(0) var img: texture_2d<f32>;
@group(1) @binding(1) var<uniform> G: Grade;
fn T(uv: vec2f) -> vec4f { return textureSampleLevel(img, sLinear, uv, 0.0); }
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  let uv = i.uv; let p = F.invOutputSize; let m = T(uv); let n = T(uv - vec2f(0.0, p.y)); let s = T(uv + vec2f(0.0, p.y)); let e = T(uv + vec2f(p.x, 0.0)); let w = T(uv - vec2f(p.x, 0.0)); var c = m.rgb;
  let hi = max(m.a, max(max(n.a, s.a), max(e.a, w.a))); let lo = min(m.a, min(min(n.a, s.a), min(e.a, w.a))); let con = hi - lo;
  if (con > max(0.045, hi * 0.13)) { // FXAA-style: find the edge direction, walk it, shift the sample across it
    let nw = T(uv - p).a; let se = T(uv + p).a; let ne = T(uv + vec2f(p.x, -p.y)).a; let sw = T(uv + vec2f(-p.x, p.y)).a;
    let eh = abs(nw + sw - 2.0 * w.a) + 2.0 * abs(n.a + s.a - 2.0 * m.a) + abs(ne + se - 2.0 * e.a); let ev = abs(nw + ne - 2.0 * n.a) + 2.0 * abs(w.a + e.a - 2.0 * m.a) + abs(sw + se - 2.0 * s.a); let hor = eh >= ev;
    let a = select(w.a, n.a, hor); let b = select(e.a, s.a, hor); let up = abs(a - m.a) >= abs(b - m.a); let step_ = select(p.x, p.y, hor) * select(1.0, -1.0, up); let g = 0.25 * max(abs(a - m.a), abs(b - m.a)); let avg = 0.5 * (m.a + select(b, a, up));
    var q = uv; if (hor) { q.y += step_ * 0.5; } else { q.x += step_ * 0.5; } let d = select(vec2f(0.0, p.y), vec2f(p.x, 0.0), hor); var q1 = q; var q2 = q; var l1 = 0.0; var l2 = 0.0; var d1 = false; var d2 = false; let st = array<f32, 7>(1.0, 1.0, 1.5, 2.0, 2.0, 4.0, 8.0);
    for (var k = 0; k < 7; k++) { if (!d1) { q1 -= d * st[k]; l1 = T(q1).a - avg; d1 = abs(l1) >= g; } if (!d2) { q2 += d * st[k]; l2 = T(q2).a - avg; d2 = abs(l2) >= g; } if (d1 && d2) { break; } }
    let x1 = select(uv.y - q1.y, uv.x - q1.x, hor); let x2 = select(q2.y - uv.y, q2.x - uv.x, hor); let near1 = x1 < x2; let ok = select(l2 < 0.0, l1 < 0.0, near1) != (m.a < avg); let off = select(0.0, 0.5 - min(x1, x2) / (x1 + x2), ok);
    let sub_ = clamp(abs((2.0 * (n.a + s.a + e.a + w.a) + nw + ne + sw + se) / 12.0 - m.a) / con, 0.0, 1.0); let sb = sq(smoothstep(0.0, 1.0, sub_)) * 0.6; let o = max(off, sb); var r = uv; if (hor) { r.y += o * step_; } else { r.x += o * step_; } c = T(r).rgb;
  } else if (G.sharpen > 0.0) { // contrast-adaptive sharpening everywhere else
    let mn = min(c, min(min(n.rgb, s.rgb), min(e.rgb, w.rgb))); let mx = max(c, max(max(n.rgb, s.rgb), max(e.rgb, w.rgb))); let amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3f(1e-3)), vec3f(0.0), vec3f(1.0))); let k = -amp * 0.17 * G.sharpen * smoothstep(0.012, 0.055, con); /* flat areas hold only noise */ c = clamp((c + (n.rgb + s.rgb + e.rgb + w.rgb) * k) / (1.0 + 4.0 * k), vec3f(0.0), vec3f(1.0));
  }
  // photographic grain: soft clumps about 1.6 px wide, strongest in the mid-tones, new every frame
  let gp = i.pos.xy / 1.6 + vec2f(f32(F.frame % 97u) * 17.13, f32(F.frame % 89u) * 31.7); let gr = (textureSampleLevel(blueNoiseTex, sRepeat, gp / 128.0, 0.0).r + textureSampleLevel(blueNoiseTex, sRepeat, gp / 217.0 + 0.37, 0.0).g - 1.0) * 1.3; let l = luma(c); c += gr * G.grain * (0.25 + 0.75 * (1.0 - abs(l * 2.0 - 1.0))) * 0.018;
  c *= 1.0 - G.fade; if (abs(uv.y - 0.5) > 0.5 - G.letterbox) { c = vec3f(0.0); }
  return vec4f(clamp(c + (blueNoise(i.pos.xy).xxx - 0.5) / 255.0, vec3f(0.0), vec3f(1.0)), 1.0);
}`;

export class Post {
  private p!: Record<string, GPURenderPipeline>; private pExp!: GPUComputePipeline;
  private L!: Record<string, GPUBindGroupLayout>;
  private hist: GPUTexture[] = []; private mb!: GPUTexture; private dof!: GPUTexture; private dofG!: GPUTexture; private dofP!: GPUTexture; private tileA!: GPUTexture; private tileB!: GPUTexture; private bloom!: GPUTexture; private ldr!: GPUTexture;
  private flip = 0; private uTaa: GPUBuffer; private uMb: GPUBuffer; private uDof: GPUBuffer; private uExp: GPUBuffer; private uGrade: GPUBuffer; readonly exposure: GPUBuffer;
  private g: Record<string, GPUBindGroup> = {}; private mips = 6; reset = true;
  constructor(private e: Engine) {
    const U = GPUBufferUsage.UNIFORM; const { gpu } = e;
    this.uTaa = buffer(gpu, 'taa', 16, U); this.uMb = buffer(gpu, 'mb', 16, U); this.uDof = buffer(gpu, 'dof', 16, U); this.uExp = buffer(gpu, 'exp', 48, U); this.uGrade = buffer(gpu, 'grade', GradeUniforms.size, U);
    this.exposure = buffer(gpu, 'exposure', new Float32Array([0.1, 0, 0, 0]), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  }
  async init() {
    const { gpu, layouts } = this.e; const fl = layouts.frame;
    this.L = {
      taa: layout(gpu, 'taa', [{ tex: 'f' }, { tex: 'f' }, { tex: 'f' }, { tex: 'f', type: 'depth' }, { tex: 'f' }, { uniform: 'f' }]),
      tile: layout(gpu, 'mb tile', [{ tex: 'f' }, { uniform: 'f' }, { tex: 'f', type: 'depth' }, { tex: 'f' }]), one: layout(gpu, 'one', [{ tex: 'f' }]),
      mb: layout(gpu, 'mb', [{ tex: 'f' }, { tex: 'f' }, { tex: 'f' }, { tex: 'f', type: 'depth' }, { uniform: 'f' }, { tex: 'f' }]), dof: layout(gpu, 'dof', [{ tex: 'f' }, { tex: 'f', type: 'depth' }, { uniform: 'f' }]), dofMix: layout(gpu, 'dof mix', [{ tex: 'f' }, { tex: 'f', type: 'depth' }, { uniform: 'f' }, { tex: 'f' }]),
      exp: layout(gpu, 'exp', [{ tex: 'c' }, { rwstorage: 'c' }, { uniform: 'c' }, { tex: 'c', type: 'depth' }, { tex: 'c' }]), finish: layout(gpu, 'finish', [{ tex: 'f' }, { uniform: 'f' }]), final: layout(gpu, 'final', [{ tex: 'f' }, { tex: 'f' }, { storage: 'f' }, { uniform: 'f' }, { tex: 'f' }]),
    };
    const H: GPUTextureFormat = 'rgba16float'; const f = (n: string, l: GPUBindGroupLayout, code: string, t: GPUTextureFormat | GPUColorTargetState[], c?: Record<string, number>) => fullscreenPipeline(gpu, n, [fl, l], FRAME_WGSL + code, t, c);
    const add: GPUColorTargetState[] = [{ format: H, blend: { color: { srcFactor: 'constant', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'zero', operation: 'add' } } }];
    const [taa, tile, neigh, mb, dofPre, dof, dofMix, down0, down, up, final, finish] = await Promise.all([
      f('taa', this.L.taa, TAA, H), f('mb tile', this.L.tile, MOTION_TILE, H), f('mb neigh', this.L.one, MOTION_NEIGH, H), f('motion blur', this.L.mb, MOTION, H), f('dof pre', this.L.dof, DOF_PRE, H), f('dof', this.L.finish, DOF, H), f('dof mix', this.L.dofMix, DOF_MIX, H),
      f('bloom down0', this.L.one, DOWN, H, { FIRST: 1 }), f('bloom down', this.L.one, DOWN, H, { FIRST: 0 }), f('bloom up', this.L.one, UP, add), f('final', this.L.final, FINAL, 'rgba8unorm'), f('finish', this.L.finish, FINISH, gpu.format),
    ]);
    this.p = { taa, tile, neigh, mb, dofPre, dof, dofMix, down0, down, up, final, finish }; this.pExp = await computePipeline(gpu, 'exposure', [this.L.exp], EXPOSURE);
  }
  resize() {
    const { gpu, outW: W, outH: H, renderW, renderH, targets: t } = this.e; const H16: GPUTextureFormat = 'rgba16float';
    // everything in here except the motion tiles has output size, so a change of render scale keeps it, history included
    const keep = this.hist[0]?.width === W && this.hist[0]?.height === H; this.tileA?.destroy(); this.tileB?.destroy();
    const tw = Math.ceil(renderW / 20), th = Math.ceil(renderH / 20); this.tileA = texture(gpu, 'tile a', tw, th, H16); this.tileB = texture(gpu, 'tile b', tw, th, H16);
    if (!keep) {
      for (const x of [...this.hist, this.ldr, this.mb, this.dof, this.dofG, this.dofP, this.bloom]) x?.destroy();
      this.hist = [0, 1].map((i) => texture(gpu, 'taa' + i, W, H, H16)); this.mb = texture(gpu, 'motion blur', W, H, H16); this.dof = texture(gpu, 'dof', W, H, H16); this.dofG = texture(gpu, 'dof gather', W >> 1, H >> 1, H16); this.dofP = texture(gpu, 'dof pre', W >> 1, H >> 1, H16);
      this.mips = Math.max(3, Math.min(7, Math.floor(Math.log2(H / 2)) - 2)); this.bloom = texture(gpu, 'bloom', W >> 1, H >> 1, H16, { mips: this.mips }); this.ldr = texture(gpu, 'graded', W, H, 'rgba8unorm'); this.reset = true;
    }
    this.g = {};
    const v = (m: number) => this.bloom.createView({ baseMipLevel: m, mipLevelCount: 1 });
    for (let i = 0; i < 2; i++) this.g['taa' + i] = group(gpu, 'taa', this.L.taa, [t.hdr, this.hist[1 - i], t.velocity, t.depth, t.volVel, this.uTaa]);
    this.g.tile = group(gpu, 'tile', this.L.tile, [t.velocity, this.uMb, t.depth, t.volVel]); this.g.neigh = group(gpu, 'neigh', this.L.one, [this.tileA]);
    for (let i = 0; i < 2; i++) { this.g['mb' + i] = group(gpu, 'mb', this.L.mb, [this.hist[i], this.tileB, t.velocity, t.depth, this.uMb, t.volVel]); this.g['dofH' + i] = group(gpu, 'dof', this.L.dof, [this.hist[i], t.depth, this.uDof]); this.g['mixH' + i] = group(gpu, 'dof mix', this.L.dofMix, [this.hist[i], t.depth, this.uDof, this.dofG]); }
    this.g.dofG = group(gpu, 'dof gather', this.L.finish, [this.dofP, this.uDof]); this.g.dofM = group(gpu, 'dof', this.L.dof, [this.mb, t.depth, this.uDof]); this.g.mixM = group(gpu, 'dof mix', this.L.dofMix, [this.mb, t.depth, this.uDof, this.dofG]);
    for (const [k, s] of [['H0', this.hist[0]], ['H1', this.hist[1]], ['M', this.mb], ['D', this.dof]] as const) { this.g['b0' + k] = group(gpu, 'b0', this.L.one, [s]); this.g['fin' + k] = group(gpu, 'fin', this.L.final, [s, v(0), this.exposure, this.uGrade, v(Math.min(4, this.mips - 1))]); }
    for (let m = 0; m < this.mips; m++) this.g['bm' + m] = group(gpu, 'bm', this.L.one, [v(m)]);
    this.g.finish = group(gpu, 'finish', this.L.finish, [this.ldr, this.uGrade]);
    this.g.exp = group(gpu, 'exp', this.L.exp, [v(Math.min(3, this.mips - 1)), this.exposure, this.uExp, t.depth, t.volVel]);
  }
  /** 0 … 1, how bright the finished picture is on average; read back a few times per second */ brightness = 0.45; private back: GPUBuffer | null = null; private backBusy = false;
  readBack() {
    const { gpu, frame } = this.e; if (this.backBusy || frame % 12) return; const b = (this.back ??= gpu.device.createBuffer({ label: 'brightness', size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })); const enc = gpu.device.createCommandEncoder(); enc.copyBufferToBuffer(this.exposure, 12, b, 0, 4); gpu.queue.submit([enc.finish()]);
    this.backBusy = true; b.mapAsync(GPUMapMode.READ).then(() => { const v = new Float32Array(b.getMappedRange())[0]; if (v >= 0 && v <= 1) this.brightness = v; b.unmap(); this.backBusy = false; }).catch(() => {});
  }
  history(i: number) { return this.hist[i]; }
  /** which history texture holds the previous frame */ get lastIndex() { return 1 - this.flip; }
  run(enc: GPUCommandEncoder, out: GPUTextureView, dt: number) {
    const { e } = this; const q = e.gpu.queue; const t = e.timer; const cam = e.camera; const look = e.look; const i = this.flip; this.flip ^= 1; const fg = e.groups.frame;
    q.writeBuffer(this.uTaa, 0, new Uint32Array([this.reset || e.cut ? 1 : 0, 0, 0, 0]));
    const pass = (label: string, view: GPUTextureView, pipe: GPURenderPipeline, g: GPUBindGroup, load = false, blend?: number) => {
      const p = enc.beginRenderPass({ label, colorAttachments: [{ view, loadOp: load ? 'load' : 'clear', storeOp: 'store' }], ...t.pass(label) }); p.setPipeline(pipe); p.setBindGroup(0, fg); p.setBindGroup(1, g); if (blend !== undefined) p.setBlendConstant([blend, blend, blend, 1]); p.draw(3); p.end();
    };
    pass('taa', this.hist[i].createView(), this.p.taa, this.g['taa' + i]); let src = 'H' + i;
    const shutter = e.quality.motionBlur && !e.cut ? cam.shutter * (e.film ? 1 : Math.min(1.5, 1 / 60 / Math.max(dt, 1 / 240))) : 0;
    if (shutter > 0.01) {
      q.writeBuffer(this.uMb, 0, new Float32Array([shutter, Math.min(64, e.outH * 0.045), 20, 0]));
      pass('motion blur', this.tileA.createView(), this.p.tile, this.g.tile); pass('motion blur', this.tileB.createView(), this.p.neigh, this.g.neigh); pass('motion blur', this.mb.createView(), this.p.mb, this.g['mb' + i]); src = 'M';
    }
    if (cam.aperture > 0 && e.quality.dof) {
      const f = 0.012 / Math.tan(cam.fovY / 2); const c = ((f * f) / (cam.aperture * Math.max(cam.focus - f, 0.05)) / 0.024) * e.outH; // CoC diameter in px at infinity on a 24 mm-high sensor
      q.writeBuffer(this.uDof, 0, new Float32Array([cam.focus, c * 0.5, Math.min(26, e.outH * 0.024), 0])); if (c > 0.6) { pass('dof', this.dofP.createView(), this.p.dofPre, src === 'M' ? this.g.dofM : this.g['dofH' + i]); pass('dof', this.dofG.createView(), this.p.dof, this.g.dofG); pass('dof', this.dof.createView(), this.p.dofMix, src === 'M' ? this.g.mixM : this.g['mixH' + i]); src = 'D'; }
    }
    const v = (m: number) => this.bloom.createView({ baseMipLevel: m, mipLevelCount: 1 });
    pass('bloom', v(0), this.p.down0, this.g['b0' + src]); for (let m = 1; m < this.mips; m++) pass('bloom', v(m), this.p.down, this.g['bm' + (m - 1)]);
    q.writeBuffer(this.uExp, 0, new Float32Array([look.ev + cam.ev, 2.6, 1.5, this.reset || e.cut || e.warm ? 1 : 0, -9, 9, look.fixedExposure, dt, ...e.sunScreen().uv, e.outW / e.outH, 0]));
    const c = enc.beginComputePass({ label: 'exposure', ...t.pass('bloom') }); c.setPipeline(this.pExp); c.setBindGroup(0, this.g.exp); c.dispatchWorkgroups(1); c.end();
    for (let m = this.mips - 1; m > 0; m--) pass('bloom', v(m - 1), this.p.up, this.g['bm' + m], true, 0.85);
    let wideSum = 0; for (let m = Math.min(4, this.mips - 1), w = 1; m < this.mips; m++, w *= 0.85) wideSum += w;
    // normalise the additive pyramid: weights 1 + .85 + .85² …
    let s = 0; for (let m = 0, w = 1; m < this.mips; m++, w *= 0.85) s += w;
    const sun = e.sunScreen(); GradeUniforms.set('bloom', look.bloom / s).set('vignette', look.vignette).set('grain', look.grain).set('ca', look.ca).set('saturation', look.saturation).set('contrast', look.contrast).set('temp', look.temp).set('tint', look.tint)
      .set('fade', look.fade).set('letterbox', look.letterbox).set('sharpen', look.sharpen).set('sunUV', sun.uv).set('sunVis', sun.visible).set('flare', look.flare).set('lift', look.lift).set('local', look.local).set('wide', 1 / wideSum);
    q.writeBuffer(this.uGrade, 0, GradeUniforms.data); pass('final', this.ldr.createView(), this.p.final, this.g['fin' + src]); pass('final', out, this.p.finish, this.g.finish); this.reset = false;
  }
}

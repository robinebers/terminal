// Shared WGSL. Every engine-built pipeline gets FRAME_WGSL (group 0) prepended; geometry passes also get GBUFFER_WGSL,
// shading passes get LIGHT_WGSL (group 1).
import { Struct } from './gpu.ts';

export const FrameUniforms = new Struct('Frame', {
  viewProj: 'mat4x4f', // jittered; input is a CAMERA-RELATIVE position after curve()
  viewProjNJ: 'mat4x4f', // same without TAA jitter
  prevViewProj: 'mat4x4f', // last frame, no jitter, relative to last frame's camera
  invViewProj: 'mat4x4f',
  view: 'mat4x4f', // rotation only
  proj: 'mat4x4f',
  camPos: 'vec3f', time: 'f32', // camera world position (flat world)
  camDelta: 'vec3f', dt: 'f32', // camPos - previous camPos
  sunDir: 'vec3f', halfInvR: 'f32', // toward the sun; 1 / (2 * earth radius)
  sunColor: 'vec3f', cosSunRadius: 'f32', // solar irradiance at the top of the atmosphere (engine units)
  camRight: 'vec3f', tanHalfFovY: 'f32',
  camUp: 'vec3f', aspect: 'f32',
  camFwd: 'vec3f', near: 'f32',
  renderSize: 'vec2f', invRenderSize: 'vec2f',
  outputSize: 'vec2f', invOutputSize: 'vec2f',
  jitter: 'vec2f', prevJitter: 'vec2f', // in NDC
  frame: 'u32', flags: 'u32', lzAlt: 'f32', apMaxDist: 'f32',
  wind: 'vec3f', gust: 'f32',
  rayleigh: 'vec3f', rayleighH: 'f32',
  mieS: 'vec3f', mieH: 'f32',
  mieA: 'vec3f', mieG: 'f32',
  ozone: 'vec3f', groundLevel: 'f32',
  groundAlbedo: 'vec3f', mistDensity: 'f32',
  mist: 'vec4f', // base, top, extinction 1/m, noise scale
  snow: 'vec4f', // line MSL, fade, amount, reserved
  cloudShadow: 'vec4f', // xy = centre x,z of the shadow map, z = 1 / size, w = reference altitude
  cloudSlab: 'vec4f', // lowest base, highest top, enabled, reserved
  staticShadow: 'array<mat4x4f,3>', // camera-relative (flat) position -> shadow clip
  staticShadowInfo: 'array<vec4f,3>', // texel size (m), valid, radius, depth range (m)
  dynShadow: 'array<mat4x4f,2>',
  dynShadowInfo: 'array<vec4f,2>',
  terrainInfo: 'vec4f', // level count, half size of level 0, height res, color res
  interior: 'vec4f', // cabin probe colour, amount
  user: 'array<vec4f,4>',
});

/** Group 0 for every pass. */
export const FRAME_WGSL = /* wgsl */ `
${FrameUniforms.wgsl}
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var sLinear: sampler;        // clamp, trilinear
@group(0) @binding(2) var sRepeat: sampler;        // repeat, trilinear, anisotropic
@group(0) @binding(3) var sNearest: sampler;       // clamp, nearest
@group(0) @binding(4) var blueNoiseTex: texture_2d<f32>;      // 128² RGBA blue noise
@group(0) @binding(5) var heightTex: texture_2d_array<f32>;   // terrain altitude MSL per clipmap level
@group(0) @binding(6) var auxTex: texture_2d_array<f32>;      // R water sdf, G paved, B canopy, A clean-of-baked-shadow
@group(0) @binding(7) var colorTex: texture_2d_array<f32>;    // sRGB imagery per clipmap level

const PI = 3.14159265359;
const TAU = 6.28318530718;
const EARTH_R = 6371000.0;

fn sq(x: f32) -> f32 { return x * x; }
fn saturate3(v: vec3f) -> vec3f { return clamp(v, vec3f(0.0), vec3f(1.0)); }
fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn remap(x: f32, a: f32, b: f32, c: f32, d: f32) -> f32 { return c + (d - c) * clamp((x - a) / (b - a), 0.0, 1.0); }
fn srgbToLinear(c: vec3f) -> vec3f { return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)); }
fn linearToSrgb(c: vec3f) -> vec3f { return select(1.055 * pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308)); }

// ---- hashing and noise
fn pcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn pcg3(vin: vec3u) -> vec3u { var v = vin * 1664525u + 1013904223u; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v = v ^ (v >> vec3u(16u)); v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; return v; }
fn hash11(p: f32) -> f32 { return f32(pcg(bitcast<u32>(p))) / 4294967295.0; }
fn hash21(p: vec2f) -> f32 { let i = vec2i(floor(p)); return f32(pcg3(vec3u(bitcast<vec2u>(i), 7u)).x) / 4294967295.0; }
fn hash22(p: vec2f) -> vec2f { let i = vec2i(floor(p)); return vec2f(pcg3(vec3u(bitcast<vec2u>(i), 11u)).xy) / 4294967295.0; }
fn hash33(p: vec3f) -> vec3f { let i = vec3i(floor(p)); return vec3f(pcg3(bitcast<vec3u>(i))) / 4294967295.0; }
/** Value noise with analytic derivative: x = value (-1..1), yz = d/dp */
fn vnoise2d(p: vec2f) -> vec3f {
  let i = floor(p); let f = p - i;
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  let a = hash21(i); let b = hash21(i + vec2f(1.0, 0.0)); let c = hash21(i + vec2f(0.0, 1.0)); let d = hash21(i + vec2f(1.0, 1.0));
  let k0 = a; let k1 = b - a; let k2 = c - a; let k4 = a - b - c + d;
  return vec3f(-1.0 + 2.0 * (k0 + k1 * u.x + k2 * u.y + k4 * u.x * u.y), 2.0 * du * vec2f(k1 + k4 * u.y, k2 + k4 * u.x));
}
fn vnoise(p: vec2f) -> f32 { return vnoise2d(p).x; }
fn vnoise3(p: vec3f) -> f32 {
  let i = floor(p); let f = p - i; let u = f * f * (3.0 - 2.0 * f);
  let h = vec2f(0.0, 1.0);
  let a = mix(hash33(i).x, hash33(i + h.yxx).x, u.x); let b = mix(hash33(i + h.xyx).x, hash33(i + h.yyx).x, u.x);
  let c = mix(hash33(i + h.xxy).x, hash33(i + h.yxy).x, u.x); let d = mix(hash33(i + h.xyy).x, hash33(i + h.yyy).x, u.x);
  return mix(mix(a, b, u.y), mix(c, d, u.y), u.z) * 2.0 - 1.0;
}
fn fbm2(pIn: vec2f, oct: i32) -> f32 { var p = pIn; var s = 0.0; var a = 0.5; for (var i = 0; i < oct; i++) { s += a * vnoise(p); p = mat2x2f(1.6, 1.2, -1.2, 1.6) * p; a *= 0.5; } return s; }
/** Blue noise in [0,1), different every frame (golden-ratio animated). */
fn blueNoise(pix: vec2f) -> vec4f {
  let n = textureLoad(blueNoiseTex, vec2i(pix) & vec2i(127), 0);
  return fract(n + f32(F.frame % 64u) * vec4f(0.61803399, 0.75487767, 0.56984029, 0.35530432));
}
fn blueNoiseStatic(pix: vec2f) -> vec4f { return textureLoad(blueNoiseTex, vec2i(pix) & vec2i(127), 0); }
fn ign(pix: vec2f) -> f32 { return fract(52.9829189 * fract(dot(pix + 5.588238 * f32(F.frame % 64u), vec2f(0.06711056, 0.00583715)))); }

// ---- spaces. "rel" = flat world position minus camera position.
fn curve(rel: vec3f) -> vec3f { return vec3f(rel.x, rel.y - dot(rel.xz, rel.xz) * F.halfInvR, rel.z); }
fn uncurve(rel: vec3f) -> vec3f { return vec3f(rel.x, rel.y + dot(rel.xz, rel.xz) * F.halfInvR, rel.z); }
/** Flat camera-relative position -> jittered clip position. Use for @builtin(position). */
fn relToClip(rel: vec3f) -> vec4f { return F.viewProj * vec4f(curve(rel), 1.0); }
/** Same without jitter, for velocity. */
fn relToClipNJ(rel: vec3f) -> vec4f { return F.viewProjNJ * vec4f(curve(rel), 1.0); }
/** prevRel = last frame's flat world position minus last frame's camera. For static geometry prevRel = rel + F.camDelta. */
fn prevRelToClip(prevRel: vec3f) -> vec4f { return F.prevViewProj * vec4f(curve(prevRel), 1.0); }
fn velocityUV(cur: vec4f, prev: vec4f) -> vec2f { return (cur.xy / cur.w - prev.xy / prev.w) * vec2f(0.5, -0.5); }
/** Curved camera-relative position of a pixel. depth is reversed-Z (0 = infinitely far). */
fn relFromDepth(uv: vec2f, depth: f32) -> vec3f {
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) - F.jitter;
  let d = F.camFwd + F.camRight * (ndc.x * F.tanHalfFovY * F.aspect) + F.camUp * (ndc.y * F.tanHalfFovY);
  return d * (F.near / max(depth, 1e-9));
}
fn viewDir(uv: vec2f) -> vec3f {
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) - F.jitter;
  return normalize(F.camFwd + F.camRight * (ndc.x * F.tanHalfFovY * F.aspect) + F.camUp * (ndc.y * F.tanHalfFovY));
}
fn linearDepth(depth: f32) -> f32 { return F.near / max(depth, 1e-9); }
fn basisFromNormal(n: vec3f) -> mat3x3f {
  let s = select(-1.0, 1.0, n.z >= 0.0); let a = -1.0 / (s + n.z); let b = n.x * n.y * a;
  return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n);
}
fn octEncode(nIn: vec3f) -> vec2f { let n = nIn / (abs(nIn.x) + abs(nIn.y) + abs(nIn.z)); return select((1.0 - abs(n.yx)) * select(vec2f(-1.0), vec2f(1.0), n.xy >= vec2f(0.0)), n.xy, n.z >= 0.0); }
fn octDecode(e: vec2f) -> vec3f { var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y)); let t = clamp(-n.z, 0.0, 1.0); n = vec3f(n.xy + select(vec2f(t), vec2f(-t), n.xy >= vec2f(0.0)), n.z); return normalize(n); }

// ---- terrain queries, valid in any stage. wxz = flat world x,z.
fn terrainLevel(wxz: vec2f) -> f32 {
  let d = max(abs(wxz.x), abs(wxz.y)) / (F.terrainInfo.y * 0.97);
  return clamp(ceil(log2(max(d, 1e-6))), 0.0, F.terrainInfo.x - 1.0);
}
fn levelUV(wxz: vec2f, level: f32) -> vec2f { let half = F.terrainInfo.y * exp2(level); return wxz / (2.0 * half) + 0.5; }
fn heightAtLevel(wxz: vec2f, level: f32) -> f32 { return textureSampleLevel(heightTex, sLinear, levelUV(wxz, level), i32(level), 0.0).r; }
/** Terrain altitude MSL; pass minLevel > 0 for a coarser, cheaper-to-cache answer. */
fn terrainHeight(wxz: vec2f, minLevel: f32) -> f32 { return heightAtLevel(wxz, max(terrainLevel(wxz), minLevel)); }
fn terrainNormal(wxz: vec2f, minLevel: f32) -> vec3f {
  let l = max(terrainLevel(wxz), minLevel); let e = 2.0 * F.terrainInfo.y * exp2(l) / F.terrainInfo.z;
  let hx = heightAtLevel(wxz + vec2f(e, 0.0), l) - heightAtLevel(wxz - vec2f(e, 0.0), l);
  let hz = heightAtLevel(wxz + vec2f(0.0, e), l) - heightAtLevel(wxz - vec2f(0.0, e), l);
  return normalize(vec3f(-hx, 2.0 * e, -hz));
}
`;

/** G-buffer output. Shading models are resolved in one deferred lighting pass so every module is lit identically. */
export const GBUFFER_WGSL = /* wgsl */ `
const SM_STANDARD = 1u;  // custom: x specular scale (0.5 = F0 0.04), y clear coat, z emissive strength (colour = albedo)
const SM_FOLIAGE  = 2u;  // custom: translucent tint rgb (light through the leaf)
const SM_CLOTH    = 3u;  // custom: x sheen, y transmission 0-1 (sun through nylon), z unused
const SM_WATER    = 4u;  // albedo = body scattering colour, custom: x foam, y sub-pixel wave slope variance * 8, z shallow (0-1)
const SM_SNOW     = 5u;  // custom: x sparkle, y wetness
const SM_EMISSIVE = 6u;  // albedo * custom.z * 64 added as light, no lighting
const SM_INTERIOR = 7u;  // aircraft cabin: ambient comes from the cabin probe * ao instead of the sky; custom as STANDARD
const SM_SKIN     = 8u;  // custom: x subsurface

struct GBufOut {
  @location(0) a: vec4f,  // rgba8unorm-srgb   albedo, shading model
  @location(1) b: vec4f,  // rgba16float       oct normal, roughness, metallic
  @location(2) c: vec4f,  // rgba8unorm        ao, custom
  @location(3) v: vec2f,  // rg16float         screen velocity in uv
};
struct Surface {
  albedo: vec3f, normal: vec3f, roughness: f32, metallic: f32, ao: f32, model: u32, custom: vec3f, velocity: vec2f,
};
fn surfaceDefault() -> Surface { return Surface(vec3f(0.5), vec3f(0.0, 1.0, 0.0), 0.7, 0.0, 1.0, SM_STANDARD, vec3f(0.5, 0.0, 0.0), vec2f(0.0)); }
fn packGBuffer(s: Surface) -> GBufOut {
  var o: GBufOut;
  o.a = vec4f(saturate3(s.albedo), f32(s.model) / 255.0);
  o.b = vec4f(octEncode(normalize(s.normal)), clamp(s.roughness, 0.02, 1.0), s.metallic);
  o.c = vec4f(s.ao, saturate3(s.custom));
  o.v = s.velocity;
  return o;
}
/** Tangent-space normal map without vertex tangents. rel = camera-relative position, n = geometric normal. */
fn perturbNormal(n: vec3f, rel: vec3f, uv: vec2f, tn: vec3f) -> vec3f {
  let dp1 = dpdx(rel); let dp2 = dpdy(rel); let duv1 = dpdx(uv); let duv2 = dpdy(uv);
  let dp2p = cross(dp2, n); let dp1p = cross(n, dp1);
  let t = dp2p * duv1.x + dp1p * duv2.x; let b = dp2p * duv1.y + dp1p * duv2.y;
  let im = inverseSqrt(max(max(dot(t, t), dot(b, b)), 1e-20));
  return normalize(t * im * tn.x + b * im * tn.y + n * tn.z);
}
/** Roughness increase from normal-map minification (Tokuyoshi-Kaplanyan style) — kills specular aliasing. */
fn specularAA(n: vec3f, rough: f32) -> f32 {
  let du = dpdx(n); let dv = dpdy(n); let k = min(0.5 * 0.25 * (dot(du, du) + dot(dv, dv)) * 2.0, 0.18);
  let a = rough * rough; return sqrt(sqrt(clamp(a * a + k, 0.0, 1.0)));
}
`;

/** Group 1: lighting resources for shading passes (deferred lighting, forward transparents, clouds). */
export const LIGHT_WGSL = /* wgsl */ `
@group(1) @binding(0) var transmittanceTex: texture_2d<f32>;
@group(1) @binding(1) var multiScatTex: texture_2d<f32>;
@group(1) @binding(2) var skyViewTex: texture_2d<f32>;          // rgb in-scatter, a transmittance
@group(1) @binding(3) var apScatterTex: texture_3d<f32>;
@group(1) @binding(4) var apTransTex: texture_3d<f32>;
@group(1) @binding(5) var envTex: texture_cube<f32>;            // GGX-prefiltered, roughness = mip / (mips-1)
@group(1) @binding(6) var<storage, read> sh: array<vec4f, 9>;   // sky + ground irradiance / PI, SH L2
@group(1) @binding(7) var sShadow: sampler_comparison;
@group(1) @binding(8) var staticShadowTex: texture_depth_2d_array;
@group(1) @binding(9) var dynShadowTex: texture_depth_2d_array;
@group(1) @binding(10) var terrainShadeTex: texture_2d_array<f32>; // r shadow top above ground, g occluder distance, b sky visibility, a bounce
@group(1) @binding(11) var cloudShadowTex: texture_2d<f32>;     // r transmittance along the sun ray, g mean altitude of the blocker

// ---- atmosphere (all metres; altitude above mean sea level)
const ATM_H = 100000.0;
fn raySphereTop(h: f32, mu: f32) -> f32 { // distance to the top of the atmosphere, stable for small h
  let r = EARTH_R + h; let disc = r * r * mu * mu + (ATM_H - h) * (2.0 * EARTH_R + ATM_H + h);
  return max(0.0, -r * mu + sqrt(max(disc, 0.0)));
}
fn hitsGround(h: f32, mu: f32) -> bool { let r = EARTH_R + h; return mu < 0.0 && r * r * (mu * mu - 1.0) + EARTH_R * EARTH_R >= 0.0; }
fn altAlong(h: f32, mu: f32, t: f32) -> f32 {
  let r = EARTH_R + h; let n = h * (2.0 * EARTH_R + h) + t * t + 2.0 * r * mu * t;
  return n / (sqrt(max(EARTH_R * EARTH_R + n, 0.0)) + EARTH_R);
}
fn transUV(h: f32, mu: f32) -> vec2f {
  let H = sqrt(ATM_H * (2.0 * EARTH_R + ATM_H)); let rho = sqrt(max(h, 0.0) * (2.0 * EARTH_R + max(h, 0.0)));
  let d = raySphereTop(h, mu); let dMin = ATM_H - h; let dMax = rho + H;
  return vec2f(0.5 / 256.0 + clamp((d - dMin) / (dMax - dMin), 0.0, 1.0) * (1.0 - 1.0 / 256.0), 0.5 / 64.0 + rho / H * (1.0 - 1.0 / 64.0));
}
/** Transmittance from altitude h toward a direction with zenith cosine mu, including the soft planet horizon. */
fn sunTransmittance(h: f32, mu: f32) -> vec3f {
  let r = EARTH_R + max(h, 0.0); let muH = -sqrt(max(1.0 - sq(EARTH_R / r), 0.0));
  let vis = smoothstep(-0.0046, 0.0046, mu - muH);
  return textureSampleLevel(transmittanceTex, sLinear, transUV(max(h, 0.0), max(mu, muH + 0.0002)), 0.0).rgb * vis;
}
fn skyViewUV(h: f32, dir: vec3f) -> vec2f {
  let r = EARTH_R + max(h, 1.0); let vH = sqrt(max(r * r - EARTH_R * EARTH_R, 0.0)); let beta = acos(clamp(vH / r, 0.0, 1.0)); let zh = PI - beta;
  let vz = acos(clamp(dir.y, -1.0, 1.0)); var v: f32;
  if (vz < zh) { v = (1.0 - sqrt(max(1.0 - vz / zh, 0.0))) * 0.5; } else { v = 0.5 + 0.5 * sqrt(clamp((vz - zh) / beta, 0.0, 1.0)); }
  let sd = normalize(F.sunDir.xz + vec2f(1e-6, 0.0)); let dd = normalize(dir.xz + vec2f(1e-7, 0.0));
  let az = acos(clamp(dot(sd, dd), -1.0, 1.0)); // symmetric about the sun
  return vec2f(sqrt(az / PI) * (1.0 - 1.0 / 192.0) + 0.5 / 192.0, clamp(v, 0.5 / 128.0, 1.0 - 0.5 / 128.0));
}
/** Sky radiance for a direction seen from the camera altitude (no sun disc). a = transmittance to space/ground. */
fn skyRadiance(dir: vec3f) -> vec4f { return textureSampleLevel(skyViewTex, sLinear, skyViewUV(F.camPos.y, dir), 0.0); }
fn sunDisc(dir: vec3f) -> vec3f {
  let c = dot(dir, F.sunDir); if (c < F.cosSunRadius - 0.00002) { return vec3f(0.0); }
  let edge = smoothstep(F.cosSunRadius - 0.0000025, F.cosSunRadius + 0.0000025, c);
  let r = clamp(sqrt(max(1.0 - c * c, 0.0)) / sqrt(1.0 - F.cosSunRadius * F.cosSunRadius), 0.0, 1.0); let mu = sqrt(max(1.0 - r * r, 0.0));
  return F.sunColor * 9000.0 * edge * pow(vec3f(max(mu, 0.02)), vec3f(0.42, 0.51, 0.65)) * sunTransmittance(F.camPos.y, F.sunDir.y);
}
/** Aerial perspective for a point at camera distance dist (m) seen at screen uv. */
struct Aerial { scatter: vec3f, trans: vec3f };
fn aerial(uv: vec2f, dist: f32) -> Aerial {
  let w = sqrt(clamp(dist / F.apMaxDist, 0.0, 1.0)); let D = 48.0; let z = w * D; let near = clamp(z / 0.5, 0.0, 1.0);
  let c = vec3f(uv, clamp(z, 0.5, D - 0.5) / D);
  return Aerial(textureSampleLevel(apScatterTex, sLinear, c, 0.0).rgb * near, mix(vec3f(1.0), textureSampleLevel(apTransTex, sLinear, c, 0.0).rgb, near));
}

// ---- ambient
fn shIrradiance(n: vec3f) -> vec3f { // already divided by PI: multiply by albedo
  return max(vec3f(0.0), sh[0].rgb + sh[1].rgb * n.y + sh[2].rgb * n.z + sh[3].rgb * n.x + sh[4].rgb * (n.x * n.y) + sh[5].rgb * (n.y * n.z)
    + sh[6].rgb * (3.0 * n.z * n.z - 1.0) + sh[7].rgb * (n.x * n.z) + sh[8].rgb * (n.x * n.x - n.y * n.y));
}
const ENV_MIPS = 6.0;
fn envSpecular(r: vec3f, rough: f32) -> vec3f { return textureSampleLevel(envTex, sLinear, r, sqrt(clamp(rough, 0.0, 1.0)) * (ENV_MIPS - 1.0)).rgb; }

// ---- shadows. rel = FLAT camera-relative position (uncurved).
const VOGEL = 2.39996323;
fn pcfStatic(layer: i32, clip: vec3f, texel: f32, radiusM: f32, rot: f32, taps: i32) -> f32 {
  let uv = clip.xy * vec2f(0.5, -0.5) + 0.5; let s = radiusM / (texel * f32(textureDimensions(staticShadowTex).x)); var sum = 0.0;
  for (var i = 0; i < taps; i++) { let a = f32(i) * VOGEL + rot; let r = sqrt((f32(i) + 0.5) / f32(taps)); sum += textureSampleCompareLevel(staticShadowTex, sShadow, uv + vec2f(cos(a), sin(a)) * r * s, layer, clip.z); }
  return sum / f32(taps);
}
fn staticShadow(rel: vec3f, n: vec3f, rot: f32) -> f32 {
  for (var i = 0; i < 3; i++) {
    let info = F.staticShadowInfo[i]; if (info.y <= 0.001) { continue; }
    let off = n * info.x * (1.0 + 2.0 * (1.0 - clamp(dot(n, F.sunDir), 0.0, 1.0))) + F.sunDir * info.x * 0.6;
    let c = (F.staticShadow[i] * vec4f(rel + off, 1.0)).xyz;
    if (all(abs(c.xy) < vec2f(0.985)) && c.z > 0.0 && c.z < 1.0) {
      let edge = smoothstep(0.985, 0.9, max(abs(c.x), abs(c.y))) * info.y;
      let s = pcfStatic(i, c, info.x, max(info.x * 1.6, 0.12), rot, 10);
      if (edge > 0.999 || i == 2) { return mix(1.0, s, edge); }
      let j = i + 1; let inf2 = F.staticShadowInfo[j]; if (inf2.y <= 0.001) { return mix(1.0, s, smoothstep(0.985, 0.9, max(abs(c.x), abs(c.y)))); }
      let c2 = (F.staticShadow[j] * vec4f(rel + n * inf2.x * 2.0 + F.sunDir * inf2.x * 0.6, 1.0)).xyz;
      return mix(pcfStatic(j, c2, inf2.x, inf2.x * 1.6, rot, 8), s, edge);
    }
  }
  return 1.0;
}
fn dynamicShadow(rel: vec3f, n: vec3f, rot: f32) -> f32 {
  for (var i = 0; i < 2; i++) {
    let info = F.dynShadowInfo[i]; if (info.y < 0.5) { continue; }
    let c = (F.dynShadow[i] * vec4f(rel + n * info.x * 1.8 + F.sunDir * info.x * 0.8, 1.0)).xyz;
    if (all(abs(c.xy) < vec2f(0.97)) && c.z > 0.0 && c.z < 1.0) {
      let uv = c.xy * vec2f(0.5, -0.5) + 0.5; let size = 2.0 * info.z;
      // contact hardening: find the casters, then blur by the sun's half-degree over the distance to them. Your own shadow
      // starts as a pale smudge far below and sharpens until it meets your feet.
      let search = min(2.8, info.z * 0.2) / size; var zb = 0.0; var nb = 0.0;
      for (var k = 0; k < 8; k++) { let a = f32(k) * VOGEL + rot; let q = uv + vec2f(cos(a), sin(a)) * sqrt((f32(k) + 0.5) / 8.0) * search; let d = textureLoad(dynShadowTex, clamp(vec2i(q * 2048.0), vec2i(0), vec2i(2047)), i, 0); if (d > c.z + 0.006 / info.w) { zb += d; nb += 1.0; } } // anything more than 6 mm nearer to the sun
      if (nb < 0.5) { // probably open sky; four close taps catch thin walls the search stepped over
        var q = 0.0; for (var k = 0; k < 4; k++) { let a = f32(k) * 1.5708 + rot; q += textureSampleCompareLevel(dynShadowTex, sShadow, uv + vec2f(cos(a), sin(a)) * (1.1 / 2048.0), i, c.z); } return q * 0.25;
      }
      let R = clamp((zb / nb - c.z) * info.w * 0.0047 / size, 1.4 / 2048.0, search); var sum = 0.0;
      for (var k = 0; k < 12; k++) { let a = f32(k) * VOGEL + rot; let r = sqrt((f32(k) + 0.5) / 12.0) * R; sum += textureSampleCompareLevel(dynShadowTex, sShadow, uv + vec2f(cos(a), sin(a)) * r, i, c.z); }
      return sum / 12.0;
    }
  }
  return 1.0;
}
/** Mountain / horizon shadows for any point in the air or on the ground. World position. */
fn terrainShade(w: vec3f) -> vec2f { // x sun visibility, y sky visibility
  let l = max(terrainLevel(w.xz), 1.0); let s = textureSampleLevel(terrainShadeTex, sLinear, levelUV(w.xz, l), i32(l), 0.0);
  let pen = max(s.g * 0.0093, 1.5 * exp2(l) * 0.25); let above = w.y - heightAtLevel(w.xz, l); // penumbra from the solar angular diameter; s.r is relative to the ground
  return vec2f(smoothstep(-1.0, 0.0, (above - s.r) / pen), mix(1.0, s.b, clamp(1.0 - above / 600.0, 0.0, 1.0)));
}
fn cloudShadow(w: vec3f) -> f32 {
  if (F.cloudSlab.z < 0.5) { return 1.0; }
  let k = (F.cloudShadow.w - w.y) / max(F.sunDir.y, 0.05); let p = w.xz + F.sunDir.xz * k; let uv = (p - F.cloudShadow.xy) * F.cloudShadow.z + 0.5;
  let s = textureSampleLevel(cloudShadowTex, sLinear, uv, 0.0).rg; let e = smoothstep(0.5, 0.42, max(abs(uv.x - 0.5), abs(uv.y - 0.5)));
  return mix(1.0, mix(s.r, 1.0, smoothstep(s.g - 300.0, s.g + 300.0, w.y)), e);
}
/** All sun occlusion except screen-space contact shadows. rel flat, w = F.camPos + rel. */
fn sunVisibility(rel: vec3f, n: vec3f, rot: f32) -> f32 {
  let w = rel + F.camPos; var v = terrainShade(w).x; if (v <= 0.001) { return 0.0; }
  v *= cloudShadow(w);
  if (dot(rel, rel) < 1.2e4 * 1.2e4) { v *= staticShadow(rel, n, rot); }
  if (dot(rel, rel) < 1000.0 * 1000.0) { v *= dynamicShadow(rel, n, rot); }
  return v;
}

// ---- BRDF
fn dGGX(nh: f32, a: f32) -> f32 { let a2 = a * a; let d = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * d * d); }
fn vSmith(nv: f32, nl: f32, a: f32) -> f32 { let a2 = a * a; return 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 1e-5); }
fn fSchlick(f0: vec3f, vh: f32) -> vec3f { let p = pow(1.0 - vh, 5.0); return f0 + (min(vec3f(1.0), f0 * 25.0) - f0) * p; }
fn envBRDF(f0: vec3f, rough: f32, nv: f32) -> vec3f { // Karis analytic split-sum
  let r = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04); let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
  let ab = vec2f(-1.04, 1.04) * a004 + r.zw; return f0 * ab.x + min(vec3f(1.0), f0 * 25.0) * ab.y;
}
fn specGGX(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: vec3f) -> vec3f {
  let h = normalize(v + l); let nl = max(dot(n, l), 0.0); let nv = max(dot(n, v), 1e-3); let a = max(rough * rough, 0.0021);
  return dGGX(max(dot(n, h), 0.0), a) * vSmith(nv, nl, a) * fSchlick(f0, max(dot(v, h), 0.0)) * nl;
}
`;

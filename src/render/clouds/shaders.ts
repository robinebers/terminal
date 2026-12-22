// WGSL of the cloud renderer. FIELD is the density model, shared by the view march, the light volume, the ground-shadow map and reflections.
import { Struct } from '../../engine/gpu.ts';
import { COARSE, NOISE, VOL } from './bake.ts';

export const LAYERS = 3;
/** march pixels per side of a screen tile */ export const TILE = 8;
export const LV = { xy: 192, z: 24 };

export const CloudUniforms = new Struct('Clouds', {
  layer: `array<vec4f,${LAYERS * 6}>`,
  /** layer count, frame jitter xy (in march pixels), wind time */ info: 'vec4f',
  march: 'vec4f', // march size, 1 / march size
  q: 'vec4f', // max iterations, near step, step growth per metre, local light samples
  sheet: 'vec4f', // cirrus altitude, its optical depth, altocumulus altitude, its optical depth
  sheetUV: 'vec4f', // cos, sin of the cirrus wind axis, 1 / cirrus tile, 1 / altocumulus tile
  sheetOff: 'vec4f', // drift of cirrus and altocumulus, m
  rain: 'vec4f', // extinction, depth below base, streak size, layer
  plume: 'array<vec4f,4>', // two plumes: origin + length; axis xz, strength, spread
  hist: 'vec4f', // 1 = history valid, max samples, texel of the shadow map (m), render pixels per march pixel
  velocity: 'vec4f', // mean cloud drift m/s xyz, warmth: exponent on the sun's path transmittance (1 = physical)
  order: 'vec4f', // layer indices from the lowest to the highest
  tune: 'vec4f', // depth jitter between neighbours, new opacity that triggers relighting, dev switches
  shadow: 'vec4f', // centre xz, size, reference altitude of the map being drawn
});

/** @group(2). p = world position (flat). Layer record l (6 vec4): see accessors. */
/** Per-pipeline knowledge about the layer. The generic version asks the uniform; march pipelines get constants so the compiler drops what a layer never uses. */
export const KIND_ANY = `fn isFog(L: Layer) -> bool { return L.kind > 1.5; } fn isRidge(L: Layer) -> bool { return L.kind > 0.1 && L.kind < 0.9; }\n`;
export const kindOf = (fog: boolean, ridge: boolean) => `fn isFog(L: Layer) -> bool { return ${fog}; } fn isRidge(L: Layer) -> bool { return ${ridge}; }\n`;
export const CLOUD_FIELD = /* wgsl */ `
${CloudUniforms.wgsl}
@group(2) @binding(0) var<uniform> C: Clouds;
@group(2) @binding(1) var fieldTex: texture_3d<f32>;
@group(2) @binding(2) var noiseTex: texture_3d<f32>;
@group(2) @binding(3) var weatherTex: texture_2d<f32>;
@group(2) @binding(4) var lightVol: texture_3d<f32>;
@group(2) @binding(5) var sheetTex: texture_2d<f32>;
@group(2) @binding(6) var sVol: sampler;   // repeat, repeat, clamp
@group(2) @binding(7) var sTile: sampler;  // repeat, linear inside one mip (pick the mip stochastically with pickLod)
struct Layer { base: f32, top: f32, invTile: f32, sigma: f32, off: vec2f, y0: f32, invHv: f32, kind: f32, amp1: f32, inv1: f32, amp2: f32, inv2: f32, edge: f32, wind: vec2f, boil: f32, z0: f32, z1: f32, texel1: f32, cull: f32, cullDist: f32, far: f32, seed: f32, ceil: f32 };
fn getLayer(i: i32) -> Layer {
  let a = C.layer[i * 6]; let b = C.layer[i * 6 + 1]; let c = C.layer[i * 6 + 2]; let d = C.layer[i * 6 + 3]; let e = C.layer[i * 6 + 4]; let f = C.layer[i * 6 + 5];
  return Layer(a.x, a.y, a.z, a.w, b.xy, b.z, b.w, c.x, c.y, c.z, c.w, d.x, d.y, d.zw, e.x, e.y, e.z, e.w, f.x, f.y, f.z, f.w, b.z + 1.0 / b.w - 8.0);
}
/** Weather decides which clouds exist: softness doubles as rank, so small ragged ones go first and whole clouds vanish, not slices. 0 keep … 1 gone */
fn cullAt(L: Layer, xz: vec2f, soft: f32) -> f32 {
  if (L.cull <= 0.0) { return 0.0; }
  if (isFog(L)) { // valley fog: banks along the walls and over the village; open air above the landing meadow and thin shreds in mid-valley
    let h = terrainHeight(xz, 3.0); let mid = smoothstep(40.0, 190.0, L.base - h) * (1.0 - 0.75 * smoothstep(-900.0, -1700.0, xz.y)); return max(smoothstep(1250.0, 650.0, length(xz)) * smoothstep(15.0, 95.0, L.base - h), mid * 0.26);
  }
  let w = textureSampleLevel(weatherTex, sTile, (xz - L.off) * L.invTile * 0.2371 + L.seed, 0.0).r; var room = (w - L.cull) * 3.0;
  if (isRidge(L)) { // mountain cumulus: they form over the crests, not over the valleys (the landing area is exempt)
    room -= 1.6 * smoothstep(700.0, 1500.0, L.base - terrainHeight(xz, 5.0)) * smoothstep(900.0, 2600.0, length(xz));
  }
  return clamp((soft - room) * 9.0, 0.0, 1.0);
}
fn volUV(L: Layer, p: vec3f, half: f32) -> vec3f { let w = clamp((p.y - L.y0) * L.invHv, half, 1.0 - half); return vec3f((p.xz - L.off) * L.invTile, mix(L.z0, L.z1, w)); }
/** x = distance to the smooth cloud body (m), y = softness */
fn body(L: Layer, p: vec3f, cull: f32) -> vec2f { let s = textureSampleLevel(fieldTex, sVol, volUV(L, p, 0.5 / ${VOL.z}.0), 0.0).rg; return vec2f(s.r + cull * L.cullDist, min(s.g + cull, 1.0)); }
/** conservative distance from the coarse mip, for long skips */
fn bodyCoarse(L: Layer, p: vec3f) -> f32 { return textureSampleLevel(fieldTex, sVol, volUV(L, p, 0.5 / ${VOL.z / COARSE}.0), 2.0).r; }
/** A slow meander of the noise domain, so its tile never lines up into a visible grid. Varies over kilometres: set once per step, shared by the light samples. */
var<private> drift_: vec3f;
fn setDrift(L: Layer, p: vec3f) { let u = (p.xz - L.off) * L.inv1; drift_ = vec3f(sin(u.y * 0.37 + 1.3) + 0.6 * sin(u.y * 0.83 + u.x * 0.29), 0.0, sin(u.x * 0.41 + 0.7) + 0.6 * sin(u.x * 0.71 - u.y * 0.33)) * (0.42 / L.inv1) - vec3f(L.off.x, L.boil, L.off.y);}
/** Slowly varying character of the surface, 150 to 600 m: x = crisp (fresh turrets) … smooth, y = size of the small domes */
var<private> patch_: vec2f;
fn patches(L: Layer, p: vec3f) {
  let a = vec3f(p.x - L.off.x, p.y - L.boil * 0.5, p.z - L.off.y); let s1 = sin(a.x / 58.0 + 1.3 * sin(a.z / 83.0 + a.y / 71.0)); let s2 = sin(a.z / 67.0 + 1.2 * sin(a.x / 101.0 - a.y / 59.0) + 2.1); let s3 = sin((a.x + a.z) / 37.0 + 1.1 * s2 + a.y / 43.0);
  patch_ = vec2f((s1 + s2) * 0.36 + s3 * 0.22, s2 * 0.45 - s1 * 0.35);
}
/** How much small relief: none on the flat base, little in melted places, most on young tops */
var<private> crisp_: f32;
/** 1 on the belly of a cloud, 0 on its flanks, rims and tops */
var<private> belly_: f32 = 0.0;
/** distance added by the weather at this step (cull * cullDist), set where the weather is looked up */
var<private> body0_: f32;
fn crispAt(L: Layer, y: f32, n1a: f32, small: f32) -> f32 { let h = clamp((y - L.base) / (L.top - L.base), 0.0, 1.0); return smoothstep(-0.24, 0.55, patch_.x + (n1a - 0.5) * 0.9 + (h - 0.45) * 0.55 + max(small - 0.25, 0.0) * 0.9); }
/** 0 where the flat condensation level is the nearest surface, 1 on flanks and tops (the field stores 0.7 × distance) */
fn offBase(L: Layer, y: f32, bx: f32) -> f32 { return select(smoothstep(10.0, 42.0, bx + 0.7 * (y - L.base)), 1.0, L.kind > 0.9); }
const ROT2 = mat3x3f(0.7986, 0.2181, -0.5610, 0.0, 0.9320, 0.3624, 0.6018, -0.2894, 0.7443);
const ROT3 = mat3x3f(0.4540, -0.4540, 0.7667, 0.0, 0.8604, 0.5095, -0.8910, -0.2313, 0.3906);
fn hull(L: Layer) -> f32 { return L.amp1 * 0.25 + L.amp2 * 0.25; }
/** Blue-noise offset for stochastic mip selection: one mip per fetch instead of two */
var<private> lodJit: f32 = 0.5;
fn pickLod(l: f32) -> f32 { return max(floor(l + lodJit), 0.0); }
fn noiseAt(q: vec3f, texels: f32) -> vec4f { return textureSampleLevel(noiseTex, sTile, q, floor(max(log2(max(texels, 1.0)) - 0.35, 0.0) + lodJit)); }
/** 0 in creases … 1 on the crests of the relief, left behind by density() */
var<private> relief: f32;
/** remaining distance to the displaced surface when density() returned 0 */
var<private> clear_: f32;
/** signed distance to the fully displaced surface (m), and the small-dome noise there; both left behind by density() */
var<private> dist_: f32; var<private> n2_: f32; var<private> soft_: f32;
/** false: leave out the metre-scale octaves (light rays, the approach, the interior) */
var<private> skin_: bool = true;
/** Extinction 0 … 1. foot = footprint of the sample (m), dist = camera distance (m; large to skip the close-up octaves). */
fn density(L: Layer, p: vec3f, b: vec2f, foot: f32, dist: f32) -> f32 {
  let q = p + drift_; let up = clamp((p.y - L.base) / (L.amp1 * 1.1), 0.16, 1.0);
  let n1 = noiseAt(q * L.inv1, foot * L.inv1 * ${NOISE}.0); let soft = clamp(b.y + (n1.a - 0.5) * 1.1 + smoothstep(0.62, 0.8, n1.a) * 0.45, 0.0, 1.0);
  var lift = offBase(L, p.y, b.x); if (skin_ && lift < 0.9 && abs(b.x) < 24.0) { lift = max(lift, 0.9 * smoothstep(-24.0, -5.0, body(L, p + vec3f(0.0, 42.0, 0.0), 0.0).x + body0_)); } /* thin above: the torn rim, not the belly */ var d = b.x - L.amp1 * up * (mix(0.6 + (n1.a - 0.5) * 0.9, mix(n1.r, n1.b, soft * 0.5), lift) - 0.60); // the base only heaves, 80 to 300 m wide
  relief = mix(0.6, n1.r, lift); clear_ = d - L.amp2 * 0.36; dist_ = clear_; if (clear_ > 0.0) { return 0.0; }
  if ((dist > 1100.0 && d < -2.0 * L.amp2) || (dist > 300.0 && lift < 0.02 && soft < 0.5)) { // deep inside, or on a belly: the small domes have no say here
    crisp_ = 0.0; belly_ = 1.0 - lift; n2_ = 0.6; soft_ = soft; dist_ = d; let e = max(L.edge * mix(1.0, 5.0, soft * soft), foot * 0.7); let t = clamp(-d / e, 0.0, 1.0);
    return t * mix(1.0, t, soft) * (0.5 + 0.5 * smoothstep(0.0, 0.5, (p.y - L.base) / (L.top - L.base))) * mix(1.0, 0.55, soft);
  }
  patches(L, p);
  let n2 = noiseAt(ROT2 * (q + vec3f(0.0, L.boil * -0.6, 0.0)) * L.inv2, foot * L.inv2 * ${NOISE}.0); let crisp = crispAt(L, p.y, n1.a, b.y); let torn = smoothstep(0.5, 0.85, soft); crisp_ = mix(0.16, 1.0, crisp) * lift; belly_ = 1.0 - lift;
  let dome = mix(n2.g, n2.r, smoothstep(-0.35, 0.4, patch_.y + 0.25 - crisp * 0.4)); // the same fetch holds domes of twice the size: from tight on turret tops to broad on the flanks
  d -= L.amp2 * mix(1.0, 1.8, soft) * mix(0.45, 1.0, up) * mix(mix(0.5, 1.3, crisp) * lift, 0.9, torn * mix(0.6, 1.0, lift)) * (mix(dome, n2.b, soft) - 0.60); relief = mix(relief, dome, 0.42 * crisp_);
  let air = n1.a + (n1.r - 0.6) * 0.45 - (n2.g - 0.6) * 0.55; let deep = smoothstep(-0.32, -0.75, d / L.amp1);
  var fill = mix(1.0, mix(0.035, 0.75, smoothstep(350.0, 1100.0, dist)), smoothstep(0.47, 0.56, air) * deep * lift); relief = mix(relief, relief - 0.9 * (air - 0.42), deep * 0.55); // pockets of dry air with billowing walls, for whoever is inside; from afar they would only leak the glare behind
  n2_ = dome; soft_ = soft; let texels = foot * L.inv2 * 2.7 * ${NOISE}.0; let fineK = smoothstep(7.2, 3.4, texels) * crisp_ * crisp; // gone before a bump gets smaller than three output pixels
  if (!isFog(L) && ((dist < 300.0 && (skin_ || dist < 120.0)) || (skin_ && d > -0.8 * L.amp2 && fineK > 0.2))) { // metre-scale relief on the skin; right at the camera also the curls that stream past the visor
    let k = smoothstep(300.0, 110.0, dist); let n3 = noiseAt(ROT3 * q * L.inv2 * 2.7 + n2.rgb * 0.05, texels * mix(1.0, 1.4, k));
    let k4 = smoothstep(90.0, 25.0, dist); var n4 = 0.5; if (k4 > 0.0) { n4 = noiseAt(q * L.inv2 * 9.7, foot * 2.2 * L.inv2 * 9.7 * ${NOISE}.0).b; }
    let c = mix(n3.g, n3.b, 0.35 + 0.65 * soft) - 0.6; d -= L.amp2 * 0.42 * max(fineK, 0.5 * k) * (c + (n4 - 0.5) * 0.45 * k4); let c2 = c + 0.1 + (n4 - 0.5) * 0.45 * k4; fill *= mix(1.0, clamp(1.0 + 3.8 * c2 + 2.2 * (n2.g - 0.62), mix(0.55, 0.08, k4), mix(1.5, 2.2, k4)), k); relief = mix(relief, 0.5 * (n3.g + n3.b) + (n4 - 0.5) * 0.3 * k4, mix(0.3 * fineK, 0.55, k));
  }
  dist_ = d; let e = max(L.edge * mix(1.0, 5.0, soft * soft) * (1.0 + 4.0 * smoothstep(320.0, 90.0, dist)), foot * 0.7); /* at arm's length a cloud has no edge */ let t = clamp(-d / e, 0.0, 1.0); let lwc = 0.5 + 0.5 * smoothstep(0.0, 0.5, (p.y - L.base) / (L.top - L.base)); // liquid water grows with height above the base
  return t * mix(1.0, t, soft) * lwc * fill * mix(1.0, 0.55, soft);
}
/** Density without the small relief, for light rays */
fn densityCoarse(L: Layer, p: vec3f, b: vec2f, foot: f32) -> f32 {
  let q = p + drift_; let up = clamp((p.y - L.base) / (L.amp1 * 1.1), 0.16, 1.0); let n1 = noiseAt(q * L.inv1, foot * L.inv1 * ${NOISE}.0); let soft = clamp(b.y + (n1.a - 0.5) * 1.1, 0.0, 1.0);
  let d = b.x - L.amp1 * up * (mix(0.6 + (n1.a - 0.5) * 0.9, mix(n1.r, n1.b, soft * 0.5), offBase(L, p.y, b.x)) - 0.60); return clamp(-d / (L.edge * mix(1.0, 5.0, soft * soft) + L.amp2 * 0.25) + 0.15, 0.0, 1.0) * mix(1.0, 0.55, soft) * 0.9;
}
/** Roots of altitude(t) = cy + dy t + k t² (the earth curves away from a straight ray): interval inside [lo, hi]. y <= x if none. */
fn slabRange(cy: f32, dy: f32, k: f32, lo: f32, hi: f32) -> vec2f {
  var a = 0.0; let FAR = 3e5;
  if (cy > hi) { let c = cy - hi; let s = dy * dy - 4.0 * k * c; if (dy >= 0.0 || s < 0.0) { return vec2f(1.0, 0.0); } a = 2.0 * c / (-dy + sqrt(s)); }
  if (cy < lo) { let c = cy - lo; let s = sqrt(dy * dy - 4.0 * k * c); a = -2.0 * c / max(dy + s, 1e-7); }
  var b = FAR; let ch = cy - hi; let sh_ = dy * dy - 4.0 * k * ch; // leaving through the top
  if (ch <= 0.0) { b = min(b, -2.0 * ch / max(dy + sqrt(sh_), 1e-7)); } else if (sh_ >= 0.0) { b = min(b, (-dy + sqrt(sh_)) / max(2.0 * k, 1e-12)); }
  if (cy >= lo && dy < 0.0) { let c = cy - lo; let s = dy * dy - 4.0 * k * c; if (s >= 0.0) { b = min(b, 2.0 * c / (-dy + sqrt(s))); } }
  return vec2f(a, b);
}
`;

/** Bakes sun optical depth and sky / ground openness of one layer into the low-resolution light volume, a slice at a time. */
export const LIGHTVOL_WGSL = /* wgsl */ `
@group(3) @binding(0) var dst: texture_storage_3d<rgba16float, write>;
struct B { layer: i32, z0: u32, count: u32, pad: u32 };
@group(3) @binding(1) var<uniform> P: B;
fn od(L: Layer, p0: vec3f, dir: vec3f, reach: f32, n: i32) -> f32 {
  var s = 0.0; var t = 0.0; var tl = reach; if (dir.y > 0.001) { tl = min(tl, (L.ceil - p0.y) / dir.y); } if (dir.y < -0.001) { tl = min(tl, (p0.y - L.base + 40.0) / -dir.y); }
  if (tl <= 0.0) { return 0.0; }
  for (var i = 0; i < n; i++) { let a = (f32(i) + 1.0) / f32(n); let t1 = tl * a * mix(a, 1.0, 0.25); let p = p0 + dir * (t + t1) * 0.5; let b = body(L, p, 0.0); if (b.x < hull(L)) { s += density(L, p, b, (t1 - t) * 0.5, 1e6) * (t1 - t); } t = t1; }
  return s * L.sigma;
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let L = getLayer(P.layer); let z = P.z0 + id.z; let p = vec3f((f32(id.x) + 0.5) / ${LV.xy}.0 / L.invTile + L.off.x, L.y0 + (f32(z) + 0.5) / ${LV.z}.0 / L.invHv, (f32(id.y) + 0.5) / ${LV.xy}.0 / L.invTile + L.off.y); setDrift(L, p);
  let sun = od(L, p, F.sunDir, 5200.0, 44); var sky = 0.0; var gnd = 0.0; let reach = (L.top - L.base) * 1.6 + 200.0;
  for (var i = 0; i < 5; i++) { let a = f32(i) * TAU / 5.0 + 0.3; var d = vec3f(cos(a) * 0.8, 0.6, sin(a) * 0.8); if (i == 4) { d = vec3f(0.0, 1.0, 0.0); } sky += 1.0 / (1.0 + 0.16 * od(L, p, d, reach, 6)); if (i > 2) { d.y = -abs(d.y); gnd += 1.0 / (1.0 + 0.16 * od(L, p, d, reach, 5)); } }
  textureStore(dst, vec3u(id.xy, u32(P.layer) * ${LV.z}u + z), vec4f(min(sun, 200.0), sky / 5.0, gnd / 2.0, 1.0));
}`;

/** Ray-marches all volumetric layers, the high sheets, rain shafts and summit plumes along one view ray. */
export const CLOUD_MARCH = /* wgsl */ `
/** Ambient without clouds in it. The engine's SH comes from the reflection cube, which contains these clouds: using it here would feed back and step as faces refresh. */
var<private> aUp: vec3f; var<private> aSide: vec3f; var<private> aGnd: vec3f;
fn initAmbient() {
  let s = normalize(F.sunDir.xz + vec2f(1e-5, 0.0)); let c = vec2f(-s.y, s.x); let e = 0.82; let v = 0.57;
  let a = skyRadiance(vec3f(s.x * e, v, s.y * e)).rgb; let b = skyRadiance(vec3f(c.x * e, v, c.y * e)).rgb; let d = skyRadiance(vec3f(-s.x * e, v, -s.y * e)).rgb; let z = skyRadiance(vec3f(0.0, 1.0, 0.0)).rgb;
  aUp = min(a, b * 3.0) * 0.2 + b * 0.4 + d * 0.2 + z * 0.2; aSide = d * 0.45 + b * 0.35 + z * 0.2; let hz = 0.0;
  aGnd = F.groundAlbedo * (F.sunColor * sunTransmittance(hz + F.groundLevel, F.sunDir.y) * max(F.sunDir.y, 0.0) / PI + aUp) * 0.85 + aSide * 0.12;
}
struct Hit { L: vec3f, T: f32, front: f32, mean: f32 };
fn hg(c: f32, g: f32) -> f32 { let k = 1.0 + g * g - 2.0 * g * c; return (1.0 - g * g) / (4.0 * PI * k * sqrt(k)); }
struct Phase { a: f32, b: f32, c: f32 };
fn cloudPhase(c: f32) -> Phase { return Phase(mix(hg(c, 0.88), hg(c, -0.25), 0.3) + 0.25 * hg(c, 0.965), mix(hg(c, 0.55), hg(c, -0.2), 0.45), mix(hg(c, 0.2), hg(c, -0.1), 0.5)); }
/** Radiance scattered toward the eye per unit of sun irradiance at sun optical depth od: single scattering + widening octaves + a diffusive tail */
fn sunScatter(P: Phase, od: f32) -> f32 { return P.a * exp(-od) + 0.75 * P.b * exp(-0.32 * od) + 1.7 * P.c / (1.0 + 0.2 * od) * (0.1 + 0.9 * exp(-0.08 * od)); }
/** Sunlight reaching a cloud, with a little extra reddening because one ray sees many low-sun paths */
fn cloudSun(h: f32, mu: f32) -> vec3f { let t = sunTransmittance(max(h, 0.0), mu); return F.sunColor * t * pow(max(t / max(luma(t), 1e-4), vec3f(1e-3)), vec3f(C.velocity.w - 1.0)); }
fn alongRay(dir: vec3f, t: f32) -> vec3f { return uncurve(dir * t); }

var<private> steps_: vec2f; // skip and shading iterations, for the dev heat map
/** One layer along one ray, from t0 on (span: two stretches worth looking at, see the tile pass). T0 = transmittance in front of it, only for early termination. No aerial perspective. */
fn marchLayer(L: Layer, dir: vec3f, span: vec4f, tMax: f32, T0: f32, jit: vec2f, pix: f32, iters: i32, coarse: f32) -> Hit {
  var o = Hit(vec3f(0.0), 1.0, 1e6, tMax); let k = dot(dir.xz, dir.xz) * F.halfInvR; let H = hull(L); let r = slabRange(F.camPos.y, dir.y, k, L.base - H - 12.0, L.ceil); var t = max(max(r.x, 0.0), span.x); let tEnd = min(min(r.y, tMax), min(95000.0, max(span.y, span.w))); if (tEnd <= t) { return o; }
  let fog = isFog(L); let nu = dot(dir, F.sunDir); let ph = cloudPhase(nu); let step0 = select(C.q.y, 14.0, fog); let stepK = select(C.q.z, 0.05, fog); let mfp = 1.0 / L.sigma; let reach = 0.95 * L.amp1; let ls = min(i32(C.q.w), 3); let fine = pix * C.hist.w; let stop = min(0.09 / max(T0, 1e-3), 0.3); // never near 1: the clean-up below divides by the opacity
  var cull = 0.0; var inside = 0.0; var shade = 1.0; var sunC = vec3f(-1.0); var light = vec3f(0.0); var wsum = 0.0; var msum = 0.0; var it = 0; var since = 0.0; var tOut = t; var dOut = 1e3; var hard = 1.0; var sunS_ = -1.0;
  loop {
    if (it >= iters || t >= tEnd || o.T < stop) { break; }
    if (t > span.y && t < span.z) { t = span.z; inside = 0.0; if (t >= tEnd) { break; } }
    // Tight skip loop first, so that a whole SIMD group reaches the cloud before any lane starts shading
    var dt = 0.0; var ts = 0.0; var rel = vec3f(0.0); var p = vec3f(0.0); var b = vec2f(1e4, 0.0); var distant = 0.0; var pd = 0.0; var pt = t; var leap = 0.0; var om = 1.6; // over-relaxed sphere tracing: leap further than the clearance, step back if the spheres did not overlap
    loop {
      it++; steps_.x += 1.0; if (t > span.y && t < span.z) { t = span.z; if (t >= tEnd) { break; } }
      let late = 1.0 + 9.0 * sq(f32(it) / f32(iters)); /* spend the budget over the whole ray: stopping early would show the sky through a cloud */ let grain = t * fine * (1.0 + t * 0.00003); dt = max(min(step0 + t * stepK, mfp * 0.8), grain) * coarse * late;
      if (inside > 0.5) { dt = min(dt, max(mfp / hard * select(0.45 + inside * 0.4, 0.5 + inside * 0.9, hard > 2.5), grain * 0.5) * coarse * late); } // under the skin: steps follow the visible extinction, so the interior costs three or four samples
      ts = t + select(dt, min(dt, 5.0 + grain), !fog && inside < 0.5) * jit.x; rel = alongRay(dir, ts); p = F.camPos + rel; let loose = smoothstep(300.0, 1200.0, t); /* overshoot only where the thin shell is subpixel */ distant = smoothstep(select(9000.0, 5000.0, L.kind > 0.9), select(34000.0, 16000.0, L.kind > 0.9), t);
      let far = bodyCoarse(L, p) - H; if (leap > 0.0 && max(far, 0.0) + pd < leap) { t = pt + pd; leap = 0.0; om = 1.0; if (it >= iters) { break; } continue; }
      if (far > 30.0) { pt = ts; pd = far; leap = far * om; tOut = ts; dOut = far; t = ts + max(leap, dt * mix(1.0, 0.6, distant)); if (om == 1.0) { leap = 0.0; } om = 1.6; inside = 0.0; if (t >= tEnd || it >= iters) { break; } continue; } leap = 0.0;
      b = body(L, p, 0.0);
      if (b.x <= H && L.cull > 0.0) { cull = cullAt(L, p.xz, b.y); body0_ = cull * L.cullDist; b.x += cull * L.cullDist; b.y = min(b.y + cull, 1.0); } if (b.x <= H) { break; }
      tOut = ts; dOut = b.x; t = ts + max((b.x - H) * mix(0.95, 1.2, loose) + H * 0.35 * loose, min(dt, 8.0 + grain) * mix(1.0, 0.6, distant)); inside = 0.0; if (t >= tEnd || it >= iters) { break; }
    }
    if (b.x > H) { break; }
    steps_.y += 1.0; let foot = max(ts * pix, dt * 0.05); var rho = 0.0; relief = 0.6; clear_ = 0.0; dist_ = 0.0;
    if (distant < 0.97) { setDrift(L, p); skin_ = inside > 0.5 && inside < 1.5; rho = density(L, p, b, foot, ts); skin_ = true; }
    if (distant > 0.0) { let soft = ts * fine * 1.3 + 30.0; rho = mix(rho, 0.8 * smoothstep(0.0, 1.0, 0.42 - b.x / soft), distant); dist_ *= 1.0 - distant; } // far away the shape is filtered to the size of a march pixel instead of sampled
    if (rho < 0.004) { tOut = ts; dOut = max(dist_, 0.5); inside = 0.0; t = ts + clamp(dist_, max(3.0, ts * fine * 1.3), max(dt, 14.0)); continue; }
    if (!fog && inside < 0.5 && ts - tOut > 2.0 + ts * pix && distant < 0.3) { // stepped into the cloud: walk back to its skin, that is where every visible detail sits
      var a = tOut; var da = min(dOut, 40.0); var z = ts; var dz = min(dist_, -0.3);
      for (var k = 0; k < 2; k++) { // one look at the coarse relief, one at the full one
        skin_ = k == 1; let m = mix(a, z, clamp(da / (da - dz), 0.15, 0.85)); let pm = F.camPos + alongRay(dir, m); var bm = body(L, pm, cull); let r2 = select(0.0, density(L, pm, bm, m * pix, m), bm.x <= H);
        if (r2 > 0.004) { z = m; dz = min(dist_, -0.3); } else { a = m; da = max(select(bm.x, dist_, bm.x <= H), 0.3); } }
      skin_ = true;
      t = z; inside = 1.0; hard = mix(1.0, mix(7.0, 1.6, max(b.y, soft_)), smoothstep(70.0, 280.0, z)); continue;
    }
    if (inside < 0.5) { hard = select(mix(1.0, mix(7.0, 1.6, max(b.y, soft_)), smoothstep(70.0, 280.0, ts) * (1.0 - distant)), 1.0, fog); }
    dt = min(min(dt, mix(1e5, 3.2 * L.amp1, step(0.01, distant))), tEnd - t); t += dt; inside += 1.0;
    let ext = rho * L.sigma; let tr = exp(-ext * hard * dt); /* to the eye a cumulus is a solid with a skin: visible extinction is higher than the one light diffuses through */ let w = o.T * (1.0 - tr); var crest = 0.96;
    if (!fog) { let nearK = 1.0 - smoothstep(120.0, 420.0, ts); crest = mix(mix(0.58, 0.45, nearK), mix(1.1, 1.2, nearK), smoothstep(0.32, 0.8, relief)); crest = mix(crest, 1.0, distant); }
    if (sunC.x < 0.0) { sunC = cloudSun(p.y, F.sunDir.y + dot(rel.xz, F.sunDir.xz) / EARTH_R); o.front = max(ts - dt, 0.0); }
    // Light is evaluated where it matters: faint samples deep inside reuse the previous one.
    since += w; if (sunS_ < 0.0 || since > C.tune.y) {
      since = 0.0;
      if (sunS_ < 0.0) { shade = terrainShade(p).x; }
      var od = 0.0; var lp = p; let n20 = n2_; let cr0 = crisp_; let belly0 = select(belly_, 0.0, distant > 0.9 || fog); let crisp0 = clamp((crisp_ - 0.16) / 0.84, 0.0, 1.0);
      if (!fog && distant < 0.6) { var s0 = 0.0; let nl = select(1, ls, w > 0.10); for (var j = 0; j < nl; j++) { let a = (f32(j) + 1.0) / f32(nl); let s1 = reach * a * a; let sp = p + F.sunDir * mix(s0, s1, 0.42 + 0.16 * jit.y); let sb = body(L, sp, cull); if (sb.x < H) { od += densityCoarse(L, sp, sb, max(foot, (s1 - s0) * 0.12)) * (s1 - s0);  } s0 = s1; } od *= L.sigma * 2.4; lp += F.sunDir * reach * 0.8; }
      let lv = textureSampleLevel(lightVol, sVol, volUV(L, lp, 0.5 / ${LV.z}.0), 0.0); let pow_ = 1.0 - 0.55 * exp(-ext * 26.0 - od * 1.4) * (0.5 - 0.5 * nu); // powder: thin rims lack multiple scattering when seen from the sunny side
      let open = mix(lv.yz, vec2f(1.0), cull * 0.8); sunS_ = 1.0;
      var tilt = 1.0; if (!fog && ts * pix < 6.0 && cr0 > 0.22) { let n = noiseAt(ROT2 * (p + drift_ + vec3f(0.0, L.boil * -0.6, 0.0) + F.sunDir * L.amp2 * 0.32) * L.inv2, foot * L.inv2 * ${NOISE}.0); let dm = mix(n.g, n.r, smoothstep(-0.35, 0.4, patch_.y + 0.25 - crisp0 * 0.4)); tilt = mix(1.0, clamp(1.0 + (n20 - dm) * 1.9 * smoothstep(0.22, 0.9, cr0), 0.55, 1.5), smoothstep(6.0, 2.0, ts * pix)); } // small domes: bright toward the sun, shaded behind
      light = sunC * (sunScatter(ph, (od + lv.x * (1.0 - cull)) * mix(1.0, 0.4, distant)) * pow_ * shade * tilt) + (mix(aSide, aUp, 0.55) * open.x + aGnd * open.y * 0.55) * 1.15; light *= mix(1.0, mix(0.7, 1.0, smoothstep(0.18, 0.72, open.x)), belly0); /* bellies: grey under a thick cloud, bright where it is thin */
      if (ts < 260.0) { let k = 1.0 - smoothstep(50.0, 260.0, ts); light *= mix(1.0, 1.15 + 0.5 * nu, k); light = mix(light, vec3f(luma(light)), 0.6 * k); } // inside: light arrives from everywhere, a little more from the sun, and nearly white
    }
    o.L += light * (w * crest); msum += w * ts; wsum += w; o.T *= tr;
  }
  if (o.T < stop) { o.L /= max(1.0 - o.T, 0.5); o.T = 0.0; } if (wsum > 0.0) { o.mean = msum / wsum; let gone = smoothstep(42000.0, 95000.0, o.mean); o.L *= 1.0 - gone; o.T = mix(o.T, 1.0, gone); } return o;
}

/** Cirrus and altocumulus sheets, behind everything volumetric. Returns premultiplied radiance + transmittance; dist out through w of the struct. */
struct Sheet { L: vec3f, T: f32, dist: f32 };
fn sheetAt(dir: vec3f, alt: f32, pix: f32) -> f32 { let c = F.camPos.y - alt; if (c > -50.0) { return -1.0; } let k = dot(dir.xz, dir.xz) * F.halfInvR; let s = sqrt(dir.y * dir.y - 4.0 * k * c); return -2.0 * c / max(dir.y + s, 1e-6); }
fn highClouds(dir: vec3f, pix: f32) -> Sheet {
  var o = Sheet(vec3f(0.0), 1.0, 0.0); let nu = dot(dir, F.sunDir); let sky = aUp; let gnd = aGnd;
  if (C.sheet.w > 0.0) { // altocumulus: a thin slab, crossed in four jittered steps so that cloudlets have a body instead of a printed outline
    let t = sheetAt(dir, C.sheet.z, pix); if (t > 0.0 && t < 62000.0) {
      let rel = alongRay(dir, t); let p = F.camPos + rel; let up = max(dir.y + t * 2.0 * F.halfInvR, 0.02); let slant = min(1.0 / up, 3.5); let uv = (p.xz - C.sheetOff.zw) * C.sheetUV.w; let flat_ = smoothstep(0.24, 0.07, up); let step_ = dir.xz / max(up, 0.28) * 130.0 * (1.0 - 0.8 * flat_) * C.sheetUV.w; // edge-on the layer closes up: cloudlets merge into thin soft bands
      let lod = log2(max(t * pix * C.hist.w * 0.7 * sqrt(slant) * C.sheetUV.w * 1024.0, 1.0)) + 3.2 * flat_; let detail = smoothstep(16000.0, 5000.0, t) * smoothstep(0.38, 0.8, up); /* foreshortened, the small domes turn into combs */ var fine = 0.5; if (detail > 0.0) { fine = textureSampleLevel(noiseTex, sTile, vec3f(p.x - C.sheetOff.z, 0.0, p.z - C.sheetOff.w) / 1150.0, max(log2(t * pix * C.hist.w * 0.11 / up), 0.0)).g; }
      var occ = 0.0; var shade = 0.0; for (var k = 0; k < 4; k++) { let y = (f32(k) + lodJit) * 0.5 - 1.0; let a = textureSampleLevel(sheetTex, sTile, uv + step_ * y, pickLod(lod)); let d = a.g - max(0.72 - fine, 0.0) * 0.8 * detail * (1.0 - a.g * 0.5); let v = smoothstep(0.0, mix(0.6, 0.85, flat_), d - abs(y) * 0.4 * (1.0 - flat_)); occ += v * 0.25; shade += a.b * v * 0.25; }
      if (occ > 0.003) { let fade = smoothstep(62000.0, 20000.0, t); let od = C.sheet.w * occ * slant * 0.6 * fade; let T = exp(-od); let sunC = cloudSun(p.y, F.sunDir.y + dot(rel.xz, F.sunDir.xz) / EARTH_R);
        let ph = cloudPhase(nu); let S = sunC * sunScatter(ph, shade / occ * C.sheet.w * 0.9 + occ * 0.7) + (sky * 0.5 + gnd * 0.4) * 0.75; o.L = S * (1.0 - T); o.T = T; o.dist = t; }
    }
  }
  if (C.sheet.y > 0.0 && o.T > 0.02) {
    let t = sheetAt(dir, C.sheet.x, pix); if (t > 0.0 && t < 260000.0) {
      let rel = alongRay(dir, t); let p = F.camPos + rel; let q = p.xz - C.sheetOff.xy; let uv = vec2f(q.x * C.sheetUV.x + q.y * C.sheetUV.y, -q.x * C.sheetUV.y + q.y * C.sheetUV.x) * C.sheetUV.z; let slant = 1.0 / max(dir.y + t * 2.0 * F.halfInvR, 0.05);
      let lod = log2(max(t * pix * slant * 0.45 * C.sheetUV.z * 1024.0, 1.0)); let a = textureSampleLevel(sheetTex, sTile, uv, pickLod(lod)); let big = textureSampleLevel(sheetTex, sTile, uv * 0.31 + 0.37, pickLod(lod - 1.7)); let fine = textureSampleLevel(sheetTex, sTile, uv * 3.7 + 0.11, pickLod(lod + 1.9));
      let d = a.r * smoothstep(0.25, 0.8, big.a) * 1.5 * (0.6 + 0.8 * fine.a) + big.r * 0.16; let od = C.sheet.y * d * min(slant, 5.0) * smoothstep(260000.0, 90000.0, t);
      if (od > 0.0005) { let T = exp(-od); let sunC = cloudSun(p.y, F.sunDir.y + dot(rel.xz, F.sunDir.xz) / EARTH_R); let ice = mix(hg(nu, 0.78), hg(nu, 0.1), 0.45); // ice: strong forward lobe, flat side scatter
        let S = sunC * ice * 1.15 + (sky + gnd) * 0.28; o.L += o.T * S * (1.0 - T); o.T *= T; if (o.dist == 0.0) { o.dist = t; } }
    }
  }
  return o;
}

/** Rain shafts and virga under the larger cumulus */
fn rainShafts(dir: vec3f, tMax: f32, jit: f32) -> Sheet {
  var o = Sheet(vec3f(0.0), 1.0, 0.0); let L = getLayer(i32(C.rain.w)); let k = dot(dir.xz, dir.xz) * F.halfInvR; let r = slabRange(F.camPos.y, dir.y, k, L.base - C.rain.y, L.base + 30.0);
  let a = max(r.x, 0.0); let b = min(min(r.y, tMax), 70000.0); if (b <= a) { return o; } let N = 8; let nu = dot(dir, F.sunDir); let sky = aUp; var ws = 0.0; var t0 = a; let ph = min(mix(hg(nu, 0.72), hg(nu, 0.0), 0.55), 0.2);
  let sunC = cloudSun(L.base - 300.0, F.sunDir.y);
  for (var i = 0; i < N; i++) {
    let f = (f32(i) + 1.0) / f32(N); let t1 = a + (b - a) * f * mix(f, 1.0, 0.4); let dt = t1 - t0; let t = t0 + dt * jit; t0 = t1; let p = F.camPos + alongRay(dir, t); let fall = (L.base - p.y) / C.rain.y; if (fall > 1.0) { continue; }
    let q = p.xz + L.wind * max(L.base - p.y, 0.0) * 0.045; let up = vec3f(q.x, L.base + 0.22 * (L.top - L.base), q.y); if (bodyCoarse(L, up) > -0.02 * (L.top - L.base)) { continue; } let s = textureSampleLevel(fieldTex, sVol, volUV(L, up, 0.5 / ${VOL.z}.0), 0.0); let c = cullAt(L, q, s.g);
    let core = smoothstep(-0.05, -0.32, (s.r + c * L.cullDist) / (L.top - L.base) + s.g * 0.3); if (core <= 0.0) { continue; }
    let st = textureSampleLevel(noiseTex, sTile, vec3f(q.x, p.y * 0.05 + F.time * 0.4, q.y) / C.rain.z, 1.0).b; let e = C.rain.x * smoothstep(150.0, 1100.0, t) * core * clamp(st * 1.7 - 0.35, 0.0, 1.0) * smoothstep(1.0, 0.25, fall + (st - 0.5) * 0.5) * smoothstep(0.02, 0.16, fall); let T = exp(-e * dt);
    let vis = terrainShade(p).x * cloudShadow(p); let w = o.T * (1.0 - T); o.L += w * (sunC * vis * ph + sky * 0.4); o.dist += w * t; ws += w; o.T *= T;
  }
  if (ws > 0.0) { o.dist /= ws; } return o;
}

/** Snow banner blown off a summit by the jet stream */
fn summitPlume(dir: vec3f, tMax: f32, jit: f32, idx: i32) -> Sheet {
  var o = Sheet(vec3f(0.0), 1.0, 0.0); let A = C.plume[idx * 2]; let B = C.plume[idx * 2 + 1]; if (B.z <= 0.0) { return o; }
  let axis = vec3f(B.x, 0.0, B.y); let side = vec3f(-B.y, 0.0, B.x); let len = A.w; let o0 = F.camPos - A.xyz; let k = dot(dir.xz, dir.xz) * F.halfInvR; let tc = max(-dot(o0, dir), 0.0); let d = normalize(vec3f(dir.x, dir.y + 2.0 * k * tc, dir.z)); let c0 = vec3f(o0.x, o0.y - k * tc * tc, o0.z);
  let ro = vec3f(dot(c0, axis), c0.y, dot(c0, side)); let rd = vec3f(dot(d, axis), d.y, dot(d, side)); let lo = vec3f(-60.0, -0.16 * len, -0.2 * len); let hi = vec3f(len, 0.2 * len, 0.2 * len); let iv = 1.0 / (rd + vec3f(1e-7)); let u = (lo - ro) * iv; let v = (hi - ro) * iv; let mn = min(u, v); let mx = max(u, v);
  let a = max(max(mn.x, max(mn.y, mn.z)), 0.0); let b = min(min(mx.x, min(mx.y, mx.z)), tMax); if (b <= a) { return o; } let N = 14; let dt = (b - a) / f32(N); let nu = dot(dir, F.sunDir); let ph = mix(hg(nu, 0.75), hg(nu, 0.0), 0.5) * 1.35; let sunC = F.sunColor * sunTransmittance(A.y, F.sunDir.y); let sky = aUp; var ws = 0.0;
  for (var i = 0; i < N; i++) {
    let t = a + (f32(i) + jit) * dt; let q = ro + rd * t; let s = max(q.x, 0.0) / len; let wid = len * (0.022 + 0.085 * pow(s, 0.8)); let blow = F.time * 34.0;
    let n = textureSampleLevel(noiseTex, sTile, vec3f((q.x - blow) * 0.3, q.y, q.z) / (len * 0.42), 0.0); let m = textureSampleLevel(noiseTex, sTile, vec3f((q.x - blow * 1.15) * 0.25, q.y, q.z) / (len * 0.13), 0.0);
    let mid = len * (0.07 * s - 0.05 * s * s) + (n.a - 0.5) * wid * 2.2; let r2 = (sq(q.y - mid) * 1.7 + sq(q.z + (n.g - 0.5) * wid * 1.6)) / (wid * wid);
    let dens = exp(-r2 * 1.6) * clamp(m.b * 1.5 - 0.25 + (1.0 - s) * 0.35, 0.0, 1.4) * smoothstep(-0.02, 0.015, q.x / len) * pow(clamp(1.0 - s * (0.75 + 0.5 * n.a), 0.0, 1.0), 1.3) / (1.0 + 4.0 * s); let T = exp(-dens * B.z * dt);
    let w = o.T * (1.0 - T); o.L += w * (sunC * ph * terrainShade(A.xyz + axis * q.x + side * q.z + vec3f(0.0, q.y, 0.0)).x + sky * 0.5); o.dist += w * t; ws += w; o.T *= T;
  }
  if (ws > 0.0) { o.dist /= ws; } return o;
}
`;

/** Main view: writes premultiplied radiance + transmittance and (front, mean, scene) distances / 4. */
/** One texel per 8×8 march pixels: cone-traces the coarse distance field and stores, per layer, the two stretches of the ray in which any of the tile's rays can be near a cloud: near, far, near, far (/ 4). */
export const TILE_WGSL = /* wgsl */ `
@group(3) @binding(0) var depthT: texture_depth_2d;
struct Out { @location(0) a: vec4f, @location(1) b: vec4f, @location(2) c: vec4f };
@fragment fn fs(i: FsOut) -> Out {
  let uv = i.pos.xy * f32(${TILE}) * C.march.zw; let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0); let v = F.camFwd + F.camRight * (ndc.x * F.tanHalfFovY * F.aspect) + F.camUp * (ndc.y * F.tanHalfFovY); let dir = normalize(v);
  let cone = f32(${TILE} + 2) * 0.7072 * 2.0 * F.tanHalfFovY * C.march.w; let k = dot(dir.xz, dir.xz) * F.halfInvR; let cy = F.camPos.y; var o = array<vec4f, 3>(vec4f(1e6, 0.0, 1e6, 0.0), vec4f(1e6, 0.0, 1e6, 0.0), vec4f(1e6, 0.0, 1e6, 0.0));
  // farthest surface in the tile
  var z = 1.0; let m = vec2i(F.renderSize) - 1; for (var a = 0; a < 5; a++) { for (var b = 0; b < 5; b++) { let q = (uv + (vec2f(f32(a), f32(b)) / 4.0 - 0.5) * f32(${TILE} + 1) * C.march.zw) * F.renderSize; z = min(z, textureLoad(depthT, clamp(vec2i(q), vec2i(0), m), 0)); } }
  let tMax = select(linearDepth(z) * length(v) * 1.15 + 10.0, 262000.0, z <= 0.0);
  for (var l = 0; l < i32(C.info.x); l++) {
    let L = getLayer(l); let H = hull(L); let pad = H + 12.0;
    // the slab is widened by the cone: its edge rays enter and leave earlier or later than the centre ray
    let r0 = slabRange(cy, dir.y + cone, k, L.base - pad, L.ceil); let r1 = slabRange(cy, dir.y - cone, k, L.base - pad, L.ceil); let r2 = slabRange(cy, dir.y, k, L.base - pad, L.ceil);
    var a = 1e6; var b = 0.0; if (r0.y > r0.x) { a = min(a, r0.x); b = max(b, r0.y); } if (r1.y > r1.x) { a = min(a, r1.x); b = max(b, r1.y); } if (r2.y > r2.x) { a = min(a, r2.x); b = max(b, r2.y); }
    b = min(min(b, tMax), L.far); var t = max(a, 0.0); if (t >= b) { continue; } var r = vec4f(1e6, 0.0, 1e6, 0.0); var inIt = false; var second = false; var last = t;
    for (var n = 0; n < 150; n++) {
      let p = F.camPos + uncurve(dir * t); let rad = t * cone; var d = bodyCoarse(L, p);
      if (d < H + rad && L.cull > 0.0 && !isFog(L) && rad < 60.0) { let s = textureSampleLevel(fieldTex, sVol, volUV(L, p, 0.5 / ${VOL.z}.0), 0.0).g; if (cullAt(L, p.xz, s) > 0.995) { d += L.cullDist * 0.5; } }
      let g = d - H - rad; let stepIn = max(rad * 0.7, 45.0);
      if (g <= 4.0) {
        if (!inIt) { inIt = true; if (r.x > 9e5) { r.x = last; } else if (!second && last - r.y > 250.0) { second = true; r.z = last; } }
        t += stepIn; if (second) { r.w = t + stepIn; } else { r.y = t + stepIn; }
      } else { inIt = false; last = t; t += g * 0.94; }
      if (t >= b) { break; }
    }
    if (t < b) { if (second) { r.w = b; } else if (r.x > 9e5) { r.x = t; r.y = b; } else { r.y = b; } } // ran out of steps: be safe
    o[l] = r;
  }
  return Out(min(o[0], vec4f(262000.0)) * 0.25, min(o[1], vec4f(262000.0)) * 0.25, min(o[2], vec4f(262000.0)) * 0.25);
}`;
/** Which tiles have anything in them after the march (with a border), so that resolve and velocity touch only those */
export const MASK_WGSL = /* wgsl */ `
@group(1) @binding(0) var cur: texture_2d<f32>;
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  let b = (i.pos.xy - 0.5) * f32(${TILE}); let s = 1.0 / vec2f(textureDimensions(cur)); var t = 1.0;
  for (var y = 0; y < ${TILE / 2 + 2}; y++) { for (var x = 0; x < ${TILE / 2 + 2}; x++) { let g = textureGather(3, cur, sNearest, (b + vec2f(f32(x), f32(y)) * 2.0 - 1.0) * s); t = min(t, min(min(g.x, g.y), min(g.z, g.w))); } }
  return vec4f(select(0.0, 1.0, t < 0.9999));
}`;
/** Instanced quads over the marked tiles */
export const TILE_VS = /* wgsl */ `
struct TV { @builtin(position) pos: vec4f };
@group(3) @binding(0) var maskT: texture_2d<f32>;
@vertex fn vsTile(@builtin(vertex_index) v: u32, @builtin(instance_index) n: u32) -> TV {
  let w = textureDimensions(maskT).x; let t = vec2u(n % w, n / w); if (textureLoad(maskT, t, 0).r < 0.5) { return TV(vec4f(2.0, 2.0, 2.0, 1.0)); }
  let c = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 1.0))[v]; let uv = (vec2f(t) + c) * f32(${TILE}) * C.march.zw; return TV(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0));
}`;

const RAY = /* wgsl */ `
struct Ray { dir: vec3f, tMax: f32, uv: vec2f, sky: bool };
/** Ray of a march pixel and the farthest surface in the block it covers (nearer pixels are recovered analytically in the resolve) */
fn rayAt(pos: vec2f) -> Ray {
  let uv = (pos + C.info.yz) * C.march.zw; let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0); let v = F.camFwd + F.camRight * (ndc.x * F.tanHalfFovY * F.aspect) + F.camUp * (ndc.y * F.tanHalfFovY); let vl = length(v);
  let px = uv * F.renderSize; let m = vec2i(F.renderSize) - 1; let r = 0.5 * F.renderSize * C.march.zw; var z = 1.0;
  for (var k = 0; k < 5; k++) { let o = array<vec2f, 5>(vec2f(0.0), vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0))[k]; z = min(z, textureLoad(depthT, clamp(vec2i(px + o * r), vec2i(0), m), 0)); }
  return Ray(v / vl, select(linearDepth(z) * vl, 262000.0, z <= 0.0), uv, z <= 0.0);
}
`;
/** One volumetric layer (index and kind compiled in), drawn over the tiles that can touch it. (radiance, transmittance) without aerial perspective + front and mean distance / 4 */
export const layerWGSL = (li: number, layer: number) => /* wgsl */ `
@group(3) @binding(0) var depthT: texture_depth_2d;
@group(3) @binding(1) var tileT: texture_2d<f32>;
@group(3) @binding(2) var priorC: texture_2d<f32>; // the layer drawn before this one
@group(3) @binding(3) var priorD: texture_2d<f32>;
struct MV { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) t0: vec4f, @location(1) @interpolate(flat) up: vec3f, @location(2) @interpolate(flat) side: vec3f, @location(3) @interpolate(flat) gnd: vec3f };
@vertex fn vsTile(@builtin(vertex_index) v: u32, @builtin(instance_index) n: u32) -> MV {
  let w = u32(ceil(C.march.x / f32(${TILE}))); let t = vec2u(n % w, n / w); var t0 = textureLoad(tileT, t, 0) * 4.0; if (C.tune.w > 0.5) { t0 = vec4f(0.0, 3e5, 3e5, 0.0); } var o: MV; o.pos = vec4f(2.0, 2.0, 2.0, 1.0); if (t0.x > 250000.0) { return o; }
  let c = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 1.0))[v]; let uv = (vec2f(t) + c) * f32(${TILE}) * C.march.zw; initAmbient(); return MV(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), t0, aUp, aSide, aGnd);
}
${RAY}
struct Out { @location(0) c: vec4f, @location(1) d: vec4f };
@fragment fn fs(i: MV) -> Out {
  let r = rayAt(i.pos.xy); let L = getLayer(${li}); var T0 = 1.0;
  ${layer > 0 ? 'let q = vec2i(i.pos.xy); let pc = textureLoad(priorC, q, 0).a; if (pc < 0.95 && textureLoad(priorD, q, 0).y * 4.0 < i.t0.x) { T0 = pc; } if (T0 < 0.06) { return Out(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(65500.0)); }' : ''}
  let bn = blueNoise(i.pos.xy); lodJit = bn.z; aUp = i.up; aSide = i.side; aGnd = i.gnd; let depth01 = fract(f32(F.frame % 64u) * 0.61803399 + blueNoiseStatic(i.pos.xy).x * C.tune.x); // STATIC noise: the animated one already contains the frame term, and their sum is not uniform over time (each pixel would converge to its own error)
  var h = marchLayer(L, r.dir, i.t0, r.tMax, T0, vec2f(depth01, bn.y), 2.0 * F.tanHalfFovY / F.renderSize.y, i32(max(C.q.x, C.tune.z)), 1.0); if (C.tune.w > 1.5) { h.L = vec3f(1.0 - h.T) * 0.2; } var c = vec4f(min(h.L, vec3f(3000.0)), h.T); if (C.q.w > 8.0) { c = vec4f(steps_ * 0.05, 0.0, 0.0); }
  return Out(c, vec4f(min(h.front, 262000.0), min(h.mean, 262000.0), 0.0, 0.0) * 0.25);
}`;
/** Rain shafts at half the march resolution: broad, soft curtains. (radiance, transmittance) + distance / 4 */
export const rainWGSL = /* wgsl */ `
@group(3) @binding(0) var depthT: texture_depth_2d;
${RAY}
struct Out { @location(0) c: vec4f, @location(1) d: vec4f };
@fragment fn fs(i: FsOut) -> Out { let r = rayAt(i.pos.xy * 2.0); initAmbient(); let s = rainShafts(r.dir, r.tMax, fract(f32(F.frame % 64u) * 0.61803399 + blueNoiseStatic(i.pos.xy).z * 0.06)); return Out(vec4f(min(s.L, vec3f(200.0)), s.T), vec4f(select(s.dist, 262000.0, s.T > 0.9999)) * 0.25); }`;
/** Everything of a pixel put together, front to back: volumetric layers with aerial perspective, rain, plumes, high sheets */
export const combineWGSL = (layers: number, rain: boolean, plume: boolean, sheets: boolean) => /* wgsl */ `
@group(3) @binding(0) var depthT: texture_depth_2d;
@group(3) @binding(1) var c0: texture_2d<f32>; @group(3) @binding(2) var d0: texture_2d<f32>;
@group(3) @binding(3) var c1: texture_2d<f32>; @group(3) @binding(4) var d1: texture_2d<f32>;
@group(3) @binding(5) var c2: texture_2d<f32>; @group(3) @binding(6) var d2: texture_2d<f32>;
@group(3) @binding(7) var rainC: texture_2d<f32>; @group(3) @binding(8) var rainD: texture_2d<f32>;
struct MV { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) up: vec3f, @location(1) @interpolate(flat) side: vec3f, @location(2) @interpolate(flat) gnd: vec3f };
@vertex fn vsMarch(@builtin(vertex_index) i: u32) -> MV { initAmbient(); let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return MV(vec4f(p * 2.0 - 1.0, 0.0, 1.0), aUp, aSide, aGnd); } // constant over the frame
${RAY}
struct Out { @location(0) c: vec4f, @location(1) d: vec4f };
var<private> acc: vec4f = vec4f(0.0, 0.0, 0.0, 1.0); var<private> msum: f32 = 0.0; var<private> front: f32 = 1e6;
fn put(uv: vec2f, L: vec3f, T: f32, dist: f32, fr: f32) { let w = 1.0 - T; if (w < 0.0003) { return; } let ap = aerial(uv, dist); acc = vec4f(acc.rgb + acc.a * (L * ap.trans + ap.scatter * w), acc.a); msum += acc.a * w * dist; front = min(front, fr); acc.a *= T; }
@fragment fn fs(i: MV) -> Out {
  let q = vec2i(i.pos.xy); let r = rayAt(i.pos.xy); aUp = i.up; aSide = i.side; aGnd = i.gnd; var o: Out;
  var c = array<vec4f, 3>(textureLoad(c0, q, 0), ${layers > 1 ? 'textureLoad(c1, q, 0)' : 'vec4f(0.0, 0.0, 0.0, 1.0)'}, ${layers > 2 ? 'textureLoad(c2, q, 0)' : 'vec4f(0.0, 0.0, 0.0, 1.0)'}); var d = array<vec2f, 3>(textureLoad(d0, q, 0).xy, ${layers > 1 ? 'textureLoad(d1, q, 0).xy' : 'vec2f(65500.0)'}, ${layers > 2 ? 'textureLoad(d2, q, 0).xy' : 'vec2f(65500.0)'});
  if (C.q.w > 8.0) { o.c = vec4f(c[0].rgb * (1.0 - step(0.5, c[0].a)) + c[1].rgb * (1.0 - step(0.5, c[1].a)), 0.0); return o; }
  ${layers > 1 ? 'if (d[1].y < d[0].y) { let a = c[0]; c[0] = c[1]; c[1] = a; let b = d[0]; d[0] = d[1]; d[1] = b; }' : ''}${layers > 2 ? ' if (d[2].y < d[1].y) { let a = c[1]; c[1] = c[2]; c[2] = a; let b = d[1]; d[1] = d[2]; d[2] = b; } if (d[1].y < d[0].y) { let a = c[0]; c[0] = c[1]; c[1] = a; let b = d[0]; d[0] = d[1]; d[1] = b; }' : ''}
  ${plume ? 'let bn = blueNoise(i.pos.xy);' : ''}
  ${rain ? 'let ruv = i.pos.xy * C.march.zw; let rs = 0.75 / vec2f(textureDimensions(rainC)); let rc = 0.25 * (textureSampleLevel(rainC, sLinear, ruv + rs, 0.0) + textureSampleLevel(rainC, sLinear, ruv - rs, 0.0) + textureSampleLevel(rainC, sLinear, ruv + vec2f(rs.x, -rs.y), 0.0) + textureSampleLevel(rainC, sLinear, ruv + vec2f(-rs.x, rs.y), 0.0)); let gd = textureGather(0, rainD, sLinear, ruv); let rd = min(min(gd.x, gd.y), min(gd.z, gd.w)) * 4.0; let wet = rd < r.tMax && rc.a < 0.9999; let first = wet && F.camPos.y < getLayer(i32(C.rain.w)).base; if (first) { let m0 = msum; put(r.uv, rc.rgb, rc.a, rd, rd * 0.8); msum = m0 + (1.0 - rc.a) * min(d[0].y * 4.0, min(r.tMax, 60000.0)); }' : ''}
  for (var k = 0; k < ${layers}; k++) { put(r.uv, c[k].rgb, c[k].a, d[k].y * 4.0, d[k].x * 4.0); }
  ${rain ? 'if (wet && !first) { put(r.uv, rc.rgb, rc.a, rd, rd * 0.8); }' : ''}
  ${plume ? 'for (var k = 0; k < 2; k++) { if (acc.a > 0.02) { let s = summitPlume(r.dir, r.tMax, bn.w, k); put(r.uv, s.L, s.T, s.dist, s.dist * 0.95); } }' : ''}
  ${sheets ? 'if (r.sky && acc.a > 0.01 && r.dir.y > -0.03) { lodJit = blueNoise(i.pos.xy).z; let s = highClouds(r.dir, 2.0 * F.tanHalfFovY / F.renderSize.y); put(r.uv, s.L, s.T, s.dist, s.dist * 0.98); }' : ''}
  { let k = smoothstep(0.0025, 0.012, 1.0 - acc.a); acc = vec4f(acc.rgb * k, 1.0 - (1.0 - acc.a) * k); msum *= k; } // below half a percent nobody sees it, and the tile can be skipped
  var T = acc.a; var mean = msum / max(1.0 - T, 1e-5); if (T > 0.9995) { mean = min(r.tMax, 200000.0); front = mean; } if (T < 0.014) { T = 0.0; }
  o.c = vec4f(min(acc.rgb, vec3f(3000.0)), T); o.d = vec4f(min(front, 262000.0), min(mean, 262000.0), min(r.tMax, 262000.0), 0.0) * 0.25; return o;
}`;

/** Neighbourhood statistics at march resolution. They are smooth by nature, so the full-size resolve reads them with one bilinear fetch each. */
export const STATS_WGSL = CloudUniforms.wgsl + /* wgsl */ `
@group(2) @binding(0) var<uniform> C: Clouds;
@group(2) @binding(1) var curC: texture_2d<f32>;
@group(2) @binding(2) var curD: texture_2d<f32>;
struct Out { @location(0) mean: vec4f, @location(1) sd: vec4f, @location(2) d: vec4f }; // d: log2 of the reprojection distance, front / 4, layered 0-1, -
@fragment fn fs(i: TV) -> Out {
  let q0 = vec2i(i.pos.xy); let mm = vec2i(C.march.xy) - 1; let z0 = textureLoad(curD, q0, 0).z * 4.0;
  var m1 = vec4f(0.0); var m2 = vec4f(0.0); var mw = 0.0; var ld = 0.0; var lf = 0.0; var lw = 0.0; var near = 1e6; var farD = 0.0; var clear = 0.0; var dense = 1.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let q = clamp(q0 + vec2i(x, y), vec2i(0), mm); let c = textureLoad(curC, q, 0); let d = textureLoad(curD, q, 0).xyz * 4.0; var w = exp(-f32(x * x + y * y) * 0.9); if (abs(d.z - z0) > z0 * 0.08 + 1.0 && min(d.z, z0) < d.y + 600.0) { w *= 0.004; } // another surface behind it
    let v = vec4f(c.rgb / (1.0 + luma(c.rgb) * 0.25), c.a); m1 += v * w; m2 += v * v * w; mw += w; let o = (1.0 - c.a) * w; let u = o + w * 1e-5; ld += log2(max(d.y, 0.05)) * u; lf += d.x * u; lw += u; clear = max(clear, c.a); dense = min(dense, c.a); if (o > 0.02 * w) { near = min(near, d.x); farD = max(farD, d.y); }
  } }
  // thin haze at the lens over sky or over something farther: one pixel, two motions
  let haze = smoothstep(1100.0, 350.0, near) * max(smoothstep(0.01, 0.06, clear) * smoothstep(0.3, 0.7, dense), smoothstep(1.4, 2.4, farD / max(near + 40.0, 1.0)));
  if (haze > 0.02) { for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) { if (max(abs(x), abs(y)) < 2) { continue; } let q = clamp(q0 + vec2i(x, y), vec2i(0), mm); let c = textureLoad(curC, q, 0); let z = textureLoad(curD, q, 0).z * 4.0; let w = haze * exp(-f32(x * x + y * y) * 0.25) * select(1.0, 0.004, abs(z - z0) > z0 * 0.08 + 1.0); let v = vec4f(c.rgb / (1.0 + luma(c.rgb) * 0.25), c.a); m1 += v * w; m2 += v * v * w; mw += w; } } }
  let a = m1 / mw; let l = ld / lw; let far = log2(max(farD, 0.05)); // follow the far cloud: its edges are what the eye tracks, the haze has none
  return Out(a, sqrt(max(m2 / mw - a * a, vec4f(0.0))), vec4f(select(l, mix(l, far, haze), farD > 0.0), lf / lw * 0.25, haze, 0.0));
}`;
const CUT = /* wgsl */ `
/** The part of a cloud sample that lies in front of distance z, assuming even extinction between its front and twice its mean depth */
fn cutAt(c: vec4f, front: f32, mean: f32, z: f32) -> vec4f {
  if (c.a > 0.9995) { return vec4f(0.0, 0.0, 0.0, 1.0); } if (z <= front) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let s = 1.0 / max(mean - front, 0.5); let full = max(-log(max(c.a, 0.002)), 1e-3); let od = mix(min(full, s * (z - front) * min(full, 1.0)), full, smoothstep(mean + 150.0, mean + 600.0, z)); let T = exp(-od); // a surface well behind the cloud takes nothing away from it
  return vec4f(c.rgb * ((1.0 - T) / max(1.0 - max(c.a, 0.002), 1e-3)), T);
}
`;
/** Temporal super-resolution: every march sample is placed where its ray really went, into a history of output resolution. */
export const RESOLVE_WGSL = CloudUniforms.wgsl + /* wgsl */ `
@group(2) @binding(0) var<uniform> C: Clouds;
@group(2) @binding(1) var curC: texture_2d<f32>;
@group(2) @binding(2) var curD: texture_2d<f32>;
@group(2) @binding(3) var histC: texture_2d<f32>;
@group(2) @binding(4) var histD: texture_2d<f32>;
@group(2) @binding(5) var depthT: texture_depth_2d;
@group(2) @binding(6) var statM: texture_2d<f32>;
@group(2) @binding(7) var statS: texture_2d<f32>;
@group(2) @binding(8) var statD: texture_2d<f32>;
struct Out { @location(0) c: vec4f, @location(1) d: vec4f };
${CUT}
const SHARP = 3.2;
/** Catmull-Rom in five taps: the history is resampled every frame, bilinear would melt it */
fn histCR(uv: vec2f) -> vec4f {
  let s = F.outputSize; let p = uv * s; let c = floor(p - 0.5) + 0.5; let f = p - c;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f)); let w1 = 1.0 + f * f * (-2.5 + 1.5 * f); let w2 = f * (0.5 + f * (2.0 - 1.5 * f)); let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2; let t0 = (c - 1.0) / s; let t3 = (c + 2.0) / s; let t12 = (c + w2 / w12) / s; let m = textureSampleLevel(histC, sLinear, t12, 0.0); var r = m * (w12.x * w12.y); var w = w12.x * w12.y;
  var k = w12.x * w0.y; r += textureSampleLevel(histC, sLinear, vec2f(t12.x, t0.y), 0.0) * k; w += k; k = w0.x * w12.y; r += textureSampleLevel(histC, sLinear, vec2f(t0.x, t12.y), 0.0) * k; w += k;
  k = w3.x * w12.y; r += textureSampleLevel(histC, sLinear, vec2f(t3.x, t12.y), 0.0) * k; w += k; k = w12.x * w3.y; r += textureSampleLevel(histC, sLinear, vec2f(t12.x, t3.y), 0.0) * k; w += k;
  return max(r / w, vec4f(0.0));
}
fn sq1(c: vec3f) -> vec3f { return c / (1.0 + luma(c) * 0.25); }
fn un1(c: vec3f) -> vec3f { return c / max(1.0 - luma(c) * 0.25, 0.02); }
@fragment fn fs(i: TV) -> Out {
  let uv = i.pos.xy * F.invOutputSize; let zb = textureLoad(depthT, clamp(vec2i((uv + F.jitter * vec2f(0.5, -0.5)) * F.renderSize), vec2i(0), vec2i(F.renderSize) - 1), 0); let nd = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0); let v = F.camFwd + F.camRight * (nd.x * F.tanHalfFovY * F.aspect) + F.camUp * (nd.y * F.tanHalfFovY); let vl = length(v); let dir = v / vl;
  let z = select(linearDepth(zb) * vl, 262000.0, zb <= 0.0); 
  let ip = uv * C.march.xy; let mm = vec2i(C.march.xy) - 1; let gz = textureGather(2, curD, sLinear, uv) * 4.0; let behind = textureGather(1, curD, sLinear, uv) * 4.0 + 600.0; let even = all((abs(gz - z) < vec4f(z * 0.05 + 0.5)) | ((gz > behind) & (vec4f(z) > behind))); // same surface behind the whole neighbourhood, or all of it well behind the cloud
  var cur: vec4f; var soft: vec4f; var sd: vec4f; var conf = 0.0; var fd: vec2f; var mixed = 0.0; var known = true; let narrow = sq(F.outputSize.x * C.march.z) / (2.0 * 0.72 * 0.72); // each new sample speaks for the output pixels right around it
  if (even) { // smooth image, spread and distance come filtered from the statistics pass; only the nearest march sample is read sharply
    let su = uv - C.info.yz * C.march.zw; soft = textureSampleLevel(statM, sLinear, su, 0.0); if (soft.a > 0.9997) { return Out(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(z * 0.25, z * 0.25, z * 0.25, C.hist.y)); }
    sd = textureSampleLevel(statS, sLinear, su, 0.0); let d = textureSampleLevel(statD, sLinear, su, 0.0); fd = vec2f(d.y * 4.0, exp2(d.x)); mixed = d.z;
    let q = clamp(vec2i(floor(ip - C.info.yz)), vec2i(0), mm); let c = textureLoad(curC, q, 0); let e = vec2f(q) + 0.5 + C.info.yz - ip; conf = exp(-dot(e, e) * narrow); cur = mix(vec4f(sq1(c.rgb), c.a), soft, mixed);
  } else {
    var sum = vec4f(0.0); var ws = 0.0; var m1 = vec4f(0.0); var m2 = vec4f(0.0); var mw = 0.0; var fw = 0.0; let bp = vec2i(floor(ip));
    for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
      let q = clamp(bp + vec2i(x, y), vec2i(0), mm); var c = textureLoad(curC, q, 0); let d = textureLoad(curD, q, 0).xyz * 4.0; let e = vec2f(q) + 0.5 + C.info.yz - ip; let g = exp(-dot(e, e) * SHARP);
      let near = d.z < z * 0.93 - 1.0; if (d.z > z * 1.02 + 0.5) { c = cutAt(c, d.x, d.y, z); } let w = g * select(1.0, 0.004, near) + 1e-6;
      let v = vec4f(sq1(c.rgb), c.a); sum += v * w; ws += w; if (!near) { conf = max(conf, exp(-dot(e, e) * narrow)); let mk = 0.35 + g; m1 += v * mk; m2 += v * v * mk; mw += mk; } let o = (1.0 - c.a) * w + w * 1e-4; fd += min(d.xy, vec2f(262000.0)) * o; fw += o;
    } }
    cur = sum / ws; fd /= fw; known = mw > 0.0; soft = select(cur, m1 / max(mw, 1e-4), known); sd = sqrt(max(m2 / max(mw, 1e-4) - soft * soft, vec4f(0.0)));
    if (soft.a > 0.9997) { return Out(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(z * 0.25, z * 0.25, z * 0.25, C.hist.y)); }
  }
  let mean = fd.y;
  var o: Out; var acc = 0.0; var res = cur; let rel = uncurve(dir * mean); let prevRel = rel + F.camDelta - C.velocity.xyz * F.dt;
  let pc = prevRelToClip(prevRel); let puv = pc.xy / pc.w * vec2f(0.5, -0.5) + 0.5;
  if (C.hist.x > 0.5 && pc.w > 0.0 && all(puv > vec2f(0.0)) && all(puv < vec2f(1.0))) {
    var hp = puv; var hd = textureLoad(histD, clamp(vec2i(puv * F.outputSize), vec2i(0), vec2i(F.outputSize) - 1), 0); let need = min(z, mean * 1.15) * 0.9 - 2.0;
    if (hd.z * 4.0 < need) { // a person or a line covered this spot a frame ago: the cloud right beside it is the best history there is
      for (var k = 0; k < 8; k++) { let a = f32(k) * 2.39996 + 0.7; let q = puv + vec2f(cos(a), sin(a)) * (3.3 + f32(k) * 2.9) * F.invOutputSize; let d = textureLoad(histD, clamp(vec2i(q * F.outputSize), vec2i(0), vec2i(F.outputSize) - 1), 0); if (d.z * 4.0 >= need) { hd = d; hd.w = min(d.w, 3.0); hp = q; break; } }
    }
    let speed = length((uv - puv) * F.outputSize); var h = vec4f(0.0); if (speed > 0.03) { h = histCR(hp); } else { h = textureSampleLevel(histC, sLinear, hp, 0.0); } let hs = hd.z * 4.0; var n = hd.w;
    if (hs < need) { n = 0.0; }
    if (hs > z * 1.03 + 1.0) { h = cutAt(h, hd.x * 4.0, hd.y * 4.0, z); }
    var hh = vec4f(sq1(h.rgb), min(h.a, 1.0));
    // Clouds are solids with a known distance: history is refused where that distance disagrees. Colour only has to be plausible, the box is wide enough for detail finer than a march pixel.
    let hm = hd.y * 4.0; if (h.a < 0.5 && soft.a < 0.5) { n *= 1.0 - smoothstep(0.10, 0.30, abs(log(max(hm, 1.0) / max(mean, 1.0)))) * (1.0 - mixed); }
    if (known) { let ext = sd * mix(3.6, 2.6, clamp(speed / 30.0, 0.0, 1.0)) * mix(1.0, 0.6, mixed) + vec4f(vec3f(0.05 * (0.1 + soft.x)), 0.03); let c = clamp(hh, soft - ext, soft + ext); let off = abs(hh - c) / (ext + 1e-4); let stale = smoothstep(0.15, 1.2, max(max(off.x, off.y), max(off.z, off.w))); hh = mix(c, soft, stale); n *= 1.0 - 0.8 * stale; } // never rest on the edge of the box: that is the smooth image minus the noise, i.e. a picture of the noise
    let ripe = smoothstep(0.8, 2.6, n); if (known) { cur = mix(soft, cur, ripe * smoothstep(-40.0, 160.0, mean) * mix(1.0, 0.35, clamp((speed - 6.0) / 24.0, 0.0, 1.0))); } // while the image is young, every pixel counts alike, or the sample grid shows
    let wc = mix(max(conf, 0.12), conf, ripe) + 0.004; let nn = min(n, mix(C.hist.y, 5.0, mixed)); res = mix(hh, cur, clamp(wc / (nn + wc), 0.0006, 1.0)); acc = min(nn + wc, 40.0);
  } else { acc = 0.12; res = soft; }
  let c = vec4f(un1(res.rgb), clamp(res.a, 0.0, 1.0)); o.c = vec4f(max(c.rgb, vec3f(0.0)), c.a); o.d = vec4f(fd.x * 0.25, mean * 0.25, z * 0.25, acc); return o;
}`;

/** Output-resolution clouds over the jittered HDR image. Sampling at the jittered position lets the engine's own upscaler keep every bit of it. */
export const compositeWGSL = (layer: number) => /* wgsl */ `
@group(3) @binding(1) var resC: texture_2d<f32>;
@group(3) @binding(2) var resD: texture_2d<f32>;
@group(3) @binding(3) var depthT: texture_depth_2d;
${CUT}
/** Relief the low-resolution march cannot have resolved yet: the cloud's own noise at pixel scale minus the same noise at march scale, at the visible skin. Fades out as real samples arrive. */
fn skin(cIn: vec4f, dir: vec3f, dist: f32, young: f32) -> vec4f {
  let L = getLayer(${Math.max(0, layer)}); let p = F.camPos + uncurve(dir * dist); if (p.y < L.base - 60.0 || p.y > L.ceil) { return cIn; }
  let fine = dist * 2.0 * F.tanHalfFovY * F.invRenderSize.y; let wide = dist * 2.0 * F.tanHalfFovY * C.march.w; setDrift(L, p); patches(L, p); let cr = crispAt(L, p.y, 0.5, 0.0); let amt0 = mix(0.16, 1.0, cr) * max(smoothstep(25.0, 90.0, p.y - L.base), smoothstep(0.10, -0.05, dir.y)); if (amt0 < 0.03) { return cIn; } let q = ROT2 * (p + drift_ - vec3f(0.0, L.boil * 0.6, 0.0)) * L.inv2; let k = L.inv2 * ${NOISE}.0; let sz = smoothstep(-0.35, 0.4, patch_.y + 0.25 - cr * 0.4);
  let l0 = max(log2(fine * k) + 0.3, 0.0); let l1 = max(log2(wide * k * 0.8), l0); if (l1 - l0 < 0.3) { return cIn; }
  let a = textureSampleLevel(noiseTex, sTile, q, floor(l0 + 0.5)); let b4 = textureSampleLevel(noiseTex, sTile, q, floor(l1 + 0.5)); let s4 = textureSampleLevel(noiseTex, sTile, q + ROT2 * F.sunDir * L.amp2 * 0.32 * L.inv2, floor(l0 + 0.5)); let ad = mix(a.g, a.r, sz); let b = mix(b4.g, b4.r, sz); let s = mix(s4.g, s4.r, sz);
  let fk = smoothstep(7.2, 3.4, fine * k * 2.7) * cr; var h3 = 0.0; if (fk > 0.04) { h3 = fk * (textureSampleLevel(noiseTex, sTile, ROT3 * (p + drift_) * L.inv2 * 2.7 + a.rgb * 0.05, floor(max(log2(fine * k * 2.7), 0.0) + 0.5)).g - 0.61); }
  let h = ad - b; let amt = amt0 * young * smoothstep(9000.0, 4000.0, dist) * smoothstep(60.0, 260.0, dist); let light = clamp(1.0 + amt * (h * 1.1 + h3 * 0.45 + (ad - s) * 0.9), 0.45, 1.6);
  var c = vec4f(cIn.rgb * light, cIn.a); let o = 1.0 - c.a;
  if (o > 0.03 && o < 0.985) { // the blurred rim is a distance in disguise: displace it by the missing relief and redraw it a few pixels wide (sharper would trace the march grid)
    let sd = (o - 0.5) * wide * 1.3 + L.amp2 * (h * 0.9 + h3 * 0.36); let e = smoothstep(-fine * 1.7, fine * 1.7, sd); let o2 = mix(o, e, amt * 0.85); c = vec4f(c.rgb * (o2 / o), 1.0 - o2);
  }
  return c;
}
@fragment fn fs(i: TV) -> @location(0) vec4f {
  let uv = i.pos.xy * F.invRenderSize; let zb = textureLoad(depthT, vec2i(i.pos.xy), 0); let nd = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) - F.jitter; let v = F.camFwd + F.camRight * (nd.x * F.tanHalfFovY * F.aspect) + F.camUp * (nd.y * F.tanHalfFovY); let vl = length(v); let z = select(linearDepth(zb) * vl, 262000.0, zb <= 0.0);
  let u = uv - F.jitter * vec2f(0.5, -0.5); let m = vec2i(F.outputSize) - 1; let q = clamp(vec2i(u * F.outputSize), vec2i(0), m); var dn = textureLoad(resD, q, 0); var d = dn.xyz * 4.0; var c: vec4f;
  if (abs(d.z - z) < z * 0.06 + 1.0 || (d.z > d.y + 600.0 && z > d.y + 600.0)) { c = textureSampleLevel(resC, sLinear, u, 0.0); } else { // silhouette: use the neighbour that looked past the same surface
    var best = abs(log(d.z / z)); var bq = q; for (var k = 0; k < 8; k++) { let o = array<vec2i, 8>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1), vec2i(1, 1), vec2i(-1, 1), vec2i(1, -1), vec2i(-1, -1))[k]; let p = clamp(q + o, vec2i(0), m); let e = textureLoad(resD, p, 0); let l = abs(log(e.z * 4.0 / z)); if (l < best) { best = l; bq = p; dn = e; } } d = dn.xyz * 4.0; c = textureLoad(resC, bq, 0); if (d.z > z * 1.02 + 0.5) { c = cutAt(c, d.x, d.y, z); }
  }
  ${layer >= 0 ? 'let young = 1.0 - smoothstep(0.7, 3.2, dn.w); if (young > 0.02 && c.a < 0.97 && d.y < 9000.0 && C.tune.w < 0.9) { c = skin(c, v / vl, d.y, young); }' : ''}
  return c;
}`;

export const VOLVEL_WGSL = CloudUniforms.wgsl + /* wgsl */ `
@group(2) @binding(0) var<uniform> C: Clouds;
@group(2) @binding(1) var resC: texture_2d<f32>;
@group(2) @binding(2) var resD: texture_2d<f32>;
@fragment fn fs(i: TV) -> @location(0) vec4f {
  let uv = i.pos.xy * 2.0 * F.invRenderSize; let q = min(vec2i(uv * F.outputSize), vec2i(F.outputSize) - 1); let T = textureLoad(resC, q, 0).a; if (T > 0.998) { return vec4f(0.0); }
  // The engine reads this half-size map with filtering, so near a silhouette the person's own velocity must win: take the lowest opacity around
  var clearest = T; for (var k = 0; k < 4; k++) { let g = textureGather(3, resC, sLinear, uv + (vec2f(f32(k & 1), f32(k >> 1)) * 5.0 - 2.5) * F.invOutputSize); clearest = max(clearest, max(max(g.x, g.y), max(g.z, g.w))); } let d = textureLoad(resD, q, 0);
  let nd = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0); let dir = normalize(F.camFwd + F.camRight * (nd.x * F.tanHalfFovY * F.aspect) + F.camUp * (nd.y * F.tanHalfFovY)); let mean = d.y * 4.0; let rel = uncurve(dir * mean);
  let vel = velocityUV(relToClipNJ(rel), prevRelToClip(rel + F.camDelta - C.velocity.xyz * F.dt)); let a = 1.0 - clearest; let near = smoothstep(260.0, 40.0, mean);
  return vec4f(vel, a, a * clamp(0.45 * near + 0.5 * smoothstep(1.2, 0.2, d.w), 0.0, 1.0));
}`;

/** Sun transmittance onto the ground; one texel = one sun ray through the reference altitude. */
export const SHADOW_MAP_WGSL = /* wgsl */ `
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  let q = C.shadow.xy + (i.uv - 0.5) * C.shadow.z; let sl = F.sunDir.xz / max(F.sunDir.y, 0.05); let inv = 1.0 / max(F.sunDir.y, 0.05); let foot = C.hist.z * 0.35; var od = 0.0; var alt = 0.0; var ws = 0.0; var deepest = 1e6; let jit = 0.5;
  for (var li = 0; li < i32(C.info.x); li++) {
    let L = getLayer(li); let H = hull(L); let n = 56; var y = L.ceil; let lo = L.base - 5.0; let step_ = max((L.top - L.base) / 24.0, 7.0) * min(1.0, F.sunDir.y * 3.0);
    for (var k = 0; k < n; k++) { if (y < lo || od > 7.0) { break; } let ys = y - step_ * jit; let p = vec3f(q.x + sl.x * (ys - C.shadow.w), ys, q.y + sl.y * (ys - C.shadow.w)); var b = body(L, p, 0.0); if (b.x < H && L.cull > 0.0) { let c = cullAt(L, p.xz, b.y); b.x += c * L.cullDist; b.y = min(b.y + c, 1.0); } deepest = min(deepest, b.x - H * 0.35); let gap = b.x - H; if (gap > 0.0) { y -= max(gap * 0.92 * F.sunDir.y, step_); continue; } setDrift(L, p);
      let e = density(L, p, b, foot, 1e6) * L.sigma * step_ * inv; od += e; alt += e * ys; ws += e; y -= step_; }
  }
  let solid = smoothstep(0.0, 1.5 * C.hist.z, -deepest); // fade over one and a half texels inside the rim: no saw teeth on the ground
  return vec4f(mix(1.0, exp(-od), solid), select(C.shadow.w, alt / max(ws, 1e-5), ws > 1e-4), 0.0, 1.0);
}`;

/** Clouds in the reflection cube */
export const ENV_WGSL = /* wgsl */ `
struct E { face: u32, a: u32, b: u32, c: u32 };
@group(3) @binding(0) var<uniform> E_: E;
fn faceDir(face: u32, uv: vec2f) -> vec3f {
  let p = uv * 2.0 - 1.0;
  switch (face) { case 0u: { return normalize(vec3f(1.0, -p.y, -p.x)); } case 1u: { return normalize(vec3f(-1.0, -p.y, p.x)); } case 2u: { return normalize(vec3f(p.x, 1.0, p.y)); } case 3u: { return normalize(vec3f(p.x, -1.0, -p.y)); } case 4u: { return normalize(vec3f(p.x, -p.y, 1.0)); } default: { return normalize(vec3f(-p.x, -p.y, -1.0)); } }
}
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  let d = faceDir(E_.face, i.uv); var tMax = 262000.0; let down = hitsGround(max(F.camPos.y, 1.0), d.y);
  if (down) { let g = select(F.groundLevel, terrainHeight(F.camPos.xz, 3.0), F.terrainInfo.x > 1.0); tMax = max(F.camPos.y - g, 0.0) / max(-d.y, 0.004); }
  initAmbient(); let jit = blueNoise(i.pos.xy).xy; var h = Hit(vec3f(0.0), 1.0, 1e6, 0.0); let up = d.y > 0.0; let n = i32(C.info.x); var ms = 0.0;
  for (var k = 0; k < n; k++) { if (h.T < 0.06) { break; } let l = getLayer(i32(C.order[select(n - 1 - k, k, up)])); let g = marchLayer(l, d, vec4f(0.0, 3e5, 3e5, 0.0), tMax, h.T, jit, 2.0 / 64.0, i32(C.q.x) / 3 + 4, 1.8); h.L += h.T * g.L; ms += h.T * (1.0 - g.T) * g.mean; h.T *= g.T; } h.mean = ms / max(1.0 - h.T, 1e-4); let s = skyRadiance(d); let haze = exp(-h.mean * (F.mieS.y * exp(-F.camPos.y / F.mieH) + F.rayleigh.y * exp(-F.camPos.y / F.rayleighH))); var L = h.L * haze + s.rgb * (1.0 - h.T) * (1.0 - haze); var T = h.T;
  if (!down && T > 0.02) { let c = highClouds(d, 2.0 / 64.0); L += T * c.L; T *= c.T; }
  return vec4f(min(L, vec3f(400.0)), T);
}`;

/** 64² reflection march -> 128² cube face */
export const ENV_BLIT_WGSL = /* wgsl */ `
@group(1) @binding(0) var t: texture_2d<f32>;
@fragment fn fs(i: FsOut) -> @location(0) vec4f { return textureSampleLevel(t, sLinear, i.uv, 0.0); }`;

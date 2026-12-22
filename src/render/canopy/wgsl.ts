// Shaders of the parachute: cage refinement (compute), fabric, lines, shadows.
//
// Fabric lights itself and goes through the G-buffer as SM_EMISSIVE: the deferred pass treats everything in a shadow map as opaque, but a
// wing is two sheets of translucent nylon with ribs in between. Here the sun is traced through the cell analytically — the far skin
// tints the light, ribs throw soft dark bands, light entering the open nose stays white. Aerial perspective, clouds and TAA still apply.
import { Struct } from '../../engine/gpu.ts';
import { LIGHT_WGSL } from '../../engine/wgsl.ts';
import { SEG } from './rig.ts';
import { NC, NR } from './shape.ts';

export const CanopyU = new Struct('Canopy', {
  origin: 'vec3f', reset: 'f32', prevOrigin: 'vec3f', dtSeg: 'f32',
  twM: 'vec4f', twU: 'vec4f', twP: 'vec4f', ptwM: 'vec4f', ptwU: 'vec4f', ptwP: 'vec4f',
  sag: 'vec4f', ground: 'vec4f', /* crumple, inflated, airspeed, time */ info: 'vec4f',
  top: 'array<vec4f,9>', bot: 'array<vec4f,9>', /* rib tape stab slider chute riser toggle line bag */ pal: 'array<vec4f,9>',
});
export const K = { TOP: 0, BOT: 1, RIB: 2, STAB: 3, SLIDER: 4, CHUTE: 5, BAG: 6, RISER: 7, TOGGLE: 8, LINK: 9 } as const;

const TYPES = /* wgsl */ `
${CanopyU.wgsl}
struct Vtx { p: vec4f, n: vec4f, t: vec4f, q: vec4f }; // p.w distance to the opposite skin; q previous position
struct Fine { a: vec4f, b: vec4f }; // a: column, row, patch, panel / rib height; b: metres across, chord fraction, kind, chord length
`;

/** One invocation per fine vertex. */
export const REFINE = /* wgsl */ `
${TYPES}
@group(0) @binding(0) var<uniform> C: Canopy;
@group(0) @binding(1) var<storage, read> cage: array<vec4f>;
@group(0) @binding(2) var<storage, read> fine: array<Fine>;
@group(0) @binding(3) var<storage, read> patches: array<vec4u>; // base, columns, rows, mode | wrap << 4 | flip << 5
@group(0) @binding(4) var<storage, read_write> verts: array<Vtx>;
const W = ${NC}u; const H = ${NR}u;
fn cr(t: f32) -> vec4f { return vec4f(t * (-0.5 + t * (1.0 - 0.5 * t)), 1.0 + t * t * (1.5 * t - 2.5), t * (0.5 + t * (2.0 - 1.5 * t)), t * t * (0.5 * t - 0.5)); }
fn dcr(t: f32) -> vec4f { return vec4f(-0.5 + t * (2.0 - 1.5 * t), t * (4.5 * t - 5.0), 0.5 + t * (4.0 - 4.5 * t), t * (1.5 * t - 1.0)); }
struct P3 { p: vec3f, u: vec3f, v: vec3f };
/** skin: parabola through rib - middle - rib, spline along the chord */
fn skin(base: u32, panel: u32, t: f32, cv: f32) -> P3 {
  let i = min(u32(cv), H - 2u); let f = cv - f32(i); let w = cr(f); let d = dcr(f); let j = panel * 2u;
  let a = vec3f((1.0 - t) * (1.0 - 2.0 * t), 4.0 * t * (1.0 - t), t * (2.0 * t - 1.0)); let da = vec3f(4.0 * t - 3.0, 4.0 - 8.0 * t, 4.0 * t - 1.0);
  var o = P3(vec3f(0.0), vec3f(0.0), vec3f(0.0));
  for (var k = 0u; k < 4u; k++) { let r = base + u32(clamp(i32(i) + i32(k) - 1, 0, i32(H) - 1)) * W + j; let A = cage[r].xyz; let B = cage[r + 1u].xyz; let D = cage[r + 2u].xyz;
    let p = A * a.x + B * a.y + D * a.z; o.p += p * w[k]; o.v += p * d[k]; o.u += (A * da.x + B * da.y + D * da.z) * w[k]; }
  return o;
}
fn ribEdge(base: u32, col: u32, cv: f32) -> P3 {
  let i = min(u32(cv), H - 2u); let f = cv - f32(i); let w = cr(f); let d = dcr(f); var o = P3(vec3f(0.0), vec3f(0.0), vec3f(0.0));
  for (var k = 0u; k < 4u; k++) { let p = cage[base + u32(clamp(i32(i) + i32(k) - 1, 0, i32(H) - 1)) * W + col].xyz; o.p += p * w[k]; o.v += p * d[k]; } return o;
}
fn smoothPatch(q: vec4u, cu: f32, cv: f32) -> P3 {
  let wrap = ((q.w >> 4u) & 1u) == 1u; let i = min(u32(cv), q.z - 2u); let j = select(min(u32(cu), q.y - 2u), u32(cu), wrap); let f = cv - f32(i); let g = cu - f32(j);
  let w = cr(f); let dw = dcr(f); let x = cr(g); let dx = dcr(g); var o = P3(vec3f(0.0), vec3f(0.0), vec3f(0.0));
  for (var k = 0u; k < 4u; k++) { let r = q.x + u32(clamp(i32(i) + i32(k) - 1, 0, i32(q.z) - 1)) * q.y;
    for (var m = 0u; m < 4u; m++) { let c = i32(j) + i32(m) - 1; let cc = select(u32(clamp(c, 0, i32(q.y) - 1)), u32(c + i32(q.y)) % q.y, wrap); let p = cage[r + cc].xyz; o.p += p * (w[k] * x[m]); o.u += p * (w[k] * dx[m]); o.v += p * (dw[k] * x[m]); } }
  return o;
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&fine)) { return; } let f = fine[id.x]; let q = patches[u32(f.a.z)]; let mode = q.w & 15u; var s: P3; var thick = 0.0;
  if (mode == 0u) { let t = (f.a.x - f.a.w * 2.0) * 0.5; s = skin(q.x, u32(f.a.w), t, f.a.y); thick = distance(s.p, skin(q.y, u32(f.a.w), t, f.a.y).p); }
  else if (mode == 1u) { let c = u32(f.a.x); let a = ribEdge(q.x, c, f.a.y); let b = ribEdge(q.y, c, f.a.y); s.p = mix(a.p, b.p, f.a.w); s.u = mix(a.v, b.v, f.a.w); s.v = b.p - a.p; thick = length(s.v); }
  else { s = smoothPatch(q, f.a.x, f.a.y); }
  var n = select(cross(s.v, s.u), cross(s.u, s.v), ((q.w >> 5u) & 1u) == 1u); let l = length(n); n = select(vec3f(0.0, 1.0, 0.0), n / max(l, 1e-12), l > 1e-10); let tl = length(s.u);
  let old = verts[id.x].p.xyz; verts[id.x] = Vtx(vec4f(s.p, thick), vec4f(n, 0.0), vec4f(select(vec3f(1.0, 0.0, 0.0), s.u / max(tl, 1e-9), tl > 1e-7), 0.0), vec4f(select(old, s.p, C.reset > 0.5), 0.0));
}`;

const OBJ = /* wgsl */ `
${TYPES}
@group(2) @binding(0) var<uniform> C: Canopy;
@group(2) @binding(1) var<storage, read> verts: array<Vtx>;
@group(2) @binding(2) var<storage, read> fine: array<Fine>;
@group(2) @binding(3) var<storage, read> segs: array<array<vec4f, ${SEG / 4}>>; // a, half width | b, sag | previous a, sag | previous b | colour, vibration
`;

const FABRIC = /* wgsl */ `
struct V { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) n: vec3f, @location(2) t: vec3f, @location(3) uv: vec4f, @location(4) @interpolate(flat) k: vec2f, @location(5) cur: vec4f, @location(6) prv: vec4f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let v = verts[i]; let f = fine[i]; let rel = C.origin + v.p.xyz; var o: V; o.pos = relToClip(rel); o.cur = relToClipNJ(rel); o.prv = prevRelToClip(C.prevOrigin + v.q.xyz); o.rel = curve(rel);
  o.n = v.n.xyz; o.t = v.t.xyz; o.uv = vec4f(f.a.x, f.b.y, select(f.a.y, f.a.w, f.b.z == ${K.RIB}.0), v.p.w); o.k = vec2f(f.b.z, f.a.w); return o;
}
const PANEL = 0.182; // metres of fabric per cage column
fn chordAt(cu: f32) -> f32 { return 2.62 * (1.0 - 0.26 * pow(abs(cu / 18.0 - 1.0), 2.6)); }
fn panelColour(cu: f32, bottom: bool) -> vec3f { let k = u32(clamp(cu * 0.25, 0.0, 8.0)); return select(C.top[k].rgb, C.bot[k].rgb, bottom); }
/** light that makes it through one layer of dyed ripstop */
fn through(alb: vec3f) -> vec3f { return 0.72 * pow(alb, vec3f(1.05)) + 0.003; }
fn line(d: f32, half: f32) -> f32 { let w = max(fwidth(d), 1e-5); return clamp((half - d) / w + 0.5, 0.0, 1.0) * clamp(half * 2.0 / w, 0.0, 1.0); }
fn emit(L: vec3f, n: vec3f, vel: vec2f) -> GBufOut { // radiance through 8-bit albedo x emissive scale
  var s = surfaceDefault(); let m = max(L.r, max(L.g, L.b)); let z = clamp(ceil(m * 255.0 / 64.0), 1.0, 255.0); s.albedo = max(L, vec3f(0.0)) / (z * 64.0 / 255.0); s.custom = vec3f(0.0, 0.0, z / 255.0); s.model = SM_EMISSIVE; s.normal = n; s.roughness = 0.6; s.velocity = vel; return packGBuffer(s);
}
/** Sun visibility for fabric. Mountains and clouds always, scenery only near the ground, people and other canopies with four taps: nylon scatters, so nothing sharper would survive. */
fn sunOn(rel: vec3f, n: vec3f, rot: f32) -> f32 {
  let w = rel + F.camPos; var v = terrainShade(w).x * cloudShadow(w); if (C.ground.w > 0.5) { v *= staticShadow(rel, n, rot); }
  for (var k = 0; k < 2; k++) { let q = F.dynShadowInfo[k]; let c = (F.dynShadow[k] * vec4f(rel + n * q.x * 1.8 + F.sunDir * q.x * 0.8, 1.0)).xyz;
    if (all(abs(c.xy) < vec2f(0.97)) && c.z > 0.0 && c.z < 1.0) { let uv = c.xy * vec2f(0.5, -0.5) + 0.5; let d = vec2f(cos(rot), sin(rot)) * (1.3 / 2048.0); let e = vec2f(-d.y, d.x) * 0.6;
      return v * 0.25 * (textureSampleCompareLevel(dynShadowTex, sShadow, uv + d, k, c.z) + textureSampleCompareLevel(dynShadowTex, sShadow, uv - d, k, c.z) + textureSampleCompareLevel(dynShadowTex, sShadow, uv + e, k, c.z) + textureSampleCompareLevel(dynShadowTex, sShadow, uv - e, k, c.z)); } }
  return v;
}
fn shadeFabric(i: V, front: bool) -> GBufOut {
  let kind = u32(i.k.x + 0.5); let V0 = -normalize(i.rel); let L = F.sunDir; let fl = uncurve(i.rel); let w = F.camPos + fl; let rot = blueNoise(i.pos.xy).x * TAU; let vel = velocityUV(i.cur, i.prv);
  var No = normalize(i.n); let T = normalize(i.t - No * dot(i.t, No)); let cu = i.uv.x; let c = i.uv.y; let H = i.uv.w; let crumple = C.info.x;
  let E0 = F.sunColor * sunTransmittance(max(w.y, 0.0), L.y); var alb = vec3f(0.5); var trans = 1.0; var ao = 1.0; var rough = 0.48;

  if (kind >= ${K.BAG}u) { // hardware: lit by the engine
    var s = surfaceDefault(); s.model = SM_CLOTH; s.normal = select(-No, No, front); s.velocity = vel; s.roughness = 0.75; s.custom = vec3f(0.12, 0.0, 0.0); let along = i.uv.z;
    if (kind == ${K.RISER}u) { s.albedo = C.pal[5].rgb; let m = along * 0.0883; let ribs = sin(m * TAU / 0.0032) * clamp(1.0 - fwidth(m) / 0.0016, 0.0, 1.0); s.albedo *= 1.0 + 0.25 * ribs; let st = step(0.93, along / 6.0) + step(along / 6.0, 0.07); s.albedo = mix(s.albedo, vec3f(0.5, 0.48, 0.42), 0.35 * clamp(st, 0.0, 1.0) * step(0.5, fract(m / 0.006))); s.normal = normalize(s.normal + cross(T, s.normal) * ribs * 0.18); }
    else if (kind == ${K.TOGGLE}u) { s.albedo = C.pal[6].rgb; }
    else if (kind == ${K.LINK}u) { s.albedo = vec3f(0.1); s.roughness = 0.6; }
    else { s.albedo = C.pal[8].rgb; s.roughness = 0.6; }
    return packGBuffer(s);
  }

  let B0 = cross(No, T); let chord = chordAt(cu); let xm = cu * PANEL; let cm = c * chord;
  // ---- the cloth itself: seams, tapes, ripstop, wrinkles
  var g = vec2f(0.0); let foot = max(length(fwidth(vec2f(xm, cm))), 1e-5); let fine1 = clamp(1.3 - foot * 26.0, 0.0, 1.0);
  if (kind <= ${K.BOT}u) {
    let bottom = kind == ${K.BOT}u; alb = panelColour(cu, bottom); let r = round(cu * 0.5); let dm = abs(cu * 0.5 - r) * 2.0 * PANEL; let loaded = (i32(r) & 1) == 0;
    let n2 = vnoise2d(vec2f(xm * 3.1 + 7.0, cm * 4.3)); g += n2.yz * (0.016 + 0.13 * crumple);
    if (fine1 > 0.0) { if (dm < 0.14) { g.y += vnoise2d(vec2f(cm * 31.0, dm * 7.0 + r * 13.7)).y * exp(-dm / 0.045) * (0.085 + 0.08 * crumple) * fine1; } g += vnoise2d(vec2f(xm * 9.0 + cm * 5.0, cm * 12.0 - xm * 4.0)).yz * (0.012 + 0.11 * crumple) * fine1; }
    if (bottom && loaded) { { let q = vec2f(dm, cm - select(select(0.79, 0.57, c < 0.68), select(0.33, 0.11, c < 0.22), c < 0.45) * chord); let d = length(q); let an = atan2(q.y, q.x + 1e-4); g += vec2f(-sin(an), cos(an)) * sin(an * 11.0) * 0.16 * exp(-d / 0.09) * smoothstep(0.0, 0.03, d) * fine1; // creases fan out from every line
        let tab = line(max(abs(q.x) - 0.004, abs(q.y) - 0.022), 0.008); alb = mix(alb, C.pal[1].rgb, tab); trans *= 1.0 - 0.75 * tab; } }
    let seam = line(dm, select(0.005, 0.0085, loaded)); trans *= 1.0 - 0.62 * seam; alb *= 1.0 - 0.25 * seam; ao *= mix(0.72, 1.0, smoothstep(0.0, 0.05, dm));
    let hem = max(line(cm, 0.011), line(chord - cm, 0.008)); alb = mix(alb, C.pal[1].rgb, hem); trans *= 1.0 - 0.7 * hem;
    let span = line(abs(cm - 0.57 * chord), 0.004); trans *= 1.0 - 0.3 * span * f32(bottom);
  } else if (kind == ${K.STAB}u) { alb = C.pal[2].rgb; let hem = line(2.0 - i.uv.z, 0.05); alb = mix(alb, C.pal[1].rgb, hem); trans *= 1.0 - 0.6 * hem; }
  else if (kind == ${K.SLIDER}u) { alb = C.pal[3].rgb; let e = min(min(cu, 6.0 - cu), min(i.uv.z, 6.0 - i.uv.z)) * 0.095; let tape = max(line(e, 0.014), line(abs(cu - 3.0) * 0.095, 0.009)); alb = mix(alb, C.pal[1].rgb, tape); trans *= 1.0 - 0.7 * tape; g += vnoise2d(vec2f(cu, i.uv.z) * 1.9).yz * 0.12;
    let k = length(vec2f(min(cu, 6.0 - cu), min(i.uv.z, 6.0 - i.uv.z)) * 0.095 - vec2f(0.022)); if (k < 0.017) { alb = vec3f(0.45, 0.44, 0.42); trans = 0.0; rough = 0.25; if (k < 0.009) { alb = vec3f(0.02); } } }
  else if (kind == ${K.CHUTE}u) { alb = C.pal[4].rgb; if (i.uv.z > 3.15) { alb = vec3f(0.5); } let sm = line(abs(fract(cu / 3.0 + 0.5) - 0.5) * 0.3, 0.006); trans *= 1.0 - 0.6 * sm; }
  let grid = max(1.0 - smoothstep(0.05, 0.12, abs(fract(xm / 0.0052) - 0.5)), 1.0 - smoothstep(0.05, 0.12, abs(fract(cm / 0.0052) - 0.5))) * clamp(1.4 - foot / 0.0024, 0.0, 1.0); trans *= 1.0 - 0.22 * grid; alb *= 1.0 - 0.07 * grid;
  let G = g / max(1.0, length(g) * 1.6); let Ns = No; let ngl = dot(Ns, L); No = normalize(No - T * G.x - B0 * G.y);
  // wrinkles modulate the light, the smooth shape decides which side it is on
  let nlo = select(min(dot(No, L), 0.0), max(dot(No, L), 0.0), ngl > 0.0); let Tc = through(alb) * trans; let N = select(-No, No, front); let nv = clamp(dot(N, V0), 0.02, 1.0); let off = 0.03;

  var Eo = vec3f(0.0); var Ei = vec3f(0.0); var vis = 0.0; var hot = vec3f(0.0); let fwd = pow(clamp(dot(-V0, L), 0.0, 1.0), 14.0);
  if (kind == ${K.RIB}u) {
    // inside the cell: ribs stand in the glow of the skins around them
    let U = normalize(cross(No, T)); let k = abs(dot(U, L)); vis = sunOn(fl + L * (H / max(k, 0.15) + 0.1), L, rot); let up = panelColour(cu + 0.4, dot(L, vec3f(0.0, 1.0, 0.0)) < 0.0); let open = exp(-c * 9.0);
    let glow = E0 * vis * (through(up) * (0.35 + 0.5 * k) + open * 0.35 * abs(dot(No, L))) + PI * shIrradiance(vec3f(0.0, 1.0, 0.0)) * (through(up) * 0.7 + open * 0.5);
    let tape = max(line(i.uv.z * H, 0.01), line((1.0 - i.uv.z) * H, 0.01)); return emit((alb * C.pal[0].rgb * 2.0 * (1.0 - 0.3 * tape)) * glow / PI, N, vel);
  }
  let cell = kind <= ${K.BOT}u; let amb = PI * shIrradiance(No) * ao;
  if (ngl > 0.0) { vis = sunOn(fl + Ns * 0.05 + L * 0.05, Ns, rot); Eo = E0 * nlo * vis; }
  Eo += amb;
  if (cell) {
    let other = panelColour(cu, kind == ${K.TOP}u); let same = through(other);
    Ei = PI * shIrradiance(-No) * (same * 0.95 + 0.02 + 0.3 * exp(-c * 14.0));
    if (ngl < 0.0) {
      let s = min(H / max(-ngl, 0.1), 1.6); let cu2 = cu + dot(L, T) * s / PANEL; let c2 = c + dot(L, B0) * s / chord * select(-1.0, 1.0, kind == ${K.TOP}u) * -1.0;
      vis = sunOn(fl + L * (s + 0.12), L, rot); var tint = through(panelColour(cu2, kind == ${K.TOP}u)); tint = mix(tint, vec3f(0.9), smoothstep(-0.005, -0.05, c2)); // straight in through the nose
      if (cu2 < 0.0 || cu2 > 36.0) { tint = through(C.pal[0].rgb); }
      let a = cu * 0.5; let b = cu2 * 0.5; let sp = abs(b - a) + 1e-4; let near = select(a - floor(a), ceil(a) - a, b > a) / sp; // where along the ray the first rib stands
      let crease = clamp(1.0 + 2.6 * dot(G, vec2f(dot(L, T), dot(L, B0))) / max(-ngl, 0.35), 0.45, 1.7); let band = 1.0 - 0.6 * smoothstep(1.06, 0.62, near) * smoothstep(0.0, 0.02, sp); let far = pow(0.6, max(sp - 1.0, 0.0));
      Ei += E0 * vis * (tint * -nlo * mix(1.0, band * far, C.info.y) * crease * 0.9 + same * 0.12); hot = E0 * vis * tint * fwd * 0.5 * mix(1.0, band, C.info.y);
    } else { Ei += E0 * nlo * vis * Tc * 0.35; }
  } else {
    Ei = PI * shIrradiance(-No) * 0.9; if (ngl < 0.0) { vis = sunOn(fl - Ns * off, -No, rot); Ei += E0 * -nlo * vis; hot = E0 * vis * fwd * 0.6; }
  }
  var Lo = select(alb * Ei + Tc * Eo, alb * Eo + Tc * Ei, front) / PI;
  if ((ngl < 0.0) == front) { Lo += Tc * hot / PI; }
  // silicone-coated nylon has a soft sheen
  let ra = specularAA(N, rough + 0.12 * crumple); let nl = dot(N, L); let R = reflect(-V0, N); let so = select(0.25, 1.0, front || !cell) * ao;
  if (nl > 0.0 && (front || !cell)) { Lo += E0 * vis * specGGX(N, V0, L, ra, vec3f(0.034)) * mix(1.0, 0.3, pow(1.0 - nv, 2.0)); }
  Lo += envSpecular(R, ra) * envBRDF(vec3f(0.045), ra, nv) * so;
  return emit(Lo, N, vel);
}
@fragment fn fs(i: V, @builtin(front_facing) front: bool) -> GBufOut { return shadeFabric(i, front); }
/** ribs with crossports */
@fragment fn fsRib(i: V, @builtin(front_facing) front: bool) -> GBufOut {
  let c = i.uv.y; let h = i.uv.z; let end = i.uv.x < 0.5 || i.uv.x > 35.5;
  if (u32(i.k.x + 0.5) == ${K.RIB}u && !end) { let x = array<f32, 4>(0.21, 0.33, 0.45, 0.57); for (var k = 0; k < 4; k++) { let d = vec2f((c - x[k]) * 2.5, (h - 0.52) * i.uv.w) / vec2f(0.075, 0.06) ; if (dot(d, d) < 1.0) { discard; } } }
  if (u32(i.k.x + 0.5) == ${K.CHUTE}u && i.uv.z > 3.15) { let m = fract(vec2f(i.uv.x, i.uv.z) * 14.0); let holes = min(m.x, m.y) > 0.28; let far = (fwidth(i.uv.z) * 14.0) > 0.5; let haze = (blueNoise(i.pos.xy).y) < 0.5; if (select(holes, haze, far)) { discard; } } // marquisette
  return shadeFabric(i, front);
}`;

const RIBBON = /* wgsl */ `
const LS = 10u; // sections per line
fn twisted(p: vec3f, M: vec4f, U: vec4f, P: vec4f) -> vec3f {
  if (abs(M.w) < 0.01) { return p; } let r = p - M.xyz; let h = dot(r, U.xyz); let x = r - U.xyz * h; let a = M.w * (1.0 - smoothstep(U.w, P.x, h));
  let pin = 1.0 - 0.94 * smoothstep(1.3, 3.8, abs(M.w)) * smoothstep(U.w, U.w + 0.35, h) * (1.0 - smoothstep(P.x - 1.6, P.x, h)); return M.xyz + U.xyz * h + (x * cos(a) + cross(U.xyz, x) * sin(a)) * pin;
}
fn onLine(a: vec3f, b: vec3f, sag: f32, vib: f32, t: f32, time: f32, id: u32) -> vec3f {
  var p = mix(a, b, t) + C.sag.xyz * (4.0 * sag * t * (1.0 - t)); let d = normalize(b - a + 1e-5); let s = normalize(cross(d, vec3f(0.31, 0.2, 0.93))); let ph = f32(id) * 2.399;
  p += (s * sin(time * (83.0 + f32(id % 7u) * 9.0) + ph) + cross(d, s) * sin(time * (71.0 + f32(id % 5u) * 8.0) + ph * 1.7)) * vib * sin(PI * t) * (0.6 + 0.4 * sin(PI * 3.0 * t + ph)); return p;
}
fn grounded(p: vec3f) -> vec3f { return vec3f(p.x, max(p.y, C.ground.z + C.ground.x * p.x + C.ground.y * p.z + 0.012), p.z); }
fn cur(id: u32, t: f32) -> vec3f { let s = segs[id]; return grounded(twisted(onLine(s[0].xyz, s[1].xyz, s[1].w, s[4].w, t, C.info.w, id), C.twM, C.twU, C.twP)); }
fn old(id: u32, t: f32) -> vec3f { let s = segs[id]; return grounded(twisted(onLine(s[2].xyz, s[3].xyz, s[2].w, s[4].w, t, C.info.w - C.dtSeg, id), C.ptwM, C.ptwU, C.ptwP)); }
fn corner(vi: u32) -> vec2f { let q = vi / 6u; let c = array<vec2u, 6>(vec2u(0u, 0u), vec2u(1u, 0u), vec2u(0u, 1u), vec2u(1u, 0u), vec2u(1u, 1u), vec2u(0u, 1u))[vi % 6u]; return vec2f(f32(q + c.x) / f32(LS), f32(c.y) * 2.0 - 1.0); }
`;
const LINES = RIBBON + /* wgsl */ `
struct R { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) x: f32, @location(2) side: vec3f, @location(3) @interpolate(flat) col: vec4f, @location(4) cur: vec4f, @location(5) prv: vec4f, @location(6) m: f32, @location(7) @interpolate(flat) h: f32 };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) id: u32) -> R {
  let c = corner(vi); let s = segs[id]; let p = cur(id, c.x); let e = 0.04; let tan = cur(id, min(c.x + e, 1.0)) - cur(id, max(c.x - e, 0.0)); let rel = C.origin + p;
  var side = cross(tan, rel); let l = length(side); side = select(vec3f(0.0), side / max(l, 1e-9), l > 1e-9); let px = max(dot(rel, F.camFwd), 0.05) * 2.0 * F.tanHalfFovY * F.invRenderSize.y; let hw = max(s[0].w, px * 0.5); let wide = hw + px * 0.5; // half a pixel of skirt for the analytic edge
  var o: R; let r = rel + side * c.y * wide; o.pos = relToClip(r); o.cur = relToClipNJ(r); o.prv = prevRelToClip(C.prevOrigin + old(id, c.x) + side * c.y * wide); o.rel = curve(r); o.x = c.y * wide / hw; o.h = hw / px; o.side = side; o.col = vec4f(s[4].rgb, clamp(1.4 * s[0].w / hw, 0.24, 1.0)); o.m = c.x * length(s[1].xyz - s[0].xyz); return o;
}
struct LineOut { @location(0) c: vec4f, @location(1) v: vec4f };
@fragment fn fs(i: R) -> LineOut {
  let V = -normalize(i.rel); let nx = clamp(i.x, -1.0, 1.0); var s = surfaceDefault(); s.normal = normalize(i.side * nx * 0.9 + V * sqrt(max(1.0 - nx * nx * 0.81, 0.05))); s.model = SM_CLOTH; s.custom = vec3f(0.2, 0.3, 0.0); s.roughness = 0.6;
  let br = sin((i.m / 0.004 + i.x) * PI) * clamp(1.0 - fwidth(i.m) / 0.002, 0.0, 1.0); s.albedo = i.col.rgb * (1.0 + 0.18 * br);
  let edge = clamp((i.h - abs(i.x) * i.h) + 0.5, 0.0, 1.0); let a = edge * i.col.w; let ap = aerial(i.pos.xy * F.invRenderSize, length(i.rel)); let lit = shadeSurface(s, i.rel, ign(i.pos.xy) * TAU, 1.0, 1.0);
  return LineOut(vec4f((lit * ap.trans + ap.scatter) * a, a), vec4f(velocityUV(i.cur, i.prv), 0.0, smoothstep(0.02, 0.2, a)));
}`;

export const FABRIC_CODE = LIGHT_WGSL.replaceAll('@group(1)', '@group(3)') + OBJ + FABRIC;
export const LINES_CODE = OBJ + LINES;
/** One texel in four stays open: nylon lets about a quarter of the light through. */
export const FABRIC_SHADOW = OBJ + /* wgsl */ `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return relToShadow(C.origin + verts[i].p.xyz); }
@fragment fn fs(@builtin(position) p: vec4f) { let q = vec2u(p.xy); if (((q.x + q.y * 2u) & 3u) == 0u) { discard; } }`;
export const LINES_SHADOW = OBJ + RIBBON + /* wgsl */ `
struct R { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) c: f32 };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) id: u32) -> R { let c = corner(vi); let p = cur(id, c.x); let tan = cur(id, min(c.x + 0.04, 1.0)) - cur(id, max(c.x - 0.04, 0.0)); let hw = max(segs[id][0].w, S.info.x * 0.55); return R(relToShadow(C.origin + p + normalize(cross(tan, F.sunDir) + 1e-7) * c.y * hw), segs[id][0].w / hw); }
@fragment fn fs(i: R) { let q = vec2u(i.pos.xy); if (i.c < (f32((q.x * 5u + q.y * 3u) & 7u) + 0.5) / 8.0) { discard; } }`;
export const LINE_VERTS = 60;

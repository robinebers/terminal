// Stone pyramids. Far and middle distance: an eroded hull per face whose courses are solved and box-filtered analytically in the fragment
// shader, so 200 parallel steps melt into the right mean instead of moiré. Close by: every stone is a bevelled block made in the vertex shader.
import type { Engine, ShadowView } from '../../engine/engine.ts';
import { buffer, group, layout } from '../../engine/gpu.ts';
import { v3, type V3 } from '../../engine/math.ts';
import { loadGz } from '../../engine/textures.ts';

interface Pyr { name: string; c: [number, number]; y: number; half: number; cot: number; h: number; az: number; first: number; n: number; seed: number }
interface Head { gu: number; gv: number; courses: number; pyramids: Pyr[] }
/** blocks replace the hull inside this distance (metres); they cross-fade over the last fifth */
const BLOCKS = 135;

const COMMON = /* wgsl */ `
struct PyrU { camA: vec4f, camB: vec4f, k: vec4f };  // camera x,z coarse + fine, camB.w altitude; k: block radius, grid columns, grid rows
struct Pyr { c: vec4f, s: vec4f, t: vec4u };         // centre x, z, base altitude, half side | cotangent of the slope, height, cos, sin of the azimuth | first course, courses, seed, grid start
@group(2) @binding(0) var<uniform> C: PyrU;
@group(2) @binding(1) var<storage, read> pyr: array<Pyr>;
@group(2) @binding(2) var<storage, read> course: array<f32>;
@group(2) @binding(3) var<storage, read> grid: array<f32>;
@group(2) @binding(4) var noiseTex: texture_2d<f32>; // four independent tiling noises, 32 features across, mean 0.5
/** outward normal of a face in x,z; 0 north, 1 east, 2 south, 3 west */
fn faceN(P: Pyr, f: u32) -> vec2f { let n = array<vec2f, 4>(vec2f(0.0, -1.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(-1.0, 0.0))[f]; return vec2f(n.x * P.s.z - n.y * P.s.w, n.x * P.s.w + n.y * P.s.z); }
fn faceT(n: vec2f) -> vec2f { return vec2f(n.y, -n.x); } // to the right as seen from outside
fn cell(P: Pyr, f: u32, i: u32, j: u32) -> f32 { let w = u32(C.k.y) + 1u; return grid[P.t.w + (f * (u32(C.k.z) + 1u) + min(j, u32(C.k.z))) * w + min(i, u32(C.k.y))]; }
fn off(g: f32) -> f32 { return g - 64.0 * floor(g / 64.0) - 16.0; }
/** inward offset (x) and material (y) at u = -1 … 1 across the face and height y */
fn surfaceAt(P: Pyr, f: u32, u: f32, y: f32) -> vec2f {
  let a = clamp(u * 0.5 + 0.5, 0.0, 1.0) * C.k.y; let b = clamp(y / P.s.y, 0.0, 1.0) * C.k.z; let i = u32(a); let j = u32(b); let s = fract(a); let t = fract(b); let g00 = cell(P, f, i, j); let g10 = cell(P, f, i + 1u, j); let g01 = cell(P, f, i, j + 1u); let g11 = cell(P, f, i + 1u, j + 1u);
  let near = select(select(g00, g10, s > 0.5), select(g01, g11, s > 0.5), t > 0.5); return vec2f(mix(mix(off(g00), off(g10), s), mix(off(g01), off(g11), s), t), floor(near / 64.0));
}
/** light lost in hollows: how far a grid point lies behind its surroundings, seven metres around */
fn hollow(P: Pyr, f: u32, i: u32, j: u32, hw: f32) -> f32 { let di = clamp(u32(7.0 / max(hw, 1.0) * C.k.y * 0.5), 1u, 12u); let dj = u32(clamp(6.0 / P.s.y * C.k.z, 1.0, 12.0)); let e = off(cell(P, f, i, j)); let m = off(cell(P, f, select(0u, i - di, i > di), j)) + off(cell(P, f, i + di, j)) + off(cell(P, f, i, select(0u, j - dj, j > dj))) + off(cell(P, f, i, j + dj)); return 1.0 - clamp((e - m * 0.25 - 0.1) * 0.17, 0.0, 0.62); }
fn placeP(P: Pyr, l: vec3f) -> vec3f { return vec3f((P.c.x - C.camA.x) - C.camB.x + l.x, P.c.z + l.y - C.camB.w, (P.c.y - C.camA.y) - C.camB.y + l.z); }
struct Hull { l: vec3f, cap: f32, n: vec2f, cav: f32 };
/** corner of a hull quad; one extra row closes the top */
fn hull(vi: u32, ii: u32) -> Hull {
  let P = pyr[ii >> 6u]; let f = (ii >> 4u) & 3u; let st = 1u << (ii & 15u); let nu = u32(C.k.y) / st; let q = vi / 6u; let c = array<vec2u, 6>(vec2u(0u, 0u), vec2u(1u, 0u), vec2u(1u, 1u), vec2u(0u, 0u), vec2u(1u, 1u), vec2u(0u, 1u))[vi % 6u]; let i = (q % nu + c.x) * st; let j0 = (q / nu + c.y) * st; let j = min(j0, u32(C.k.z)); let cap = j0 > u32(C.k.z);
  let n = faceN(P, f); let t = faceT(n); let y = f32(j) / C.k.z * P.s.y; let hw = P.c.w - y * P.s.x; var e = off(cell(P, f, i, j)); let u = f32(i) / C.k.y * 2.0 - 1.0; var ec = off(cell(P, f, select(0u, u32(C.k.y), u > 0.0), j)); let q0 = n * hw + t * u * hw; let dc = length(placeP(P, vec3f(q0.x, y, q0.y))); let sink = 1.05 * smoothstep(C.k.x, C.k.x * 0.82, dc) * step(cell(P, f, i, j), 63.9); e += sink; ec += sink; /* near the camera the blocks stand in front of it */ var o = n * (hw - e) + t * u * (hw - ec); if (cap) { o = vec2f(0.0); }
  return Hull(vec3f(o.x, select(y, -1.5, j == 0u && !cap), o.y), select(0.0, 1.0, cap), n, hollow(P, f, i, j, hw));
}
// ---- masonry: every course has its own stone width, every stone its own ends, setback and height
fn hb(a: i32, b: i32, s: u32) -> vec3f { return vec3f(pcg3(vec3u(bitcast<u32>(a), bitcast<u32>(b), s))) / 4294967295.0; }
fn stoneW(k: i32, h: f32, s: u32) -> f32 { return h * (1.65 + 0.95 * hb(k, 3, s).x) + 0.3; }
fn stoneEdge(i: i32, k: i32, w: f32, s: u32) -> f32 { return (f32(i) + (hb(i, k, s + 1u).x - 0.5) * 0.52) * w; }
struct Stone { i: i32, a: f32, b: f32, inset: f32, h: vec3f };
fn stoneOf(i: i32, k: i32, w: f32, s: u32) -> Stone { let h = hb(i, k, s + 2u); let gone = step(0.972, h.y); return Stone(i, stoneEdge(i, k, w, s), stoneEdge(i + 1, k, w, s), h.x * h.x * h.x * 0.15 + gone * 0.55, h); }
fn stoneAt(u: f32, k: i32, w: f32, s: u32) -> Stone { var i = i32(floor(u / w)); if (u < stoneEdge(i, k, w, s)) { i -= 1; } else if (u >= stoneEdge(i + 1, k, w, s)) { i += 1; } return stoneOf(i, k, w, s); }
`;

const SHADOW = COMMON + /* wgsl */ `
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f { let h = hull(vi, ii); return relToShadow(placeP(pyr[ii >> 6u], h.l)); }`;

const MATERIAL = /* wgsl */ `
/** weathered nummulitic limestone; q = metres along and up the face, id = stone hash */
fn tn(q: vec2f) -> vec4f { return textureSample(noiseTex, sRepeat, q * 0.03125) * 2.0 - 1.0; }
fn stoneColour(q: vec2f, y: f32, fw: f32, seed: f32, H: f32) -> vec3f {
  let o = seed * vec2f(0.37, 0.71); let big = tn(q * 0.035 + o * 9.0); let mid = tn(q * vec2f(0.21, 0.31) + o); let fine = tn(q * 2.3 + 3.0); let bands = tn(vec2f(q.x * 0.012 + seed, q.y * 0.36)).x; // groups of courses weather alike
  let dark = big.x * 0.62 + big.y * 0.3 + mid.y * 0.34 + bands * 0.4; var c = mix(vec3f(0.445, 0.378, 0.302), vec3f(0.278, 0.218, 0.164), clamp(0.3 + dark, 0.0, 1.0) * 0.72); c = mix(c, vec3f(0.515, 0.456, 0.378), clamp(mid.x * 0.95 - 0.12 - bands * 0.3, 0.0, 1.0) * 0.62); return c * (1.0 + 0.16 * fine.x) * mix(0.9, 1.0, smoothstep(0.0, 9.0, y));
}
/** brightness of single stones, then of groups of 2, 4 and 8, each fading before it falls below the pixel */
fn mottle(u: f32, k: i32, h: f32, du: f32, fy: f32, s: u32) -> f32 { var m = 0.0; var wd = h * 1.9; var kk = k; var hh = h; var a = 0.2; for (var l = 0u; l < 4u; l++) { let f = 1.0 - smoothstep(0.35, 0.95, max(du / wd, fy / hh)); if (f > 0.0) { m += (hb(i32(floor(u / wd + 0.37 * f32(kk % 5))), kk, s + 200u + l).x - 0.5) * a * f; } wd *= 2.2; hh *= 2.0; kk = kk / 2; a *= 0.86; } return 1.0 + m * 1.35; }
fn granite(q: vec2f, fw: f32) -> vec3f { let k = 1.0 - smoothstep(0.02, 0.08, fw); return mix(vec3f(0.2, 0.166, 0.148), vec3f(0.142, 0.124, 0.11), clamp(0.5 + tn(q * 0.23).x * 0.9, 0.0, 1.0)) * (1.0 + 0.18 * tn(q * 0.7).y + 0.35 * k * tn(q * 28.0).z); }
fn noSun(n: vec3f) -> vec3f { return normalize(n - F.sunDir * (dot(n, F.sunDir) + 0.04)); }
fn rough3(n: vec3f, t: vec3f, b: vec3f, q: vec2f, amp: f32, fw: f32) -> vec3f { let a = tn(q * 1.7).zw * 0.2 + tn(q * 5.9).wz * 0.15; return normalize(n - (t * a.x + b * a.y) * amp); }
`;

const HULL = COMMON + MATERIAL + /* wgsl */ `
struct V { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) cap: vec2f, @location(2) @interpolate(flat) id: u32 };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> V { let h = hull(vi, ii); let r = placeP(pyr[ii >> 6u], h.l); var o: V; o.pos = relToClip(r); o.rel = curve(r); o.cap = vec2f(h.cap, h.cav); o.id = ii; return o; }
fn courseOf(P: Pyr, y: f32) -> i32 { let n = i32(P.t.y); var lo = 0; var hi = n; for (var s = 0; s < 8; s++) { let m = (lo + hi) >> 1u; if (course[i32(P.t.x) + m] <= y) { lo = m; } else { hi = m; } } return clamp(lo, 0, n - 1); }
/** integral of "this height shows a tread" from the ground to y when each course shows its tread over the first fraction f; k0 = a course near y */
fn treads(P: Pyr, y: f32, f: f32, k0: i32) -> f32 { let n = i32(P.t.y) - 1; let c = i32(P.t.x); var k = k0; for (var s = 0; s < 4; s++) { if (k > 0 && course[c + k] > y) { k -= 1; } else if (k < n && course[c + k + 1] <= y) { k += 1; } else { break; } } let a = course[c + k]; return f * a + min(max(y - a, 0.0), f * (course[c + k + 1] - a)); }
fn share(P: Pyr, y: f32, fy: f32, f: f32, k: i32, h: f32) -> f32 { if (fy > 2.6 * h) { return f; } return clamp((treads(P, y + fy * 0.5, f, k) - treads(P, y - fy * 0.5, f, k)) / fy, 0.0, 1.0); }
@fragment fn fs(i: V) -> GBufOut {
  let P = pyr[i.id >> 6u]; let r = uncurve(i.rel); let dist = length(r);
  let w = r + F.camPos; let f = (i.id >> 4u) & 3u; let n2 = faceN(P, f); let t2 = faceT(n2); let N = vec3f(n2.x, 0.0, n2.y); let T = vec3f(t2.x, 0.0, t2.y); let up = vec3f(0.0, 1.0, 0.0); let p = vec2f((w.x - P.c.x), (w.z - P.c.y)); let y = w.y - P.c.z; let u = dot(p, t2); let V = r / dist; let sl = normalize(vec2f(1.0, P.s.x)); let S = N * sl.x + up * sl.y; let seed = P.t.z;
  let fy = max(length(vec2f(dpdx(w.y), dpdy(w.y))), 1e-4); let du = abs(dpdx(u)) + abs(dpdy(u)); let fw = max(fy, 0.7 * du); let hw = max(P.c.w - y * P.s.x, 1.0); let mg = cell(P, f, u32(clamp(u / hw * 0.5 + 0.5, 0.0, 1.0) * C.k.y + 0.5), u32(clamp(y / P.s.y, 0.0, 1.0) * C.k.z + 0.5)); let m = vec2f(0.0, floor(mg / 64.0)); let cav = i.cap.y; var s = surfaceDefault(); s.custom = vec3f(0.3, 0.0, 0.0); s.velocity = velocityUV(relToClipNJ(r), prevRelToClip(r + F.camDelta));
  if (i.cap.x > 0.02 || y > P.s.y - 0.05) { s.albedo = stoneColour(p, y, fw, f32(seed), P.s.y) * 1.08; s.normal = rough3(up, vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), p, 0.8, fw); s.roughness = 0.92; return packGBuffer(s); }
  let k = courseOf(P, clamp(y, 0.0, P.s.y - 0.01)); let y0 = course[i32(P.t.x) + k]; let y1 = course[i32(P.t.x) + k + 1]; let h = y1 - y0; let q = vec2f(u, y); let warm = stoneColour(q, y, fw, f32(seed + f), P.s.y) * mottle(u, k, h, du, fy, seed + f) * (1.0 + (hb(k, 9, seed + f).x - 0.5) * 0.26 * (1.0 - smoothstep(0.5, 1.6, fy / h)));
  if (m.y > 0.5) { // casing (1) or granite (2): dressed planes with fine joints
    let g = m.y > 1.5; let wd = h * select(1.6, 2.1, g) + 0.3; let st = stoneAt(u, k, wd, seed + 31u); let ju = min(u - st.a, st.b - u); let jy = min(y - y0, y1 - y); let jw = 0.012 + fw * 0.5; let near = 1.0 - smoothstep(0.12, 0.45, fw); let joint = max(1.0 - smoothstep(0.0, jw, ju), 1.0 - smoothstep(0.0, jw, jy)) * near; let pit = smoothstep(0.25, 0.75, tn(q * 2.3 + 5.0).y * 0.6 + tn(q * 0.45).z * 0.6) * (1.0 - smoothstep(0.3, 1.2, fw));
    let blk = 1.0 + (st.h.z - 0.5) * 0.2 * (1.0 - smoothstep(0.4, 1.6, fw)); let pat = tn(q * vec2f(0.05, 0.028) + 9.0).x * 0.6 + tn(q * vec2f(0.13, 0.08)).y * 0.3; s.albedo = select(mix(vec3f(0.52, 0.458, 0.378), vec3f(0.335, 0.272, 0.212), clamp(0.45 + pat * 1.25, 0.0, 1.0)) * blk, granite(q, fw) * blk, g); s.albedo *= 1.0 - 0.5 * joint - 0.22 * pit;
    let bs = select(0.0, 0.35 * near, g); let nb = vec2f((u - (st.a + st.b) * 0.5) / wd, (y - (y0 + y1) * 0.5) / h) * bs; s.normal = rough3(normalize(S + T * nb.x + up * nb.y), T, up, q, 0.25 + 0.5 * pit, fw); s.roughness = select(0.56 + 0.22 * pit, 0.62, g); s.custom.x = 0.45; s.ao = (1.0 - 0.3 * joint) * cav; return packGBuffer(s);
  }
  // ---- the stair seen from here. In face height, each course shows its tread over the first fraction ft and its riser above
  let dx = -dot(V, N); let dy = V.y; var ft = 0.0; if (dy < 0.0) { let q1 = -dy * P.s.x / max(dx, 1e-4); ft = select(q1 / (1.0 + q1), 1.0, dx <= 0.0); }
  let cov = select(share(P, y, fy, ft, k, h), 0.0, ft <= 0.0); let dusty = warm * vec3f(1.1, 1.09, 1.05); let riserA = warm * 0.93;
  let ne = up * cov + N * (1.0 - cov); let ln = length(ne); let foot = share(P, y, fy, 0.17, k, h); let bed = (1.0 - 0.5 * foot * (1.0 - cov)) * mix(1.0, 1.06, cov); /* shadow line in the bed joint under every riser */ var alb = mix(riserA, dusty, cov) * ln * bed; var nrm = ne / ln; var ao = mix(0.8, 0.88, cov); // a mix of two lit planes: |n| goes into the albedo so that n.l stays exact
  let det = 1.0 - smoothstep(0.24, 0.62, fw / max(h, 0.4));
  if (det > 0.0) {
    let wd = stoneW(k, h, seed + f); let tr = select(1e6, (y1 - y) * P.s.x / max(dx, 1e-4), dx > 1e-4); var hit = vec3f(u, y, 0.0); let ub = u + dot(V, T) * tr; var st = stoneAt(ub, k, wd, seed + f); let tq = tr + st.inset / max(dx, 1e-4); var yh = y + dy * tq; var uh = u + dot(V, T) * tq; var a2: vec3f; var n: vec3f; var o = 1.0;
    if (yh < y0) { // tread: top of the course below, sand and chips toward the wall
      let tt = (y - y0) / max(-dy, 1e-4); uh = u + dot(V, T) * tt; let back = clamp((tr - tt) * dx / (h * P.s.x + 0.2), 0.0, 1.0); let wb = stoneW(k - 1, h, seed + f); let sb = stoneAt(uh, k - 1, wb, seed + f); let j = 1.0 - smoothstep(0.0, 0.03 + du * 0.5, min(uh - sb.a, sb.b - uh)); let deep = back; let qq = vec2f(uh, y0 + back * 0.8); a2 = stoneColour(qq * 1.3, y, fw, f32(seed), P.s.y) * (1.04 + (sb.h.z - 0.5) * 0.22) * (1.0 - 0.35 * j); a2 = mix(a2, vec3f(0.47, 0.41, 0.315), smoothstep(0.35, 0.0, deep) * smoothstep(-0.1, 0.5, tn(vec2f(uh * 0.6, f32(k) * 3.7)).x) * 0.8); n = rough3(up, T, -N, vec2f(uh, back + f32(k)), 0.85, fw); o = 0.6 + 0.4 * smoothstep(0.0, 0.5, deep);
    } else {
      st = stoneAt(uh, k, wd, seed + f); let eu = min(uh - st.a, st.b - uh); let ey = min(yh - y0, y1 - yh); let ed = min(eu, ey); let chip = 0.05 + 0.1 * hb(st.i, k, 77u).x + 0.05 * tn(vec2f(uh, yh) * 4.0).x; let j = 1.0 - smoothstep(0.0, 0.025 + du * 0.5, eu); let qq = vec2f(uh, yh); a2 = warm * (0.97 + (st.h.z - 0.5) * 0.3) * mix(vec3f(1.0), vec3f(1.12, 1.1, 1.05), smoothstep(0.93, 0.98, st.h.x)); a2 *= 1.0 - 0.55 * j;
      let bev = (1.0 - smoothstep(0.0, chip, ed)) * 0.8; let bn = select(up * sign(yh - (y0 + y1) * 0.5), T * sign(uh - (st.a + st.b) * 0.5), eu < ey); n = rough3(normalize(N + bn * bev), T, up, qq, 1.0, fw); o = (0.68 + 0.32 * smoothstep(0.0, 0.45, yh - y0)) * (1.0 - 0.35 * clamp(st.inset * 1.4, 0.0, 1.0));
      let ln2 = dot(F.sunDir, N); let lt = dot(F.sunDir, T); if (ln2 > 0.02) { let side = select(st.i - 1, st.i + 1, lt > 0.0); let nb = stoneOf(side, k, wd, seed + f); let reach = (st.inset - nb.inset) * abs(lt) / ln2; let du2 = select(uh - st.a, st.b - uh, lt > 0.0); if (du2 < reach) { n = noSun(n); } } // a stone that stands proud shades its neighbour
    }
    alb = mix(alb, a2, det); nrm = normalize(mix(nrm, n, det)); ao = mix(ao, o, det);
  }
  s.albedo = alb * mix(1.0, cav, 0.45); s.normal = nrm; s.ao = ao * cav; s.roughness = 0.93; return packGBuffer(s);
}`;

const BLOCK = COMMON + MATERIAL + /* wgsl */ `
struct V { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) n: vec3f, @location(2) q: vec4f, @location(3) @interpolate(flat) id: vec3u }; // q: along, up, depth, course height
// bevelled box without back and floor: front, top, two ends and the three visible bevels
const FACES = array<vec4u, 8>(vec4u(0u, 1u, 2u, 3u), vec4u(4u, 5u, 6u, 7u), vec4u(8u, 0u, 3u, 9u), vec4u(1u, 10u, 11u, 2u), vec4u(3u, 2u, 5u, 4u), vec4u(9u, 3u, 4u, 12u), vec4u(2u, 11u, 13u, 5u), vec4u(14u, 15u, 1u, 0u));
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> V {
  let P = pyr[ii >> 21u]; let f = (ii >> 19u) & 3u; let k = i32((ii >> 10u) & 511u); let i = i32(ii & 1023u) - 512; let y0 = course[i32(P.t.x) + k]; let y1 = course[i32(P.t.x) + k + 1]; let h = y1 - y0; let s = P.t.z + f; let st = stoneOf(i, k, stoneW(k, h, s), s);
  let hw = P.c.w - y1 * P.s.x; let um = (st.a + st.b) * 0.5; let e = surfaceAt(P, f, um / max(hw, 1.0), y1); let n2 = faceN(P, f); let t2 = faceT(n2); let ec = off(cell(P, f, select(0u, u32(C.k.y), um > 0.0), u32(y1 / P.s.y * C.k.z))); let lim = hw - ec; let a = max(st.a, -lim) + 0.007; let b = min(st.b, lim) - 0.007; var o: V;
  if (b - a < 0.15 || e.y > 0.5) { o.pos = vec4f(0.0, 0.0, -1.0, 1.0); return o; }
  let c = min(0.03 + 0.1 * st.h.y * st.h.z, min(b - a, h) * 0.3); let cx = c * 0.42; let H = h * (1.0 - 0.07 * st.h.z * step(0.7, st.h.y)); let d = 1.1 + h * P.s.x; let fr = -st.inset - (hb(i, k, 91u).x - 0.5) * 0.06; let q = FACES[(vi / 6u) % 8u][array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u)[vi % 6u]];
  var l: vec3f; switch (q) { // along, up, out
    case 0u: { l = vec3f(a + cx, 0.0, fr); } case 1u: { l = vec3f(b - cx, 0.0, fr); } case 2u: { l = vec3f(b - cx, H - c, fr); } case 3u: { l = vec3f(a + cx, H - c, fr); } case 4u: { l = vec3f(a + cx, H, fr - c); } case 5u: { l = vec3f(b - cx, H, fr - c); } case 6u: { l = vec3f(b - cx, H, fr - d); } case 7u: { l = vec3f(a + cx, H, fr - d); }
    case 8u: { l = vec3f(a, 0.0, fr - c); } case 9u: { l = vec3f(a, H - c, fr - c); } case 10u: { l = vec3f(b, 0.0, fr - c); } case 11u: { l = vec3f(b, H - c, fr - c); } case 12u: { l = vec3f(a, H - c, fr - d); } case 13u: { l = vec3f(b, H - c, fr - d); } case 14u: { l = vec3f(a + cx, -0.2, fr); } default: { l = vec3f(b - cx, -0.2, fr); } }
  let jit = (hb(i * 16 + i32(q), k, 5u) - 0.5) * c * 0.9; l += vec3f(jit.x, jit.y * 0.7, jit.z); let T = vec3f(t2.x, 0.0, t2.y); let N = vec3f(n2.x, 0.0, n2.y); let fn_ = array<vec3f, 8>(N, vec3f(0.0, 1.0, 0.0), normalize(N - T), normalize(N + T), normalize(N + vec3f(0.0, 1.0, 0.0)), normalize(vec3f(0.0, 0.6, 0.0) - T), normalize(vec3f(0.0, 0.6, 0.0) + T), N)[(vi / 6u) % 8u];
  let wl = N * (hw - e.x + l.z) + T * l.x + vec3f(0.0, y0 + l.y, 0.0); let r = placeP(P, wl); o.pos = relToClip(r); o.rel = curve(r); o.n = fn_; o.q = vec4f(l.x, y0 + l.y, l.z - fr, h); o.id = vec3u(ii, u32(st.h.z * 65535.0), u32(st.h.x * 65535.0)); return o;
}
@fragment fn fs(i: V) -> GBufOut {
  let r = uncurve(i.rel); let dist = length(r); if (ign(i.pos.xy) >= smoothstep(C.k.x, C.k.x * 0.8, dist)) { discard; }
  let P = pyr[i.id.x >> 21u]; let f = (i.id.x >> 19u) & 3u; let k = i32((i.id.x >> 10u) & 511u); let y0 = course[i32(P.t.x) + k]; let n = normalize(i.n); let fw = max(length(dpdx(r)), length(dpdy(r))); let hz = f32(i.id.y) / 65535.0; let hx = f32(i.id.z) / 65535.0; var s = surfaceDefault(); let q = select(vec2f(i.q.x, i.q.y), vec2f(i.q.x, i.q.z * 1.3 + f32(k) * 2.7), n.y > 0.8);
  let A = normalize(cross(vec3f(0.0, 1.0, 0.0), select(n, vec3f(n.x, 0.0, n.z), abs(n.y) < 0.9) + vec3f(1e-4, 0.0, 0.0))); let B = cross(n, A); s.albedo = stoneColour(q, i.q.y, fw, f32(P.t.z + f), P.s.y) * (0.95 + (hz - 0.5) * 0.42); let brk = smoothstep(0.93, 0.98, hx); s.albedo *= mix(vec3f(1.0), vec3f(1.14, 1.12, 1.06), brk); let bevel = step(0.05, abs(n.y)) * step(abs(n.y), 0.9); s.albedo *= 1.0 + 0.08 * bevel;
  let pits = smoothstep(0.4, 0.9, tn(q * 7.0).x * 0.7 + tn(q * 17.0).y * 0.4) * (1.0 - smoothstep(0.02, 0.09, fw)); s.albedo *= 1.0 - 0.3 * pits; if (n.y > 0.8) { let back = clamp(-i.q.z / (i.q.w * P.s.x + 0.2), 0.0, 1.2); s.albedo = mix(s.albedo * 1.05, vec3f(0.47, 0.41, 0.315), smoothstep(0.45, 1.0, back) * smoothstep(-0.1, 0.5, tn(vec2f(i.q.x * 0.6, f32(k) * 3.7)).x) * 0.85); s.ao = 1.0 - 0.4 * smoothstep(0.5, 1.0, back); } else { s.ao = 0.66 + 0.34 * smoothstep(0.0, 0.45, i.q.y - y0); }
  s.normal = rough3(n, A, B, q, 1.1, fw); s.roughness = 0.93; s.custom = vec3f(0.3, 0.0, 0.0); s.velocity = velocityUV(relToClipNJ(r), prevRelToClip(r + F.camDelta)); return packGBuffer(s);
}`;

export class Pyramids {
  private head!: Head; private course!: Float32Array; private grid!: Float32Array; private p: Record<string, GPURenderPipeline> = {}; private g!: GPUBindGroup; private ubo!: GPUBuffer; private lists: [first: number, count: number][] = []; private hulls: { inst: number; verts: number }[] = []; stats = { blocks: 0, tris: 0 };

  static async load(e: Engine, url: string): Promise<Pyramids | null> {
    const h = await fetch(url, { method: 'HEAD' }).catch(() => null); if (!h?.ok) return null; const p = new Pyramids(); const b = await loadGz(url); const dv = new DataView(b); const n = dv.getUint32(4, true); p.head = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 8, n))); let o = 8 + n; p.course = new Float32Array(b, o, p.head.courses); o += p.head.courses * 4; p.grid = new Float32Array(b, o); await p.init(e); return p;
  }
  private async init(e: Engine) {
    const { gpu } = e, S = GPUBufferUsage.STORAGE, H = this.head; const L = layout(gpu, 'pyramids', [{ uniform: 'vf' }, { storage: 'vf' }, { storage: 'vf' }, { storage: 'vf' }, { tex: 'f' }]); this.ubo = buffer(gpu, 'pyr u', 48, GPUBufferUsage.UNIFORM); const cells = 4 * (H.gv + 1) * (H.gu + 1); const d = new ArrayBuffer(H.pyramids.length * 48), f = new Float32Array(d), u = new Uint32Array(d);
    H.pyramids.forEach((q, i) => { f.set([...q.c, q.y, q.half, q.cot, q.h, Math.cos(q.az), Math.sin(q.az)], i * 12); u.set([q.first, q.n, q.seed, i * cells], i * 12 + 8); }); this.g = group(gpu, 'pyramids', L, [this.ubo, buffer(gpu, 'pyr', d, S), buffer(gpu, 'pyr courses', this.course.slice(), S), buffer(gpu, 'pyr grid', this.grid.slice(), S), this.noise(e)]);
    [this.p.hull, this.p.block, this.p.sh] = await Promise.all([e.gbufferPipeline({ label: 'pyramid hull', code: HULL, layouts: [L] }), e.gbufferPipeline({ label: 'pyramid blocks', code: BLOCK, layouts: [L] }), e.shadowPipeline({ label: 'pyramid shadow', code: SHADOW, layouts: [L], cull: 'none' })]);
  }
  /** 256² tiling value noise, four channels, with mips: replaces per-pixel hashing and filters itself */
  private noise(e: Engine): GPUTexture {
    const N = 256, C = 32, S = N / C; let seed = 7; const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296); const g = Array.from({ length: 4 }, () => Float32Array.from({ length: C * C }, rnd)); let px = new Float32Array(N * N * 4); const f = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const i = Math.floor(x / S), j = Math.floor(y / S), u = f((x % S) / S), v = f((y % S) / S), i1 = (i + 1) % C, j1 = (j + 1) % C; for (let c = 0; c < 4; c++) { const q = g[c]; px[(y * N + x) * 4 + c] = (q[j * C + i] * (1 - u) + q[j * C + i1] * u) * (1 - v) + (q[j1 * C + i] * (1 - u) + q[j1 * C + i1] * u) * v; } }
    const mips = 9; const t = e.gpu.device.createTexture({ label: 'stone noise', size: [N, N], format: 'rgba8unorm', mipLevelCount: mips, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    for (let m = 0, n = N; m < mips; m++, n >>= 1) { e.gpu.queue.writeTexture({ texture: t, mipLevel: m }, Uint8Array.from(px, (v) => Math.round(v * 255)), { bytesPerRow: n * 4 }, [n, n]); if (n === 1) break; const h = n >> 1, q = new Float32Array(h * h * 4); for (let y = 0; y < h; y++) for (let x = 0; x < h; x++) for (let c = 0; c < 4; c++) q[(y * h + x) * 4 + c] = (px[(y * 2 * n + x * 2) * 4 + c] + px[(y * 2 * n + x * 2 + 1) * 4 + c] + px[((y * 2 + 1) * n + x * 2) * 4 + c] + px[((y * 2 + 1) * n + x * 2 + 1) * 4 + c]) / 4; px = q; }
    return t;
  }
  /** face normal and right-hand tangent, as in the shader */
  private frame(q: Pyr, f: number) { const [a, b] = [[0, -1], [1, 0], [0, 1], [-1, 0]][f], c = Math.cos(q.az), s = Math.sin(q.az); const n = [a * c - b * s, a * s + b * c]; return { n, t: [n[1], -n[0]] }; }
  private inst(pi: number, f: number, lod: number) { return (pi << 6) | (f << 4) | lod; }
  private verts(lod: number) { const H = this.head; return (H.gu >> lod) * ((H.gv >> lod) + 1) * 6; }

  update(e: Engine) {
    const c = e.camera.pos, H = this.head; const ax = Math.round(c[0] / 64) * 64, az = Math.round(c[2] / 64) * 64; e.gpu.queue.writeBuffer(this.ubo, 0, new Float32Array([ax, az, 0, 0, c[0] - ax, c[2] - az, 0, c[1], BLOCKS, H.gu, H.gv, 0])); this.lists.length = this.hulls.length = 0; this.stats = { blocks: 0, tris: 0 };
    H.pyramids.forEach((q, pi) => {
      const px = c[0] - q.c[0], pz = c[2] - q.c[1], py = c[1] - q.y; const d = Math.hypot(Math.max(Math.abs(px) - q.half, 0), Math.max(Math.abs(pz) - q.half, 0), Math.max(py - q.h, 0)); const lod = d < 420 ? 0 : d < 1700 ? 1 : 2;
      for (let f = 0; f < 4; f++) {
        const { n, t } = this.frame(q, f); const out = px * n[0] + pz * n[1] - (q.half - py * q.cot); if (out < -6) continue; const v = this.verts(lod); this.hulls.push({ inst: this.inst(pi, f, lod), verts: v }); this.stats.tris += v / 3;
        const pd = out / Math.hypot(1, q.cot); if (pd > BLOCKS) continue; const cu = px * t[0] + pz * t[1]; // distance to the face plane, then a disc on it, one run of stones per course
        for (let k = 0; k < q.n; k++) {
          const y = this.course[q.first + k + 1], hw = q.half - y * q.cot; const dn = px * n[0] + pz * n[1] - hw, dy = py - y; const left = BLOCKS * BLOCKS - dn * dn - dy * dy; if (left <= 0) continue; const h = y - this.course[q.first + k], r = Math.sqrt(left), w = this.stoneW(k, h, q.seed + f); const a = Math.max(-511, Math.floor(Math.max(cu - r, -hw) / w) - 1), b = Math.min(511, Math.ceil(Math.min(cu + r, hw) / w) + 1); if (b < a) continue;
          this.lists.push([(pi * 2 ** 21 + f * 2 ** 19 + k * 1024 + a + 512) >>> 0, b - a + 1]); this.stats.blocks += b - a + 1;
        }
      }
    }); this.stats.tris += this.stats.blocks * 16;
  }
  /** hb(k, 3, s).x of the shader */
  private stoneW(k: number, h: number, s: number) { const m = Math.imul; let x = (m(k, 1664525) + 1013904223) >>> 0, y = (m(3, 1664525) + 1013904223) >>> 0, z = (m(s, 1664525) + 1013904223) >>> 0; x = (x + m(y, z)) >>> 0; y = (y + m(z, x)) >>> 0; z = (z + m(x, y)) >>> 0; x ^= x >>> 16; y ^= y >>> 16; z ^= z >>> 16; x = (x + m(y >>> 0, z >>> 0)) >>> 0; return h * (1.65 + (0.95 * x) / 4294967295) + 0.3; }

  gbuffer(p: GPURenderPassEncoder) {
    p.setBindGroup(2, this.g); p.setPipeline(this.p.hull); for (const h of this.hulls) p.draw(h.verts, 1, 0, h.inst); if (!this.lists.length) return; p.setPipeline(this.p.block); for (const [a, n] of this.lists) p.draw(48, n, 0, a);
  }
  shadow(e: Engine, p: GPURenderPassEncoder, v: ShadowView) {
    p.setBindGroup(2, this.g); p.setPipeline(this.p.sh); const z = e.sunDir, x = v3.norm(v3.cross([0, 1, 0], z)), y = v3.cross(z, x); const lod = v.texel < 0.7 ? 0 : 1;
    this.head.pyramids.forEach((q, pi) => { const m: V3 = [q.c[0] - v.center[0], q.y + q.h / 2 - v.center[1], q.c[1] - v.center[2]], R = Math.hypot(q.half * 1.42, q.h / 2); if (Math.abs(v3.dot(m, x)) > v.radius + R || Math.abs(v3.dot(m, y)) > v.radius + R) return; for (let f = 0; f < 4; f++) p.draw(this.verts(lod), 1, 0, this.inst(pi, f, lod)); });
  }
  /** altitude of the stone surface at a point, -Infinity beside the pyramids */
  at(x: number, z: number): number {
    const H = this.head; let top = -Infinity; const row = H.gu + 1;
    H.pyramids.forEach((q, pi) => {
      const px = x - q.c[0], pz = z - q.c[1]; if (Math.hypot(px, pz) > q.half * 1.5) return; let best = Infinity, f = 0, bu = 0; for (let k = 0; k < 4; k++) { const { n, t } = this.frame(q, k); const d = q.half - (px * n[0] + pz * n[1]); if (d < best) { best = d; f = k; bu = px * t[0] + pz * t[1]; } } if (best < 0) return;
      let y = Math.min(q.h, best / q.cot); for (let i = 0; i < 3; i++) { const hw = Math.max(q.half - y * q.cot, 0.5); const a = Math.round(Math.max(0, Math.min(1, bu / hw / 2 + 0.5)) * H.gu), b = Math.round((y / q.h) * H.gv); const g = this.grid[(pi * 4 + f) * (H.gv + 1) * row + b * row + a]; y = Math.max(0, Math.min(q.h, (best - ((g % 64) - 16)) / q.cot)); } if (y > 0.2) top = Math.max(top, q.y + y);
    }); return top;
  }
}

// WGSL of the city: vertex pulling for walls and roofs, one façade material for everything (extruded walls and landmark meshes).

export const COMMON = /* wgsl */ `
struct CityU { camA: vec4f, camB: vec4f, lod: vec4f }; // camera x,z split coarse + fine (exact at 20 km), camB.w: camera altitude, lod: low-rise fade start, end, unused, debug
struct Bld { o: vec4f, k: u32, wall: u32, glass: u32, m: u32 }; // o: x, z, base altitude, façade height | style, flags, seed | floors, roof, ground offset, parapet
struct Wall { a: u32, b: u32, y: u32, id: u32, u: u32, n: u32 };
struct RoofV { xz: u32, yn: u32, id: u32 };
@group(2) @binding(0) var<uniform> C: CityU;
@group(2) @binding(1) var<storage, read> blds: array<Bld>;
@group(2) @binding(2) var<storage, read> walls: array<Wall>;
@group(2) @binding(3) var<storage, read> roofs: array<RoofV>;
@group(2) @binding(4) var<storage, read> styles: array<vec4f>;
@group(2) @binding(5) var sandA: texture_2d<f32>;
@group(2) @binding(6) var sandN: texture_2d<f32>;
fn s16(v: u32) -> vec2f { let i = bitcast<i32>(v); return vec2f(f32((i << 16u) >> 16u), f32(i >> 16u)); }
fn u16x2(v: u32) -> vec2f { return vec2f(f32(v & 65535u), f32(v >> 16u)); }
/** record-local point -> camera relative (flat) */
fn place(B: Bld, l: vec3f) -> vec3f { return vec3f((B.o.x - C.camA.x) - C.camB.x + l.x, B.o.z + l.y - C.camB.w, (B.o.y - C.camA.y) - C.camB.y + l.z); }
/** low buildings sink into the ground at the end of their draw range instead of popping */
fn sink(B: Bld, y: f32) -> f32 { if ((B.o.w > 25.0 && (B.k & 1024u) == 0u) || (B.k & 512u) != 0u) { return y; } let d = length(vec3f(B.o.xy - C.camA.xy - C.camB.xy, B.o.z - C.camB.w)); /* the same distance the chunks are culled by */ return y * smoothstep(C.lod.y, C.lod.x, d); }
struct WV { l: vec3f, n: vec3f, uv: vec2f, run: f32, id: u32, ty: u32 };
fn wallVertex(vi: u32) -> WV {
  let w = walls[vi >> 2u]; let c = vi & 3u; let r = c == 1u || c == 2u; let t = c >= 2u; let xz = s16(select(w.a, w.b, r)) * 0.02; let yy = u16x2(w.y) * 0.02; let wt = w.id >> 20u; let y = select(yy.x, yy.y, t && !(wt == 3u && !r) && !(wt == 4u && r)); let e = s16(w.b) - s16(w.a);
  let na = u16x2(w.n) * (TAU / 65536.0); let a = select(na.x, na.y, r); let uu = u16x2(w.u) * 0.04; return WV(vec3f(xz.x, y, xz.y), vec3f(cos(a), 0.0, sin(a)), vec2f(uu.x + select(0.0, length(e) * 0.02, r), y), uu.y, w.id & 0xfffffu, w.id >> 20u);
}
`;

export const SHADOW = COMMON + /* wgsl */ `
@vertex fn vsWall(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f { let w = wallVertex(vi); let B = blds[w.id]; return relToShadow(place(B, vec3f(w.l.x, sink(B, w.l.y), w.l.z))); } // shadows shrink with the houses that cast them
@vertex fn vsRoof(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f { let r = roofs[vi]; let xz = s16(r.xz) * 0.02; let B = blds[r.id & 0xfffffu]; return relToShadow(place(B, vec3f(xz.x, sink(B, f32(r.yn & 65535u) * 0.02), xz.y))); }
@vertex fn vsMesh(@location(0) p: vec3f, @location(3) id: u32) -> @builtin(position) vec4f { return relToShadow(place(blds[id & 0xfffffu], p)); }
`;

export const MAIN = COMMON + /* wgsl */ `
struct V { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) n: vec3f, @location(2) uv: vec2f, @location(3) @interpolate(flat) id: u32, @location(4) @interpolate(flat) run: f32 }; // id: building | type << 20
fn emit(rel: vec3f, n: vec3f, uv: vec2f, id: u32, run: f32) -> V { var o: V; o.pos = relToClip(rel); o.rel = curve(rel); o.n = n; o.uv = uv; o.id = id; o.run = run; return o; }
@vertex fn vsWall(@builtin(vertex_index) vi: u32) -> V { let w = wallVertex(vi); let B = blds[w.id]; var l = w.l; l.y = sink(B, l.y); return emit(place(B, l), w.n, w.uv, w.id | (w.ty << 20u), w.run); }
@vertex fn vsRoof(@builtin(vertex_index) vi: u32) -> V {
  let r = roofs[vi]; let B = blds[r.id & 0xfffffu]; let xz = s16(r.xz) * 0.02; let q = bitcast<i32>(r.yn); let nx = f32((q << 8u) >> 24u) / 127.0; let nz = f32(q >> 24u) / 127.0; let fl = r.id >> 20u; let ny = sqrt(max(1.0 - nx * nx - nz * nz, 0.0)) * select(1.0, -1.0, (fl & 8u) != 0u);
  let y = f32(r.yn & 65535u) * 0.02; return emit(place(B, vec3f(xz.x, sink(B, y), xz.y)), vec3f(nx, ny, nz), xz, r.id, y);
}
@vertex fn vsMesh(@location(0) p: vec3f, @location(1) n: vec2f, @location(2) uv: vec2f, @location(3) id: u32) -> V { let ao = select(1.0, f32((id >> 20u) & 255u) / 255.0, (id >> 20u) != 0u); return emit(place(blds[id & 0xfffffu], p), octDecode(n) * (0.25 + 0.75 * ao), uv * (65535.0 * 0.04), id & 0xfffffu, 0.0); }

struct Sty { wall: vec3f, wallR: f32, glass: vec3f, glassR: f32, bay: f32, floorH: f32, mx: f32, sill: f32, head: f32, recess: f32, balc: f32, balP: f32, balM: f32, rail: f32, nx: f32, ny: f32, mull: f32, mullL: f32, spand: f32, slab: f32, accent: vec3f, accN: f32, gnd: f32, gndH: f32, mech: f32, arch: f32, pil: f32, pilN: f32, curt: f32, dirt: f32, kind: f32, jit: f32, tilt: f32, lit: f32, surf: f32, trim: f32, pal: f32, shut: f32, baseH: f32, flower: f32, door: f32, plank: f32 };
fn sty(i: u32) -> Sty { let o = i * 12u; let a = styles[o]; let b = styles[o + 1u]; let c = styles[o + 2u]; let d = styles[o + 3u]; let e = styles[o + 4u]; let f = styles[o + 5u]; let g = styles[o + 6u]; let h = styles[o + 7u]; let j = styles[o + 8u]; let k = styles[o + 9u]; let l = styles[o + 10u]; let m = styles[o + 11u];
  return Sty(a.rgb, a.w, b.rgb, b.w, c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w, e.x, e.y, e.z, e.w, f.x, f.y, f.z, f.w, g.rgb, g.w, h.x, h.y, h.z, h.w, j.x, j.y, j.z, j.w, k.x, k.y, k.z, k.w, l.x, l.y, l.z, l.w, m.x, m.y, m.z, m.w); }
fn h31(a: f32, b: f32, s: u32) -> vec3f { return vec3f(pcg3(vec3u(bitcast<vec2u>(vec2i(i32(a), i32(b))), s))) / 4294967295.0; }
/** integral of a periodic pulse (1 inside [a,b] of every period p), used as an exact box filter: detail melts into its mean, never into moiré */
fn pint(x: f32, a: f32, b: f32, p: f32) -> f32 { let k = floor(x / p); return k * (b - a) + clamp(x - k * p - a, 0.0, b - a); }
fn pulse(x: f32, a: f32, b: f32, p: f32, w: f32) -> f32 { if (b <= a) { return 0.0; } let f = max(w, 1e-3); return clamp((pint(x + f * 0.5, a, b, p) - pint(x - f * 0.5, a, b, p)) / f, 0.0, 1.0); }

/** Glass as metal/rough data: F0 tint and the diffuse colour seen behind the pane. */
fn glassMat(s: ptr<function, Surface>, f0: vec3f, behind: vec3f, rough: f32) { let a = luma(f0); let b = luma(behind); (*s).metallic = a / max(a + b, 1e-3); (*s).albedo = f0 + behind; (*s).roughness = rough; }
/** What stands across the street, as seen in a pane: an endless hashed skyline 130 m away. 1 = open sky. */
fn streetSky(w: vec3f, R: vec3f, soft: f32) -> f32 {
  let l = max(length(R.xz), 0.05); let p = w.xz + R.xz / l * 130.0; let c = floor(p / 46.0); let h = hash22(c); let f = abs(fract(p / 46.0) - 0.5); let top = select(8.0, 25.0 + h.y * 120.0, h.x < 0.42) ; let y = w.y + R.y / l * 130.0;
  let inside = 1.0 - smoothstep(0.36, 0.40 + soft * 0.1, max(f.x, f.y)); return 1.0 - inside * smoothstep(4.0 + soft * 30.0, -4.0 - soft * 30.0, y - top);
}
fn shadowed(n: vec3f) -> vec3f { return normalize(n - F.sunDir * (dot(n, F.sunDir) + 0.04)); } // no sun on this texel: the deferred pass sees n.l < 0

/** paint of window frames, shutters and doors */
fn paint(pal: f32, h: vec3f) -> vec3f {
  if (pal < 1.5) { let a = array<vec3f, 5>(vec3f(0.035, 0.13, 0.36), vec3f(0.03, 0.2, 0.12), vec3f(0.2, 0.05, 0.03), vec3f(0.05, 0.26, 0.33), vec3f(0.11, 0.055, 0.028)); return a[u32(h.x * 4.99)] * (0.8 + 0.4 * h.y); }
  if (pal < 4.5) { let a = array<vec3f, 5>(vec3f(0.03, 0.105, 0.045), vec3f(0.27, 0.025, 0.02), vec3f(0.035, 0.13, 0.05), vec3f(0.1, 0.045, 0.02), vec3f(0.06, 0.03, 0.018)); return a[u32(h.x * 4.99)] * (0.8 + 0.4 * h.y); }
  return select(vec3f(0.42, 0.4, 0.36), vec3f(0.03, 0.028, 0.026), pal < 5.5);
}
struct Skin { a: vec3f, n: vec2f };
/** rubble, ashlar, timber beams, boards: per-piece colour, joints and relief, melting into the plain colour with distance */
fn skin(surf: f32, size: f32, base: vec3f, p: vec2f, duv: vec2f, seed: u32) -> Skin {
  if (surf < 0.5) { let g = vnoise(p * 3.1) * 0.04 + vnoise(p * 11.0) * 0.03 * (1.0 - smoothstep(0.03, 0.1, duv.x)); return Skin(base * (1.0 + g), vec2f(0.0)); }
  if (surf > 6.5) { let k1 = 1.0 - smoothstep(0.06, 0.3, max(duv.x, duv.y)); let st = vnoise(vec2f(p.x * 0.25, p.y * 1.7)) * 0.5 + vnoise(p * vec2f(0.6, 1.1) + 7.0) * 0.5; let pock = smoothstep(0.45, 0.95, vnoise(p * 3.7) * 0.6 + vnoise(p * 9.1) * 0.5) * k1; let g = vnoise2d(p * 2.6).yz * 0.1 * k1; return Skin(base * (1.0 + 0.2 * st) * (1.0 - 0.28 * pock) * mix(vec3f(1.0), vec3f(1.05, 0.96, 0.86), 0.5 + 0.5 * st), -g); }
  if (surf > 5.5) { let fy = 1.0 - smoothstep(0.25, 1.2, duv.y); let wob = p.y + vnoise(p * vec2f(0.12, 0.3)) * 0.35; let b = vnoise(vec2f(wob * 1.15, 3.0)) * 0.6 + vnoise(vec2f(wob * 2.9, 9.0)) * 0.45 * fy; let pit = smoothstep(0.2, 0.8, vnoise(p * vec2f(1.6, 3.1)) * 0.6 + vnoise(p * 5.0) * 0.4) * (1.0 - smoothstep(0.1, 0.5, max(duv.x, duv.y))); let g = vnoise2d(p * vec2f(0.7, 2.6)).yz * 0.06 * fy; return Skin(base * (1.0 + 0.3 * b) * (1.0 - 0.16 * pit) * mix(vec3f(1.0), vec3f(1.06, 0.97, 0.86), 0.5 + 0.5 * b), -g); }
  let m = max(duv.x, duv.y); let k = 1.0 - smoothstep(0.22, 0.6, m / size); let wide = vnoise(p * vec2f(0.5, 0.9) + f32(seed & 63u)); var a = base * (1.0 + 0.16 * wide); if (k <= 0.0) { return Skin(a * 0.93, vec2f(0.0)); }
  if (surf > 4.5) { let row = floor(p.y / size); let q = vec2f(p.x / (size * 2.9) + 0.5 * (row % 2.0), row); let h = h31(floor(q.x), row, seed); let e = min(fract(q.x) * size * 2.9, fract(p.y / size) * size); return Skin(mix(a, a * (0.78 + 0.5 * h.x) * mix(1.55, 1.0, smoothstep(0.006, 0.016 + m * 0.6, e)), k), vec2f(0.0)); }
  if (surf < 1.5 || surf > 3.5) {
    let rough = select(0.25, 1.0, surf < 1.5); let q = p + vec2f(vnoise(p * 2.3), vnoise(p.yx * 2.9 + 7.0)) * 0.035 * rough; let row = floor(q.y / size); let hr = h31(row, 1.0, seed); let w = size * (1.5 + 1.3 * hr.x); let x = q.x / w + hr.y * 9.0; let c = floor(x); let split = 0.35 + 0.3 * h31(c, row, seed + 3u).x; let fx = x - c; let left = fx < split; let hx = h31(c * 2.0 + select(1.0, 0.0, left), row, seed + 9u); let sx = select((fx - split) / (1.0 - split), fx / split, left); let sw = w * select(1.0 - split, split, left); let fy = q.y / size - row;
    let ed = min(min(sx, 1.0 - sx) * sw, min(fy, 1.0 - fy) * size); let j = 1.0 - smoothstep(0.004, 0.016 + m * 0.7, ed); let white = smoothstep(0.32, 0.5, luma(base)); let vary = mix(0.62, 0.16, white) * mix(0.42, 1.0, rough) * select(1.0, 0.4, size > 0.45); let tone = 1.0 + (hx.x - 0.5) * 2.0 * vary; let hue = vec3f(1.0) + (hx.y - 0.5) * vary * vec3f(0.35, 0.0, -0.35);
    let jc = select(mix(vec3f(0.42), vec3f(0.72), white), vec3f(1.7), surf > 3.5 && white < 0.5); return Skin(mix(a, a * tone * hue * (1.0 + 0.12 * vnoise(p * 23.0)) * mix(vec3f(1.0), jc, j), k), select(vec2f(sx - 0.5, fy - 0.5) * mix(0.25, 0.75, rough), sign(vec2f(sx - 0.5, fy - 0.5)) * smoothstep(vec2f(0.36), vec2f(0.5), abs(vec2f(sx - 0.5, fy - 0.5))) * 0.3 + vnoise2d(p * 2.4).yz * 0.09, size > 0.45) * k * (1.0 - white * 0.4)); // big blocks are flat with worn edges, small rubble is round
  }
  let q = select(p, p.yx, surf > 2.5); let row = floor(q.y / size); let fy = q.y / size - row; let h = h31(row, floor((q.x + 3.7 * h31(row, 2.0, seed).x) / 4.6), seed); let grain = vnoise(vec2f(q.x * 1.6, q.y * 46.0)) * 0.5 + vnoise(vec2f(q.x * 5.0, q.y * 110.0)) * 0.3; let gap = 1.0 - smoothstep(0.0, 0.05 + m / size * 0.6, min(fy, 1.0 - fy));
  a *= (0.72 + 0.56 * h.x) * (vec3f(1.0) + (h.y - 0.5) * vec3f(0.12, 0.0, -0.2)) * (1.0 + 0.3 * grain * (1.0 - smoothstep(0.02, 0.08, m))); a *= 1.0 - 0.62 * gap; let nn = vec2f(0.0, (fy - 0.5) * 0.5) * k; return Skin(mix(base * (1.0 + 0.16 * wide) * 0.9, a, k), select(nn, nn.yx, surf > 2.5));
}
fn petals(p: vec2f, w: f32) -> vec3f { let h = hash22(p * 14.0); let k = 1.0 - smoothstep(0.03, 0.12, w); let bloom = step(0.56, h.x); return mix(vec3f(0.2, 0.05, 0.035), mix(vec3f(0.035, 0.075, 0.018), mix(vec3f(0.5, 0.02, 0.02), vec3f(0.55, 0.09, 0.16), step(0.7, h.y)), bloom), k); }
/** one filter window over a period, shared by every element on that axis. The period doubles (1, 2, 4 … storeys or bays) as long as it would span fewer than
 *  about two pixels: contrast stays, the mean stays, no moiré. The step between groups is dithered and resolved by the temporal filter. */
struct Win { k: f32, a: f32, b: f32, w: f32, p: f32, g: f32 };
fn win(x: f32, p: f32, w: f32, dith: f32) -> Win { let l = max(log2(max(w, 1e-4) / (0.44 * p)), 0.0); let fl = floor(l); let g = exp2(fl + select(0.0, 1.0, smoothstep(0.55, 0.95, l - fl) > dith)); let q = p * g; let h = max(w * 0.3, 1e-3); let x0 = (x - h) / q; let x1 = (x + h) / q; return Win(floor(x1) - floor(x0), fract(x0), fract(x1), 2.0 * h / q, p, g); }
/** covered share of [a,b] metres within the period */
fn iv(W: Win, a: f32, b: f32) -> f32 { let s = a / W.p; let d = max(b / W.p - s, 0.0); return clamp((W.k * d + clamp(W.b - s, 0.0, d) - clamp(W.a - s, 0.0, d)) / W.w, 0.0, 1.0); }
fn span(u: f32, a: f32, b: f32, w: f32) -> f32 { return clamp((min(u + w * 0.5, b) - max(u - w * 0.5, a)) / max(w, 1e-3), 0.0, 1.0); }
/** the big order of a tower front, one scheme per tower, snapped to its bays: x = full-height glass strip, y = pier */
fn order(u: f32, run: f32, bays: f32, bw: f32, H: f32, z: vec3f, w: f32) -> vec2f {
  if (run < 13.0 || H < 42.0) { return vec2f(0.0); } let t = u32(z.x * 5.99); let b = floor(bays * 0.5); var st = 0.0; var pr = max(span(u, 0.0, 0.85, w), span(u, run - 0.85, run, w)); let c = bays * 0.5;
  switch (t) {
    case 0u: { let h = max(round(bays * 0.11), 0.5); st = span(u, (c - h) * bw, (c + h) * bw, w); }
    case 1u: { let a = round(bays * 0.17); let e = max(a + 1.0, round(bays * 0.31)); st = max(span(u, a * bw, e * bw, w), span(u, (bays - e) * bw, (bays - a) * bw, w)); }
    case 2u: { let h = max(round(bays * 0.2), 0.5); st = span(u, (c - h) * bw, (c + h) * bw, w); pr = max(pr, max(span(u, (c - h) * bw - 0.6, (c - h) * bw, w), span(u, (c + h) * bw, (c + h) * bw + 0.6, w))); }
    case 3u: { let n = 2.0 + floor(z.y * 2.0); pr = max(pr, pulse(u, 0.0, 0.75, n * bw, w)); }
    case 4u: { let e = max(1.0, round(bays * 0.15)); st = max(span(u, 0.0, e * bw, w), span(u, (bays - e) * bw, run, w)); pr = 0.0; }
    default: {} }
  return vec2f(st, pr);
}
/** a tower front beyond a few hundred metres: every element as filtered coverage, glass that mirrors the bright sky, balconies as dark slots under pale slabs */
fn towerFar(S: Sty, N: vec3f, wall: vec3f, f0: vec3f, u: f32, v: f32, H: f32, run: f32, bw: f32, bays: f32, fh: f32, mN: f32, duv: vec2f, seed: u32, z: vec3f, sky: f32, gh: f32, dith: f32) -> Surface {
  var s = surfaceDefault(); let wx = duv.x * 0.6; let zo = order(u, run, bays, bw, H, z, wx); let cw = S.mx < 0.01; let Y = win(v, fh, duv.y, dith); let X = win(u, bw, duv.x, dith); let pw = 1.0 - zo.y;
  let c0 = max(X.g, Y.g); let k0 = floor(v / (fh * c0)); let q = h31(floor(u / (bw * c0)), k0, seed); let row = h31(k0, 5.0, seed + 3u);
  var g = 0.0; if (cw) { g = iv(Y, max(S.slab, 0.42 + 0.3 * S.spand), fh) * (1.0 - 0.7 * iv(X, 0.0, 0.17)); } else { g = iv(X, S.mx, bw - S.mx) * iv(Y, max(S.sill, S.slab), fh - S.head); } if (zo.x > 0.0) { g = mix(g, iv(Y, 0.45, fh) * (1.0 - 0.45 * iv(X, 0.0, 0.2)), zo.x); }
  var sl = 0.0; var rail = 0.0; if (S.balP > 0.5) { var bal = 1.0 - 0.8 * iv(X, 0.0, 0.15); if (S.balP > 1.5) { let P = u32(S.balP); let c = u / bw; let M = u32(S.balM); let e = wx / bw * 0.5; let m0 = (M >> (u32(floor(c - e) + 64.0 * S.balP) % P)) & 1u; let m1 = (M >> (u32(floor(c + e) + 64.0 * S.balP) % P)) & 1u; let t = clamp((c + e - floor(c + e)) / max(2.0 * e, 1e-3), 0.0, 1.0); bal = mix(mix(f32(m0), f32(m1), t), f32(countOneBits(M)) / S.balP, smoothstep(0.8, 1.6, wx / bw)); }
    bal *= (1.0 - zo.x) * pw; g *= 1.0 - bal; sl = iv(Y, S.slab + 1.0, fh) * bal; if (S.rail < 1.5) { rail = iv(Y, S.slab, S.slab + 1.0) * bal * 0.55; } }
  if (S.pil > 0.0) { g *= 1.0 - pulse(u, 0.0, S.pil, bw * S.pilN, wx); } var mc = 0.0; if (mN > 1.5) { mc = pulse(v, (mN - 1.0) * fh, mN * fh, mN * fh, duv.y * 0.6); } g *= pw * (1.0 - mc); sl *= 1.0 - mc;
  if (v < gh) { g = iv(X, 0.35, bw - 0.35) * span(v, 0.3, gh - 1.2, duv.y); }
  let gl = g + rail + sl * 0.38; let blind = smoothstep(0.72, 0.86, q.y) * 0.3; let sweep = 0.1 * sin(u * 0.13 + z.y * 40.0 + v * 0.021) * sin(v * 0.047 + z.z * 40.0); let f = f0 * (1.0 + sweep + (q.x - 0.5) * select(0.72, 0.36, cw)) * (1.0 + (row.y - 0.5) * 0.24) * select(1.0, 0.5, row.x > 0.955) * mix(0.72, 1.0, sky) * (1.0 - blind); let inside = vec3f(0.03) + vec3f(0.36, 0.34, 0.3) * blind;
  var wA = wall * (1.0 + 0.1 * zo.y); if (S.accN > 0.5) { wA = mix(wA, S.accent, pulse(u, 0.0, bw * 0.5, bw * S.accN, wx)); } if (cw) { wA = mix(wall * 0.72, vec3f(S.mullL), 0.45); } wA = mix(wA, wall * 0.36, mc);
  let F = f * gl; let D = wA * max(1.0 - g - rail - sl, 0.0) + wall * 0.1 * sl + inside * g; s.albedo = F + D; s.metallic = luma(F) / max(luma(s.albedo), 1e-3); s.roughness = mix(S.wallR, 0.1, sqrt(clamp(gl, 0.0, 1.0))); s.ao = 1.0 - 0.5 * sl; s.normal = N; s.custom = vec3f(0.45, 0.0, 0.0); return s;
}
/** coated glazing: in the shade it is the bright sky one sees in it */
fn coated(f: vec3f, k: f32) -> vec3f { return min(mix(f, vec3f(luma(f)) * vec3f(0.94, 1.0, 1.08), 0.5) * (1.5 + 0.7 * k) + vec3f(0.02, 0.025, 0.031), vec3f(0.42)); }
fn facade(i: V, B: Bld, S: Sty, nIn: vec3f, w: vec3f, dist: f32, duv: vec2f) -> Surface {
  var s = surfaceDefault(); let up = vec3f(0.0, 1.0, 0.0); let N = nIn; let hz = length(N.xz); let T = select(vec3f(1.0, 0.0, 0.0), vec3f(N.z, 0.0, -N.x) / max(hz, 1e-4), hz > 1e-3); /* level faces have no horizontal tangent */ let U = cross(N, T); let seed = B.k >> 16u; let goff = f32((B.m >> 16u) & 255u) * 0.1; let par = f32(B.m >> 24u) * 0.05; let pit = (B.k & 256u) != 0u; let slope = f32(B.m >> 24u) * 0.01; let PC = paint(S.pal, h31(f32(seed), 21.0, 5u));
  let ty = i.id >> 20u; let H = B.o.w; let v = i.uv.y - goff; let floors = max(f32(B.m & 255u), 1.0); let fh = H / floors; let run = i.run;
  let bays = max(1.0, round(run / S.bay)); let bw = select(S.bay, run / bays, run > 0.0); let u = i.uv.x; let J = h31(f32(seed), 3.0, 5u);
  // wall paint: building tint, stains, age
  var wall = select(S.wall, unpack4x8unorm(B.wall).rgb, false); let wc = unpack4x8unorm(B.wall); wall = mix(S.wall, srgbToLinear(wc.rgb), wc.a); wall *= (1.0 + (J.x - 0.5) * S.jit * 2.4) * (vec3f(1.0) + (J.y - 0.5) * S.jit * vec3f(0.5, 0.0, -0.9)); let near = 1.0 - smoothstep(120.0, 700.0, dist);
  let fab = (B.k & 1024u) != 0u; let blank = select(S.shut < 0.0 && h31(floor(run * 7.0), 9.0, seed).x < -S.shut, ty == 9u, fab); // fabric houses know their party walls
  if ((B.k & 2048u) != 0u) { let lot = h31(floor(u / 11.5), floor(N.x * 2.0 + N.z * 5.0), seed); let tone = 0.82 + 0.36 * lot.y; wall = select(select(vec3f(0.45, 0.395, 0.315), vec3f(0.4, 0.37, 0.325), lot.x > 0.8), S.wall, lot.x < 0.52) * tone; } // far body of several lots
  if (S.shut < 0.0 && duv.y > fh * 0.26 && ty != 1u) { // storeys under three pixels: the mean façade, with window groups of whatever size still resolves as texture
    let dead = blank || v > H || v < 0.0; let cw = select((1.0 - 2.0 * S.mx / bw) * (1.0 - (S.sill + S.head) / fh), 0.0, dead); let lv = max(log2(max(duv.x / bw, duv.y / fh) * 1.5), 0.0); let l0 = floor(lv); let c0 = exp2(l0); let g0 = h31(floor(u / (bw * c0)), floor(v / (fh * c0)), seed).x; let g1 = h31(floor(u / (bw * c0 * 2.0)), floor(v / (fh * c0 * 2.0)), seed).x; let g = (mix(g0, g1, lv - l0) - 0.5) * select(1.15, 0.3, dead);
    s.albedo = mix(mix(wall, vec3f(0.33, 0.31, 0.275), select(0.0, 0.22, S.surf > 4.5)) * (1.0 - S.dirt * 0.16), vec3f(0.05, 0.047, 0.044), clamp(cw * (1.0 + g * 2.0), 0.0, 0.8)) * (1.0 + g * 0.22); s.albedo *= mix(0.72, 1.0, smoothstep(0.0, 9.0, v)); s.normal = N; s.roughness = 0.85; s.custom = vec3f(0.3, 0.0, 0.0); s.ao = mix(0.6, 1.0, smoothstep(-1.0, 11.0, v)); return s;
  }
  let tw_ = S.pal < 0.5 && S.shut >= 0.0 && S.kind < 0.5 && !fab && H > 15.0 && !blank; let mN = select(select(0.0, 15.0 + floor(J.z * 11.0), tw_ && floors > 24.0 && run > 0.0), S.mech, S.mech > 1.5 && floors > 12.0); let zz = h31(f32(seed), 8.0, 5u); let lodT = max(duv.x / bw, duv.y / fh); let dith = ign(i.pos.xy);
  if (tw_ && smoothstep(0.1, 0.17, lodT) > dith && v >= 0.0 && (v < H || run <= 0.0) && ty != 1u && ty != 2u && !(run > 0.0 && run < S.bay * 0.62)) {
    let VV = normalize(i.rel); let sky = streetSky(w, reflect(VV, N), 1.0); let gf = select(0.0, max(1.0, round(S.gndH / fh)) * fh, S.gnd > 0.5 && floors > 2.5); var fr = mix(S.glass, srgbToLinear(unpack4x8unorm(B.glass).rgb), unpack4x8unorm(B.glass).a); fr = coated(fr, J.y);
    return towerFar(S, N, wall * (1.0 - S.dirt * 0.12), fr, u, v, H, run, bw, bays, fh, mN, duv, seed, zz, sky, gf, dith);
  }
  let stain = vnoise(vec2f(u * 0.9 + f32(seed & 255u), v * 0.07)) * 0.5 + vnoise(vec2f(u * 0.13, v * 0.11 + f32(seed & 255u))) * 0.5; let grime = clamp(0.5 + 0.5 * stain, 0.0, 1.0); wall *= 1.0 - S.dirt * (0.24 * grime + 0.16 * smoothstep(3.0, 0.0, v));
  var wn = vec2f(0.0); if (S.surf + S.pal + S.baseH > 0.0) { // village surfaces: rubble plinth, rendered ground storey, masonry or timber above
    let under = v < 0.05; let ren = !under && v < S.baseH; let rub = under || (ren && S.pal < 0.5); let mat = select(select(S.surf, 0.0, ren), 1.0, rub); let col = select(select(wall, vec3f(0.66, 0.64, 0.58) * (0.86 + 0.2 * J.z) * (1.0 - 0.2 * grime), ren), select(vec3f(0.27, 0.255, 0.23), wall, S.kind > 0.5), rub); let k = skin(mat, max(S.plank, 0.1), col, vec2f(u, v), duv, seed); wall = k.a; wn = k.n;
    if (S.surf > 4.5 && S.surf < 5.5 && !under) { let fr = max(pulse(u + 0.16, 0.0, 0.32, bw * select(2.0, 1.0, bays < 2.5), duv.x), pulse(v + 0.12, 0.0, 0.3, fh, duv.y)); let cc = vec3f(0.33, 0.31, 0.275) * (1.0 + 0.2 * vnoise(vec2f(u, v) * 1.3)); wall = mix(wall, cc, fr); wn *= 1.0 - fr; }
    if (S.surf > 1.5 && S.surf < 3.5 && !ren) { wall *= mix(1.0, 0.7, smoothstep(H * 0.55, H + 1.0, v)); }                                       // larch blackens under the eaves
  }
  s.albedo = wall; s.roughness = S.wallR; s.normal = normalize(N + T * wn.x + U * wn.y); s.custom = vec3f(select(0.5, 0.28, S.wallR > 0.75), 0.0, 0.0); // rough mineral surfaces: weak specular even toward a low sun
  if (S.kind == 5.0) { // folded stone screen: a lattice of large triangles, thin enough to glow a little from behind
    let g = vec2f(u / S.bay, v / S.bay * 1.1547); let sk = vec2f(g.x - 0.5 * fract(g.y) - 0.5 * floor(g.y), g.y); let c = floor(sk); let ff = fract(sk); let upT = ff.x + ff.y < 1.0; let hh = h31(c.x * 2.0 + select(1.0, 0.0, upT), c.y, 5u); let sub = fract(g * 6.0 + vec2f(-0.5 * fract(g.y * 6.0), 0.0)); let e1 = min(min(ff.x, ff.y), abs(1.0 - ff.x - ff.y)) * S.bay; let ln = 1.0 - smoothstep(0.1, 0.2 + duv.x, e1); let ls = (1.0 - smoothstep(0.03, 0.07 + duv.x * 0.4, min(sub.x, sub.y))) * (1.0 - smoothstep(0.3, 1.0, duv.x)); s.albedo = wall * (0.82 + 0.34 * hh.x) * (1.0 - 0.45 * ln - 0.18 * ls); s.normal = normalize(N + T * (hh.y - 0.5) * 0.16 + U * (hh.z - 0.5) * 0.16); s.roughness = 0.5; return s; }
  if (ty == 5u) { let k = skin(3.0, 0.14, S.wall * 1.15, vec2f(u, v), duv, seed); let cut = pulse(u, 0.055, 0.085, 0.14, duv.x) * pulse(fract(v), 0.0, 1.0, 1.0, 0.01); s.albedo = k.a * (1.0 - 0.5 * cut); s.normal = normalize(N + T * k.n.x); return s; }
  if (ty == 6u) { s.albedo = petals(vec2f(u, v), duv.x); s.model = SM_FOLIAGE; s.custom = s.albedo * 0.4; s.roughness = 0.7; let h = hash22(vec2f(u, v) * 14.0) - 0.5; s.normal = normalize(N + T * h.x + U * (h.y + 0.4)); return s; }
  if (ty == 1u || ty == 2u || S.kind > 0.5 || (run > 0.0 && run < S.bay * 0.62)) {
    if (S.kind == 2.0) { let k = 1.0 - smoothstep(0.1, 0.3, duv.x); let ph = u * TAU / 0.33; s.normal = normalize(N + T * cos(ph) * 0.45 * k); s.albedo *= 0.94 + 0.06 * k * sin(ph); s.roughness = mix(0.6, S.wallR, k); s.albedo *= 1.0 - 0.5 * pulse(u, 0.0, 4.2, 18.0, duv.x) * step(v, 4.4) * step(1.0, v + 1.0); }
    if (S.kind == 4.0) { let l = pulse(v, 0.0, 0.11, 0.2, duv.y); let side = smoothstep(0.2, 0.6, fract(u * 0.31 + J.x)); s.albedo *= 1.0 - 0.45 * l * side; s.metallic = 0.25; }
    return s;
  }
  if (run > 0.0 && v > H - 0.02 && !pit) { s.albedo *= 0.96 + 0.08 * pulse(v - H, par - 0.2, par, 100.0, duv.y); return s; }        // parapet
  if (v < 0.0) { s.albedo *= select(0.8, 1.0, S.pal > 0.0); return s; }
  let ng = select(0.0, max(1.0, round(S.gndH / fh)), S.gnd > 0.5 && floors > 2.5); let k = floor(v / fh); let j = floor(u / bw); let x = u - j * bw; let y = v - k * fh; let V = normalize(uncurve(i.rel)); let d = vec3f(dot(V, T), dot(V, U), max(-dot(V, N), 0.03));
  let L = vec3f(dot(F.sunDir, T), dot(F.sunDir, U), dot(F.sunDir, N)); let isG = v < ng * fh; let mech = mN > 1.5 && (k % mN) == mN - 1.0;
  // pattern of this column
  let P = max(S.balP, 1.0); let q = u32(((j % P) + P) % P); let M = u32(S.balM); var bal = S.balP > 0.5 && ((M >> q) & 1u) == 1u; var zo = vec2f(0.0); if (tw_) { zo = order((j + 0.5) * bw, run, bays, bw, H, zz, 0.01); if (zo.x > 0.5) { bal = false; } } let bL = ((M >> ((q + u32(P) - 1u) % u32(P))) & 1u) == 1u; let bR = ((M >> ((q + 1u) % u32(P))) & 1u) == 1u; let share = select(0.0, f32(countOneBits(M)) / P, S.balP > 0.5);
  // openings that would run into the sloping edge of a gable are left out; one bay of some walls is the door
  let rl = H + slope * min(j * bw + S.mx, run - (j + 1.0) * bw + S.mx); let blind = blank || (pit && v > H - 0.02 - 0.3 * fh && k + 1.0 > floors - 0.01 && k * fh + fh - S.head > max(rl - 0.22, select(0.0, H, k < floors - 0.5))); let dh = h31(floor(run * 10.0), 4.0, seed); let isD = S.door > 0.0 && k == 0.0 && dh.x < S.door && j == floor(dh.y * bays); let vs = h31(j, k, seed + 41u); let hasS = S.shut > 0.0 && vs.x < S.shut && !isD; let sw = (bw - 2.0 * S.mx) * 0.5;
  let lod = select(smoothstep(0.09, 0.2, max(duv.x / bw, duv.y / fh)), 0.0, tw_); let R = reflect(V, N);

  // ---------- filtered look: everything as box-filtered coverage
  let colAA = smoothstep(0.25, 0.9, duv.x / bw); let bf = mix(select(0.0, 1.0, bal), share, colAA);
  let ox = pulse(u, S.mx, bw - S.mx, bw, duv.x); let oy = pulse(v, max(S.sill, S.slab), fh - S.head, fh, duv.y); let sp = select(0.0, pulse(v, 0.0, S.spand, fh, duv.y), S.spand > 0.0);
  let by = pulse(v, S.slab + select(0.0, 1.0, S.rail > 1.5), fh - 0.05, fh, duv.y); var cov = mix(ox * oy, by * 0.62, bf); let ml = pulse(u, 0.0, S.mull, bw / max(S.nx, 1.0), duv.x) * 0.9 + pulse(v, 0.0, S.mull * 1.4, fh, duv.y) * 0.6;
  var f0 = mix(S.glass, srgbToLinear(unpack4x8unorm(B.glass).rgb), select(unpack4x8unorm(B.glass).a, 0.0, pit || fab)); if (blind || isD) { cov = 0.0; } let inside = mix(vec3f(0.035, 0.035, 0.034), vec3f(0.3, 0.29, 0.27), S.curt * 0.34) ; let far = surfaceDefault(); var fs = far;
  if (tw_) { f0 = coated(f0, J.y); }
  let pass2 = sq(clamp(1.0 - 2.3 * luma(f0), 0.12, 1.0)) * 0.8; let hf = h31(j, k, seed); let cellv = 1.0 - smoothstep(0.35, 1.1, max(duv.x / bw, duv.y / fh));   // per-window variation survives until windows merge
  let sky = streetSky(w, R, 0.4 + 0.6 * lod); let f0s = f0 * mix(0.58, 1.0, sky);
  glassMat(&fs, f0s * (1.0 + (hf.x - 0.5) * 0.25 * cellv), inside * pass2 * (1.0 + (hf.y - 0.5) * 1.3 * cellv), S.glassR + 0.05);
  let shade = mix(1.0, 0.8, bf * smoothstep(0.5, 2.0, S.balc)); let gM = fs.metallic; let gA = fs.albedo * mix(1.0, shade, 1.0); let gR = fs.roughness;
  var wA = wall; if (S.accN > 0.5) { wA = mix(wA, S.accent, pulse(u, 0.0, bw * 0.5, bw * S.accN, duv.x)); } wA = mix(wA, vec3f(S.mullL), select(0.0, clamp(ml, 0.0, 1.0), S.mx < 0.01)); let slabL = select(0.0, pulse(v, 0.0, S.slab, fh, duv.y), S.slab > 0.0); if (S.mx < 0.01) { cov *= 1.0 - max(slabL, 0.0); cov *= 1.0 - clamp(ml, 0.0, 0.9) * 0.8; }
  if (S.pal > 0.0 && !blind) { let tw = S.trim; let wx = pulse(u, S.mx - tw, bw - S.mx + tw, bw, duv.x) * pulse(v, S.sill - tw, fh - S.head + tw, fh, duv.y); wA = mix(wA, select(PC, select(vec3f(0.62), vec3f(0.4, 0.38, 0.34), S.pal > 3.5), S.pal > 2.5 && S.pal < 4.5), clamp(wx - cov, 0.0, 1.0) * select(1.0, 0.0, isD));
    if (hasS) { let sx = pulse(u, S.mx - tw - sw, S.mx - tw, bw, duv.x) + pulse(u, bw - S.mx + tw, bw - S.mx + tw + sw, bw, duv.x); wA = mix(wA, PC, clamp(sx, 0.0, 1.0) * oy); } if (isD) { wA = mix(wA, PC * 0.7, ox * pulse(v, 0.0, 2.05, 1000.0, duv.y)); } }
  if (S.pil > 0.0) { cov *= 1.0 - pulse(u, 0.0, S.pil, bw * S.pilN, duv.x); }
  if (mech) { let lv = pulse(v, 0.05, 0.16, 0.22, duv.y); wA = wall * mix(0.62, 0.35, lv); cov = 0.0; }
  if (isG) { cov = pulse(u, 0.3, bw - 0.3, bw, duv.x) * pulse(v, 0.2, ng * fh - 1.1, ng * fh, duv.y); }
  if (!tw_ || blind) { s.normal = normalize(N + (T * wn.x + U * wn.y) * (1.0 - cov)); s.albedo = mix(wA, gA, cov); s.metallic = gM * cov * mix(1.0, 0.75, share); s.roughness = mix(S.wallR, gR, smoothstep(0.0, 1.0, cov)); s.ao = mix(1.0, 0.82, bf * by); s.custom.x = 0.5;
  if (sp > 0.0 && !mech && !isG) { s.albedo = mix(s.albedo, f0s * 0.9 + wall * 0.06, sp * 0.85 * (1.0 - clamp(ml, 0.0, 1.0))); }
  if (lod >= 0.999 || mech) { return s; } }

  // ---------- near look: openings with real depth, evaluated by ray casting inside the cell
  var o = surfaceDefault(); o.albedo = select(wA, wall, S.pal > 0.0); o.roughness = S.wallR; o.normal = normalize(N + T * wn.x + U * wn.y); let mullC = select(vec3f(S.mullL), PC, S.pal > 0.5 && S.pal < 1.5); let e = max(duv, vec2f(0.004)); var x0 = S.mx; var x1 = bw - S.mx; var y0 = max(S.sill, 0.0); var y1 = fh - S.head; var D = max(S.recess, 0.02); var nx = max(S.nx, 1.0); var ny = max(S.ny, 1.0); var Y = y; var Fh = fh;
  if (isG) { Fh = ng * fh; Y = v; x0 = 0.3; x1 = bw - 0.3; y0 = 0.15; y1 = Fh - 1.1; D = 0.45; nx = 2.0; ny = 1.0; }
  else if (bal) { D = S.balc; y0 = S.slab; y1 = fh - 0.02; x0 = select(0.14, -200.0, (bL && P > 1.0) || P < 1.5); x1 = select(bw - 0.14, 200.0, (bR && P > 1.0) || P < 1.5); if (P < 1.5) { x0 = select(-200.0, 0.09, j % 2.0 == 0.0); x1 = select(200.0, bw, j % 2.0 == 1.0); } }
  if (zo.x > 0.5 && !isG) { x0 = 0.06; x1 = bw - 0.06; y0 = 0.45; y1 = fh - 0.02; D = 0.1; nx = 2.0; ny = 1.0; }
  if (tw_ && !isG && run > 0.0) { let pe = order(u, run, bays, bw, H, zz, 0.02).y; if (pe > 0.5) { x0 = 1e3; } }
  if (isD) { y0 = 0.02; y1 = min(2.05, fh - 0.3); x0 = (bw - 1.0) * 0.5; x1 = x0 + 1.0; }
  if (S.pil > 0.0 && !isG && (j % S.pilN) == 0.0) { x0 = max(x0, S.pil); }
  var arch = 1e3; if (S.arch > 0.0 && !bal) { let r = (x1 - x0) * 0.5; let cx = (x0 + x1) * 0.5; let ay = y1 - r * S.arch; if (Y > ay) { let ex = (x - cx) / r; let ey = (Y - ay) / (r * S.arch); arch = 1.0 - sqrt(ex * ex + ey * ey); } }
  let inO = min(min(x - x0, x1 - x), min(Y - y0, y1 - Y)); let open = inO > 0.0 && arch > 0.0 && !blind;
  if (open) {
    let tz = D / d.z; let tx = select((x0 - x) / min(d.x, -1e-4), (x1 - x) / max(d.x, 1e-4), d.x > 0.0); let tyy = select((y0 - Y) / min(d.y, -1e-4), (y1 - Y) / max(d.y, 1e-4), d.y > 0.0); let t = min(tz, min(tx, tyy)); let p = vec3f(x, Y, 0.0) + d * t; let depth = p.z / D;
    // is the hit point in the sun? walk back out through the opening
    var lit = 0.0; if (L.z > 0.01) { let g = p.z / L.z; let a = p.xy + L.xy * g; let m = min(min(a.x - x0, x1 - a.x), y1 - a.y); lit = smoothstep(-0.02, 0.04, m); if (bal && S.rail > 1.5) { lit *= smoothstep(-0.02, 0.04, a.y - (y0 + select(1.0, 0.0, S.rail > 2.5))); } }
    if (tz <= t + 1e-5) {
      // back plane: glazing
      let gu = j * bw + p.x; let pw = select((x1 - x0) / nx, bw / nx, bal); let lx = select(p.x - x0, gu - floor(gu / bw) * bw, bal); let gy0 = select(y0, y0 + 0.08, bal); let gy1 = select(y1, fh - 0.28, bal); let pi = floor(lx / pw); let px = lx - pi * pw; let phh = (gy1 - gy0) / ny; let pk = floor((p.y - gy0) / phh); let py = p.y - gy0 - pk * phh;
      let hid = h31(floor(gu / bw) * 8.0 + pi, k * 4.0 + pk, seed + 17u); let room = h31(floor(gu / bw), k, seed + 91u); let mw = S.mull; let ed = min(min(px, pw - px) - mw * 0.5, min(py, phh - py) - mw * 0.5); let fr = 1.0 - smoothstep(-e.x * 0.5, e.x * 0.5, ed); let solid = bal && (p.y > gy1 || p.y < gy0 || fract(gu / bw * 0.5 + 0.13) < select(0.0, 0.16, P > 1.5));
      if (isD) { let bd = pulse(p.x, 0.0, 0.012, 0.16, e.x); o.albedo = PC * (0.75 - 0.35 * bd); o.normal = N; o.roughness = 0.6; if (S.pal > 2.5) { o.albedo = vec3f(0.12, 0.06, 0.03) * (1.0 - 0.4 * bd); } }
      else if (solid) { o.albedo = wall * 0.92; o.normal = N; o.roughness = S.wallR; } else {
        // room behind the pane: curtains, blinds, a shallow box with floor, ceiling and back wall
        let rw = select(bw, x1 - x0, !bal); let rx = clamp(lx / max(rw, 0.1), 0.0, 1.0); let depR = 4.5; let tb = depR / d.z; let hy = p.y + d.y * tb; var c = vec3f(0.05, 0.047, 0.043); let tc = select((y0 - p.y) / min(d.y, -1e-3), (y1 + 0.2 - p.y) / max(d.y, 1e-3), d.y > 0.0);
        if (tc < tb) { c = select(vec3f(0.06, 0.05, 0.04), vec3f(0.11, 0.108, 0.1), d.y > 0.0) * exp(-tc * d.z * 0.35); } let sx = p.x + d.x * min(tb, tc); c *= 0.75 + 0.5 * step(0.5, fract(sx / 3.1 + room.x)); c += 0.05 * room.z * step(0.55, fract(sx * 0.7 + room.y)) * step(hy, y0 + 1.0);
        let cw = select(0.12 + 0.2 * room.y, 1.0, room.x < S.curt * 0.55); let drape = step(rx, cw * 0.5) + step(1.0 - rx, cw * 0.5); if (drape > 0.0 && S.curt > 0.01) { let fold = 0.85 + 0.15 * sin(gu * 42.0 + sin(gu * 7.0)); c = mix(vec3f(0.46, 0.44, 0.4), vec3f(0.4, 0.33, 0.25), room.z) * fold * 0.62; }
        if (room.y < S.curt * 0.4) { let bh = y1 - (y1 - y0) * (0.25 + 0.6 * room.z); if (p.y > bh) { c = vec3f(0.42, 0.41, 0.38) * 0.7; } }
        var gn = N + T * ((hid.x - 0.5) * 2.0 * S.tilt + (px / pw - 0.5) * S.tilt * 1.3) + U * ((hid.y - 0.5) * 2.0 * S.tilt + (py / phh - 0.5) * S.tilt * 0.9); gn = normalize(gn); let sk2 = streetSky(w, reflect(V, gn), 0.12); let tint = f0 * (0.9 + 0.2 * hid.z) * mix(0.55, 1.0, sk2); glassMat(&o, tint, c * pass2, S.glassR * (0.8 + 0.6 * hid.z)); o.normal = gn;
        if (room.x > 1.0 - S.lit * 0.5) { o.albedo = max(o.albedo, vec3f(0.24, 0.17, 0.09) * (0.6 + 0.6 * step(0.5, fract(gu * 0.9 + room.y)))); o.custom.z = 0.0042; }
        if (S.spand > 0.0 && y < S.spand && !isG) { glassMat(&o, tint * 0.85, wall * 0.1, S.glassR * 1.5); o.custom.z = 0.0; }
        o.albedo = mix(o.albedo, mullC * (0.9 + 0.2 * J.y), fr); o.metallic = mix(o.metallic, 0.2, fr); o.roughness = mix(o.roughness, 0.45, fr); o.normal = normalize(mix(o.normal, N, fr));
      }
      o.ao = mix(1.0, 0.55, clamp(D * 0.45, 0.0, 1.0)) * (0.65 + 0.35 * smoothstep(0.0, 0.5 + D * 0.3, y1 - p.y)); if (lit < 0.5) { if (o.metallic < 0.5) { o.normal = shadowed(o.normal); } else { o.albedo *= vec3f(0.97); } }
    } else {
      let vert = tyy < tx; o.normal = select(T * -sign(d.x), U * -sign(d.y), vert); o.albedo = select(wall, select(wall * 0.95, mix(wall, vec3f(0.3, 0.27, 0.23), 0.6), d.y < 0.0), vert); o.albedo *= vec3f(0.92, 0.87, 0.78); o.roughness = 0.8; o.ao = mix(0.85, 0.35, clamp(depth, 0.0, 1.0)); if (lit < 0.5 || dot(o.normal, F.sunDir) < 0.0) { o.normal = shadowed(o.normal); }
    }
    // railing in the outer plane
    if (bal && !isG && S.rail > 0.5) { let ry = Y - S.slab; if (ry < 1.05) {
      if (S.rail < 1.5) { let post = pulse(u, 0.0, 0.05, bw / 3.0, e.x); let top = smoothstep(0.98 - e.y, 0.99, ry); let g = max(post, top); o.albedo = mix(mix(o.albedo, vec3f(0.3, 0.38, 0.38), 0.38), vec3f(0.55), g); o.metallic = mix(max(o.metallic * 0.6, 0.16), 0.3, g); o.roughness = mix(0.16, 0.4, g); o.normal = normalize(mix(o.normal, N, 0.75)); }
      else if (S.rail < 2.5) { o.albedo = wall * 0.98; o.normal = N; o.roughness = S.wallR; o.ao = 1.0; o.metallic = 0.0; o.custom.z = 0.0; }
      else { let g = max(pulse(u, 0.0, 0.03, 0.13, e.x), smoothstep(0.97, 1.0, ry)); o.albedo = mix(o.albedo, vec3f(0.12, 0.11, 0.1), g); o.metallic *= 1.0 - g; o.normal = normalize(mix(o.normal, N, g)); o.roughness = mix(o.roughness, 0.5, g); }
    } }
  } else {
    // plane of the wall: slab edges, shadow gaps, joints
    if (isG) { let sign = step(y1 + 0.15, Y) * step(Y, Fh - 0.2); let sh = h31(j, 1.0, seed + 5u); if (S.gnd < 1.5 && sign > 0.0) { o.albedo = mix(wall * 0.8, vec3f(0.08) + sh * vec3f(0.35, 0.3, 0.3), step(0.35, sh.y)); o.roughness = 0.4; } }
    else if (S.pal > 0.0) { if (!blind) { // painted surround, shutters, flower boxes in the wall plane
        let dO = max(max(x0 - x, x - x1), max(y0 - Y, Y - y1)); let tw = S.trim; if (arch < 0.0 && dO < 0.0) { o.albedo = wall; } else if (dO < tw) { o.albedo = select(PC, select(vec3f(0.6, 0.59, 0.55), vec3f(0.4, 0.38, 0.34), S.pal > 3.5), S.pal > 2.5 && S.pal < 4.5) * (0.92 + 0.1 * vnoise(vec2f(u, v) * 9.0)); if (isD) { o.albedo = PC * 0.8; } o.normal = N; o.roughness = 0.6; }
        let ax = select(x0 - tw - x, x - x1 - tw, x > (x0 + x1) * 0.5); if (hasS && ax > 0.0 && ax < sw && Y > y0 - 0.03 && Y < y1 + 0.03) { let inn = min(min(ax, sw - ax), min(Y - y0 + 0.03, y1 + 0.03 - Y)); let sl = fract(Y / 0.055); let kk = 1.0 - smoothstep(0.015, 0.04, e.y); o.albedo = PC * (1.0 - 0.4 * kk * step(0.06, inn) * smoothstep(0.75, 1.0, sl)) * (0.9 + 0.2 * vs.z); o.normal = normalize(N + U * (sl - 0.5) * 0.5 * kk * step(0.06, inn)); o.roughness = 0.55; }
        if (S.flower > 0.0 && vs.y < S.flower && !isD && x > x0 - 0.08 && x < x1 + 0.08 && Y < y0 - 0.02 && Y > y0 - 0.36) { let hh = y0 - 0.1 - 0.14 * hash21(vec2f(u * 11.0, 3.0)); if (Y > y0 - 0.24) { o.albedo = petals(vec2f(u, v), e.x); o.roughness = 0.7; } else { o.albedo = vec3f(0.1, 0.05, 0.028); } o.normal = N; }
      } o.ao = 1.0; }
    else { let sl = step(y, S.slab); o.albedo *= mix(1.0, 1.06, sl); let jt = 1.0 - near * 0.18 * max(pulse(v, 0.0, 0.02, fh, e.y), pulse(u, 0.0, 0.015, bw, e.x)); o.albedo *= jt; o.ao = 1.0 - 0.25 * smoothstep(0.35, 0.0, S.slab + 0.35 - y) * step(S.slab, y) * step(0.01, S.slab); }
  }
  let mixf = lod; o.albedo = mix(o.albedo, s.albedo, mixf); o.normal = normalize(mix(o.normal, N, mixf)); o.roughness = mix(o.roughness, s.roughness, mixf); o.metallic = mix(o.metallic, s.metallic, mixf); o.ao = mix(o.ao, s.ao, mixf); o.custom = vec3f(0.5, 0.0, o.custom.z * (1.0 - mixf)); return o;
}

fn satellite(w: vec2f) -> vec3f { let l = terrainLevel(w); let k = 1.0 / (2.0 * F.terrainInfo.y * exp2(l)); return textureSampleGrad(colorTex, sLinear, levelUV(w, l), i32(l), dpdx(w) * k, dpdy(w) * k).rgb; }

fn rcDust(B: Bld) -> vec3f { return srgbToLinear(unpack4x8unorm(B.glass).rgb); }
fn roof(i: V, B: Bld, S: Sty, n: vec3f, w: vec3f, dist: f32) -> Surface {
  var s = surfaceDefault(); let seed = B.k >> 16u; let fl = i.id >> 20u; let ty = (B.m >> 8u) & 255u; let J = h31(f32(seed), 9.0, 3u); s.normal = n; let p = w.xz; let px = max(length(dpdx(p)), length(dpdy(p))); let sat = satellite(p); let wc = unpack4x8unorm(B.wall); let wall = mix(S.wall, srgbToLinear(wc.rgb), wc.a);
  let pit = (B.k & 256u) != 0u; let rc = srgbToLinear(unpack4x8unorm(B.glass).rgb); let timber = vec3f(0.1, 0.062, 0.04) * (0.8 + 0.5 * J.x);
  if (pit && (n.y < -0.2 || (fl & 16u) != 0u)) { let q = select(p, vec2f(dot(p, vec2f(n.z, -n.x)), w.y), (fl & 16u) != 0u); let b = 1.0 - 0.4 * pulse(q.x, 0.0, 0.015, 0.16, px); s.albedo = select(timber * b, mix(rc, vec3f(luma(rc)), 0.3) * 0.7, ty == 4u && (fl & 16u) != 0u); s.roughness = 0.75; if (n.y < -0.2) { s.normal = shadowed(n); s.ao = 0.75; } return s; }
  if (n.y < -0.5) { s.albedo = wall * 0.8; s.normal = shadowed(n); return s; }
  if (((fl & 3u) != 0u) && S.kind == 1.0 && S.surf > 0.5 && S.plank > 0.45) { let g = fbm2(p * 0.5 + J.xy * 20.0, 3); s.albedo = mix(S.wall, sat, 0.45 + 0.3 * smoothstep(-0.2, 0.4, g)) * (1.0 + 0.18 * g + 0.12 * vnoise(p * 5.0) * (1.0 - smoothstep(0.05, 0.3, px))); s.normal = normalize(n + vec3f(vnoise(p * 1.7), 0.0, vnoise(p.yx * 1.9)) * 0.12); s.roughness = 0.92; s.custom.x = 0.3; return s; } // wall tops and causeways under blown sand
  if ((fl & 1u) != 0u) { s.albedo = wall * 0.95; s.roughness = 0.8; return s; }
  if ((fl & 2u) != 0u) { s.albedo = S.wall * (0.75 + 0.3 * J.x); s.roughness = 0.5; let fan = length(fract(p / 1.3) - 0.5); if (S.kind == 4.0) { s.albedo *= mix(1.0, select(1.0, 0.25, fan < 0.36), 1.0 - smoothstep(0.2, 0.6, px)); } return s; }
  let grain = fbm2(p * 0.35 + J.xy * 40.0, 3); let fine = vnoise(p * 9.0) * (1.0 - smoothstep(0.03, 0.12, px));
  if (pit && (fl & 4u) != 0u) { // village roofs in their mapped colour: corrugated sheet, clay or concrete tiles, slate and shingle
    let dn = normalize(n.xz + vec2f(1e-5, 0.0)); let a = dot(p, dn) / max(n.y, 0.2); let b = dot(p, vec2f(-dn.y, dn.x)); let bt = vec3f(-dn.y, 0.0, dn.x); let dw = vec3f(dn.x, 0.0, dn.y);
    if (ty == 4u) {
      let k = 1.0 - smoothstep(0.07, 0.16, px); let sheet = h31(floor(b / 0.85), floor(a / 2.4 + 0.37), seed); let seam = max(pulse(a + 0.9, 0.0, 0.035, 2.4, px), pulse(b, 0.0, 0.02, 0.85, px)); let rust = smoothstep(0.35, 0.75, vnoise(p * 0.8 + J.xy * 30.0) * 0.6 + vnoise(vec2f(b * 5.0, a * 0.5)) * 0.4 + (J.z - 0.6)); s.albedo = rc * (0.86 + 0.28 * sheet.x) * (1.0 + 0.12 * grain); s.albedo = mix(s.albedo, vec3f(0.17, 0.075, 0.035), rust * 0.6); s.albedo *= 1.0 - 0.35 * seam;
      s.normal = normalize(n + bt * sin(b * TAU / 0.19) * 0.42 * k); s.roughness = mix(0.42, 0.75, max(rust, 0.4 * (1.0 - k))); s.metallic = 0.12 * (1.0 - rust); return s;
    }
    let sz = select(vec2f(0.24, 0.29), vec2f(0.2, 0.16), ty == 8u); let row = floor(a / sz.y); let fa = a / sz.y - row; let bb = b / sz.x + 0.5 * (row % 2.0); let g = h31(floor(bb), row, seed); let fb = fract(bb); let k = 1.0 - smoothstep(0.06, 0.2, px); let moss = smoothstep(0.1, 0.6, vnoise(p * 0.5 + J.zy * 20.0)) * step(0.45, J.y);
    s.albedo = rc * (1.0 + 0.14 * grain) * (1.0 + k * (g.x - 0.5) * 0.55) * (vec3f(1.0) + (g.y - 0.5) * k * vec3f(0.2, 0.0, -0.2)); s.albedo = mix(s.albedo, vec3f(0.075, 0.08, 0.035), moss * 0.35); s.albedo *= 1.0 - k * (0.5 * smoothstep(0.86, 1.0, fa) + 0.25 * smoothstep(0.08, 0.0, min(fb, 1.0 - fb) * 2.0 * sz.x)); s.normal = normalize(n + (dw * (fa - 0.35) * 0.3 + bt * select(cos(fb * TAU) * 0.18, 0.0, ty == 8u)) * k); s.roughness = 0.8; return s;
  }
  if ((fl & 4u) != 0u || (ty == 3u && n.y < 0.98)) { // pitched, tiled
    let dn = normalize(n.xz + vec2f(1e-5, 0.0)); let a = dot(p, dn) / max(n.y, 0.2); let b = dot(p, vec2f(-dn.y, dn.x)); let k = 1.0 - smoothstep(0.08, 0.22, px); let row = fract(a / 0.36); let wave = cos(b * TAU / 0.24); let g = hash22(vec2f(floor(b / 0.24), floor(a / 0.36)) + 0.5); let hue = J.x;
    let base = mix(mix(vec3f(0.34, 0.15, 0.085), vec3f(0.43, 0.27, 0.16), smoothstep(0.35, 0.75, hue)), vec3f(0.3, 0.26, 0.21), step(0.86, hue)); let ls = luma(sat); s.albedo = mix(base, base * clamp(ls / 0.22, 0.6, 1.5), 0.4) * (0.92 + 0.16 * grain) * (1.0 + k * (g.x - 0.5) * 0.3) * (1.0 - k * 0.45 * smoothstep(0.14, 0.0, row)); s.roughness = 0.72;
    let bt = vec3f(-dn.y, 0.0, dn.x); s.normal = normalize(n + bt * -sin(b * TAU / 0.24) * 0.45 * k + vec3f(dn.x, 0.0, dn.y) * 0.18 * k * (row - 0.5)); return s;
  }
  switch (ty) {
    case 0u: { s.albedo = clamp(mix(sat, vec3f(luma(sat)) * vec3f(1.04, 1.0, 0.94), 0.25), vec3f(0.06), vec3f(0.62)) * (1.0 + 0.1 * grain + 0.12 * fine); s.roughness = 0.85; }
    case 2u: { let t = 1.0 - max(pulse(p.x, 0.0, 0.03, 0.6, px), pulse(p.y, 0.0, 0.03, 0.6, px)) * 0.3; s.albedo = vec3f(0.44, 0.41, 0.36) * (0.9 + 0.22 * grain + 0.1 * fine) * t; s.roughness = 0.8; }
    case 4u: { let rb = cos(dot(p, vec2f(0.8, 0.6)) * TAU / 0.4); let k = 1.0 - smoothstep(0.08, 0.2, px); s.albedo = vec3f(0.6, 0.6, 0.58) * (0.92 + 0.14 * grain); s.normal = normalize(n + vec3f(0.8, 0.0, 0.6) * rb * 0.25 * k); s.roughness = 0.45; s.metallic = 0.15; }
    case 5u: { s.albedo = vec3f(0.66, 0.65, 0.62) * (0.88 + 0.2 * grain); s.roughness = 0.6; }
    case 6u: { s.albedo = vec3f(0.4, 0.3, 0.2) * (0.9 + 0.2 * grain) * (1.0 - 0.3 * pulse(p.x, 0.0, 0.02, 0.15, px)); s.roughness = 0.7; }
    case 7u: { glassMat(&s, vec3f(0.14, 0.18, 0.2), vec3f(0.05), 0.1); s.albedo = mix(s.albedo, vec3f(0.5), max(pulse(p.x, 0.0, 0.12, 2.0, px), pulse(p.y, 0.0, 0.12, 2.0, px))); }
    case 8u: { let r = 1.0 - 0.3 * pulse(p.y, 0.0, 0.05, 0.4, px); s.albedo = vec3f(0.13, 0.12, 0.115) * (0.85 + 0.3 * grain) * r; s.roughness = 0.7; }
    case 10u: { s.model = SM_WATER; s.albedo = vec3f(0.03, 0.2, 0.24); let a = vnoise2d(p * 1.7 + F.time * 0.35).yz * 0.02 + vnoise2d(p * 4.1 - F.time * 0.5).yz * 0.008; let k = 1.0 - smoothstep(0.1, 0.5, px); s.normal = normalize(vec3f(a.x * k, 1.0, a.y * k)); s.custom = vec3f(0.0, 0.0006 * 8.0 + 0.002 * (1.0 - k), 0.0); s.roughness = 0.06; }
    case 11u: { let q = p * 0.31 + J.xy * 50.0; let a = vnoise(q); let b = vnoise(q * 3.7 + 9.0) * (1.0 - smoothstep(0.6, 2.4, px)); let d = smoothstep(0.35, 0.8, vnoise(q * 1.7 + 31.0) * 0.6 + b * 0.5); let cell = h31(floor((p.x + p.y * 0.35) / 12.0), floor((p.y - p.x * 0.35) / 11.0), seed); s.albedo = rcDust(B) * select(0.92 + 0.3 * J.x, 0.72 + 0.6 * cell.x, (B.k & 2048u) != 0u) * (1.0 + 0.2 * a + 0.22 * b); s.albedo = mix(s.albedo, vec3f(0.16, 0.135, 0.11), d * 0.5); s.albedo *= 1.0 + 0.16 * fine; s.roughness = 0.92; s.custom.x = 0.3; } // dust, rubble, tar patches
    default: { s.albedo = mix(vec3f(0.3, 0.285, 0.26), vec3f(0.42, 0.4, 0.37), J.y) * (0.86 + 0.28 * grain + 0.14 * fine); s.albedo *= 1.0 - 0.35 * smoothstep(0.35, 0.7, vnoise(p * 0.11 + J.yz * 60.0)) * 0.6; s.roughness = 0.9; }
  }
  if (ty == 9u) { let c = (i.uv - 0.0); let r = length(c); let aa = px + 0.02; let ring = 1.0 - smoothstep(0.35, 0.35 + aa, abs(r - 8.5)); let hh = max(step(abs(abs(c.x) - 1.7), 0.45) * step(abs(c.y), 3.2), step(abs(c.x), 1.7) * step(abs(c.y), 0.45)); s.albedo = mix(select(s.albedo, vec3f(0.2, 0.32, 0.22), r < 10.5), vec3f(0.72), max(ring, hh)); }
  return s;
}

const SANDTONE = vec3f(1.3309, 0.9511, 0.5096); // terrain look.sand over its luminance (src/render/terrain/index.ts)
/** wind-blown sand: the terrain's colour rule and texture (same tile, same phase), plus ripples across the wind and gravel in the hollows */
fn sandBank(n: vec3f, w: vec3f, dist: f32) -> Surface {
  var s = surfaceDefault(); let p = w.xz; let px = max(length(dpdx(p)), length(dpdy(p))); let img = satellite(p); let base = mix(img, luma(img) * SANDTONE, 0.7 * smoothstep(0.97, 1.12, img.r / max(img.g, 1e-3))); let near = smoothstep(260.0, 30.0, dist);
  let q = p / 2.6; let q2 = mat2x2f(0.819, 0.574, -0.574, 0.819) * p / 9.62; let avg = textureSampleLevel(sandA, sLinear, vec2f(0.5), 8.0).rgb; let c = textureSampleBias(sandA, sRepeat, q, -0.7); let c2 = textureSampleBias(sandA, sRepeat, q2, -0.7); let m = textureSampleBias(sandN, sRepeat, q, -0.7); let m2 = textureSampleBias(sandN, sRepeat, q2, -0.7);
  let a = (c.rgb / avg) * mix(vec3f(1.0), c2.rgb / avg, 0.55); s.albedo = base * mix(vec3f(1.0), clamp(a, vec3f(0.25), vec3f(2.6)), near * 0.85); var nn = ((m.xy - 0.5) * 2.0 + (m2.xy - 0.5) * 1.1) * near * 0.75;
  let slope = 1.0 - n.y; let wob = vnoise(p * 0.45) * 0.9 + vnoise(p * 1.3) * 0.25; let k1 = (1.0 - smoothstep(0.03, 0.1, px)) * smoothstep(0.02, 0.1, slope) * smoothstep(-0.5, 0.3, vnoise(p * 0.21 + 4.0)); let ph = dot(p, vec2f(0.24, 0.97)) * 46.0 + wob * 7.0; nn += vec2f(0.24, 0.97) * cos(ph) * 0.17 * k1; s.albedo *= 1.0 + 0.05 * sin(ph) * k1;
  let gr = hash22(p * 17.0); let gk = step(0.93 + 0.05 * slope * 4.0, gr.x) * (1.0 - smoothstep(0.02, 0.07, px)); s.albedo = mix(s.albedo, vec3f(0.36, 0.31, 0.245) * (0.6 + 0.8 * gr.y), gk * 0.8);
  s.normal = normalize(n + vec3f(nn.x, 0.0, -nn.y)); s.roughness = 0.9; s.ao = mix(1.0, m.w, near * 0.8); s.custom = vec3f(0.3, 0.0, 0.0); return s;
}
fn finish(i: V, sIn: Surface) -> GBufOut { var s = sIn; let r = uncurve(i.rel); s.velocity = velocityUV(relToClipNJ(r), prevRelToClip(r + F.camDelta)); return packGBuffer(s); }
@fragment fn fsWall(i: V) -> GBufOut { let B = blds[i.id & 0xfffffu]; let S = sty(B.k & 255u); let r = uncurve(i.rel); let duv = max(abs(dpdx(i.uv)) + abs(dpdy(i.uv)), vec2f(1e-4)); return finish(i, facade(i, B, S, normalize(i.n), r + F.camPos, length(r), duv)); }
@fragment fn fsRoof(i: V) -> GBufOut { let B = blds[i.id & 0xfffffu]; let S = sty(B.k & 255u); let r = uncurve(i.rel); return finish(i, roof(i, B, S, normalize(i.n), r + F.camPos, length(r))); }
@fragment fn fsMesh(i: V, @builtin(front_facing) ff: bool) -> GBufOut {
  let B = blds[i.id & 0xfffffu]; let S = sty(B.k & 255u); let r = uncurve(i.rel); let duv = max(abs(dpdx(i.uv)) + abs(dpdy(i.uv)), vec2f(1e-4)); var n = normalize(i.n); if (!ff) { n = -n; }
  let isRoof = abs(n.y) > 0.72 && (S.kind < 0.5 || S.kind == 2.0); let w = r + F.camPos; if (isRoof) { return finish(i, roof(i, B, S, n, w, length(r))); }
  if (S.kind == 6.0) { return finish(i, sandBank(n, w, length(r))); }
  if (S.kind == 3.0) { var s = surfaceDefault(); s.albedo = S.wall * (0.97 + 0.05 * vnoise(i.uv * 0.2)) * (1.0 - 0.22 * max(pulse(i.uv.x, 0.0, 0.14, S.bay, duv.x), pulse(i.uv.y, 0.0, 0.14, S.floorH, duv.y))); s.normal = n; s.roughness = S.wallR; s.model = SM_CLOTH; s.custom = vec3f(0.2, 0.25, 0.0); return finish(i, s); }
  var o = facade(i, B, S, n, w, length(r), duv); let ao = clamp((length(i.n) - 0.25) / 0.75, 0.0, 1.0); o.ao *= ao; o.albedo *= mix(0.5, 1.0, ao); return finish(i, o);
}
`;
